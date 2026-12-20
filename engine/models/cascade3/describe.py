"""Declarative Cascade-3 (`cascade3`) model description on TandemEngine's shared passes and WindowJointServing.

52-layer hybrid backbone (`23 MixMamba2` + `6 Cascade3NoPEAttn` + `23 MoE` non-gated ReLU^2)
over `ResidualAdd(add_rms, eps, add2=add2)` with exact 2-rounding MoE seam, family-scoped EXL3 `mul1`
support, bounded `GraphCache`, and lookup speculation.
"""

from __future__ import annotations

import os

import torch

from engine.methods.formats.bf16_rows import row_invariant_bf16
from engine.methods.manifest import Manifest
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.linear import Linear
from engine.methods.ops.mix_mamba2 import MixMamba2
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.mlp_moe import MoE
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_add import ResidualAdd
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities, CostModel
from engine.models.cascade3 import knobs as _knobs  # noqa: F401
from engine.models.cascade3.attn import Cascade3NoPEAttn
from engine.models.cascade3.config import Cascade3Config
from engine.models.cascade3.exl3_format import (
    Cascade3Exl3Format,
    Cascade3Exl3Weight,
    Cascade3FP32Format,
    Cascade3SharedRelu2Op,
    make_exl3_kernels,
)
from engine.models.cascade3.guards import (
    install_cascade3_runtime_guards,
    last_graph_safe,
    ops_graph_safe,
    set_last_graph_safe,
)
from engine.models.cascade3.load import LoadedCascade3, load_cascade3_weights
from engine.models.cascade3.moe import (
    Cascade3Combine,
    Cascade3Exl3Relu2Bank,
    Cascade3Experts,
    add2,
    add_rms,
    make_router_select,
)
from engine.models.cascade3.spec import DEFAULT_CARD_SAMPLING
from engine.models.cascade3.tokenizer import load_tokenizer
from engine.settings import SETTINGS as _S

BLOCK_ROWS = 64
CHUNK_ROWS = 4096
CHUNK_PARTS = 8
PREFILL_WINDOW = 4

MODULES = (
    "engine/methods/execution.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/formats/bf16_rows.py",
    "engine/methods/formats/expert_bank.py",
    "engine/methods/ops/base.py",
    "engine/methods/ops/embed.py",
    "engine/methods/ops/head.py",
    "engine/methods/ops/linear.py",
    "engine/methods/ops/mix_mamba2.py",
    "engine/methods/ops/mlp_combine.py",
    "engine/methods/ops/mlp_dense.py",
    "engine/methods/ops/mlp_moe.py",
    "engine/methods/ops/norm_gated.py",
    "engine/methods/ops/pick.py",
    "engine/methods/ops/residual_add.py",
    "engine/methods/ops/route_topk.py",
    "engine/methods/passes/graphs.py",
    "engine/methods/passes/plan.py",
    "engine/methods/passes/runtime.py",
    "engine/methods/passes/stage.py",
    "engine/methods/passes/state.py",
    "engine/models/cascade3/__init__.py",
    "engine/models/cascade3/arch.py",
    "engine/models/cascade3/attn.py",
    "engine/models/cascade3/config.py",
    "engine/models/cascade3/describe.py",
    "engine/models/cascade3/exl3_format.py",
    "engine/models/cascade3/guards.py",
    "engine/models/cascade3/kernels.py",
    "engine/models/cascade3/knobs.py",
    "engine/models/cascade3/load.py",
    "engine/models/cascade3/moe.py",
    "engine/models/cascade3/spec.py",
    "engine/models/cascade3/tokenizer.py",
    "tools/exl3_linear.py",
    "tools/exl3_relu2.py",
    "tools/fn_prefill_kernels.py",
    "tools/k_exl3_relu2_fp8.py",
    "tools/k_exl3_rows128.py",
    "tools/k_mamba2_sm121.py",
    "tools/k_nope_gqa.py",
)

CAPS = Capabilities(
    caches=True,
    side_slots=True,
    anchor_grid=CHUNK_ROWS,
    shadow=False,
    joint_verify=True,
    side_lane=False,
    joint_plain=True,
    prompt_rows=False,
    reread_end=False,
    grid_only=True,
)


def manifest() -> Manifest:
    return Manifest(arch="cascade3", modules=MODULES)


_FP8_DENSE_SKIP_TAGS = frozenset(("mamba_in", "mamba_out", "attn_qkv", "attn_o", "shared"))


def parse_fp8_dense_skip(spec: str) -> frozenset[str]:
    """Parse `CASCADE3_FP8_DENSE_SKIP` comma-separated projection tags (`mamba_in`, `mamba_out`, `attn_qkv`, `attn_o`, `shared`, `all`)."""
    raw = (spec or "").strip()
    if not raw:
        return frozenset()
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    out: set[str] = set()
    for tok in tokens:
        if tok == "all":
            out.update(_FP8_DENSE_SKIP_TAGS)
        elif tok in _FP8_DENSE_SKIP_TAGS:
            out.add(tok)
        else:
            raise ValueError(
                f"Unknown CASCADE3_FP8_DENSE_SKIP tag {tok!r}; expected 'all' or subset of {sorted(_FP8_DENSE_SKIP_TAGS)}"
            )
    return frozenset(out)


def _self_check_status(sc_info: dict | None) -> str:
    if sc_info is None:
        return "skipped"
    return "passed" if bool(sc_info.get("ok")) else "failed"


def _lin(w, fmts, *, label: str = "", f32: bool = False) -> Linear:
    if isinstance(w, (list, tuple)):
        return Linear(None, fmts, parts=tuple(w), label=label, f32=f32)
    return Linear(w, fmts, label=label, f32=f32)


def describe(
    cfg: Cascade3Config,
    loaded: LoadedCascade3,
    device: str = "cuda",
    max_len: int = 32768,
    *,
    exact_chunk: bool | None = None,
    mamba_kernels=None,
    attn_kernels=None,
    exl3_kernels=None,
    fp8_moe_prefill: bool | None = None,
) -> Model:
    """Build declarative `passes.plan.Model` for Cascade-3 (`M` Mamba-2, `*` NoPE GQA, `E` ReLU^2 MoE)."""
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    W = loaded.W
    dt = W["embeddings.weight"].dtype
    use_exact_chunk = (_S.get("CASCADE3_EXACT_CHUNK") == "1") if exact_chunk is None else bool(exact_chunk)
    sm121_on = is_cuda and (_S.get("CASCADE3_SM121_KERNELS") != "0")
    mamba_bf16_bmm = _S.get("CASCADE3_MAMBA_BF16_BMM") != "0"
    fp8_prefill_on = is_cuda and (_S.get("CASCADE3_FP8_PREFILL") != "0")
    fp8_dense_skip = parse_fp8_dense_skip(_S.get("CASCADE3_FP8_DENSE_SKIP") or "")
    fp8_moe_on = (
        (is_cuda and (_S.get("CASCADE3_FP8_MOE_PREFILL") != "0"))
        if fp8_moe_prefill is None
        else (is_cuda and bool(fp8_moe_prefill))
    )
    dense_fp8_cache_on = _S.get("CASCADE3_DENSE_FP8_CACHE") != "0"

    if mamba_kernels is None and sm121_on:
        from tools.k_mamba2_sm121 import Mamba2SM121Kernels

        # Single shared instance across all 23 Mamba-2 layers (required by MixMamba2.commit_layers_multi).
        mamba_kernels = Mamba2SM121Kernels(n_groups=cfg.n_groups, bf16_bmm=mamba_bf16_bmm)
    if attn_kernels is None and sm121_on:
        from tools.k_nope_gqa import NoPEGQAKernels

        # Single shared instance + bounded preallocated split-K workspace across all 6 attention layers.
        # Pass the concrete tensor device (`cuda:0`, not indexless `cuda`) so init & runtime share one key.
        ws_dev = W["embeddings.weight"].device if W["embeddings.weight"].is_cuda else dev
        attn_kernels = NoPEGQAKernels(
            hq=cfg.num_attention_heads,
            hk=cfg.num_key_value_heads,
            d=cfg.head_dim,
            max_rows=BLOCK_ROWS,
            max_len=max_len,
            device=ws_dev,
        )
    if exl3_kernels is None and (sm121_on or fp8_prefill_on):
        # Single shared EXL3 kernel bundle + DenseFP8Cache across all 52 layers.
        any_fp8_dense = fp8_prefill_on and (fp8_dense_skip != _FP8_DENSE_SKIP_TAGS)
        exl3_kernels = make_exl3_kernels(
            sm121_rows=sm121_on,
            fp8_prefill=any_fp8_dense,
            dense_fp8_cache=(dense_fp8_cache_on and any_fp8_dense),
        )
    loaded._exl3_kernels = exl3_kernels
    loaded._attn_kernels = attn_kernels
    loaded._fp8_dense_skip = fp8_dense_skip

    bf16_fmt = row_invariant_bf16(dev, BLOCK_ROWS)
    fp32_fmt = Cascade3FP32Format(rows_max=BLOCK_ROWS, kernels=exl3_kernels)
    fmts = (
        Cascade3Exl3Format(rows_max=BLOCK_ROWS, kernels=exl3_kernels),
        fp32_fmt,
        bf16_fmt,
    )
    if fp8_dense_skip:
        exl3_kernels_nofp8 = make_exl3_kernels(
            sm121_rows=getattr(exl3_kernels, "sm121_rows", sm121_on),
            fp8_prefill=False,
            dense_fp8_cache=False,
        )
        fmts_nofp8 = (
            Cascade3Exl3Format(rows_max=BLOCK_ROWS, kernels=exl3_kernels_nofp8),
            fp32_fmt,
            bf16_fmt,
        )
    else:
        exl3_kernels_nofp8 = exl3_kernels
        fmts_nofp8 = fmts

    def _fmts_for(tag: str):
        return fmts_nofp8 if tag in fp8_dense_skip else fmts

    sites: list[Site] = []
    n_layers = cfg.num_hidden_layers
    for li, lt in enumerate(cfg.layer_types):
        m = f"layers.{li}.mixer."
        next_norm = W[f"layers.{li + 1}.norm.weight"] if li + 1 < n_layers else W["norm_f.weight"]

        if lt == "mamba":
            op = MixMamba2(
                layer=li,
                in_proj=_lin(W[m + "in_proj"], _fmts_for("mamba_in"), label=f"L{li}.mamba.in_proj"),
                out_proj=_lin(W[m + "out_proj"], _fmts_for("mamba_out"), label=f"L{li}.mamba.out_proj"),
                conv_weight=W[m + "conv1d.weight"],
                conv_bias=W[m + "conv1d.bias"],
                a_log=W[m + "A_log"],
                d_skip=W[m + "D"],
                dt_bias=W[m + "dt_bias"],
                norm_weight=W[m + "norm.weight"],
                num_heads=cfg.mamba_num_heads,
                head_dim=cfg.mamba_head_dim,
                state_size=cfg.ssm_state_size,
                n_groups=cfg.n_groups,
                conv_kernel=cfg.conv_kernel,
                dt_limit=cfg.time_step_limit,
                eps=cfg.layer_norm_epsilon,
                chunk_size=cfg.chunk_size,
                dtype=dt,
                exact_chunk=use_exact_chunk,
                kernels=mamba_kernels,
            )
        elif lt == "attention":
            op = Cascade3NoPEAttn(
                layer=li,
                qkv=_lin(W[m + "qkv"], _fmts_for("attn_qkv"), label=f"L{li}.attn.qkv"),
                out=_lin(W[m + "o_proj"], _fmts_for("attn_o"), label=f"L{li}.attn.o_proj"),
                heads=cfg.num_attention_heads,
                kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                dtype=dt,
                block_rows=BLOCK_ROWS,
                kernels=attn_kernels,
            )
        elif lt == "moe":
            bias = W[m + "gate.e_score_correction_bias"]
            route = RouteTopK(
                make_router_select(bias, cfg.num_experts_per_tok, scale=cfg.routed_scaling_factor, eps=1e-20),
                logits=_lin(W[m + "gate.weight"], fmts, label=f"L{li}.moe.gate", f32=True),
                k=cfg.num_experts_per_tok,
                rule="sigmoid",
                bias=bias,
                renorm=True,
                scale=cfg.routed_scaling_factor,
                eps=1e-20,
                logits_dtype=torch.float32,
                label=f"L{li}.moe.route",
            )
            w_su = W[m + "shared_experts.up_proj"]
            w_sd = W[m + "shared_experts.down_proj"]
            sh_skip = "shared" in fp8_dense_skip
            sh_fmts = fmts_nofp8 if sh_skip else fmts
            sh_kerns = exl3_kernels_nofp8 if sh_skip else exl3_kernels
            if (
                isinstance(w_su, Cascade3Exl3Weight)
                and isinstance(w_sd, Cascade3Exl3Weight)
                and (sm121_on or (fp8_prefill_on and not sh_skip))
            ):
                shared = Cascade3SharedRelu2Op(
                    w_su,
                    w_sd,
                    sh_fmts,
                    logical_intermediate=cfg.moe_shared_expert_intermediate_size,
                    rows_max=BLOCK_ROWS,
                    kernels=sh_kerns,
                    label=f"L{li}.shared",
                )
            else:
                shared = DenseMLP(
                    down=_lin(w_sd, sh_fmts, label=f"L{li}.shared.down"),
                    width=cfg.moe_shared_expert_intermediate_size,
                    up=_lin(w_su, sh_fmts, label=f"L{li}.shared.up"),
                    activation="relu2",
                    label=f"L{li}.shared",
                )
            bank = loaded.experts[li]
            if fp8_moe_on and isinstance(bank, Cascade3Exl3Relu2Bank):
                from tools.k_exl3_relu2_fp8 import Cascade3Relu2FP8Bank

                if not isinstance(bank, Cascade3Relu2FP8Bank):
                    bank = Cascade3Relu2FP8Bank.from_bank(bank)
            use_bf16_pair = is_cuda and (
                hasattr(bank, "moe_relu2_chunk_sorted_bf16") or hasattr(bank, "moe_relu2_chunk_bf16")
            )
            op = MoE(
                route=route,
                experts=Cascade3Experts(bank, bf16_pair=use_bf16_pair),
                combine=Cascade3Combine(dt, E=cfg.n_routed_experts),
                shared=shared,
                join="pair",
                label=f"L{li}.moe",
            )
        else:
            raise ValueError(f"Unsupported layer type {lt!r} at layer {li}")

        sites.append(Site(op=op, open={}, close={"next_norm": next_norm}))

    model = Model(
        embed=Embed(W["embeddings.weight"]),
        residual=ResidualAdd(add_rms, cfg.layer_norm_epsilon, add2=add2),
        sites=sites,
        head=Head(W["lm_head"], fmts),
        pick=Pick(),
        vocab=cfg.vocab_size,
        hidden=cfg.hidden_size,
        dtype=dt,
        begin={"norm": W["layers.0.norm.weight"]},
        end={},
        block_rows=BLOCK_ROWS,
        chunk_rows=CHUNK_ROWS,
        chunk_parts=CHUNK_PARTS,
    )
    set_last_graph_safe(ops_graph_safe(model.ops(), dev))
    return model


def _graphs_enabled() -> bool:
    return last_graph_safe() and (_S.get("CASCADE3_GRAPHS") != "0")


def _profile_of(path: str) -> str:
    raw = os.path.basename(os.path.normpath(path)).lower()
    full = os.path.normpath(path).lower()
    if raw.startswith("cascade3-"):
        return raw
    if "k6mix" in raw or "exl3-k6" in raw or "exl3-6." in raw or "k6mix" in full:
        return "cascade3-exl3-k6mix-h8"
    if "exl3" in raw or "exl3" in full:
        return "cascade3-exl3"
    if "bf16" in raw or "bf16" in full:
        return "cascade3-bf16"
    return f"cascade3-{raw}"


def _prefill_window_setting() -> int:
    try:
        return max(1, min(CHUNK_PARTS, int(_S.get("CASCADE3_PREFILL_WINDOW") or PREFILL_WINDOW)))
    except ValueError:
        return PREFILL_WINDOW


def _cascade3_precapture(srv, drafter) -> None:
    """Prewarm DenseFP8Cache (dense projections only) and pre-capture C1 `{1, 2, 4, 8, 16}` graphs."""
    rt = srv.fn
    if rt.device.type != "cuda":
        return
    loaded = getattr(srv, "loaded", None)
    exl3_k = getattr(loaded, "_exl3_kernels", None) if loaded is not None else None
    cache = getattr(exl3_k, "fp8_cache", None) if exl3_k is not None else None
    if cache is not None and cache.enabled and loaded is not None:
        skip_tags = getattr(loaded, "_fp8_dense_skip", frozenset()) or frozenset()

        def _key_skipped(k: str) -> bool:
            if not skip_tags:
                return False
            if k.endswith(".mixer.in_proj"):
                return "mamba_in" in skip_tags
            if k.endswith(".mixer.out_proj"):
                return "mamba_out" in skip_tags
            if k.endswith(".mixer.qkv"):
                return "attn_qkv" in skip_tags
            if k.endswith(".mixer.o_proj"):
                return "attn_o" in skip_tags
            if ".mixer.shared_experts." in k:
                return "shared" in skip_tags
            return False

        dense_ws = []
        for k, w in loaded.W.items():
            if _key_skipped(k):
                continue
            if isinstance(w, Cascade3Exl3Weight) and not w.out_fp32:
                dense_ws.append(w)
            elif isinstance(w, (list, tuple)):
                for p in w:
                    if isinstance(p, Cascade3Exl3Weight) and not p.out_fp32:
                        dense_ws.append(p)
        if dense_ws:
            cache.prewarm(dense_ws)

    if srv.gc is None:
        return
    srv._in_precapture = True
    try:
        srv.restart()
        srv._ensure(BLOCK_ROWS + 8)
        rt.decode(1, srv.st, key=srv._key(1), graphs=srv.gc)
        for b in (2, 4, 8, 16):
            if b <= BLOCK_ROWS:
                rt.verify([1] * b, list(range(-1, b - 1)), srv.st, key=srv._key(b), graphs=srv.gc)
        srv.restart()
    finally:
        srv._in_precapture = False


def _attn_workspace_bytes(srv) -> int:
    """Bytes of the single bounded NoPE GQA split-K scratch workspace shared across all attention layers."""
    loaded = getattr(srv, "loaded", None)
    ak = getattr(loaded, "_attn_kernels", None) if loaded is not None else None
    if ak is not None and hasattr(ak, "workspace_bytes"):
        return int(ak.workspace_bytes())
    from tools.k_nope_gqa import MAX_GLOBAL_NS, class_of

    cfg = getattr(srv, "cfg", None)
    hq = int(getattr(cfg, "num_attention_heads", 32))
    d = int(getattr(cfg, "head_dim", 128))
    max_ns = min(MAX_GLOBAL_NS, class_of(srv.max_len, srv.max_len))
    return 0 if max_ns <= 1 else int(BLOCK_ROWS * hq * max_ns * (d + 2) * 4)


def _cost_model(srv) -> CostModel:
    """Cascade-3 state + workspace pricing including the bounded shared NoPE GQA split-K scratch."""
    from engine.methods.serving.serving import WS_CAP_BASE, WS_LINE_FLOOR

    secs = srv.st.sections()
    rec = sum(t.numel() * t.element_size() for k, t in secs.items() if k.startswith("m2.S."))
    conv = sum(t.numel() * t.element_size() for k, t in secs.items() if k.startswith("m2.conv."))
    other = sum(t.numel() * t.element_size() for k, t in secs.items() if not k.startswith(("m2.S.", "m2.conv.")))
    sec = rec + conv + other
    row = sum(t.numel() // t.shape[ax] * t.element_size() for _, t, ax in srv.st.views())
    g = srv._ws_geometry()
    attn_ws = _attn_workspace_bytes(srv)
    cap = max(g["cap"], WS_CAP_BASE + attn_ws)

    def _ws_rows(n_ctx: int, rows: int, line: bool = True) -> int:
        return min(srv._workspace_rows(n_ctx, rows, line=line) + attn_ws, cap)

    return CostModel(
        section_bytes=sec,
        view_bytes_per_token=row,
        parts={"recurrent": rec + other, "conv": conv},
        prefill_tok_s=srv.family.prefill_tok_s,
        workspace_floor=WS_LINE_FLOOR + attn_ws,
        workspace_per_token=g["line_row"],
        workspace_cap=cap,
        workspace_rows=_ws_rows,
    )


FAMILY = build.Family(
    label="Cascade3",
    model_id="nemotron-labs-cascade-3-30b-a3b",
    caps=CAPS,
    manifest=manifest,
    load=load_cascade3_weights,
    describe=describe,
    tokenizer=load_tokenizer,
    profile_of=_profile_of,
    prefill_tok_s=7000.0,
    graphs=_graphs_enabled,
    cost=_cost_model,
    weights_info={"kv_cache": "bf16_nope_6L", "linear_state": "mamba2_fp32_23L"},
    prefill_window=PREFILL_WINDOW,
)


def _wire_cascade3_joint_graphs(eng, sc_ok: bool) -> None:
    """Wire Cascade-3 precapture and bounded joint CUDA graphs when graphs are eligible and self-check passed."""
    rt = getattr(eng, "fn", None) if eng is not None else None
    if (
        rt is not None
        and eng is not None
        and eng.gc is not None
        and sc_ok
        and getattr(eng.caps, "joint_verify", False)
        and rt.backend.can_capture
        and (_S.get("CASCADE3_GRAPHS") != "0")
    ):
        rt._precapture_fn = _cascade3_precapture
        if _S.get("CASCADE3_JOINT_GRAPHS") != "0":
            from engine.methods.passes.graphs import GraphCache
            from engine.models.graph_set import GraphSet

            rt._joint_graphs = True
            rt._joint_gc = rt.joint_graphs = GraphCache(
                GraphSet(), warmups=0, max_graphs=64, backend=rt.backend
            )
            rt._joint_prefill = True
            rt._joint_policy = {
                "max_rows": BLOCK_ROWS,
                "shares": {2: 8, 3: 8, 4: 8, 5: 4, 6: 4, 7: 4, 8: 4},
                "rows_at": {1: 16, 2: 16, 3: 24, 4: 32, 5: 20, 6: 24, 7: 28, 8: 32},
                "buckets": {
                    1: (1, 2, 4, 8, 16),
                    2: (1, 2, 4, 8),
                    3: (1, 2, 4, 8),
                    4: (1, 2, 4, 8),
                    5: (1, 2, 4),
                    6: (1, 2, 4),
                    7: (1, 2, 4),
                    8: (1, 2, 4),
                },
                "tree_cap": lambda e, cap: min(16 if e <= 1 else (8 if e <= 4 else 4), cap),
            }


def _resolved_family(family: build.Family = FAMILY) -> build.Family:
    pw = _prefill_window_setting()
    if pw != family.prefill_window:
        from dataclasses import replace

        return replace(family, prefill_window=pw)
    return family


def build_serving(
    path: str,
    max_len: int,
    tok=None,
    *,
    device=None,
    check: bool = True,
    kv_pool=None,
    arch_side_slots: bool | None = None,
    log=print,
    family: build.Family | None = None,
):
    """Build a Cascade-3 serving object with family-scoped runtime/commit/graph/prefill guards installed."""
    fam = _resolved_family(FAMILY if family is None else family)
    srv, info = build.build(
        fam,
        path,
        max_len,
        tok=tok,
        log=log,
        device=device,
        check=check,
        kv_pool=kv_pool,
        arch_side_slots=arch_side_slots,
    )
    sc_info = info.get("self_check")
    sc_status = _self_check_status(sc_info)
    info["self_check_status"] = sc_status
    install_cascade3_runtime_guards(srv, sc_info, lane_plain=(_S.get("CASCADE3_LANE_PLAIN") == "1"))
    _wire_cascade3_joint_graphs(srv, sc_status != "failed")
    return srv, info


def serve(a, ctx) -> dict:
    """Server builder (`Arch.serve = engine.models.cascade3.describe:serve`)."""
    fam = _resolved_family(FAMILY)
    out = build.serve(a, ctx, fam)
    out["serving"]["card_sampling"] = dict(DEFAULT_CARD_SAMPLING)

    eng = out.get("engine")
    sc_info = (out["serving"].get("weights_info") or {}).get("self_check")
    sc_status = _self_check_status(sc_info)
    lane_plain_on = _S.get("CASCADE3_LANE_PLAIN") == "1"
    if eng is not None:
        install_cascade3_runtime_guards(eng, sc_info, lane_plain=lane_plain_on)
        if sc_status == "failed":
            out["drafter"] = None
            out["serving"]["tree"] = False
            if getattr(a, "drafter", "none") == "none":
                ctx.log(f"[server] {fam.label} self-check FAILED: speculation and joint verify off, plain decode only")
        _wire_cascade3_joint_graphs(eng, sc_status != "failed")

    wi = dict(out["serving"].get("weights_info") or {})
    wi["self_check_status"] = sc_status
    if not os.environ.get("QSE_WEIGHTS"):
        wi["name"] = _profile_of(a.model)
    out["serving"]["weights_info"] = wi
    return out


__all__ = [
    "BLOCK_ROWS",
    "CAPS",
    "CHUNK_PARTS",
    "CHUNK_ROWS",
    "FAMILY",
    "MODULES",
    "PREFILL_WINDOW",
    "build_serving",
    "describe",
    "manifest",
    "parse_fp8_dense_skip",
    "serve",
]
