"""Declarative NemoChonk model description on TandemEngine's shared ops, passes, and JointServing.

Zero bespoke engine or family C++ extensions:
  - `Embed` -> `ResidualWide` (3-stream static-logit wide residuals with pre-mixer shortcut carry)
  - 40 hybrid blocks (`32 MixGDP` + `8 AttnSparseMQA(IndexDSA)`):
      * 4 non-gated clamped-ReLU2 `DenseMLP`
      * 28 dual-input shortcut latent `MoE` (`MXFP4MoEBank` / EXL3 + `NormRMS` post-combine latent norm + shared `DenseMLP`)
      * 8 mixer-only blocks (`GDP+None`)
  - Formats ordered strictly before permissive `Nvfp4`: `(Exl3, MXFP4Linear, MXFP8Linear, row_invariant_bf16)`.
"""

from __future__ import annotations

import dataclasses
import os

import torch

from engine.methods.formats.bf16_rows import row_invariant_bf16
from engine.methods.formats.exl3 import Exl3
from engine.methods.formats.mxfp4 import MXFP4Linear
from engine.methods.formats.mxfp8 import MXFP8Linear
from engine.methods.manifest import Manifest
from engine.methods.ops.attn_sparse_mqa import AttnSparseMQA
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.image_rows import ImageRows
from engine.methods.ops.index_dsa import IndexDSA
from engine.methods.ops.linear import Linear
from engine.methods.ops.mix_gdp import MixGDP
from engine.methods.ops.mlp_combine import Combine
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.mlp_moe import Experts, MoE
from engine.methods.ops.norm_rms import NormRMS
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_wide import ResidualWide
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities
from engine.models.nemochonk import knobs as _knobs
from engine.models.nemochonk import vision as NV
from engine.models.nemochonk.config import NemoChonkConfig
from engine.models.nemochonk.names import LoadedNemoChonk, load_nemochonk_weights, resolve_pack_paths
from engine.models.nemochonk.tokenizer import load_tokenizer
from engine.settings import SETTINGS as _S
from tools.k_mxfp4_moe import sigmoid_bias_topk
from tools.k_wide_residual import rmsnorm_rows

BLOCK_ROWS = 32
CHUNK_ROWS = 4096
CHUNK_PARTS = 8
_VALID_ANCHOR_GRIDS = (4096, 1024, 512)
_DEFAULT_PREFILL_WINDOW = 4


def _anchor_grid() -> int:
    """Validated NemoChonk chunk/anchor grid (SPD-381): 4096 (bit-exact default), 1024, or 512."""
    raw = (_S.get("NEMOCHONK_ANCHOR_GRID") or str(CHUNK_ROWS)).strip()
    try:
        grid = int(raw)
    except ValueError as exc:
        raise ValueError(f"NEMOCHONK_ANCHOR_GRID must be one of {_VALID_ANCHOR_GRIDS}, got {raw!r}") from exc
    if grid not in _VALID_ANCHOR_GRIDS:
        raise ValueError(f"NEMOCHONK_ANCHOR_GRID must be one of {_VALID_ANCHOR_GRIDS}, got {grid}")
    return grid


def _prefill_window(grid: int) -> int:
    """Keep the layer-major prefill window at 16,384 tokens across finer anchor grids (SPD-381)."""
    return max(_DEFAULT_PREFILL_WINDOW, (_DEFAULT_PREFILL_WINDOW * CHUNK_ROWS) // int(grid))


def _window_min_chunk() -> int:
    """Minimum chunk size eligible for multi-chunk layer-major grouping in `prefill_window` (SPD-381).

    Keep tails at or below both `EXL3_CHUNK_UNTIL` (skinny vs slab EXL3) and the large-E MXFP4 MoE
    prefill cut (192) solo so cold and grid-restored prefills dispatch the exact same kernel across
    every tail length `1..chunk_rows`.
    """
    return max(65, int(_S.get("EXL3_CHUNK_UNTIL")) + 1, 193)

MODULES = (
    "engine/methods/execution.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/formats/bf16_rows.py",
    "engine/methods/formats/exl3.py",
    "engine/methods/formats/expert_bank.py",
    "engine/methods/formats/mxfp4.py",
    "engine/methods/formats/mxfp8.py",
    "engine/methods/ops/attn_sparse_mqa.py",
    "engine/methods/ops/base.py",
    "engine/methods/ops/embed.py",
    "engine/methods/ops/head.py",
    "engine/methods/ops/image_rows.py",
    "engine/methods/ops/index_dsa.py",
    "engine/methods/ops/linear.py",
    "engine/methods/ops/mix_gdp.py",
    "engine/methods/ops/mlp_combine.py",
    "engine/methods/ops/mlp_dense.py",
    "engine/methods/ops/mlp_moe.py",
    "engine/methods/ops/norm_gated.py",
    "engine/methods/ops/norm_rms.py",
    "engine/methods/ops/pick.py",
    "engine/methods/ops/residual_wide.py",
    "engine/methods/ops/route_topk.py",
    "engine/methods/passes/graphs.py",
    "engine/methods/passes/plan.py",
    "engine/methods/passes/runtime.py",
    "engine/methods/passes/stage.py",
    "engine/methods/passes/state.py",
    "engine/methods/sequential_mtp.py",
    "engine/models/nemochonk/config.py",
    "engine/models/nemochonk/describe.py",
    "engine/models/nemochonk/knobs.py",
    "engine/models/nemochonk/names.py",
    "engine/models/nemochonk/spec.py",
    "engine/models/nemochonk/tokenizer.py",
    "engine/models/nemochonk/vision.py",
    "engine/vision.py",
    "tools/exl3_relu2.py",
    "tools/fn_prefill_kernels.py",
    "tools/k_dsa.py",
    "tools/k_gdp.py",
    "tools/k_mxfp4_moe.py",
    "tools/k_sparse_mqa.py",
    "tools/k_wide_residual.py",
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
    return Manifest(
        arch="nemochonk",
        modules=MODULES,
    )


def _lin(w, fmts, *, label: str = "", f32: bool = False) -> Linear:
    if isinstance(w, (list, tuple)):
        return Linear(None, fmts, parts=tuple(w), label=label, f32=f32)
    return Linear(w, fmts, label=label, f32=f32)


def _make_router_select(bias: torch.Tensor, k: int, scale: float, bias_space: str):
    def select(logits: torch.Tensor):
        return sigmoid_bias_topk(logits, bias, k, routed_scale=scale, bias_space=bias_space)

    select.__qualname__ = f"nemochonk.sigmoid_bias_topk.{k}.{bias_space}"
    return select


def describe(
    cfg: NemoChonkConfig,
    loaded: LoadedNemoChonk,
    device: str = "cuda",
    max_len: int = 32768,
) -> Model:
    """Build declarative `passes.plan.Model` from `NemoChonkConfig` and `LoadedNemoChonk`."""
    dev = torch.device(device)
    dt = loaded.embed.dtype
    exact_chunk = _S.get("NEMOCHONK_EXACT_CHUNK") == "1"

    # Strict format precedence: Exl3, MXFP4, MXFP8, row-invariant BF16 (never permissive Nvfp4 first)
    fmts = (
        Exl3(rows_max=BLOCK_ROWS, kernel="dense_rows", small=("dense", 0, 1), host="each", chunk="slab_rot"),
        MXFP4Linear(),
        MXFP8Linear(),
        row_invariant_bf16(dev, BLOCK_ROWS),
    )

    sites: list[Site] = []
    for spec in cfg.block_specs:
        bi = spec.block_idx
        blk = loaded.blocks[bi]

        if spec.is_linear_attention:
            mixer = MixGDP(
                layer=bi,
                qkv_gate=_lin(blk["gdp_qkv_gate"], fmts, label=f"L{bi}.gdp.qkv_gate"),
                decay_beta=_lin(blk["gdp_decay_beta"], fmts, label=f"L{bi}.gdp.decay_beta", f32=True),
                out=_lin(blk["gdp_wo"], fmts, label=f"L{bi}.gdp.wo"),
                conv_weight=blk["gdp_conv"],
                a_log=blk["gdp_a_log"],
                dt_bias=blk["gdp_dt_bias"],
                norm_weight=blk["gdp_o_norm"],
                heads=cfg.gdp_n_v_heads,
                key_dim=cfg.gdp_qk_head_dim,
                value_dim=cfg.gdp_v_head_dim,
                num_householder=cfg.gdp_num_householder,
                eps=cfg.rms_norm_eps,
                lower_bound=cfg.gdp_decay_lower_bound,
                dtype=dt,
                exact_chunk=exact_chunk,
            )
        else:
            indexer = IndexDSA(
                layer=bi,
                q_input_norm_w=blk["idx_q_in_w"],
                q_input_norm_b=blk["idx_q_in_b"],
                wq_b=_lin(blk["idx_wq_b"], fmts, label=f"L{bi}.dsa.wq_b"),
                wk=_lin(blk["idx_wk"], fmts, label=f"L{bi}.dsa.wk"),
                weights_proj=_lin(blk["idx_weights_proj"], fmts, label=f"L{bi}.dsa.weights_proj"),
                k_norm_w=blk["idx_k_norm_w"],
                k_norm_b=blk["idx_k_norm_b"],
                n_heads=cfg.dsa_n_heads,
                head_dim=cfg.dsa_head_dim,
                topk=cfg.dsa_topk,
                eps=cfg.dsa_norm_eps,
            )
            mixer = AttnSparseMQA(
                layer=bi,
                qkv=_lin(blk["smqa_qkv"], fmts, label=f"L{bi}.smqa.qkv"),
                out=_lin(blk["smqa_wo"], fmts, label=f"L{bi}.smqa.wo"),
                indexer=indexer,
                heads=cfg.num_attention_heads,
                head_dim=cfg.head_dim,
                fp8_kv_cache=cfg.dsa_fp8_kv_cache,
                dtype=dt,
            )

        mixer_open = {"read_logit": blk["attn_read_logit"], "norm": blk["attn_norm"]}
        if spec.is_moe and cfg.moe_shortcut:
            mixer_open["save_shortcut"] = (blk["sc_read_logit"], blk["sc_norm"])

        pre_ops = (ImageRows(),) if (bi == 0 and bool(cfg.vision_encoder)) else ()
        sites.append(
            Site(
                mixer,
                pre=pre_ops,
                open=mixer_open,
                close={
                    "write_logit": blk["attn_write_logit"],
                    "retention_logit": blk["attn_ret_logit"],
                },
            )
        )

        if spec.has_ffn:
            if spec.is_moe:
                shared = DenseMLP(
                    down=_lin(blk["shared_w2"], fmts, label=f"L{bi}.shared.w2"),
                    width=cfg.moe_expert_hidden_dim,
                    up=_lin(blk["shared_w1"], fmts, label=f"L{bi}.shared.w1"),
                    activation="clamped_relu2",
                    clamp_scale=cfg.activation_clamp_scale,
                    label=f"L{bi}.shared",
                )
                route = RouteTopK(
                    _make_router_select(
                        blk["moe_router_bias"],
                        cfg.moe_num_experts_per_tok,
                        cfg.moe_routed_scale,
                        cfg.moe_router_bias_space,
                    ),
                    logits=_lin(blk["moe_gate"], fmts, label=f"L{bi}.moe.gate", f32=True),
                    k=cfg.moe_num_experts_per_tok,
                    rule="sigmoid",
                    bias=blk["moe_router_bias"],
                    renorm=True,
                    scale=cfg.moe_routed_scale,
                    eps=0.0,
                    logits_dtype=torch.float32,
                    label=f"L{bi}.moe.route",
                )
                latent_norm = (
                    NormRMS(
                        blk["moe_latent_norm"],
                        cfg.rms_norm_eps,
                        kernel=rmsnorm_rows,
                        label=f"L{bi}.moe.latent_norm",
                    )
                    if cfg.moe_expert_latent_rms_norm
                    else None
                )
                ffn_op = MoE(
                    route=route,
                    experts=Experts(blk["moe_bank"]),
                    combine=Combine(dt),
                    shared=shared,
                    latent=(
                        _lin(blk["moe_down"], fmts, label=f"L{bi}.moe.down"),
                        _lin(blk["moe_up"], fmts, label=f"L{bi}.moe.up"),
                    ),
                    latent_norm=latent_norm,
                    dual_input=bool(cfg.moe_shortcut),
                    join="add",
                )
                ffn_open = {
                    "read_logit": blk["ffn_read_logit"],
                    "norm": blk["ffn_norm"],
                    "take_shortcut": bool(cfg.moe_shortcut),
                }
            else:
                ffn_op = DenseMLP(
                    down=_lin(blk["dense_w2"], fmts, label=f"L{bi}.dense.w2"),
                    width=cfg.intermediate_size,
                    up=_lin(blk["dense_w1"], fmts, label=f"L{bi}.dense.w1"),
                    activation="clamped_relu2",
                    clamp_scale=cfg.activation_clamp_scale,
                    label=f"L{bi}.dense",
                )
                ffn_open = {"read_logit": blk["ffn_read_logit"], "norm": blk["ffn_norm"]}

            sites.append(
                Site(
                    ffn_op,
                    open=ffn_open,
                    close={
                        "write_logit": blk["ffn_write_logit"],
                        "retention_logit": blk["ffn_ret_logit"],
                    },
                )
            )

    # Fuse each site's wide_write with the next site's wide_read_rmsnorm (and final readout!) so the
    # multi-stream residual R_new stays in registers across consecutive sites (0-bit identical).
    for idx, s in enumerate(sites):
        if idx + 1 < len(sites):
            nxt = sites[idx + 1]
            if not nxt.pre:
                s.close["next_read"] = (
                    nxt.open["read_logit"],
                    nxt.open["norm"],
                    nxt.open.get("save_shortcut"),
                )
                nxt.open["fused_prev"] = True
        else:
            s.close["next_read"] = (loaded.readout_logit, loaded.norm, None)

    grid = _anchor_grid()
    parts = max(CHUNK_PARTS, _prefill_window(grid))
    return Model(
        embed=Embed(loaded.embed),
        residual=ResidualWide(
            streams=cfg.wide_residual_streams,
            eps=cfg.rms_norm_eps,
            max_forget=cfg.wide_residual_max_forget,
        ),
        sites=sites,
        end={"read_logit": loaded.readout_logit, "norm": loaded.norm, "fused_prev": bool(sites)},
        head=Head(loaded.head, fmts),
        pick=Pick(),
        vocab=cfg.vocab_size,
        hidden=cfg.hidden_size,
        dtype=dt,
        block_rows=BLOCK_ROWS,
        chunk_rows=grid,
        chunk_parts=parts,
    )


def _graphs_enabled() -> bool:
    return _S.get("NEMOCHONK_GRAPHS") != "0"


def _head_hook(srv):
    """Build shared `SequentialMTPHead` when MTP weights are loaded and enabled, else `NoHead`."""
    from engine.methods.mtp_drafter import NoHead

    loaded = getattr(srv, "loaded", None)
    cfg = getattr(srv, "cfg", None)
    if loaded is None or cfg is None or loaded.mtp is None:
        return None, NoHead()
    if _S.get("NEMOCHONK_MTP") == "0":
        return None, NoHead()
    depth = int(_S.get("NEMOCHONK_MTP_DEPTH") or (cfg.mtp.get("depth", 3) if cfg.mtp else 3))
    if depth <= 0:
        return None, NoHead()

    from engine.methods.sequential_mtp import SequentialMTPHead

    mtp_dsa = (cfg.mtp or {}).get("dsa") or {}
    head = SequentialMTPHead(
        embed=loaded.embed,
        lm_head=loaded.head,
        mtp_weights=loaded.mtp,
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        heads=cfg.num_attention_heads,
        head_dim=cfg.head_dim,
        dsa_n_heads=int(mtp_dsa.get("n_heads", cfg.dsa_n_heads)),
        dsa_head_dim=int(mtp_dsa.get("head_dim", cfg.dsa_head_dim)),
        dsa_topk=int(mtp_dsa.get("topk", cfg.dsa_topk)),
        dsa_norm_eps=float(mtp_dsa.get("norm_eps", cfg.dsa_norm_eps)),
        rms_norm_eps=cfg.rms_norm_eps,
        moe_topk=cfg.moe_num_experts_per_tok,
        moe_routed_scale=cfg.moe_routed_scale,
        moe_bias_space=cfg.moe_router_bias_space,
        activation_clamp_scale=cfg.activation_clamp_scale,
        depth=depth,
        cap=int(getattr(srv, "max_len", 32768)),
        draft_head=loaded.draft_head,
        use_graphs=_graphs_enabled(),
        fn=srv.fn,
    )
    if head.use_graphs:
        head.capture_all()
    return "mtp", head


def _profile_of(path: str) -> str:
    import json

    base = f"nemochonk-{os.path.basename(os.path.normpath(path))}"
    exl3, lmh, exp, _dh = resolve_pack_paths(path)
    if exp and os.path.isfile(os.path.expanduser(exp)):
        try:
            prof = json.load(open(os.path.expanduser(exp))).get("profile")
            if isinstance(prof, str) and prof.strip():
                return prof.strip()
        except Exception:
            pass
    if exl3 and not exp:
        ex_names = [os.path.basename(p.strip()) for p in exl3.split(",") if p.strip()]
        if ex_names == ["exl3_h2_full.safetensors"]:
            return "nemochonk-exl3-h2-mxfp4"
    parts: list[str] = []
    if exl3:
        parts.extend(
            os.path.splitext(os.path.basename(p.strip()))[0]
            for p in exl3.split(",")
            if p.strip()
        )
    if exp:
        parts.append(os.path.splitext(os.path.basename(exp))[0])
    if lmh:
        parts.append(os.path.splitext(os.path.basename(lmh))[0])
    return f"nemochonk-{'+'.join(parts)}" if parts else base


FAMILY = build.Family(
    label="NemoChonk",
    model_id="nemochonk",
    caps=CAPS,
    manifest=manifest,
    load=load_nemochonk_weights,
    describe=describe,
    tokenizer=load_tokenizer,
    profile_of=_profile_of,
    graphs=_graphs_enabled,
    head=_head_hook,
    vision=NV.serve_hooks,
    weights_info={"kv_cache": "fp8_group128_528b", "linear_state": "gdp3_fp32"},
    prefill_window=4,
)


def _parse_widths() -> dict[int, int]:
    # Measured GB10 optimum on 512-expert top-16 MoE: depth=2 (W=3) at E=1, depth=1 (W=2) at E=2..8.
    # Optional override via `NEMOCHONK_WIDTHS`, e.g. `"1:3,2:2,3:2,4:2,5:2,6:2,7:2,8:2"` (0 disables fixed_width for E).
    widths = {1: 3, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2}
    raw = (_S.get("NEMOCHONK_WIDTHS") or "").strip()
    if raw:
        for tok in raw.split(","):
            tok = tok.strip()
            if ":" not in tok:
                continue
            k, v = tok.split(":", 1)
            ki, vi = int(k.strip()), int(v.strip())
            if vi <= 0:
                widths.pop(ki, None)
            else:
                widths[ki] = vi
    return widths


def _fixed_mtp_only(drafter, lanes: int) -> bool:
    """Lookup remains necessary if even one reachable lane count uses the adaptive cut."""
    head = getattr(drafter, "head", None)
    width = getattr(head, "fixed_width", None)
    return bool(getattr(head, "depth", 0) and callable(width) and lanes > 0
                and all(width(e) is not None for e in range(1, lanes + 1)))


def serve(a, ctx) -> dict:
    grid = _anchor_grid()
    fam = (
        FAMILY
        if grid == CHUNK_ROWS
        else dataclasses.replace(
            FAMILY,
            caps=dataclasses.replace(CAPS, anchor_grid=grid),
            prefill_window=_prefill_window(grid),
        )
    )
    out = build.serve(a, ctx, fam)
    eng = out.get("engine")
    rt = getattr(eng, "fn", None) if eng is not None else None
    lane_plain_on = _S.get("NEMOCHONK_LANE_PLAIN") == "1"
    min_chunk = _window_min_chunk()
    if eng is not None:
        eng.lane_plain = lane_plain_on
        eng.prefill_site_yield = True
        eng.long_prefix_wait = True
        eng._WINDOW_MIN_CHUNK = min_chunk
        orig_side_slot = eng.side_slot

        def _side_slot_lane_plain(max_len: int, drafter0=None):
            e2, d2 = orig_side_slot(max_len, drafter0)
            e2.lane_plain = lane_plain_on
            e2._WINDOW_MIN_CHUNK = min_chunk
            return e2, d2

        eng.side_slot = _side_slot_lane_plain
    if rt is not None and rt.backend.can_capture and _graphs_enabled():
        from engine.methods.passes.graphs import GraphCache
        from engine.models.graph_set import GraphSet

        widths = _parse_widths()
        rt._joint_graphs = True
        rt._joint_gc = rt.joint_graphs = GraphCache(GraphSet(), warmups=0, max_graphs=64)
        rt._joint_prefill = True
        rt._joint_policy = {
            "max_rows": BLOCK_ROWS,
            "cut": "share",
            "shares": {e: w for e, w in widths.items() if e > 1},
            "rows_at": {e: e * w for e, w in widths.items()},
            "fixed_widths": dict(widths),
            "tree_cap": lambda e, cap, _w=dict(widths): min(_w.get(e, max(2, cap // max(1, e))), cap),
        }
        # Re-capture lone MTP head graphs at the active `fixed_widths[1]` effective depth if needed
        mtp_head = getattr(eng, "heads", {}).get("mtp") if eng is not None else None
        if mtp_head is not None and hasattr(mtp_head, "capture_all"):
            mtp_head.capture_all()
        drafter = out.get("drafter")
        if _fixed_mtp_only(drafter, int(getattr(a, "parallel", 1))):
            # Side slots clone slot zero's ngram only when it exists. Fixed-width trees
            # never consult it, so do not retain seven position indexes per prompt.
            drafter.ngram = None
            drafter.lookup_disabled = True
            out["serving"]["weights_info"]["drafters"] = "mtp"
            out["describe"] = out["describe"].replace("lookup + StairCut", "fixed-width MTP")
    # Default recommended Mistral 5 sampling when generation_config.json is absent (`T=1.0, top_p=1.0, min_p=0.005`)
    out["serving"]["card_sampling"] = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.005,
        "source": "family:nemochonk",
    }
    wi = dict(out["serving"].get("weights_info") or {})
    if not os.environ.get("QSE_WEIGHTS"):
        wi["name"] = _profile_of(a.model)
    has_exl3 = bool((_S.get("NEMOCHONK_EXL3") or "").strip())
    has_exp = bool((_S.get("NEMOCHONK_EXL3_EXPERTS") or "").strip())
    wi["format"] = "exl3" if (has_exl3 and has_exp) else ("exl3+mxfp4" if has_exl3 else "mxfp4+mxfp8")
    out["serving"]["weights_info"] = wi
    return out
