"""PaddleOCR-VL-1.8 declarative model description over TandemEngine's shared ops, passes, and serving runtime.

Architecture (`PaddlePaddle/PaddleOCR-VL-1.8`, 0.9B VLM):
  - `embed_tokens` -> `ImageRows` (Site 0 pre-op: splices 27-layer SigLIP ViT + `mlp_AR` rows and stages
    3D contiguous M-RoPE `[16, 24, 24]` per-row `rope_cos`/`rope_sin` for prompt chunks with images)
  - 18 identical decoder layers:
      * Pre-norm standard RMSNorm (`eps=1e-5`, `weight` not `1 + weight`) via fused `KR.add_rms`
      * `PaddleOCRVLAttnOp`: 16Q/2KV GQA (`head_dim=128`, no QK-norm, no output gate, no bias),
        full-head NeoX split-half 3D M-RoPE (`theta=500,000`), BF16 (or opt-in FP8) KV cache,
        row-invariant 512-key split-combine decode/verify (`tools/k_rope_prep.py`), FlashAttention
        `enable_gqa=True` prefill with SDPA fallback
      * Dense SwiGLU MLP (`H=1024, I=3072`, fused `gate_up` + `KR.silu_mul` + `down_proj`, no bias)
  - Final RMSNorm + untied `lm_head` (`103,424 x 1,024`) + `Pick`

Run on CPU, `describe()` is its own exact row-wise torch reference; on CUDA (especially GB10 `sm_121a`),
it uses SM121a hardware BF16 MMA row-invariant linear kernels (`tools/k_sm121_mma.py`), Triton RoPE/GQA
and `add_rms`/`silu_mul` kernels (`tools/k_rope_prep.py`), CUDA graphs, `JointServing` (up to 8 lanes),
and lookup + StairCut speculation.
"""

from __future__ import annotations

import os
import types

import torch
import torch.nn.functional as F

from engine.methods.formats.bf16 import Plain
from engine.methods.manifest import Manifest
from engine.methods.ops.base import ROWS, Op, Props, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.image_rows import ImageRows
from engine.methods.ops.linear import Linear
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.pick import Pick
from engine.methods.ops.registry import register
from engine.methods.ops.residual_add import ResidualAdd
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities
from engine.models.paddleocr_vl import names as N
from engine.models.paddleocr_vl import vision as PV
from engine.models.paddleocr_vl.config import PaddleOCRVLConfig
from engine.settings import SETTINGS as _S
from tools import k_rope_prep as KR

#: Widest verify block (matches `tools/k_rope_prep.ANC = 65` and `k_sm121_mma` `M <= 64`).
BLOCK_ROWS = 64
#: Prompt chunk size and anchor grid.
CHUNK_ROWS = 2048
#: Model identifier in `models/` and `ops/prices/`.
MODEL_ID = "paddleocr-vl-1.8"


def _is_sm12x(dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    try:
        from tools.k_sm121_mma import is_sm12x_cuda

        return bool(is_sm12x_cuda(dev))
    except Exception:  # noqa: BLE001
        return False


def _host_bf16_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None,
                    f32: bool = False) -> torch.Tensor:
    """Row-wise CPU linear (`M=1 == M=K` bitwise): cast to fp32 per row, round back unless `f32`."""
    wf = w.float()
    M, N_ = int(x.shape[0]), int(w.shape[0])
    if M == 0:
        y = torch.empty((0, N_), dtype=torch.float32 if f32 else x.dtype, device=x.device)
    else:
        y = torch.cat([F.linear(x[i:i + 1].float(), wf) for i in range(M)], dim=0)
        if not f32:
            y = y.to(x.dtype)
    return y if out is None else out.copy_(y)


def _cuda_bf16_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None,
                    f32: bool = False) -> torch.Tensor:
    """Row-invariant CUDA BF16 linear (`M <= 64`): SM121a MMA when `K % 64 == 0`, else Triton row kernel."""
    if x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16:
        if _is_sm12x(x.device) and (int(w.shape[1]) % 64 == 0) and int(x.shape[0]) <= 64:
            from tools.k_sm121_mma import bf16_linear_mma_rows_cuda

            return bf16_linear_mma_rows_cuda(x, w, out=out, f32=f32)
        from tools.k_nvfp4_moe import bf16_linear_rows_cuda

        return bf16_linear_rows_cuda(x, w, out=out, f32=f32)
    return _host_bf16_rows(x, w, out=out, f32=f32)


def rope_inv(cfg: PaddleOCRVLConfig) -> torch.Tensor:
    """Rotary inverse frequencies `[head_dim // 2]` in fp32 on host."""
    d = int(cfg.head_dim)
    return 1.0 / (float(cfg.rope_theta) ** (torch.arange(0, d, 2, dtype=torch.float32) / d))


def rope_tables_half_and_full(
    cfg: PaddleOCRVLConfig, max_len: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(inv_freq_cpu [D/2], cos_half [L, D/2], sin_half [L, D/2], cos_full [L, D], sin_full [L, D])`."""
    inv = rope_inv(cfg)
    pos = torch.arange(int(max_len), dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    cos_h = freqs.cos().to(dtype).to(device).contiguous()
    sin_h = freqs.sin().to(dtype).to(device).contiguous()
    cos_f = torch.cat((cos_h, cos_h), dim=-1).contiguous()
    sin_f = torch.cat((sin_h, sin_h), dim=-1).contiguous()
    return inv, cos_h, sin_h, cos_f, sin_f


@register
class PaddleOCRVLAttnOp(Op):
    """GQA causal attention without QK-norm supporting 1D RoPE and staged 3D M-RoPE (`rope_cos`/`rope_sin`).

    Critical invariant for multimodal prompts (`delta != 0`):
      - `p.d["pos"]` carries the 1D rotary coordinate (`start + row + delta`).
      - `p.d["slot"]` carries the physical KV cache row (`start + row`).
      - When `ImageRows` stages per-row 3D M-RoPE `p.d["rope_cos"]` / `p.d["rope_sin"]` (`[T, D/2]`),
        `_chunk` duplicates them to `[T, D]` and passes `rpos = arange(T)` as the rotary index while
        still writing K and V into `kc`/`vc` at `p.d["slot"]`.
    """

    name = "attn.paddleocr_vl_gqa"
    stateful = True

    def __init__(
        self,
        layer: int,
        qkv: Linear,
        out: Linear,
        heads: int,
        kv_heads: int,
        head_dim: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps: float,
        kv_fp8: bool = False,
        staging=None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        if heads % kv_heads:
            raise ValueError(f"{heads} query heads over {kv_heads} KV heads")
        if kv_fp8 and staging is None:
            raise ValueError("FP8 KV cache requires staging buffers")
        self.layer = int(layer)
        self.qkv = qkv
        self.out = out
        self.hq = int(heads)
        self.hk = int(kv_heads)
        self.D = int(head_dim)
        self.cos = cos
        self.sin = sin
        self.eps = float(eps)
        self.fp8 = bool(kv_fp8)
        self.staging = staging
        self.dtype = dtype
        li = self.layer
        self.k, self.v = f"k.{li}", f"v.{li}"
        self.ks, self.vs = f"ks.{li}", f"vs.{li}"
        self.cls_key = "attn"

    def weights(self) -> dict:
        out = {}
        out.update({f"qkv.{k}": v for k, v in self.qkv.weights().items()})
        out.update({f"out.{k}": v for k, v in self.out.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        dt = torch.uint8 if self.fp8 else self.dtype
        views = (View(self.k, (self.hk, ROWS, self.D), dt), View(self.v, (self.hk, ROWS, self.D), dt))
        if self.fp8:
            views += (View(self.ks, (self.hk, ROWS), torch.float32), View(self.vs, (self.hk, ROWS), torch.float32))
        return StateDecl(views=views)

    def columns(self) -> tuple:
        return ("pos", "slot", "ctl", "anc")

    def column(self, name: str):
        if name != "anc":
            return None
        from engine.methods.passes import stage

        return stage.Column("anc", stage.INT32, int(KR.ANC), stage.anc_fill, partial=True, rows_only=True)

    def ctx_class(self, rows: int, cap: int) -> int:
        return KR.class_of(rows, cap)

    def commit_step(self) -> Step:
        names = (self.k, self.v) + ((self.ks, self.vs) if self.fp8 else ())

        def run(cctx):
            if not cctx.moved:
                return
            st, d = cctx.state, cctx.d
            for name in names:
                t = st[name]
                t.index_copy_(1, d["dst"], t.index_select(1, d["src"]))

        return Step(
            self.name, f"{self.name}.commit", run, Props(True, "R", True),
            stateful=True, lanes="each", launches=("index_copy",),
            scalars={"layer": self.layer, "kv_fp8": self.fp8},
        )

    def _core_rows(self, ctx, qkv: torch.Tensor, o: torch.Tensor) -> None:
        Hq, Hk, eps = self.hq, self.hk, self.eps
        for p in ctx.parts:
            d, st, r = p.d, p.state, p.sl
            ns = p.cls.get(self.cls_key) if getattr(p, "cls", None) else None
            if ns is None:
                ns = KR.class_of(st.length + p.M, st.cap)
            bufs = p.rb.setdefault("attn", {}).setdefault(ns, {})
            kc, vc = st[self.k], st[self.v]
            if self.fp8:
                from tools import kv_fp8 as KVF

                S = self.staging
                ks, vs = st[self.ks], st[self.vs]
                q = KR.qk_prep(qkv[r], d["pos"], S.kix[:p.M], None, None, self.cos, self.sin,
                               S.kst, S.vst, Hq, Hk, eps)
                KVF.kv_quant2(S.kst, S.vst, S.kix[:p.M], kc, ks, vc, vs, d["slot"])
                KR.attn_rows(q, kc, vc, d["ctl"], d["anc"], ns, bufs=bufs, out=o[r], ks=ks, vs=vs)
            else:
                q = KR.qk_prep(qkv[r], d["pos"], d["slot"], None, None, self.cos, self.sin,
                               kc, vc, Hq, Hk, eps)
                KR.attn_rows(q, kc, vc, d["ctl"], d["anc"], ns, bufs=bufs, out=o[r])

    def _rows(self, regime: str, device, rows) -> list[Step]:
        qkv_s = self.qkv.bind(regime, device, rows)[0]
        out_s = self.out.bind(regime, device, rows)[0]
        core = Step(
            self.name, f"{self.name}.core/{regime}", self._core_rows, Props(True, "R", False),
            stateful=True, lanes="each",
            launches=("qk_prep", "attn_rows") + (("kv_quant",) if self.fp8 else ()),
            scalars={"heads": self.hq, "kv_heads": self.hk, "head_dim": self.D, "kv_fp8": self.fp8},
        )

        def run(ctx, n):
            qkv = qkv_s(ctx, n)
            R = n.shape[0]
            o = torch.empty(R, self.hq, self.D, dtype=self.dtype, device=n.device)
            core(ctx, qkv, o)
            return out_s(ctx, o.view(R, -1))

        return composite(self.name, f"{self.name}/{regime}", run, (qkv_s, core, out_s),
                         stateful=True, scalars={"layer": self.layer})

    def _chunk(self, device, rows) -> list[Step]:
        from torch.nn.attention.bias import causal_lower_right

        qkv_s = self.qkv.bind("chunk", device, rows)[0]
        out_s = self.out.bind("chunk", device, rows)[0]
        Hq, Hk, D, eps, rep = self.hq, self.hk, self.D, self.eps, self.hq // self.hk

        def lane(p, qkv_p: torch.Tensor) -> torch.Tensor:
            st = p.state
            pos = p.d["pos"]
            slot = p.d["slot"]
            start = getattr(p, "start", None)
            T, L = int(qkv_p.shape[0]), st.length if start is None else int(start)
            kc, vc = st[self.k], st[self.v]

            rc = p.d.get("rope_cos")
            rs = p.d.get("rope_sin")
            if rc is not None and rs is not None:
                cos_t = torch.cat((rc, rc), dim=-1).contiguous()
                sin_t = torch.cat((rs, rs), dim=-1).contiguous()
                rpos = torch.arange(T, device=qkv_p.device, dtype=torch.int32)
            else:
                cos_t, sin_t = self.cos, self.sin
                rpos = pos

            if self.fp8:
                from tools import kv_fp8 as KVF

                ks, vs = st[self.ks], st[self.vs]
                kt = torch.empty(Hk, T, D, dtype=self.dtype, device=qkv_p.device)
                vt = torch.empty_like(kt)
                own = torch.arange(T, device=qkv_p.device, dtype=torch.int32)
                q = KR.qk_prep(qkv_p, rpos, own, None, None, cos_t, sin_t, kt, vt, Hq, Hk, eps)
                k = KVF.kv_dequant_cat(kc, ks, L, kt).unsqueeze(0)
                v = KVF.kv_dequant_cat(vc, vs, L, vt).unsqueeze(0)
            else:
                q = KR.qk_prep(qkv_p, rpos, slot, None, None, cos_t, sin_t, kc, vc, Hq, Hk, eps)
                k = kc[:, :L + T].unsqueeze(0)
                v = vc[:, :L + T].unsqueeze(0)

            qh = q.transpose(0, 1).unsqueeze(0)
            o = KR.chunk_attention(qh, k, v)
            if o is None:
                o = F.scaled_dot_product_attention(
                    qh, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                    attn_mask=causal_lower_right(T, L + T),
                )
            o = o[0].transpose(0, 1).reshape(T, -1)
            if self.fp8:
                from tools import kv_fp8 as KVF

                KVF.kv_quant2(kt, vt, own, kc, ks, vc, vs, slot)
            return o

        def core_fn(ctx, qkv):
            if len(ctx.parts) == 1:
                return lane(ctx.parts[0], qkv)
            return torch.cat([lane(p, qkv[p.sl]) for p in ctx.parts], dim=0)

        core = Step(
            self.name, f"{self.name}.core/chunk", core_fn, Props(True, "G", False),
            stateful=True, lanes="each",
            launches=("qk_prep", "chunk_attention", "sdpa") + (("kv_quant",) if self.fp8 else ()),
            scalars={"heads": Hq, "kv_heads": Hk, "head_dim": D, "kv_fp8": self.fp8, "mrope": "staged"},
        )

        def run(ctx, n):
            return out_s(ctx, core(ctx, qkv_s(ctx, n)))

        return composite(self.name, f"{self.name}/chunk", run, (qkv_s, core, out_s),
                         stateful=True, scalars={"layer": self.layer})

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        return [self._chunk(device, rows) if regime == "chunk" else self._rows(regime, device, rows)]


class Parts:
    """Ops of one loaded PaddleOCR-VL-1.8 model on `device` in `dtype`."""

    def __init__(
        self,
        cfg: PaddleOCRVLConfig,
        loaded: N.LoadedPaddleOCRVL,
        device="cpu",
        max_len: int = 32768,
        dtype: torch.dtype = torch.bfloat16,
        kv_fp8: bool | None = None,
    ):
        self.cfg = cfg
        self.W = loaded.W
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.dtype = dtype
        self.kv_fp8 = (_S.get("PADDLEOCR_VL_KV_FP8", "0").strip() == "1") if kv_fp8 is None else bool(kv_fp8)
        row_fn = _cuda_bf16_rows if self.cuda else _host_bf16_rows
        self.formats = [
            Plain(rows=row_fn, rows_max=BLOCK_ROWS, cast=(not self.cuda), chunk="linear" if self.cuda else "rows")
        ]
        table_len = int(max_len) + BLOCK_ROWS + 8
        self.inv_freq, self.cos_half, self.sin_half, self.cos, self.sin = rope_tables_half_and_full(
            cfg, table_len, self.device, dtype
        )
        self.staging = None
        if self.kv_fp8:
            kst = torch.zeros(cfg.num_key_value_heads, BLOCK_ROWS + 1, cfg.head_dim,
                              dtype=dtype, device=self.device)
            self.staging = types.SimpleNamespace(
                kst=kst, vst=torch.zeros_like(kst),
                kix=torch.arange(BLOCK_ROWS + 1, device=self.device, dtype=torch.int32),
            )

    def _lin(self, key: str) -> Linear:
        return Linear(self.W[key], self.formats, label=key)

    def embed(self) -> Embed:
        return Embed(self.W["embed_tokens.weight"])

    def image_rows(self) -> ImageRows:
        return ImageRows(rope=(self.cos_half, self.sin_half, self.inv_freq))

    def residual(self) -> ResidualAdd:
        return ResidualAdd(KR.add_rms, self.cfg.rms_norm_eps)

    def norm(self, li: int) -> torch.Tensor:
        if li < self.cfg.num_hidden_layers:
            return self.W[f"layers.{li}.input_layernorm.weight"]
        return self.W["norm.weight"]

    def post_norm(self, li: int) -> torch.Tensor:
        return self.W[f"layers.{li}.post_attention_layernorm.weight"]

    def attn(self, li: int) -> PaddleOCRVLAttnOp:
        c = self.cfg
        sa = f"layers.{li}.self_attn."
        return PaddleOCRVLAttnOp(
            layer=li,
            qkv=self._lin(sa + "qkv.weight"),
            out=self._lin(sa + "o_proj.weight"),
            heads=c.num_attention_heads,
            kv_heads=c.num_key_value_heads,
            head_dim=c.head_dim,
            cos=self.cos,
            sin=self.sin,
            eps=c.rms_norm_eps,
            kv_fp8=self.kv_fp8,
            staging=self.staging,
            dtype=self.dtype,
        )

    def mlp(self, li: int) -> DenseMLP:
        m = f"layers.{li}.mlp."
        return DenseMLP(
            self._lin(m + "down_proj.weight"),
            self.cfg.intermediate_size,
            gate_up=self._lin(m + "gate_up.weight"),
            act=KR.silu_mul,
            label=m + "mlp",
        )

    def head(self) -> Head:
        return Head(self.W["lm_head.weight"], self.formats)


def describe(
    cfg: PaddleOCRVLConfig,
    loaded: N.LoadedPaddleOCRVL,
    device="cpu",
    max_len: int = 32768,
    dtype: torch.dtype = torch.bfloat16,
    kv_fp8: bool | None = None,
) -> Model:
    """Build the full declarative `Model` (host CPU execution is its exact torch reference)."""
    P = Parts(cfg, loaded, device=device, max_len=max_len, dtype=dtype, kv_fp8=kv_fp8)
    sites: list[Site] = []
    for li in range(cfg.num_hidden_layers):
        pre = {"pre": (P.image_rows(),), "pre_seam": {"norm": P.norm(0)}} if li == 0 else {}
        sites.append(Site(P.attn(li), close={"next_norm": P.post_norm(li)}, **pre))
        sites.append(Site(P.mlp(li), close={"next_norm": P.norm(li + 1)}))
    return Model(
        embed=P.embed(),
        residual=P.residual(),
        sites=sites,
        head=P.head(),
        pick=Pick(),
        vocab=cfg.vocab_size,
        hidden=cfg.hidden_size,
        dtype=dtype,
        begin={"norm": P.norm(0)},
        block_rows=BLOCK_ROWS,
        chunk_rows=CHUNK_ROWS,
    )


# ------------------------------------------------------------------ Serving & Manifest
CAPS = Capabilities(
    caches=True,
    side_slots=True,
    anchor_grid=CHUNK_ROWS,
    shadow=False,
    joint_verify=True,
    joint_plain=True,
    side_lane=False,
    conductor={"notes": False},
)

#: Provisional prompt rate until measured on DGX Spark GB10 (updated with measured rate before final delivery).
PREFILL_TOK_S = 32345.0

MODULES = (
    "engine/models/paddleocr_vl/__init__.py",
    "engine/models/paddleocr_vl/arch.py",
    "engine/models/paddleocr_vl/config.py",
    "engine/models/paddleocr_vl/describe.py",
    "engine/models/paddleocr_vl/knobs.py",
    "engine/models/paddleocr_vl/names.py",
    "engine/models/paddleocr_vl/spec.py",
    "engine/models/paddleocr_vl/tokenizer.py",
    "engine/models/paddleocr_vl/vision.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/mm_layout.py",
    "engine/methods/ops/base.py",
    "engine/methods/ops/embed.py",
    "engine/methods/ops/head.py",
    "engine/methods/ops/image_rows.py",
    "engine/methods/ops/linear.py",
    "engine/methods/ops/mlp_dense.py",
    "engine/methods/ops/pick.py",
    "engine/methods/ops/registry.py",
    "engine/methods/ops/residual_add.py",
    "engine/methods/passes/graphs.py",
    "engine/methods/passes/plan.py",
    "engine/methods/passes/runtime.py",
    "engine/methods/passes/stage.py",
    "engine/methods/passes/state.py",
    "engine/methods/serving/build.py",
    "engine/methods/serving/serving.py",
    "engine/settings.py",
    "engine/vision.py",
    "tools/k_nvfp4_moe.py",
    "tools/k_rope_prep.py",
    "tools/k_sm121_mma.py",
    "tools/kv_fp8.py",
)


def manifest() -> Manifest:
    return Manifest(arch="paddleocr_vl", modules=MODULES)


def _load_tokenizer(path: str):
    from engine.models.paddleocr_vl.tokenizer import load_tokenizer

    return load_tokenizer(path)


def _profile_of(path: str) -> str:
    low = os.path.basename(os.path.abspath(path)).lower()
    if "1.8" in low or "paddleocr" in low:
        return "paddleocr-vl-1.8-bf16"
    return f"paddleocr-vl-1.8-{low}"


FAMILY = build.Family(
    label="PaddleOCR-VL-1.8",
    model_id=MODEL_ID,
    caps=CAPS,
    manifest=manifest,
    load=N.load,
    describe=describe,
    tokenizer=_load_tokenizer,
    profile_of=_profile_of,
    prefill_tok_s=PREFILL_TOK_S,
    graphs=lambda: _S.get("PADDLEOCR_VL_GRAPHS", "1") == "1",
    vision=PV.serve_hooks,
    weights_info={"format": "bf16", "kv_cache": "bf16 (18 GQA 16Q/2KV layers, 18 KiB/tok)"},
)


def _fast_commit(st, path: list[int]) -> bool:
    """Zero-launch fast commit for pure GQA prefix paths (`path == [0..n-1]`): KV rows are already in place."""
    n = len(path)
    if n == 0 or path == list(range(n)):
        st.length += n
        st.block = None
        return True
    return False


def _precapture(srv, drafter) -> None:
    """Warm prefill once and pre-capture class-0 decode and verify graphs."""
    rt = srv.fn
    if rt.device.type != "cuda" or srv.gc is None:
        return
    srv.restart()
    srv._ensure(256)
    rt.prompt(srv.st, [1] * 256, head="last")
    srv.restart()
    srv._ensure(BLOCK_ROWS + 8)
    rt.decode(1, srv.st, key=srv._key(1), graphs=srv.gc)
    for b in (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64):
        if b <= BLOCK_ROWS:
            rt.verify([1] * b, list(range(-1, b - 1)), srv.st, key=srv._key(b), graphs=srv.gc)
    srv.restart()


def serve(a, ctx):
    out = build.serve(a, ctx, FAMILY)
    eng = out.get("engine")
    rt = getattr(eng, "fn", None)
    if rt is not None:
        rt._fast_commit_fn = _fast_commit
    if rt is not None and rt.device.type == "cuda" and FAMILY.graphs():
        from engine.methods.passes.graphs import GraphCache
        from engine.models.graph_set import GraphSet

        rt._joint_graphs = True
        rt._joint_gc = rt.joint_graphs = GraphCache(GraphSet(), warmups=1)
        rt._joint_prefill = True
        rt._short_prompt_graphs = True
        rt._joint_policy = {
            "max_rows": BLOCK_ROWS,
            "shares": {2: 16, 3: 14, 4: 12, 5: 10, 6: 9, 7: 8, 8: 8},
        }
        rt._precapture_fn = _precapture
    return out
