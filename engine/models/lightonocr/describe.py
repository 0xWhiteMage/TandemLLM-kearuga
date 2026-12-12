"""LightOnOCR-3-1B declarative model description over TandemEngine's shared ops, passes, and serving runtime.

Architecture (`lightonai/LightOnOCR-3-1B`, 1B VLM):
  - `embed_tokens` -> `ImageRows` (Site 0 pre-op: splices 24-layer Pixtral ViT + 2x2 patch-merger
    projector rows into `<|image_pad|>` placeholders; 1D RoPE so `pos_delta == 0`)
  - 28 identical Qwen3 decoder layers:
      * Pre-norm standard RMSNorm (`eps=1e-6`, `weight` not `1 + weight`) via fused `KR.add_rms`
      * Shared `AttnGQA` (`engine/methods/ops/attn_gqa.py`) with 16Q/8KV GQA (`head_dim=128`,
        per-head QK-norm, standard 1D NeoX RoPE `theta=1,000,000`, BF16 or opt-in FP8 KV cache),
        backed by `engine/models/lfm2_moe/kernels.py` (`qk_prep`, `attn_rows`) and
        `tools/k_rope_prep.py` (`chunk_attention`)
      * Dense SwiGLU MLP (`H=1024, I=3072`, fused `gate_up` + `KR.silu_mul` + `down_proj`, no bias)
  - Final RMSNorm + tied `lm_head` (`151,936 x 1,024`) + `Pick`

Run on CPU, `describe()` is its own exact row-wise torch reference; on CUDA (especially GB10 `sm_121a`),
it uses SM121a hardware BF16 MMA row-invariant linear kernels (`tools/k_sm121_mma.py`), Triton QK-norm/RoPE/GQA
and `add_rms`/`silu_mul` kernels, CUDA graphs, `JointServing` (up to 8 lanes), and lookup + StairCut speculation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from engine.methods.formats.bf16 import Plain
from engine.methods.manifest import Manifest
from engine.methods.ops.attn_gqa import AttnGQA
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.image_rows import ImageRows
from engine.methods.ops.linear import Linear
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_add import ResidualAdd
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities
from engine.models.lfm2_moe import kernels as LK
from engine.models.lightonocr import names as N
from engine.models.lightonocr import vision as LV
from engine.models.lightonocr.config import LightOnOCRConfig
from engine.settings import SETTINGS as _S
from tools import k_rope_prep as KR

#: Widest verify block (matches `engine/models/lfm2_moe/kernels.ANC = 33`).
BLOCK_ROWS = 32
#: Prompt chunk size and anchor grid.
CHUNK_ROWS = 2048
#: Model identifier in `models/` and `ops/prices/`.
MODEL_ID = "lightonocr-3-1b"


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


@dataclass
class _KVStaging:
    kst: torch.Tensor
    vst: torch.Tensor
    kix: torch.Tensor


class _LightOnOCRGroup:
    """Kernel group passed to shared `AttnGQA`: Triton QK-norm/RoPE/GQA on CUDA, exact torch reference on CPU."""

    anc = LK.ANC

    @staticmethod
    def class_of(rows: int, cap: int) -> int:
        return LK.class_of(rows, cap)

    @staticmethod
    def prep(qkv: torch.Tensor, pos: torch.Tensor, slot: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor,
             cos: torch.Tensor, sin: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
             hq: int, hk: int, eps: float) -> torch.Tensor:
        if qkv.is_cuda and LK.HAVE_TRITON:
            return LK.qk_prep(qkv, pos, slot, qw, kw, cos, sin, kc, vc, hq, hk, eps)
        D = int(qw.shape[0])
        q, k, v = LK.qk_prep_reference(qkv, pos.long(), qw, kw, cos, sin, hq, hk, D, eps)
        kc[:, slot.long()] = k.transpose(0, 1).to(kc.dtype)
        vc[:, slot.long()] = v.transpose(0, 1).to(vc.dtype)
        return q.to(qkv.dtype)

    @staticmethod
    def rows(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, ctl: torch.Tensor, anc: torch.Tensor,
             ns: int, *, bufs=None, out: torch.Tensor | None = None, ks=None, vs=None) -> torch.Tensor:
        if q.is_cuda and LK.HAVE_TRITON:
            return LK.attn_rows(q, kc, vc, ctl, anc, ns, bufs=bufs, out=out, ks=ks, vs=vs)
        res = LK.attn_rows_reference(q, kc, vc, ctl, anc, ks=ks, vs=vs).to(q.dtype)
        return res if out is None else out.copy_(res)

    @staticmethod
    def chunk(qh: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        return KR.chunk_attention(qh, k, v)


class Parts:
    """Weight-bound declarative ops for LightOnOCR-3-1B."""

    def __init__(self, cfg: LightOnOCRConfig, loaded: N.Loaded, *, device="cpu", max_len: int = 16384,
                 dtype: torch.dtype = torch.bfloat16, kv_fp8: bool | None = None):
        self.cfg = cfg
        self.loaded = loaded
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.dtype = dtype
        self.max_len = int(max_len)
        self.kv_fp8 = (_S.get("LIGHTONOCR_KV_FP8", "0").strip() == "1") if kv_fp8 is None else bool(kv_fp8)
        row_fn = _cuda_bf16_rows if self.cuda else _host_bf16_rows
        self.formats = [
            Plain(rows=row_fn, rows_max=BLOCK_ROWS, cast=(not self.cuda), chunk="linear" if self.cuda else "rows")
        ]
        table_len = int(max_len) + BLOCK_ROWS + 8
        self.cos, self.sin = KR.rope_tables(
            max(table_len, 1), cfg.head_dim, cfg.rope_theta, self.device, dtype=dtype
        )
        self.group = _LightOnOCRGroup()
        self.staging = None
        if self.kv_fp8:
            self.staging = _KVStaging(
                kst=torch.empty(cfg.num_key_value_heads, BLOCK_ROWS + 1, cfg.head_dim, dtype=dtype, device=self.device),
                vst=torch.empty(cfg.num_key_value_heads, BLOCK_ROWS + 1, cfg.head_dim, dtype=dtype, device=self.device),
                kix=torch.arange(BLOCK_ROWS + 1, dtype=torch.int32, device=self.device),
            )

    def _lin(self, w: torch.Tensor, label: str) -> Linear:
        return Linear(w, self.formats, label=label)

    def embed(self) -> Embed:
        return Embed(self.loaded.embed)

    def image_rows(self) -> ImageRows:
        return ImageRows()

    def residual(self) -> ResidualAdd:
        return ResidualAdd(KR.add_rms, self.cfg.rms_norm_eps)

    def norm(self, li: int) -> torch.Tensor:
        if li == self.cfg.num_hidden_layers:
            return self.loaded.norm
        return self.loaded.layers[li].input_layernorm

    def post_norm(self, li: int) -> torch.Tensor:
        return self.loaded.layers[li].post_attention_layernorm

    def attn(self, li: int) -> AttnGQA:
        lw = self.loaded.layers[li]
        c = self.cfg
        return AttnGQA(
            layer=li,
            qkv=self._lin(lw.qkv, f"layers.{li}.self_attn.qkv"),
            out=self._lin(lw.o_proj, f"layers.{li}.self_attn.o_proj"),
            heads=c.num_attention_heads,
            kv_heads=c.num_key_value_heads,
            head_dim=c.head_dim,
            q_norm=lw.q_norm,
            k_norm=lw.k_norm,
            cos=self.cos,
            sin=self.sin,
            eps=c.rms_norm_eps,
            group=self.group,
            kv_fp8=self.kv_fp8,
            staging=self.staging,
            dtype=self.dtype,
        )

    def mlp(self, li: int) -> DenseMLP:
        lw = self.loaded.layers[li]
        return DenseMLP(
            self._lin(lw.down_proj, f"layers.{li}.mlp.down_proj"),
            self.cfg.intermediate_size,
            gate_up=self._lin(lw.gate_up, f"layers.{li}.mlp.gate_up"),
            act=KR.silu_mul,
            label=f"layers.{li}.mlp",
        )

    def head(self) -> Head:
        return Head(self.loaded.head, self.formats)


def describe(
    cfg: LightOnOCRConfig,
    loaded: N.Loaded,
    device="cpu",
    max_len: int = 16384,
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
PREFILL_TOK_S = 22743.0

MODULES = (
    "engine/models/lightonocr/__init__.py",
    "engine/models/lightonocr/arch.py",
    "engine/models/lightonocr/config.py",
    "engine/models/lightonocr/describe.py",
    "engine/models/lightonocr/knobs.py",
    "engine/models/lightonocr/names.py",
    "engine/models/lightonocr/spec.py",
    "engine/models/lightonocr/tokenizer.py",
    "engine/models/lightonocr/vision.py",
    "engine/models/lfm2_moe/kernels.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/mm_layout.py",
    "engine/methods/ops/attn_gqa.py",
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
    return Manifest(arch="lightonocr", modules=MODULES)


def _load_tokenizer(path: str):
    from engine.models.lightonocr.tokenizer import load_tokenizer

    return load_tokenizer(path)


def _profile_of(path: str) -> str:
    low = os.path.basename(os.path.abspath(path)).lower()
    if "lightonocr" in low or "1b" in low:
        return "lightonocr-3-1b-bf16"
    return f"lightonocr-3-1b-{low}"


FAMILY = build.Family(
    label="LightOnOCR-3-1B",
    model_id=MODEL_ID,
    caps=CAPS,
    manifest=manifest,
    load=N.load,
    describe=describe,
    tokenizer=_load_tokenizer,
    profile_of=_profile_of,
    prefill_tok_s=PREFILL_TOK_S,
    graphs=lambda: _S.get("LIGHTONOCR_GRAPHS", "1") == "1",
    vision=LV.serve_hooks,
    weights_info={"format": "bf16", "kv_cache": "bf16 (28 GQA 16Q/8KV QK-norm layers, 112 KiB/tok)"},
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
    for b in (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32):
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
            "shares": {2: 16, 3: 10, 4: 8, 5: 6, 6: 5, 7: 4, 8: 4},
        }
        rt._precapture_fn = _precapture
    return out
