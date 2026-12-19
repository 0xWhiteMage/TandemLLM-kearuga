"""Declarative Muse Glimmer 1.5 (`muse_glimmer`) model description on TandemEngine's shared passes and JointServing.

Supports NVFP4 (`static_w4a4` MLP + strict `W4A16` attention/embed/LM head), BF16 oracle, and EXL3 `mul1` packs
through a single declarative `Model` description with zero edits to `engine/model.py` or `engine/kvpool.py`.

Exact P0 numerical contracts preserved:
  - Weightless FP32 `pow(mean_sq + 1e-5, -0.5)` for `embed_norm`, `qk_norm`, `perception_emb_norm`
  - Centered `(1.0 + w_f32)` FP32 `rsqrt` with `eps=1e-5` (pre-norms) and `eps=1e-8` (post-norms)
  - Uncentered `w_f32` FP32 `pow(mean_sq + 1e-5, -0.5)` for final `model.language_model.norm`
  - `q = (qk_norm(q) * 3.87).to(bf16)` before NeoX RoPE (`theta=500000` on sliding layers, NoPE on `theta=0`)
  - Speculative-safe SWA-2048 ring (`bk`/`bv` scratch + `commit_step()` scatter to `dst % 2048`; 1-based `wpos`)
  - Declarative `MuseTapOp` participating directly in `commit_step()` / `commit_multi()` (safe under JointServing)
  - True FP32 `lm_head` -> `* output_multiplier` -> `softcap * tanh(x / softcap)` (EXL3 padded width cut to `vocab_size`)
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.formats.bf16_rows import row_invariant_bf16
from engine.methods.manifest import Manifest
from engine.methods.ops.base import ROWS, Op, Props, Residual, Section, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.embed import lane_tokens
from engine.methods.ops.image_rows import ImageRows
from engine.methods.ops.linear import Linear
from engine.methods.ops.pick import Pick
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities
from engine.models.muse_glimmer import knobs as _knobs  # noqa: F401
from engine.models.muse_glimmer import vision as MV
from engine.models.muse_glimmer.config import MuseGlimmerConfig, load_muse_glimmer_config
from engine.models.muse_glimmer.exl3_format import MuseExl3Format
from engine.models.muse_glimmer.names import (
    LoadedMuseGlimmer,
    MuseNVFP4Weight,
    load_muse_assistant_weights,
    load_muse_draft_head_exl3,
    load_muse_glimmer_weights,
)
from engine.models.muse_glimmer.spec import SERVE_SPEC
from engine.models.muse_glimmer.tokenizer import load_tokenizer
from engine.settings import SETTINGS as _S
from tools import k_muse_exl3_prefill as PFP8
from tools import k_muse_exl3_rows as KEX
from tools import k_muse_glimmer as KMG

BLOCK_ROWS = 64
CHUNK_ROWS = 4096
CHUNK_PARTS = 8

_R = Props(True, "R", True)
_G = Props(False, "G", False)

MODULES = (
    "engine/methods/execution.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/formats/bf16_rows.py",
    "engine/methods/formats/exl3.py",
    "engine/methods/ops/base.py",
    "engine/methods/ops/embed.py",
    "engine/methods/ops/image_rows.py",
    "engine/methods/ops/linear.py",
    "engine/methods/ops/pick.py",
    "engine/methods/passes/graphs.py",
    "engine/methods/passes/plan.py",
    "engine/methods/passes/runtime.py",
    "engine/methods/passes/stage.py",
    "engine/methods/passes/state.py",
    "engine/models/muse_glimmer/arch.py",
    "engine/models/muse_glimmer/config.py",
    "engine/models/muse_glimmer/describe.py",
    "engine/models/muse_glimmer/dflash2_graph.py",
    "engine/models/muse_glimmer/dflash2_head.py",
    "engine/models/muse_glimmer/dflash2_tree.py",
    "engine/models/muse_glimmer/exl3_format.py",
    "engine/models/muse_glimmer/knobs.py",
    "engine/models/muse_glimmer/names.py",
    "engine/models/muse_glimmer/spec.py",
    "engine/models/muse_glimmer/tokenizer.py",
    "engine/models/muse_glimmer/vision.py",
    "engine/vision.py",
    "tools/k_muse_exl3_prefill.py",
    "tools/k_muse_exl3_rows.py",
    "tools/k_muse_glimmer.py",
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
    return Manifest(arch="muse_glimmer", modules=MODULES)


# ------------------------------------------------------------------ exact norm primitives
def rms_norm_pow_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Weightless FP32 `torch.pow(mean_sq + eps, -0.5)` -> input dtype (`embed_norm`, `qk_norm`)."""
    xf = x.to(torch.float32)
    inv = torch.pow(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps), -0.5)
    return (xf * inv).to(x.dtype)


def rms_norm_centered_rsqrt(x: torch.Tensor, w_plus1_f32: torch.Tensor, eps: float) -> torch.Tensor:
    """Centered FP32 `rsqrt(var + eps) * (1.0 + w_f32)` -> input dtype (4 per-layer norms)."""
    xf = x.to(torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * inv * w_plus1_f32).to(x.dtype)


def rms_norm_uncentered_pow(x: torch.Tensor, w_f32: torch.Tensor, eps: float) -> torch.Tensor:
    """Uncentered FP32 `pow(mean_sq + eps, -0.5) * w_f32` -> input dtype (final `model.language_model.norm`)."""
    xf = x.to(torch.float32)
    inv = torch.pow(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps), -0.5)
    return (xf * inv * w_f32).to(x.dtype)


def apply_neox_rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """Exact NeoX RoPE over absolute positions `[R]` for `[R, H, D]`."""
    if theta <= 0.0:
        return x
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    angles = pos.to(torch.float32)[:, None] * inv_freq[None, :]
    cos = angles.cos().unsqueeze(1)
    sin = angles.sin().unsqueeze(1)
    xf = x.to(torch.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


# ------------------------------------------------------------------ ModelOpt NVFP4 Format
class MuseNVFP4Format(Format):
    """Strict ModelOpt NVFP4 format (`static_w4a4`, `dynamic_w4a4`, or `w4a16`) with exact row-invariant fallback."""

    name = "muse_nvfp4"

    def __init__(self, rows_max: int = BLOCK_ROWS):
        self.rows_max = int(rows_max)

    def handles(self, w) -> bool:
        return isinstance(w, MuseNVFP4Weight)

    def bind(self, w: MuseNVFP4Weight, regime: str, device=None, rows: int | None = None) -> Product:
        dev = torch.device(device) if device is not None else w.device
        fast_static = bool(
            dev.type == "cuda"
            and w.product == "static_w4a4"
            and w.input_scale is not None
            and w.w_s2.numel() == 1
            and w.N % 128 == 0
            and w.K % 128 == 0
            and KMG._have_flashinfer_fp4()
        )
        fast_w4a16 = bool(
            dev.type == "cuda"
            and w.product == "w4a16"
            and w.w_s2.numel() == 1
            and w.K % 128 == 0
            and KMG.HAVE_TRITON
        )
        if fast_static:
            KMG.warmup_nvfp4_weight(w)

            def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
                y = KMG.nvfp4_static_w4a4(x2, w, out=None if f32 else out)
                if f32:
                    y = y.to(torch.float32)
                    return y if out is None else out.copy_(y)
                return y

            launch_tag = "muse_nvfp4.fi_cutlass_w4a4"
        elif fast_w4a16:
            use_fp8_attn = bool(
                regime == "chunk"
                and not w.out_fp32
                and w.N <= 16384
                and os.environ.get("QWEN38_MUSE_NVFP4_FP8_ATTN", "1") != "0"
            )
            if use_fp8_attn:
                PFP8.prepare_nvfp4_fp8_cache(w)

                def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
                    if not f32 and int(x2.shape[0]) >= 512:
                        return PFP8.nvfp4_attn_prefill_fp8(x2, w, out=out)
                    return KMG.nvfp4_w4a16(x2, w, out=out, f32=bool(f32 or w.out_fp32))

                launch_tag = "muse_nvfp4.fp8_attn_prefill"
            else:
                def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
                    return KMG.nvfp4_w4a16(x2, w, out=out, f32=bool(f32 or w.out_fp32))

                launch_tag = "muse_nvfp4.sm121_w4a16"
        else:
            def run(x2: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False):
                y = w.matmul_ref(x2, mode=w.product, f32=bool(f32 or w.out_fp32))
                return y if out is None else out.copy_(y)

            launch_tag = f"muse_nvfp4.{w.product}_ref"

        props = Props(True, "R", regime == "chunk")
        return Product(
            run,
            props,
            launches=(launch_tag,),
            scalars={
                "format": self.name,
                "product": w.product,
                "N": w.N,
                "K": w.K,
                "has_input_scale": w.input_scale is not None,
                "out_fp32": bool(w.out_fp32),
            },
        )


# ------------------------------------------------------------------ Muse Glimmer Residual Seam
class MuseResidual(Residual):
    """Muse Glimmer 1.5 sandwich-norm residual stream over raw `h`:
      - `begin`: identity (`e -> h`)
      - `pre`: `step(ctx, h) -> h` (`ImageRows`, `MuseTapOp`)
      - `open(norm)`: centered FP32 `rsqrt` (`eps=1e-5`) -> `(x, None, h)`
      - `close(post_norm)`: centered FP32 `rsqrt` (`eps=1e-8`) -> `bf16(h + post)`
      - `end(norm)`: uncentered FP32 `pow` (`eps=1e-5`) -> `n`
    """

    name = "muse.residual"

    def __init__(self, pre_eps: float, post_eps: float):
        self.pre_eps = float(pre_eps)
        self.post_eps = float(post_eps)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list:
        raise TypeError("MuseResidual binds via begin_step/pre_step/open_step/close_step/end_step")

    def begin_step(self, regime: str, device=None) -> Step:
        check_regime(regime)
        return Step(self.name, f"{self.name}.begin/{regime}", lambda ctx, e: e, _R)

    def pre_step(self, regime: str, device=None, step: Step | None = None, **_kw) -> Step:
        check_regime(regime)
        assert step is not None
        return Step(
            self.name, f"{self.name}.pre/{regime}",
            lambda ctx, h: step(ctx, h),
            step.props.weakest(_R),
            launches=step.launches,
            stateful=step.stateful,
            lanes=step.lanes,
            subs=(step,),
        )

    def open_step(self, regime: str, device=None, norm: torch.Tensor | None = None) -> Step:
        check_regime(regime)
        assert norm is not None
        eps = self.pre_eps

        def run(ctx, h):
            return KMG.rms_centered_rsqrt(h, norm, eps), None, h

        return Step(self.name, f"{self.name}.open/{regime}", run, _R,
                    launches=("rms_centered_rsqrt",),
                    scalars={"eps": eps, "width": int(norm.shape[-1])})

    def close_step(self, regime: str, device=None, post_norm: torch.Tensor | None = None) -> Step:
        check_regime(regime)
        assert post_norm is not None
        peps = self.post_eps

        def run(ctx, h, y, carry):
            return KMG.postnorm_res_add(h, y, post_norm, peps)

        return Step(self.name, f"{self.name}.close/{regime}", run, _R,
                    launches=("rms_postnorm_add",),
                    scalars={"post_eps": peps, "width": int(post_norm.shape[-1])})

    def end_step(self, regime: str, device=None, norm: torch.Tensor | None = None) -> Step:
        check_regime(regime)
        assert norm is not None
        eps = self.pre_eps

        def run(ctx, h):
            return KMG.rms_uncentered_pow(h, norm, eps)

        return Step(self.name, f"{self.name}.end/{regime}", run, _R,
                    launches=("rms_uncentered_pow",),
                    scalars={"eps": eps, "width": int(norm.shape[-1])})


# ------------------------------------------------------------------ Muse Glimmer Ops
class MuseEmbedOp(Op):
    """Token embedding lookup (W4A16 NVFP4 row-lookup or BF16) followed by weightless FP32 `pow` `embed_norm`."""

    name = "muse.embed"

    def __init__(self, weight, eps: float, dtype: torch.dtype = torch.bfloat16):
        self.weight = weight
        self.eps = float(eps)
        self.dtype = dtype

    def weights(self) -> dict:
        return {"embed": self.weight}

    def columns(self) -> tuple:
        return ("tok",)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        w, eps, dt = self.weight, self.eps, self.dtype

        def run(ctx, tok=None):
            ids = lane_tokens(ctx) if tok is None else tok
            if isinstance(w, MuseNVFP4Weight):
                return KMG.nvfp4_embed_lookup(w, ids, eps=eps, out_dtype=dt)
            raw = w.index_select(0, ids).to(dt)
            return KMG.rms_pow_weightless(raw, eps)

        return [Step(
            self.name, f"{self.name}/{regime}", run, _R,
            launches=("embed_lookup", "rms_pow_weightless"),
            scalars={"eps": eps, "nvfp4": isinstance(w, MuseNVFP4Weight)},
        )]


class MuseTapOp(Op):
    """Declarative entry-of-layer tap recorder participating directly in `commit_step()` / `commit_multi()`."""

    name = "muse.tap"
    stateful = True

    def __init__(self, layer: int, tap_idx: int):
        self.layer = int(layer)
        self.tap_idx = int(tap_idx)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        tidx = self.tap_idx

        def run_chunk(ctx, h):
            for p in ctx.parts:
                sink = getattr(p.state, "tap_sink", None)
                if sink is not None:
                    start = getattr(p, "start", None)
                    p0 = int(p.state.length if start is None else start)
                    sink.record_chunk(tidx, p0, h[p.sl])
            return h

        def run_rows(ctx, h):
            for p in ctx.parts:
                sink = getattr(p.state, "tap_sink", None)
                if sink is None:
                    continue
                if ctx.write:
                    sink.record_rows_write(tidx, p.d["slot"], h[p.sl])
                else:
                    sink.record_scratch(tidx, h[p.sl])
            return h

        fn = run_chunk if regime == "chunk" else run_rows
        return [Step(self.name, f"{self.name}/{regime}", fn, _R, stateful=True,
                     lanes="each", launches=("tap_record",),
                     scalars={"layer": self.layer, "tap_idx": tidx})]


class MuseTapCommitOp(MuseTapOp):
    """Tap slot 0 op that also commits all 5 taps atomically in `Runtime.commit()` / `commit_tree_multi()`."""

    def commit_step(self) -> Step:
        def run_commit(cctx):
            sink = getattr(cctx.state, "tap_sink", None)
            if sink is None:
                return
            d = cctx.d
            idx = d.get("idx")
            dst = d.get("dst")
            if idx is not None and dst is not None and idx.numel() > 0:
                sink.commit_scratch(idx, dst)

        return Step(self.name, f"{self.name}.commit", run_commit, _R, stateful=True,
                    lanes="each", launches=("tap_commit",), scalars={"tap_idx": 0})


_SHARED_MULTI_ATTN_BUFS: dict[str, dict] = {}


class MuseAttnOp(Op):
    """Muse Glimmer 1.5 gated GQA (`32Q/2KV D=128`, `qk_norm * 3.87`, SWA-2048 ring or Global NoPE).

    Speculative-safe SWA isolation:
      - `wpos` stores 1-based positions (`pos + 1`) so zero-initialized / `reset_inplace()` slots mean empty.
      - Under speculative verify (`ctx.write=False`), writes SWA K/V ONLY to `bk`/`bv` scratch.
      - `commit_step()` gathers accepted rows via `d["idx"]` and scatters into `d["dst"] % W` + `wpos = dst + 1`.
      - Under plain decode (`ctx.write=True`), writes SWA K/V directly into the ring at `pos % W`.
      - Under `chunk` (prefill, including `T > 2048`), computes exact causal sliding-window attention over
        prior ring + current chunk BEFORE writing the final `min(T, W)` rows into the ring.
    """

    name = "muse.attn"
    stateful = True

    def __init__(
        self,
        layer: int,
        qkv_gate: Linear,
        o_proj: Linear,
        *,
        heads: int,
        kv_heads: int,
        head_dim: int,
        qk_eps: float,
        qk_scale_factor: float,
        rope_theta: float,
        window: int | None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.layer = int(layer)
        self.qkv_gate = qkv_gate
        self.o_proj = o_proj
        self.hq = int(heads)
        self.hk = int(kv_heads)
        self.D = int(head_dim)
        self.qk_eps = float(qk_eps)
        self.qk_scale = float(qk_scale_factor)
        self.rope_theta = float(rope_theta)
        self.window = None if window is None else int(window)
        self.dtype = dtype
        self.k = f"k.{self.layer}"
        self.v = f"v.{self.layer}"
        self.wpos = f"wpos.{self.layer}"
        self.bk = f"bk.{self.layer}"
        self.bv = f"bv.{self.layer}"
        self.cls_key = "attn"
        self._max_len = 32768
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._multi_desc_cache: dict[tuple, tuple] = {}

    def ctx_class(self, rows: int, cap: int) -> int:
        return KMG.class_of(rows, cap)

    def _get_rope(self, device: torch.device, min_len: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.rope_theta <= 0.0:
            return None, None
        need = max(self._max_len, int(min_len))
        if self._rope_cos is None or self._rope_cos.device != device or self._rope_cos.shape[0] < need:
            self._rope_cos, self._rope_sin = KMG.rope_tables_f32(need, self.D, self.rope_theta, device)
        return self._rope_cos, self._rope_sin

    def weights(self) -> dict:
        out = {f"qkv_gate.{k}": v for k, v in self.qkv_gate.weights().items()}
        out.update({f"o_proj.{k}": v for k, v in self.o_proj.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        if self.window is not None:
            W = self.window
            secs = (
                Section(self.k, (self.hk, W, self.D), self.dtype),
                Section(self.v, (self.hk, W, self.D), self.dtype),
                Section(self.wpos, (W,), torch.int64),
            )
            scratch = (
                (self.bk, (self.hk, ROWS, self.D), self.dtype),
                (self.bv, (self.hk, ROWS, self.D), self.dtype),
            )
            return StateDecl(sections=secs, scratch=scratch)
        return StateDecl(views=(
            View(self.k, (self.hk, ROWS, self.D), self.dtype),
            View(self.v, (self.hk, ROWS, self.D), self.dtype),
        ))

    def columns(self) -> tuple:
        return ("pos", "slot", "ctl", "anc")

    def column(self, name: str):
        if name == "anc":
            from engine.methods.passes import stage
            return stage.Column("anc", stage.INT32, BLOCK_ROWS + 1, stage.anc_fill, partial=True, rows_only=True)
        return None

    def commit_step(self) -> Step:
        if self.window is not None:
            W = self.window

            def run_win(cctx):
                st, d = cctx.state, cctx.d
                idx = d["idx"]
                if idx.numel() == 0:
                    return
                dst_abs = d["dst"].to(torch.long)
                dst = dst_abs % W
                sc = cctx.rb["scratch"]
                st[self.k].index_copy_(1, dst, sc[self.bk].index_select(1, idx))
                st[self.v].index_copy_(1, dst, sc[self.bv].index_select(1, idx))
                st[self.wpos].index_copy_(0, dst, dst_abs + 1)

            return Step(self.name, f"{self.name}.commit", run_win, _R, stateful=True,
                        lanes="each", launches=("swa_ring_commit",),
                        scalars={"layer": self.layer, "window": W})

        def run_global(cctx):
            if not cctx.moved:
                return
            st, d = cctx.state, cctx.d
            for nm in (self.k, self.v):
                t = st[nm]
                t.index_copy_(1, d["dst"], t.index_select(1, d["src"]))

        return Step(self.name, f"{self.name}.commit", run_global, _R, stateful=True,
                    lanes="each", launches=("global_kv_commit",), scalars={"layer": self.layer})

    def _split_prep(self, qkvg: torch.Tensor, pos: torch.Tensor):
        R = qkvg.shape[0]
        qd, kvd = self.hq * self.D, self.hk * self.D
        q, k, v, gate = qkvg.split((qd, kvd, kvd, qd), dim=-1)
        q = q.view(R, self.hq, self.D)
        k = k.view(R, self.hk, self.D)
        v = v.view(R, self.hk, self.D)
        # Exact Muse Glimmer 1.5 authority: qk_norm -> bf16 -> q *= 3.87 -> bf16 -> optional NeoX RoPE
        q = (rms_norm_pow_weightless(q, self.qk_eps).to(torch.float32) * self.qk_scale).to(q.dtype)
        k = rms_norm_pow_weightless(k, self.qk_eps)
        if self.rope_theta > 0.0:
            q = apply_neox_rope(q, pos, self.rope_theta)
            k = apply_neox_rope(k, pos, self.rope_theta)
        return q, k, v, gate

    def _attend_rows_lane(self, p, qkvg_lane: torch.Tensor, *, write: bool) -> torch.Tensor:
        d, st = p.d, p.state
        M = int(qkvg_lane.shape[0])
        if qkvg_lane.is_cuda and KMG.HAVE_TRITON and qkvg_lane.dtype == torch.bfloat16:
            qd = self.hq * self.D
            gate = qkvg_lane[:, -qd:]
            pos = d["pos"]
            slot = d["slot"]
            cos, sin = self._get_rope(qkvg_lane.device, st.cap + 64)
            bufs = p.rb.setdefault("attn", {})
            if self.window is not None:
                W = self.window
                sc = p.rb["scratch"]
                bk, bv = sc[self.bk], sc[self.bv]
                q = KMG.attn_prep_cuda(
                    qkvg_lane, pos, slot, bk, bv,
                    hq=self.hq, hk=self.hk, d=self.D,
                    qk_eps=self.qk_eps, qk_scale=self.qk_scale,
                    cos=cos, sin=sin, use_slot=False,
                )
                gated = KMG.attn_rows_cuda(
                    q, gate, st[self.k], st[self.v], bk, bv,
                    d["ctl"], d["anc"], KMG.SWA_NS, window=W, bufs=bufs,
                )
                if write:
                    slot_l = slot.to(torch.long)
                    dst = slot_l % W
                    st[self.k].index_copy_(1, dst, bk[:, :M, :])
                    st[self.v].index_copy_(1, dst, bv[:, :M, :])
                    st[self.wpos].index_copy_(0, dst, slot_l + 1)
                return gated
            kc, vc = st[self.k], st[self.v]
            q = KMG.attn_prep_cuda(
                qkvg_lane, pos, slot, kc, vc,
                hq=self.hq, hk=self.hk, d=self.D,
                qk_eps=self.qk_eps, qk_scale=self.qk_scale,
                cos=cos, sin=sin, use_slot=True,
            )
            ns = p.cls.get(self.cls_key) if getattr(p, "cls", None) else None
            if ns is None:
                ns = KMG.class_of(st.length + M, st.cap)
            return KMG.attn_rows_cuda(
                q, gate, kc, vc, None, None,
                d["ctl"], d["anc"], int(ns), window=None, bufs=bufs,
            )

        pos = d["pos"].to(torch.long)
        q, k, v, gate = self._split_prep(qkvg_lane, pos)
        scale = self.D ** -0.5
        rep = self.hq // self.hk
        ctl = d["ctl"]
        anc = d["anc"]

        if self.window is not None:
            W = self.window
            sc = p.rb["scratch"]
            sc[self.bk][:, :M, :].copy_(k.transpose(0, 1))
            sc[self.bv][:, :M, :].copy_(v.transpose(0, 1))
            kr, vr, wpos = st[self.k], st[self.v], st[self.wpos]
            out = torch.empty((M, self.hq, self.D), dtype=q.dtype, device=q.device)
            for m in range(M):
                qm_pos = int(pos[m].item())
                vis_len = int(ctl[m, 0].item())
                block_start = int(ctl[m, 1].item())
                n_anc = max(1, vis_len - block_start)

                # Valid committed ring positions strictly before block_start and within sliding window [lo, block_start)
                lo = max(0, qm_pos - W + 1)
                c_abs = wpos - 1  # -1 where empty (wpos == 0)
                valid_mask = (wpos > 0) & (c_abs >= lo) & (c_abs < block_start)
                v_slots = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                if v_slots.numel() > 0:
                    c_pos = c_abs.index_select(0, v_slots)
                    order = torch.argsort(c_pos)
                    v_slots = v_slots.index_select(0, order)
                    kc = kr.index_select(1, v_slots)  # [Hk, Nc, D]
                    vc = vr.index_select(1, v_slots)
                else:
                    kc = torch.empty((self.hk, 0, self.D), dtype=q.dtype, device=q.device)
                    vc = kc

                # Ancestor rows from current speculative block (stage.py stores absolute cache slots `block_start + row`)
                anc_slots = anc[m, :n_anc].to(torch.long)
                anc_rows = anc_slots - block_start
                anc_pos = pos.index_select(0, anc_rows)
                in_win = (qm_pos - anc_pos) < W
                anc_rows = anc_rows[in_win]
                ka = sc[self.bk].index_select(1, anc_rows)
                va = sc[self.bv].index_select(1, anc_rows)

                kall = torch.cat((kc, ka), dim=1).repeat_interleave(rep, dim=0).float()  # [Hq, Nk, D]
                vall = torch.cat((vc, va), dim=1).repeat_interleave(rep, dim=0).float()
                qm = q[m].float().unsqueeze(1)  # [Hq, 1, D]
                sc_m = torch.matmul(qm, kall.transpose(-1, -2)) * scale
                pr_m = torch.softmax(sc_m, dim=-1)
                out[m] = torch.matmul(pr_m, vall).squeeze(1).to(q.dtype)

            # Plain decode step (`ctx.write=True`, no subsequent `commit_step()`): advance ring in place.
            if write:
                slot_abs = d["slot"].to(torch.long)
                dst = slot_abs % W
                kr.index_copy_(1, dst, k.transpose(0, 1))
                vr.index_copy_(1, dst, v.transpose(0, 1))
                wpos.index_copy_(0, dst, slot_abs + 1)
        else:
            slot = d["slot"].to(torch.long)
            kc_all, vc_all = st[self.k], st[self.v]
            kc_all.index_copy_(1, slot, k.transpose(0, 1))
            vc_all.index_copy_(1, slot, v.transpose(0, 1))
            out = torch.empty((M, self.hq, self.D), dtype=q.dtype, device=q.device)
            for m in range(M):
                vis_len = int(ctl[m, 0].item())
                block_start = int(ctl[m, 1].item())
                n_anc = max(1, vis_len - block_start)
                anc_slots = anc[m, :n_anc].to(torch.long)
                if block_start > 0:
                    k_ctx = kc_all[:, :block_start, :]
                    v_ctx = vc_all[:, :block_start, :]
                    kall = torch.cat((k_ctx, kc_all.index_select(1, anc_slots)), dim=1)
                    vall = torch.cat((v_ctx, vc_all.index_select(1, anc_slots)), dim=1)
                else:
                    kall = kc_all.index_select(1, anc_slots)
                    vall = vc_all.index_select(1, anc_slots)
                kall = kall.repeat_interleave(rep, dim=0).float()
                vall = vall.repeat_interleave(rep, dim=0).float()
                qm = q[m].float().unsqueeze(1)
                sc_m = torch.matmul(qm, kall.transpose(-1, -2)) * scale
                pr_m = torch.softmax(sc_m, dim=-1)
                out[m] = torch.matmul(pr_m, vall).squeeze(1).to(q.dtype)

        o_flat = out.reshape(M, self.hq * self.D)
        if o_flat.is_cuda:
            return (o_flat.float() * torch.sigmoid(gate.float())).to(o_flat.dtype)
        return torch.cat(
            [(o_flat[i:i + 1].float() * torch.sigmoid(gate[i:i + 1].float())).to(o_flat.dtype) for i in range(M)],
            dim=0,
        )

    def _attend_chunk_lane(self, p, qkvg_lane: torch.Tensor, snap=None) -> torch.Tensor:
        d, st = p.d, p.state
        T = int(qkvg_lane.shape[0])
        start = getattr(p, "start", None)
        L = int(st.length if start is None else start)
        if qkvg_lane.is_cuda and KMG.HAVE_TRITON and qkvg_lane.dtype == torch.bfloat16:
            qd = self.hq * self.D
            gate = qkvg_lane[:, -qd:]
            pos = d["pos"]
            slot = d["slot"]
            cos, sin = self._get_rope(qkvg_lane.device, max(st.cap + 64, L + T + 64))
            if self.window is not None:
                W = self.window
                k_new = torch.empty((self.hk, T, self.D), dtype=self.dtype, device=qkvg_lane.device)
                v_new = torch.empty_like(k_new)
                q = KMG.attn_prep_cuda(
                    qkvg_lane, pos, slot, k_new, v_new,
                    hq=self.hq, hk=self.hk, d=self.D,
                    qk_eps=self.qk_eps, qk_scale=self.qk_scale,
                    cos=cos, sin=sin, use_slot=False,
                )
                gated = KMG.attn_swa_chunk_cuda(q, gate, st[self.k], st[self.v], k_new, v_new, L, window=W)
                keep = min(T, W)
                tail_slot = slot[T - keep:].to(torch.long)
                tail_ring = tail_slot % W
                st[self.k].index_copy_(1, tail_ring, k_new[:, T - keep:, :])
                st[self.v].index_copy_(1, tail_ring, v_new[:, T - keep:, :])
                st[self.wpos].index_copy_(0, tail_ring, tail_slot + 1)
                if snap is not None:
                    snap(p, (self.k, self.v, self.wpos), st)
                return gated
            kc, vc = st[self.k], st[self.v]
            q = KMG.attn_prep_cuda(
                qkvg_lane, pos, slot, kc, vc,
                hq=self.hq, hk=self.hk, d=self.D,
                qk_eps=self.qk_eps, qk_scale=self.qk_scale,
                cos=cos, sin=sin, use_slot=True,
            )
            return KMG.attn_global_chunk_cuda(q, gate, kc, vc, L, T)

        pos = d["pos"].to(torch.long)
        slot = d["slot"].to(torch.long)
        q, k, v, gate = self._split_prep(qkvg_lane, pos)
        scale = self.D ** -0.5
        rep = self.hq // self.hk

        if self.window is not None:
            W = self.window
            kr, vr, wpos = st[self.k], st[self.v], st[self.wpos]
            if L > 0:
                min_needed = max(0, L - W + 1)
                c_abs = wpos - 1
                vmask = (wpos > 0) & (c_abs >= min_needed) & (c_abs < L)
                vslots = torch.nonzero(vmask, as_tuple=False).squeeze(-1)
                if vslots.numel() > 0:
                    c_pos = c_abs.index_select(0, vslots)
                    order = torch.argsort(c_pos)
                    vslots = vslots.index_select(0, order)
                    c_pos = c_pos.index_select(0, order)
                    kc = kr.index_select(1, vslots)
                    vc = vr.index_select(1, vslots)
                else:
                    c_pos = torch.empty((0,), dtype=torch.long, device=q.device)
                    kc = torch.empty((self.hk, 0, self.D), dtype=q.dtype, device=q.device)
                    vc = kc
            else:
                c_pos = torch.empty((0,), dtype=torch.long, device=q.device)
                kc = torch.empty((self.hk, 0, self.D), dtype=q.dtype, device=q.device)
                vc = kc

            kall = torch.cat((kc, k.transpose(0, 1)), dim=1)  # [Hk, Nc + T, D]
            vall = torch.cat((vc, v.transpose(0, 1)), dim=1)
            all_pos = torch.cat((c_pos, slot), dim=0)

            q_tile = 256
            out = torch.empty((T, self.hq, self.D), dtype=q.dtype, device=q.device)
            kf = kall.repeat_interleave(rep, dim=0).float()
            vf = vall.repeat_interleave(rep, dim=0).float()
            for q0 in range(0, T, q_tile):
                q1 = min(T, q0 + q_tile)
                qp = slot[q0:q1]
                diff = qp[:, None] - all_pos[None, :]
                allow = (diff >= 0) & (diff < W)
                active_cols = torch.nonzero(allow.any(dim=0), as_tuple=False).squeeze(-1)
                c0, c1 = int(active_cols[0].item()), int(active_cols[-1].item()) + 1
                qt = q[q0:q1].transpose(0, 1).float()
                sc_t = torch.matmul(qt, kf[:, c0:c1, :].transpose(-1, -2)) * scale
                sc_t = sc_t.masked_fill(~allow[:, c0:c1].unsqueeze(0), float("-inf"))
                pr_t = torch.softmax(sc_t, dim=-1)
                out[q0:q1] = torch.matmul(pr_t, vf[:, c0:c1, :]).transpose(0, 1).to(q.dtype)

            # Update ring ONLY AFTER chunk attention finishes: write final min(T, W) rows into slot % W.
            keep = min(T, W)
            tail_slot = slot[T - keep:]
            tail_ring = tail_slot % W
            kr.index_copy_(1, tail_ring, k[T - keep:].transpose(0, 1))
            vr.index_copy_(1, tail_ring, v[T - keep:].transpose(0, 1))
            wpos.index_copy_(0, tail_ring, tail_slot + 1)
            if snap is not None:
                snap(p, (self.k, self.v, self.wpos), st)
        else:
            kc, vc = st[self.k], st[self.v]
            kc.index_copy_(1, slot, k.transpose(0, 1))
            vc.index_copy_(1, slot, v.transpose(0, 1))
            kt = kc[:, :L + T, :].repeat_interleave(rep, dim=0).unsqueeze(0)
            vt = vc[:, :L + T, :].repeat_interleave(rep, dim=0).unsqueeze(0)
            qh = q.transpose(0, 1).unsqueeze(0)
            q_idx = torch.arange(L, L + T, device=q.device)[:, None]
            k_idx = torch.arange(0, L + T, device=q.device)[None, :]
            mask = k_idx <= q_idx
            o_sdpa = F.scaled_dot_product_attention(qh.float(), kt.float(), vt.float(), attn_mask=mask, scale=scale)
            out = o_sdpa.squeeze(0).transpose(0, 1).to(q.dtype)

        o_flat = out.reshape(T, self.hq * self.D)
        if o_flat.is_cuda:
            return (o_flat.float() * torch.sigmoid(gate.float())).to(o_flat.dtype)
        return torch.cat(
            [(o_flat[i:i + 1].float() * torch.sigmoid(gate[i:i + 1].float())).to(o_flat.dtype) for i in range(T)],
            dim=0,
        )

    def _attend_rows_multi(self, parts: list, qkvg: torch.Tensor) -> torch.Tensor | None:
        """Packed 3-launch multi-lane target attention (`1,248 -> 156` launches at C8, bit-identical)."""
        if not (qkvg.is_cuda and KMG.HAVE_TRITON and qkvg.dtype == torch.bfloat16):
            return None
        dev = qkvg.device
        has_blk = self.window is not None
        D = self.D
        na0 = int(parts[0].d["anc"].shape[1])
        G = 8 if (self.hq // self.hk) >= 8 else 4
        max_cap = 0
        eff_ns = KMG.SWA_NS if has_blk else 1
        sig_items = []
        desc_rows = []
        row_lanes = []
        row_locals = []
        rg_lanes = []
        rg_r0s = []

        for b, p in enumerate(parts):
            d, st = p.d, p.state
            kc, vc = st[self.k], st[self.v]
            if has_blk:
                sc = p.rb["scratch"]
                kb, vb = sc[self.bk], sc[self.bv]
                kdst, vdst = kb, vb
            else:
                kb, vb = kc, vc
                kdst, vdst = kc, vc
                ns_b = p.cls.get(self.cls_key) if getattr(p, "cls", None) else None
                if ns_b is None:
                    ns_b = KMG.class_of(st.length + p.M, st.cap)
                if int(ns_b) > eff_ns:
                    eff_ns = int(ns_b)
            if (kc.stride(1) != D or kc.stride(2) != 1 or vc.stride(1) != D or vc.stride(2) != 1
                    or kb.stride(1) != D or kb.stride(2) != 1 or vb.stride(1) != D or vb.stride(2) != 1
                    or int(d["anc"].shape[1]) != na0):
                return None
            if st.cap > max_cap:
                max_cap = int(st.cap)
            row0 = int(p.sl.start)
            M_b = int(p.M)
            row_tup = (
                row0, M_b,
                int(d["pos"].data_ptr()), int(d["slot"].data_ptr()),
                int(kc.data_ptr()), int(vc.data_ptr()),
                int(kb.data_ptr()), int(vb.data_ptr()),
                int(d["ctl"].data_ptr()), int(d["anc"].data_ptr()),
                int(kc.stride(0)), int(vc.stride(0)),
                int(kb.stride(0)), int(vb.stride(0)),
                int(d["ctl"].stride(0)), int(d["anc"].stride(0)),
                int(kdst.data_ptr()), int(vdst.data_ptr()),
            )
            sig_items.append(row_tup)
            desc_rows.append(row_tup)
            for r in range(M_b):
                row_lanes.append(b)
                row_locals.append(r)
            for r0 in range(0, M_b, G):
                rg_lanes.append(b)
                rg_r0s.append(r0)

        sig = tuple(sig_items)
        cached = self._multi_desc_cache.get(sig)
        if cached is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            cached = (
                torch.tensor(row_lanes, dtype=torch.int32, device=dev),
                torch.tensor(row_locals, dtype=torch.int32, device=dev),
                torch.tensor(rg_lanes, dtype=torch.int32, device=dev),
                torch.tensor(rg_r0s, dtype=torch.int32, device=dev),
                torch.tensor(desc_rows, dtype=torch.int64, device=dev),
            )
            if len(self._multi_desc_cache) >= 256:
                self._multi_desc_cache.pop(next(iter(self._multi_desc_cache)))
            self._multi_desc_cache[sig] = cached
        row_lane_t, row_local_t, rg_lane_t, rg_r0_t, desc_t = cached
        cos, sin = self._get_rope(dev, max_cap + 64)
        bufs = _SHARED_MULTI_ATTN_BUFS.setdefault(str(dev), {})
        return KMG.attn_multi_rows_cuda(
            qkvg, row_lane_t, row_local_t, rg_lane_t, rg_r0_t, desc_t,
            hq=self.hq, hk=self.hk, d=D,
            qk_eps=self.qk_eps, qk_scale=self.qk_scale,
            cos=cos, sin=sin, window=self.window, ns=eff_ns, na=na0, bufs=bufs,
        )

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        qkvg_s = self.qkv_gate.bind(regime, device, rows)[0]
        o_s = self.o_proj.bind(regime, device, rows)[0]

        def run_rows(ctx, n):
            qkvg = qkvg_s(ctx, n)
            if len(ctx.parts) == 1:
                gated = self._attend_rows_lane(ctx.parts[0], qkvg, write=ctx.write)
            else:
                gated = None if ctx.write else self._attend_rows_multi(ctx.parts, qkvg)
                if gated is None:
                    gated = torch.cat([self._attend_rows_lane(p, qkvg[p.sl], write=ctx.write) for p in ctx.parts], dim=0)
            return o_s(ctx, gated)

        def run_chunk(ctx, n):
            qkvg = qkvg_s(ctx, n)
            if len(ctx.parts) == 1:
                gated = self._attend_chunk_lane(ctx.parts[0], qkvg, snap=ctx.snap)
            else:
                gated = torch.empty((int(qkvg.shape[0]), self.hq * self.D), dtype=qkvg.dtype, device=qkvg.device)
                for p in ctx.parts:
                    gated[p.sl].copy_(self._attend_chunk_lane(p, qkvg[p.sl], snap=ctx.snap))
            return o_s(ctx, gated)

        core = Step(
            self.name, f"{self.name}.core/{regime}",
            run_chunk if regime == "chunk" else run_rows,
            _G if regime == "chunk" else Props(True, "R", False),
            stateful=True, lanes="each",
            launches=("muse_attn_chunk" if regime == "chunk" else "muse_attn_rows",),
            scalars={"layer": self.layer, "window": self.window, "rope_theta": self.rope_theta,
                     "qk_scale": self.qk_scale},
        )
        return [composite(self.name, f"{self.name}/{regime}",
                          run_chunk if regime == "chunk" else run_rows,
                          (qkvg_s, core, o_s), stateful=True, scalars={"layer": self.layer})]


class MuseMLPOp(Op):
    """Muse Glimmer 1.5 SwiGLU MLP (`gate_up` -> `bf16(silu(g) * u)` -> `down_proj`)."""

    name = "muse.mlp"

    def __init__(self, layer: int, gate_up: Linear, down_proj: Linear):
        self.layer = int(layer)
        self.gate_up = gate_up
        self.down_proj = down_proj

    def weights(self) -> dict:
        out = {f"gate_up.{k}": v for k, v in self.gate_up.weights().items()}
        out.update({f"down.{k}": v for k, v in self.down_proj.weights().items()})
        return out

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        gu_s = self.gate_up.bind(regime, device, rows)[0]
        dn_s = self.down_proj.bind(regime, device, rows)[0]
        dev = torch.device(device) if device is not None else None
        gu_w = self.gate_up.w if not self.gate_up.parts else None
        down_w = self.down_proj.w if not self.down_proj.parts else None
        use_fused_silu_fp4 = bool(
            dev is not None
            and dev.type == "cuda"
            and isinstance(down_w, MuseNVFP4Weight)
            and down_w.product == "static_w4a4"
            and down_w.input_scale is not None
            and down_w.w_s2.numel() == 1
            and down_w.N % 128 == 0
            and KMG._have_flashinfer_silu_fp4()
        )
        use_fused_silu_exl3 = bool(
            not use_fused_silu_fp4
            and dev is not None
            and KEX._inline_ok(dev)
            and KEX.is_muse_exl3_weight(down_w)
            and down_w.suh.shape[0] == 1
        )
        if use_fused_silu_fp4:
            KMG.warmup_nvfp4_weight(down_w)
            if regime == "chunk":
                def run(ctx, n):
                    M = int(n.shape[0])
                    if M <= CHUNK_ROWS:
                        gu = gu_s(ctx, n)
                        return KMG.nvfp4_swiglu_down(gu, down_w)
                    # Strip multi-chunk windows at CHUNK_ROWS so NVFP4 gate_up stays on the 331 TF M=4096 tactic!
                    out = torch.empty((M, down_w.N), dtype=n.dtype, device=n.device)
                    for m0 in range(0, M, CHUNK_ROWS):
                        m1 = min(M, m0 + CHUNK_ROWS)
                        gu = gu_s(ctx, n[m0:m1])
                        KMG.nvfp4_swiglu_down(gu, down_w, out=out[m0:m1])
                    return out
            else:
                def run(ctx, n):
                    gu = gu_s(ctx, n)
                    return KMG.nvfp4_swiglu_down(gu, down_w)
        elif use_fused_silu_exl3:
            from tools import exl3_linear as _X
            from tools import exl3_slab_gemm as _SG
            use_fp8_down = bool(
                regime == "chunk" and os.environ.get("QWEN38_MUSE_EXL3_FP8_PREFILL", "1") != "0"
            )
            use_fp8_bridge = bool(
                use_fp8_down
                and KEX.is_muse_exl3_weight(gu_w)
                and gu_w.suh.shape[0] == 2
                and gu_w.sizes == [down_w.K, down_w.K]
            )

            def run(ctx, n):
                M = int(n.shape[0])
                if use_fp8_bridge and M >= 256:
                    return PFP8.exl3_mlp_fused_prefill_fp8(n, gu_w, down_w)
                gu = gu_s(ctx, n)
                if M <= BLOCK_ROWS:
                    xh = KEX.muse_swiglu_rot_in(gu, down_w)
                    return KEX.muse_exl3_rows(None, down_w, xh=xh)
                if use_fp8_down and M >= 256:
                    return PFP8.exl3_swiglu_down_prefill_fp8(gu, down_w)
                xh = KEX.muse_swiglu_rot_in(gu, down_w)
                if _SG.HAVE_TRITON:
                    return _SG.slab_matmul(None, down_w, xh=xh, M=M)
                return _X.exl3_matmul(None, down_w, xh=xh, M=M, dev=xh.device)
        else:
            def run(ctx, n):
                gu = gu_s(ctx, n)
                act = KMG.swiglu_bf16(gu)
                return dn_s(ctx, act)

        return [composite(self.name, f"{self.name}/{regime}", run, (gu_s, dn_s),
                          scalars={"layer": self.layer, "fused_silu_fp4": use_fused_silu_fp4,
                                   "fused_silu_exl3": use_fused_silu_exl3})]


class MuseHeadOp(Op):
    """True FP32 target LM head with exact `output_multiplier` and `final_logit_softcapping`.

    Never folds `output_multiplier` into the shared `lm_head` weight (DFlash-2 requires raw unscaled head).
    """

    name = "muse.head"

    def __init__(self, w, formats=(), *, vocab_size: int, output_multiplier: float, softcap: float):
        self.w = w
        self.formats = tuple(formats)
        self.vocab_size = int(vocab_size)
        self.mult = float(output_multiplier)
        self.softcap = float(softcap)

    def weights(self) -> dict:
        return {"head": self.w}

    def product(self, regime: str, device=None, rows: int | None = None):
        from engine.methods.formats.base import pick
        return pick(self.formats, self.w).bind(self.w, regime, device, rows)

    def _transform(self, logits: torch.Tensor) -> torch.Tensor:
        lg = logits[:, :self.vocab_size] if logits.shape[-1] > self.vocab_size else logits
        lg = lg.to(torch.float32)
        if self.mult != 1.0:
            lg = lg * self.mult
        if self.softcap > 0.0:
            lg = self.softcap * torch.tanh(lg / self.softcap)
        return lg

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        p = self.product(regime, device, rows)
        dev = torch.device(device) if device is not None else (self.w.device if hasattr(self.w, "device") else None)
        fused_nvfp4 = bool(
            dev is not None
            and dev.type == "cuda"
            and isinstance(self.w, MuseNVFP4Weight)
            and self.w.w_s2.numel() == 1
            and self.w.N == self.vocab_size
            and self.w.K % 128 == 0
            and KMG.HAVE_TRITON
        )
        fused_exl3 = bool(
            not fused_nvfp4
            and dev is not None
            and KEX._inline_ok(dev)
            and KEX.is_muse_exl3_weight(self.w)
            and self.w.N >= self.vocab_size
        )
        if fused_nvfp4:
            w, mult, softcap = self.w, self.mult, self.softcap

            def run(ctx, n, out=None):
                return KMG.nvfp4_w4a16(n, w, out=out, f32=True, mult=mult, softcap=softcap)
        elif fused_exl3:
            w, vcut, mult, softcap = self.w, self.vocab_size, self.mult, self.softcap

            def run(ctx, n, out=None):
                if n.is_cuda and n.dtype == torch.bfloat16 and int(n.shape[0]) <= BLOCK_ROWS:
                    return KEX.muse_exl3_rows(n, w, out=out, f32=True, v_cut=vcut, mult=mult, softcap=softcap)
                lg = self._transform(p(n, None, True))
                return lg if out is None else out.copy_(lg)
        else:
            def run(ctx, n, out=None):
                # Pass out=None so padded EXL3 heads (`w.N = 202112`) cut cleanly to `vocab_size = 202048`
                # BEFORE multiplying by `output_multiplier` and applying `softcap`.
                lg = self._transform(p(n, None, True))
                return lg if out is None else out.copy_(lg)

        return [Step(self.name, f"{self.name}/{regime}", run, p.props,
                     launches=p.launches + ("logit_softcap",),
                     scalars={"product": p.scalars, "mult": self.mult, "softcap": self.softcap,
                              "vocab_size": self.vocab_size, "fused_nvfp4": fused_nvfp4,
                              "fused_exl3": fused_exl3})]

    def outputs(self, regime: str, device=None, rows: int | None = None) -> Step:
        step = self.bind(regime, device, rows)[0]

        def run(ctx, n):
            parts = ctx.parts
            if len(parts) == 1:
                rb = parts[0].rb
                rb["hidden"].copy_(n)
                step(ctx, n, rb["logits"])
                return
            logits = step(ctx, n)
            for q in parts:
                q.rb["hidden"].copy_(n[q.sl])
                q.rb["logits"].copy_(logits[q.sl])

        return Step(self.name, f"{self.name}.outputs/{regime}", run, step.props,
                    launches=step.launches, scalars=dict(step.scalars), subs=(step,))

    def chunk_outputs(self, device=None, rows: int | None = None) -> Step:
        step = self.bind("chunk", device, rows)[0]

        def run(ctx, n):
            for q in ctx.parts:
                nq = n if len(ctx.parts) == 1 else n[q.sl]
                mode = q.rb.get("head", "last")
                q.rb["hidden"] = nq
                q.rb["logits"] = None if mode == "none" else step(ctx, nq[-1:] if mode == "last" else nq)

        return Step(self.name, f"{self.name}.chunk/chunk", run, step.props,
                    launches=step.launches, scalars=dict(step.scalars), lanes="each", subs=(step,))


# ------------------------------------------------------------------ Declarative Model Builder
def _lin(w, fmts, *, label: str = "", f32: bool = False) -> Linear:
    if isinstance(w, (list, tuple)):
        return Linear(None, fmts, parts=tuple(w), label=label, f32=f32)
    return Linear(w, fmts, label=label, f32=f32)


def describe(
    cfg: MuseGlimmerConfig,
    loaded: LoadedMuseGlimmer,
    device: str = "cuda",
    max_len: int = 32768,
    *,
    tap_layers: tuple[int, ...] = (1, 13, 25, 37, 49),
) -> Model:
    """Build declarative `passes.plan.Model` for Muse Glimmer 1.5."""
    dev = torch.device(device)
    W = loaded.W
    dt = torch.bfloat16

    # Strict format ordering: Muse-owned EXL3 (M=1..64 single launch) -> ModelOpt NVFP4 -> row-invariant BF16.
    fmts = (
        MuseExl3Format(rows_max=BLOCK_ROWS, cuts=loaded.cuts or None),
        MuseNVFP4Format(rows_max=BLOCK_ROWS),
        row_invariant_bf16(dev, BLOCK_ROWS),
    )

    tap_map = {int(li): idx for idx, li in enumerate(tap_layers) if 0 <= int(li) < cfg.num_hidden_layers}
    sites: list[Site] = []

    for li in range(cfg.num_hidden_layers):
        lp = f"layers.{li}."
        sa = lp + "self_attn."
        ml = lp + "mlp."

        pre_ops: list[Op] = []
        if li == 0 and loaded.has_vision:
            pre_ops.append(ImageRows())
        if li in tap_map:
            tidx = tap_map[li]
            pre_ops.append(MuseTapCommitOp(li, tidx) if tidx == 0 else MuseTapOp(li, tidx))

        is_swa = cfg.is_sliding(li)
        theta = cfg.rope_theta_of(li)

        attn = MuseAttnOp(
            li,
            _lin(W[sa + "qkv_gate"], fmts, label=f"L{li}.qkv_gate"),
            _lin(W[sa + "o_proj"], fmts, label=f"L{li}.o_proj"),
            heads=cfg.num_attention_heads,
            kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            qk_eps=cfg.rms_norm_eps,
            qk_scale_factor=cfg.qk_scale_factor,
            rope_theta=theta,
            window=cfg.sliding_window if is_swa else None,
            dtype=dt,
        )
        attn._max_len = max(32768, int(max_len) + 128)
        if dev.type == "cuda" and theta > 0.0:
            attn._get_rope(dev, attn._max_len)
        mlp = MuseMLPOp(
            li,
            _lin(W[ml + "gate_up"], fmts, label=f"L{li}.gate_up"),
            _lin(W[ml + "down_proj"], fmts, label=f"L{li}.down_proj"),
        )

        sites.append(Site(
            op=attn,
            pre=tuple(pre_ops),
            open={"norm": W[lp + "input_layernorm.weight"]},
            close={"post_norm": W[lp + "post_attention_layernorm.weight"]},
        ))
        sites.append(Site(
            op=mlp,
            open={"norm": W[lp + "pre_feedforward_layernorm.weight"]},
            close={"post_norm": W[lp + "post_feedforward_layernorm.weight"]},
        ))

    embed = MuseEmbedOp(W["embed_tokens"], cfg.rms_norm_eps, dtype=dt)
    head = MuseHeadOp(
        W["lm_head"], fmts,
        vocab_size=cfg.vocab_size,
        output_multiplier=cfg.output_multiplier,
        softcap=cfg.final_logit_softcapping,
    )

    return Model(
        embed=embed,
        residual=MuseResidual(cfg.rms_norm_eps, cfg.post_norm_eps),
        sites=sites,
        head=head,
        pick=Pick(),
        vocab=cfg.vocab_size,
        hidden=cfg.hidden_size,
        dtype=dt,
        begin={},
        end={"norm": W["norm.weight"]},
        block_rows=BLOCK_ROWS,
        chunk_rows=CHUNK_ROWS,
        chunk_parts=CHUNK_PARTS,
    )


def _load_for_build(path: str, device: str = "cuda", log=print):
    import time
    t0 = time.perf_counter()
    cfg = load_muse_glimmer_config(path)
    loaded = load_muse_glimmer_weights(cfg, device=device)
    timing = {"total_s": round(time.perf_counter() - t0, 2), "notes": loaded.notes}
    if log:
        log(f"[muse_glimmer] loaded {path}: {loaded.notes}")
    return cfg, loaded, timing


def _auto_assistant_path(model_path: str) -> str:
    explicit = (_S.get("MUSE_ASSISTANT_CKPT") or "").strip()
    if explicit:
        return explicit
    cand = model_path.rstrip("/") + "-assistant"
    if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "config.json")):
        return cand
    return ""


def _graphs_enabled() -> bool:
    return _S.get("MUSE_GRAPHS") != "0"


def _profile_of(path: str) -> str:
    exl3 = (_S.get("MUSE_EXL3") or "").strip()
    raw = os.path.basename(os.path.normpath(exl3 if exl3 else path)).lower()
    if raw.startswith("muse-glimmer-1.5-30b-"):
        return raw
    return f"muse-glimmer-1.5-30b-{raw}"


def _head_hook(srv):
    """Build DFlash-2 assistant draft head when companion checkpoint is available and enabled."""
    from engine.methods.mtp_drafter import NoHead
    if _S.get("MUSE_DFLASH") == "0":
        return None, NoHead()
    loaded = getattr(srv, "loaded", None)
    cfg = getattr(srv, "cfg", None)
    if loaded is None or cfg is None:
        return None, NoHead()
    apath = _auto_assistant_path(cfg.path)
    if not apath:
        return None, NoHead()
    from engine.models.muse_glimmer.dflash2_head import MuseDFlash2Head, MuseDFlash2MTPTreeAdapter
    dev = str(srv.fn.device)
    dhead = getattr(loaded, "_shared_dflash2_head", None)
    if dhead is None:
        aloaded = load_muse_assistant_weights(apath, device=dev)
        draft_head_path = (_S.get("MUSE_DRAFT_HEAD_EXL3") or "").strip()
        lm_head_w = (
            load_muse_draft_head_exl3(draft_head_path, device=dev, out_fp32=False)
            if draft_head_path else loaded.W["lm_head"]
        )
        slot_cap = max(262144, int(getattr(getattr(srv, "kv", None), "cap", 262144)))
        dhead = MuseDFlash2Head(
            aloaded,
            embed_weight=loaded.W["embed_tokens"],
            lm_head_weight=lm_head_w,
            device=dev,
            dtype=torch.bfloat16,
            max_len=slot_cap,
        )
        loaded._shared_dflash2_head = dhead
        dh_note = f", draft_head={draft_head_path}" if draft_head_path else ""
        print(f"[muse_glimmer] loaded shared DFlash-2 assistant {apath}: {aloaded.notes}{dh_note}", flush=True)
    adapter = MuseDFlash2MTPTreeAdapter(dhead, srv)
    return "dflash2", adapter


FAMILY = build.Family(
    label="MuseGlimmer",
    model_id="muse-glimmer-1.5-30b",
    caps=CAPS,
    manifest=manifest,
    load=_load_for_build,
    describe=describe,
    tokenizer=load_tokenizer,
    profile_of=_profile_of,
    graphs=_graphs_enabled,
    head=_head_hook,
    vision=MV.serve_hooks,
    weights_info={"kv_cache": "bf16_swa2048_global_nope"},
    prefill_window=4,
)


def _make_muse_fast_commit_fn(rt):
    """Build a 1-launch SM121a CUDA fast commit across all 39 SWA layers + moved Global layers + 5-tap TapSink."""
    attn_ops = [op for op in rt.model.ops() if isinstance(op, MuseAttnOp)]
    swa_ops = [a for a in attn_ops if a.window is not None]
    glb_ops = [a for a in attn_ops if a.window is None]
    if not swa_ops:
        return None
    W = int(swa_ops[0].window)
    Hk, D = int(swa_ops[0].hk), int(swa_ops[0].D)
    if (D & 7) != 0 or any(int(a.window) != W or int(a.hk) != Hk or int(a.D) != D for a in swa_ops):
        return None
    if any(int(a.hk) != Hk or int(a.D) != D for a in glb_ops):
        return None

    desc_cache: dict = {}
    stage_cache: dict = {}

    def fast_commit(st, path: list) -> bool:
        if st.block is None or rt.parked(st):
            return False
        _tokens, parents, _paths, rbkey = st.block
        p_list = [int(r) for r in path]
        if p_list and (p_list[0] != 0 or any(parents[b] != a for a, b in zip(p_list, p_list[1:]))):
            raise ValueError(f"{p_list} is not a root path of the last block")
        n = len(p_list)
        if n == 0:
            return True
        moved = any(p_list[j] != j for j in range(n))
        kr0 = st[swa_ops[0].k]
        if not (kr0.is_cuda and kr0.dtype == torch.bfloat16 and KMG._have_sm121_e2m1()):
            return False
        rb = rt._rb.get(rbkey)
        if rb is None or "scratch" not in rb:
            return False
        sc = rb["scratch"]
        dev = kr0.device
        sink = getattr(st, "tap_sink", None)
        tap_sig = (
            (sink.ring.data_ptr(), sink.scratch.data_ptr(), sink.pos.data_ptr(), sink.num_taps, sink.cap, sink.hidden_size)
            if (sink is not None and sink.ring.is_cuda and sink.ring.dtype == torch.bfloat16 and (sink.hidden_size & 7) == 0)
            else None
        )
        ckey = (id(st), rbkey)
        desc = desc_cache.get(ckey)
        sig = (
            kr0.data_ptr(),
            sc[swa_ops[0].bk].data_ptr(),
            st[glb_ops[0].k].data_ptr() if glb_ops else 0,
            st[glb_ops[0].k].stride(0) if glb_ops else 0,
            tap_sig,
        )
        if desc is None or desc["sig"] != sig:
            i64 = lambda vals: torch.tensor(vals, dtype=torch.int64, device=dev)
            desc = {
                "sig": sig,
                "bk_rows": int(sc[swa_ops[0].bk].shape[1]),
                "kr": i64([st[a.k].data_ptr() for a in swa_ops]),
                "vr": i64([st[a.v].data_ptr() for a in swa_ops]),
                "bk": i64([sc[a.bk].data_ptr() for a in swa_ops]),
                "bv": i64([sc[a.bv].data_ptr() for a in swa_ops]),
                "wp": i64([st[a.wpos].data_ptr() for a in swa_ops]),
                "gk": i64([st[a.k].data_ptr() for a in glb_ops]) if glb_ops else i64([]),
                "gv": i64([st[a.v].data_ptr() for a in glb_ops]) if glb_ops else i64([]),
                "gsh": i64([st[a.k].stride(0) for a in glb_ops]) if glb_ops else i64([]),
                "tap": tap_sig or (0, 0, 0, 0, 1, 0),
            }
            if len(desc_cache) >= 256:
                desc_cache.pop(next(iter(desc_cache)))
            desc_cache[ckey] = desc

        sb = stage_cache.get(n)
        if sb is None:
            hbuf = torch.zeros(3 * n, dtype=torch.int64, pin_memory=True)
            dbuf = torch.zeros(3 * n, dtype=torch.int64, device=dev)
            ev = torch.cuda.Event()
            ev.record()
            sb = stage_cache[n] = (hbuf, dbuf, ev)
        hbuf, dbuf, ev = sb
        ev.synchronize()
        L = int(st.length)
        hv = hbuf.numpy()
        hv[:n] = p_list
        hv[n:2 * n] = [L + r for r in p_list]
        hv[2 * n:3 * n] = range(L, L + n)
        dbuf.copy_(hbuf, non_blocking=True)
        ev.record()
        tr_p, tsc_p, tp_p, n_taps, tap_cap, tap_H = desc["tap"]
        KMG.commit_muse_all_cuda(
            desc["kr"], desc["vr"], desc["bk"], desc["bv"], desc["wp"],
            desc["gk"], desc["gv"], desc["gsh"],
            tr_p, tsc_p, tp_p,
            dbuf[:n], dbuf[n:2 * n], dbuf[2 * n:3 * n],
            Hk, W, desc["bk_rows"], D, n_taps, tap_cap, tap_H, moved,
        )
        st.length += n
        return True

    return fast_commit


def serve(a, ctx) -> dict:
    """Server builder (`Arch.serve = engine.models.muse_glimmer.describe:serve`)."""
    out = build.serve(a, ctx, FAMILY)
    # Official Muse Glimmer 1.5 generation_config.json sampling defaults (`T=1.0, top_p=0.95, top_k=64`)
    out["serving"]["card_sampling"] = {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.0,
        "source": "family:muse_glimmer",
    }
    eng = out.get("engine")
    drafter0 = out.get("drafter")
    has_dflash2 = bool(eng is not None and "dflash2" in getattr(eng, "heads", {}))
    if has_dflash2:
        out["serving"]["sampled_tree"] = "mixed"
        # DFlash-2 uses explicit fixed_width(lanes) schedules; freeze StairCut so a side slot
        # never falsely locks into a plain-decode turn after a short or multi-lane round.
        if drafter0 is not None and getattr(drafter0, "cut", None) is not None:
            drafter0.cut.frozen = True
    if eng is not None:
        rt = getattr(eng, "fn", None)
        if rt is not None and rt.device.type == "cuda" and _graphs_enabled():
            rt._joint_graphs = True
            rt._joint_policy = {
                "max_rows": BLOCK_ROWS,
                "shares": {2: 16, 3: 16, 4: 16, 5: 12, 6: 10, 7: 9, 8: 8},
            }
            fc = _make_muse_fast_commit_fn(rt)
            if fc is not None:
                rt._fast_commit_fn = fc
        lane_plain_on = _S.get("MUSE_LANE_PLAIN") == "1"
        eng.lane_plain = lane_plain_on
        orig_side_slot = eng.side_slot

        def _side_slot_muse(max_len: int, drafter0=None):
            e2, d2 = orig_side_slot(max_len, drafter0)
            e2.lane_plain = lane_plain_on
            # Ensure target & DFlash-2 RoPE tables cover side slots that exceed slot 0's initial cap (up to 1M+).
            need_rope = max(32768, int(max_len) + 128)
            dev_t = getattr(getattr(e2, "fn", None), "device", None)
            if dev_t is not None and dev_t.type == "cuda":
                rt2 = getattr(e2, "fn", None)
                if rt2 is not None and getattr(rt2, "model", None) is not None:
                    for op in rt2.model.ops():
                        if isinstance(op, MuseAttnOp) and op.rope_theta > 0.0:
                            op._max_len = max(op._max_len, need_rope)
                            op._get_rope(dev_t, op._max_len)
                dhead = getattr(out.get("w"), "_shared_dflash2_head", None)
                if dhead is not None:
                    dhead._ensure_rope(int(max_len) + 64)
            if has_dflash2 and d2 is not None and getattr(d2, "cut", None) is not None:
                d2.cut.frozen = True
            return e2, d2

        eng.side_slot = _side_slot_muse
    wi = dict(out["serving"].get("weights_info") or {})
    if not os.environ.get("QSE_WEIGHTS"):
        wi["name"] = _profile_of(a.model)
    out["serving"]["weights_info"] = wi
    return out
