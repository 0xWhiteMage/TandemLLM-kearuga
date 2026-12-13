"""SM121a-accelerated DSpark speculative draft head for `openbmb/MiniCPM5-15B-A2.5B-DSpark`.

Implements `Qwen3DSparkModel` (5 non-causal Qwen3 layers with QK-norm, full-head NeoX RoPE, `fc` + `hidden_norm`
over 5 tapped target layers `[1, 7, 13, 19, 25]`, vanilla rank-256 `markov_head`, and `confidence_head`) behind
TandemEngine's `MTPTreeDrafter` head interface:
  - Anchor-first DSpark layout (`sample_from_anchor=True` default): query block `[anchor, MASK, ..., MASK]` of length
    `block_size = 7` predicts ALL 7 draft tokens (`h[0]` from anchor -> `d_0`, ..., `h[6]` -> `d_6`).
  - Zero-copy Triton non-causal GQA kernel reading `k_buf/v_buf` up to device scalar `ctx_len` + full-step CUDA graph
    capture covering backbone + draft `lm_head` + 7 sequential exact Cauchy-Schwarz Markov steps + `confidence_head`.
  - Load-time FP8 (`fp8_mma_linear_rows_cuda`) or NVFP4 (`nvfp4_linear_mma_rows_cuda`) draft projections & shared
    draft `lm_head` (draft-only; target verification stays bit-exact).
  - Three selectable Markov decoding modes (`MINICPM5_DSPARK_MARKOV`): `cs` (default, exact Cauchy-Schwarz top-1
    pruning via `cs_prune_top1_fast`), `fixed`, and `off`.
  - Paged draft KV cache through `engine/kvpool.py` (5 KiB/token) and exposed via `views()` as `(tensor, 1)` pairs.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

from engine.methods import draft_meet
from engine.methods.ops.tap import TapSink
from engine.models.minicpm5_moe import kernels as K
from engine.settings import SETTINGS as _S

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False

_RING_TAP_CAP = 8448
_SHARED_DSPARK: dict[tuple, tuple] = {}


if _HAVE_TRITON:

    @triton.jit
    def _scatter_block_kv_kernel(
        BK, BV, K_BUF, V_BUF, CTX_LEN_PTR,
        s_bkh, s_bkn, s_bvh, s_bvn,
        s_kh, s_kn, s_vh, s_vn,
        D: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        dst = tl.load(CTX_LEN_PTR).to(tl.int64) + b
        d = tl.arange(0, D)
        k_val = tl.load(BK + g * s_bkh + b * s_bkn + d)
        v_val = tl.load(BV + g * s_bvh + b * s_bvn + d)
        tl.store(K_BUF + g * s_kh + dst * s_kn + d, k_val)
        tl.store(V_BUF + g * s_vh + dst * s_vn + d, v_val)

    @triton.jit
    def _dspark_gqa_attn_kernel(
        Q, K_BUF, V_BUF, CTX_LEN_PTR, OUT,
        s_qh, s_qb, s_kh, s_kn, s_vh, s_vn, s_ob, s_oh,
        SCALE_LOG2: tl.constexpr,
        HQ: tl.constexpr, BLK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        b = tl.program_id(1).to(tl.int64)
        total_len = tl.load(CTX_LEN_PTR).to(tl.int32) + BLK

        r = tl.arange(0, BM)
        rmask = r < REP
        qh = g * REP + r
        d = tl.arange(0, D)
        q_tile = tl.load(
            Q + qh[:, None] * s_qh + b * s_qb + d[None, :],
            mask=rmask[:, None], other=0.0,
        )  # [BM, D] bf16

        m_i = tl.full([BM], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        k_base = K_BUF + g * s_kh
        v_base = V_BUF + g * s_vh
        j0 = 0
        while j0 < total_len:
            jn = j0 + tl.arange(0, BN)
            cmask = jn < total_len
            jn64 = jn.to(tl.int64)
            k_tile = tl.load(k_base + jn64[:, None] * s_kn + d[None, :], mask=cmask[:, None], other=0.0)
            scores = tl.dot(q_tile, tl.trans(k_tile)).to(tl.float32) * SCALE_LOG2
            valid = rmask[:, None] & cmask[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            m_tile = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            safe_m = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp2(m_i - safe_m), 0.0)
            p = tl.where(valid, tl.exp2(scores - safe_m[:, None]), 0.0)

            v_tile = tl.load(v_base + jn64[:, None] * s_vn + d[None, :], mask=cmask[:, None], other=0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile).to(tl.float32)
            m_i = tl.where(m_new > -1e30, m_new, -1e38)
            j0 += BN

        den = tl.where(l_i > 0.0, l_i, 1.0)
        out_tile = (acc / den[:, None]).to(tl.bfloat16)
        tl.store(OUT + b * s_ob + qh[:, None] * s_oh + d[None, :], out_tile, mask=rmask[:, None])


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    nrm = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(dt)
    return (nrm.float() * w.float()).to(dt)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


class _DraftFP8Linear:
    """Per-channel FP8 E4M3 linear for fast draft steps (SM121a MMA pre-quantized + `_scaled_mm` for M > 64)."""

    def __init__(self, w_bf16: torch.Tensor, interleaved: bool = False):
        w = w_bf16.contiguous().to(torch.bfloat16)
        self.interleaved = bool(interleaved)
        if self.interleaved:
            I = int(w.shape[0]) // 2
            w = w.view(2, I, int(w.shape[1])).transpose(0, 1).reshape(2 * I, int(w.shape[1])).contiguous()
        self.N, self.K = int(w.shape[0]), int(w.shape[1])
        wf = w.float()
        sc = (wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).contiguous()
        q = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.w_u8 = q.view(torch.uint8)
        self.w_fp8_t = q.t()
        self.scale = sc.view(-1).contiguous()
        self.scale_t = sc.view(1, -1).contiguous()
        self._sm121 = w.is_cuda and K.is_sm12x_cuda(w.device) and (self.K % 64) == 0

    def call_prequant(
        self, x_q: torch.Tensor, s_x: torch.Tensor,
        add_in: torch.Tensor | None = None, f32: bool = False, silu_inter: bool = False,
    ) -> torch.Tensor:
        return K.fp8_mma_prequant(
            x_q, s_x, self.w_u8, self.scale, add_in=add_in, f32=f32, silu_inter=silu_inter,
        )

    def __call__(self, x: torch.Tensor, f32: bool = False, silu_inter: bool = False) -> torch.Tensor:
        x2 = x.reshape(-1, self.K).contiguous().to(torch.bfloat16)
        M = int(x2.shape[0])
        out_n = (self.N // 2) if silu_inter else self.N
        if x2.is_cuda and M <= 64 and self._sm121:
            y = K.fp8_mma_linear_fast(x2, self.w_u8, self.scale, f32=f32, silu_inter=silu_inter, slot=1)
        elif x2.is_cuda and M <= 64 and (self.K % 64) == 0:
            from tools.k_sm121_mma import fp8_mma_linear_rows_cuda
            y = fp8_mma_linear_rows_cuda(x2, self.w_u8, self.scale, f32=f32)
        elif x2.is_cuda and (self.K & 7) == 0 and (self.N & 7) == 0:
            if self._sm121:
                xq, sx = K.quant_fp8_fast(x2)
                y = K.fp8_scaled_mm(xq, sx, self.w_fp8_t, self.scale_t, f32=f32)
            else:
                from tools.k_sm121_mma import quant_fp8_rows_cuda
                xf, sx = quant_fp8_rows_cuda(x2)
                y = torch._scaled_mm(xf, self.w_fp8_t, scale_a=sx, scale_b=self.scale_t, out_dtype=torch.bfloat16)
                if f32:
                    y = y.float()
        else:
            wb = (self.w_u8.view(torch.float8_e4m3fn).float() * self.scale[:, None]).to(x2.dtype)
            y = F.linear(x2, wb)
            if f32:
                y = y.float()
        return y.view(*x.shape[:-1], out_n)


class _DraftNVFP4Linear:
    """Block-16 NVFP4 linear for fast SM121a draft steps (fused zero-SMEM `nvfp4_mma_prequant` + FP8 fallback for M > 64)."""

    def __init__(self, w_bf16: torch.Tensor, interleaved: bool = False):
        from tools.k_sm121_mma import quant_nvfp4_rows_cuda
        w = w_bf16.contiguous().to(torch.bfloat16)
        self.interleaved = bool(interleaved)
        if self.interleaved:
            I = int(w.shape[0]) // 2
            w = w.view(2, I, int(w.shape[1])).transpose(0, 1).reshape(2 * I, int(w.shape[1])).contiguous()
        self.N, self.K = int(w.shape[0]), int(w.shape[1])
        self.w_q, self.w_sf, self.w_rs = quant_nvfp4_rows_cuda(w)
        self._sm121 = w.is_cuda and K.is_sm12x_cuda(w.device) and (self.K % 128) == 0
        self._fp8_fb: _DraftFP8Linear | None = None
        if self.N <= 20000:  # keep lightweight FP8 fallback for context-projection layers (not lm_head)
            self._fp8_fb = _DraftFP8Linear(w, interleaved=False)

    def call_prequant(
        self, x_q: torch.Tensor, x_sf: torch.Tensor, x_rs: torch.Tensor,
        f32: bool = False, silu_inter: bool = False,
    ) -> torch.Tensor:
        return K.nvfp4_mma_prequant(
            x_q, x_sf, x_rs, self.w_q, self.w_sf, self.w_rs, f32=f32, silu_inter=silu_inter,
        )

    def __call__(self, x: torch.Tensor, f32: bool = False, silu_inter: bool = False) -> torch.Tensor:
        x2 = x.reshape(-1, self.K).contiguous().to(torch.bfloat16)
        out_n = (self.N // 2) if silu_inter else self.N
        if x2.is_cuda and x2.shape[0] <= 64 and self._sm121:
            y = K.nvfp4_mma_linear_fast(x2, self.w_q, self.w_sf, self.w_rs, f32=f32, silu_inter=silu_inter)
            return y.view(*x.shape[:-1], out_n)
        if x2.is_cuda and x2.shape[0] <= 64 and (self.K % 128) == 0 and not silu_inter:
            from tools.k_sm121_mma import nvfp4_linear_mma_rows_cuda
            y = nvfp4_linear_mma_rows_cuda(x2, self.w_q, self.w_sf, self.w_rs, f32=f32)
            return y.view(*x.shape[:-1], self.N)
        if self._fp8_fb is not None and not silu_inter:
            return self._fp8_fb(x, f32=f32)
        raise RuntimeError(f"_DraftNVFP4Linear M={x2.shape[0]} > 64 without fallback")


def _make_draft_lin(w: torch.Tensor, mode: str, interleaved: bool = False):
    if not w.is_cuda or w.dtype != torch.bfloat16 or mode == "bf16":
        return lambda x, f32=False, _w=w: (F.linear(x, _w).float() if f32 else F.linear(x, _w))
    if mode == "nvfp4" and (w.shape[1] % 128) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda
        if is_sm12x_cuda(w.device):
            return _DraftNVFP4Linear(w, interleaved=interleaved)
    if mode in ("fp8", "nvfp4") and (w.shape[1] % 64) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda
        if is_sm12x_cuda(w.device):
            return _DraftFP8Linear(w, interleaved=interleaved)
    return lambda x, f32=False, _w=w: (F.linear(x, _w).float() if f32 else F.linear(x, _w))


class MiniCPM5DSparkConfig:
    """Parsed `openbmb/MiniCPM5-15B-A2.5B-DSpark/config.json`."""

    def __init__(self, raw: dict):
        self.hidden_size = int(raw["hidden_size"])
        self.intermediate_size = int(raw["intermediate_size"])
        self.num_hidden_layers = int(raw["num_hidden_layers"])
        self.num_attention_heads = int(raw["num_attention_heads"])
        self.num_key_value_heads = int(raw["num_key_value_heads"])
        self.head_dim = int(raw.get("head_dim") or (self.hidden_size // self.num_attention_heads))
        self.rms_norm_eps = float(raw.get("rms_norm_eps", 1e-6))
        self.vocab_size = int(raw["vocab_size"])
        self.block_size = int(raw.get("block_size", 7))
        self.mask_token_id = int(raw.get("mask_token_id", 5))
        self.target_layer_ids = tuple(int(x) for x in raw["target_layer_ids"])
        rp = raw.get("rope_parameters") or {}
        self.rope_theta = float(rp.get("rope_theta", raw.get("rope_theta", 5000000.0)))
        self.rope_type = str(rp.get("rope_type", "default"))
        self.markov_rank = int(raw.get("markov_rank", 0))
        self.markov_head_type = str(raw.get("markov_head_type", "vanilla"))
        self.enable_confidence_head = bool(raw.get("enable_confidence_head", False))
        self.confidence_head_with_markov = bool(raw.get("confidence_head_with_markov", True))
        # Official DSpark checkpoints use anchor-first layout: all `block_size` query rows predict tokens.
        self.sample_from_anchor = bool(raw.get("sample_from_anchor", True))

    @property
    def depth(self) -> int:
        return self.block_size if self.sample_from_anchor else (self.block_size - 1)


class MiniCPM5DSparkModel:
    """Shared stateless weights + fast forward for the 5-layer DSpark backbone, Markov head & confidence head."""

    def __init__(self, dcfg: MiniCPM5DSparkConfig, W: dict[str, torch.Tensor],
                 embed_w: torch.Tensor, lm_head_w: torch.Tensor,
                 proj_mode: str = "fp8", head_mode: str = "nvfp4"):
        self.cfg = dcfg
        self.embed_w = embed_w
        self.device = embed_w.device
        self.dtype = embed_w.dtype

        L = dcfg.num_hidden_layers
        self.q_dim = dcfg.num_attention_heads * dcfg.head_dim
        self.kv_dim = dcfg.num_key_value_heads * dcfg.head_dim
        self.inter = dcfg.intermediate_size
        self._use_sm121 = (
            self.device.type == "cuda"
            and self.dtype == torch.bfloat16
            and K.is_sm12x_cuda(self.device)
            and dcfg.hidden_size == 2048
            and dcfg.num_attention_heads == 32
            and dcfg.num_key_value_heads == 2
            and dcfg.head_dim == 128
            and dcfg.block_size == 7
        )
        self.inv_freq = (
            1.0 / (float(dcfg.rope_theta) ** (
                torch.arange(0, dcfg.head_dim, 2, dtype=torch.float32, device=self.device) / dcfg.head_dim
            ))
        ).contiguous()
        self._blk_offs = torch.arange(dcfg.block_size, dtype=torch.int64, device=self.device)

        self.fc_lin = _make_draft_lin(W["fc.weight"], proj_mode)
        self.hidden_norm_w = W["hidden_norm.weight"].contiguous()
        self.final_norm_w = W["norm.weight"].contiguous()

        kv_cat = torch.cat(
            [W[f"layers.{i}.self_attn.{x}_proj.weight"] for i in range(L) for x in ("k", "v")],
            dim=0,
        ).contiguous()
        self.kv_ctx_lin = _make_draft_lin(kv_cat, proj_mode)
        self.knorm_stack = torch.stack([W[f"layers.{i}.self_attn.k_norm.weight"] for i in range(L)], dim=0).contiguous()

        inter_gu = self._use_sm121 and (proj_mode in ("fp8", "nvfp4"))
        self.layers = []
        for i in range(L):
            p = f"layers.{i}."
            qkv_w = torch.cat((
                W[p + "self_attn.q_proj.weight"],
                W[p + "self_attn.k_proj.weight"],
                W[p + "self_attn.v_proj.weight"],
            ), dim=0).contiguous()
            gu_w = torch.cat((
                W[p + "mlp.gate_proj.weight"],
                W[p + "mlp.up_proj.weight"],
            ), dim=0).contiguous()
            self.layers.append({
                "in_norm": W[p + "input_layernorm.weight"].contiguous(),
                "post_norm": W[p + "post_attention_layernorm.weight"].contiguous(),
                "q_norm": W[p + "self_attn.q_norm.weight"].contiguous(),
                "k_norm": W[p + "self_attn.k_norm.weight"].contiguous(),
                "qkv": _make_draft_lin(qkv_w, proj_mode),
                "o": _make_draft_lin(W[p + "self_attn.o_proj.weight"], proj_mode),
                "gate_up": _make_draft_lin(gu_w, proj_mode, interleaved=inter_gu),
                "down": _make_draft_lin(W[p + "mlp.down_proj.weight"], proj_mode),
            })

        self.head_lin = _make_draft_lin(lm_head_w, head_mode)

        self.markov_w1 = W.get("markov_head.markov_w1.weight")
        self.markov_w2 = W.get("markov_head.markov_w2.weight")
        if self.markov_w1 is not None:
            self.markov_w1 = self.markov_w1.contiguous()
        if self.markov_w2 is not None:
            self.markov_w2 = self.markov_w2.contiguous()
        self._use_sm121_cs = (
            self._use_sm121
            and self.markov_w1 is not None
            and self.markov_w2 is not None
            and self.markov_w1.dtype == torch.bfloat16
            and self.markov_w2.dtype == torch.bfloat16
            and int(self.markov_w1.shape[1]) == 256
            and int(self.markov_w2.shape[1]) == 256
        )
        self.markov_w2_f32: torch.Tensor | None = None
        self.markov_w2_norms: torch.Tensor | None = None
        self.markov_w2_fp8_u8: torch.Tensor | None = None
        self.markov_w2_fp8_sc: torch.Tensor | None = None
        if self.markov_w2 is not None:
            if self._use_sm121_cs:
                # Per-row FP8 E4M3 quantization cuts Markov weight traffic 2x (31.4 MB vs 62.8 MB BF16)
                # and enables batched B=1..8 single-pass CS scans; norms come from exact FP8 dequant!
                V = int(self.markov_w2.shape[0])
                w2_u8 = torch.empty((V, 256), dtype=torch.uint8, device=self.device)
                w2_sc = torch.empty((V,), dtype=torch.float32, device=self.device)
                norms = torch.empty((V,), dtype=torch.float32, device=self.device)
                step = 16384
                for v0 in range(0, V, step):
                    v1 = min(V, v0 + step)
                    blk_f = self.markov_w2[v0:v1].float()
                    sc = blk_f.abs().amax(dim=-1).clamp(min=1e-12) / 448.0
                    q = (blk_f / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    w2_u8[v0:v1].copy_(q.view(torch.uint8))
                    w2_sc[v0:v1].copy_(sc)
                    dq = q.float() * sc[:, None]
                    norms[v0:v1].copy_(torch.linalg.vector_norm(dq, dim=-1))
                self.markov_w2_fp8_u8 = w2_u8.contiguous()
                self.markov_w2_fp8_sc = w2_sc.contiguous()
                self.markov_w2_norms = norms.contiguous()
                # Free BF16 copy (saves ~63 MB VRAM); reconstruct from FP8 only if fixed mode is explicitly used.
                self.markov_w2 = None
            else:
                self.markov_w2_f32 = self.markov_w2.float().contiguous()
                self.markov_w2_norms = torch.linalg.vector_norm(self.markov_w2_f32, dim=-1).contiguous()

        self.conf_w = W.get("confidence_head.proj.weight")
        self.conf_b = W.get("confidence_head.proj.bias")
        self.conf_w_f32 = None if self.conf_w is None else self.conf_w.float().contiguous()
        self.conf_b_f32 = None if self.conf_b is None else self.conf_b.float().contiguous()
        self._packed_graphs: dict[int, "_DSparkPackedGraph"] = {}

    def _rope(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.outer(positions.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    @torch.no_grad()
    def project_context(self, taps: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project tapped target states `[N, 5, H]` at `positions [N]` -> `(keys [L, nkv, N, D], vals [L, nkv, N, D])`."""
        c = self.cfg
        N, L, eps = taps.shape[0], c.num_hidden_layers, c.rms_norm_eps
        flat = taps.reshape(N, -1).to(self.dtype)
        fc_out = self.fc_lin(flat)
        if self._use_sm121 and isinstance(self.kv_ctx_lin, _DraftFP8Linear):
            if N <= 64:
                fp8_ws = K.get_fp8_ws(self.device, N, 2048, slot=0)
                _, _ = K.add_rms_cuda(fc_out, None, self.hidden_norm_w, eps, out_fp8=fp8_ws)
                kv = self.kv_ctx_lin.call_prequant(fp8_ws[0], fp8_ws[1])
            else:
                xq = torch.empty((N, 2048), dtype=torch.uint8, device=self.device)
                sx = torch.empty((N,), dtype=torch.float32, device=self.device)
                _, _ = K.add_rms_cuda(fc_out, None, self.hidden_norm_w, eps, out_fp8=(xq, sx))
                kv = K.fp8_scaled_mm(xq, sx, self.kv_ctx_lin.w_fp8_t, self.kv_ctx_lin.scale_t)
            kv = kv.view(N, L, 2, c.num_key_value_heads, c.head_dim)
        elif self._use_sm121 and isinstance(self.kv_ctx_lin, _DraftNVFP4Linear):
            if N <= 64:
                nv4_ws = K.get_nv4_ws(self.device, N, 2048)
                _, _ = K.add_rms_cuda(fc_out, None, self.hidden_norm_w, eps, out_nv4=nv4_ws)
                kv = self.kv_ctx_lin.call_prequant(nv4_ws[0], nv4_ws[1], nv4_ws[2])
            elif self.kv_ctx_lin._fp8_fb is not None:
                xq = torch.empty((N, 2048), dtype=torch.uint8, device=self.device)
                sx = torch.empty((N,), dtype=torch.float32, device=self.device)
                _, _ = K.add_rms_cuda(fc_out, None, self.hidden_norm_w, eps, out_fp8=(xq, sx))
                kv = K.fp8_scaled_mm(xq, sx, self.kv_ctx_lin._fp8_fb.w_fp8_t, self.kv_ctx_lin._fp8_fb.scale_t)
            else:
                g = _rms(fc_out, self.hidden_norm_w, eps)
                kv = self.kv_ctx_lin(g)
            kv = kv.view(N, L, 2, c.num_key_value_heads, c.head_dim)
        else:
            g = _rms(fc_out, self.hidden_norm_w, eps)
            kv = self.kv_ctx_lin(g).view(N, L, 2, c.num_key_value_heads, c.head_dim)
        k_raw = kv[:, :, 0].transpose(0, 1)  # [L, N, nkv, D]
        kf = k_raw.float()
        k_norm = (kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + eps)).to(k_raw.dtype)
        k_norm = (k_norm.float() * self.knorm_stack[:, None, None, :].float()).to(k_raw.dtype)
        cos, sin = self._rope(positions, k_norm.dtype)
        keys = _apply_rope(k_norm.transpose(1, 2), cos[None, None, :, :], sin[None, None, :, :])
        vals = kv[:, :, 1].permute(1, 2, 0, 3).contiguous()
        return keys.contiguous(), vals

    @torch.no_grad()
    def forward_block_sm121(
        self, d_ids: torch.Tensor, d_pos0: torch.Tensor, d_ctx_len: torch.Tensor, B: int,
        *,
        k_bufs: list[torch.Tensor] | None = None, v_bufs: list[torch.Tensor] | None = None,
        kb_ptrs: torch.Tensor | None = None, vb_ptrs: torch.Tensor | None = None,
        s_kh_ptrs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SM121a fused 5-layer draft block forward for single (`B=1`) OR packed (`B=2..8`) lanes."""
        c = self.cfg
        L, eps = c.num_hidden_layers, c.rms_norm_eps
        M = B * 7
        dev = self.device
        # Wave-align DSpark split-K to GB10's 48 SMs (B=1 -> 24x2=48 CTAs = 1.0 wave; B>=2 -> 12 splits).
        ns_attn = 24 if B == 1 else 12
        ws = K.get_dspark_attn_ws(dev, B, ns=ns_attn)
        fp8_h = K.get_fp8_ws(dev, M, 2048, slot=0)
        nv4_h = K.get_nv4_ws(dev, M, 2048)

        h = F.embedding(d_ids, self.embed_w)  # [B*7, 2048]
        qkv0_lin = self.layers[0]["qkv"]
        qkv0_fp8 = isinstance(qkv0_lin, _DraftFP8Linear)
        qkv0_nv4 = isinstance(qkv0_lin, _DraftNVFP4Linear)
        _, x = K.add_rms_cuda(
            h, None, self.layers[0]["in_norm"], eps,
            out_fp8=(fp8_h if qkv0_fp8 else None),
            out_nv4=(nv4_h if qkv0_nv4 else None),
        )

        for i, lay in enumerate(self.layers):
            qkv_lin = lay["qkv"]
            if isinstance(qkv_lin, _DraftFP8Linear):
                qkv = qkv_lin.call_prequant(fp8_h[0], fp8_h[1])
            elif isinstance(qkv_lin, _DraftNVFP4Linear):
                qkv = qkv_lin.call_prequant(nv4_h[0], nv4_h[1], nv4_h[2])
            else:
                qkv = qkv_lin(x)
            o_lin = lay["o"]
            o_is_fp8 = isinstance(o_lin, _DraftFP8Linear)
            o_is_nv4 = isinstance(o_lin, _DraftNVFP4Linear)
            if B == 1:
                assert k_bufs is not None and v_bufs is not None
                K.dspark_qk_norm_rope_scatter(
                    qkv, lay["q_norm"], lay["k_norm"], self.inv_freq, d_pos0, d_ctx_len,
                    ws["q"], B=1, blk=7, eps=eps, kb0=k_bufs[i], vb0=v_bufs[i],
                )
                a_out = K.dspark_gqa_attn_sm121(
                    ws["q"], d_ctx_len, ws, B=1, ns=ns_attn,
                    out_fp8=o_is_fp8, out_nv4=o_is_nv4, kb0=k_bufs[i], vb0=v_bufs[i],
                )
            else:
                assert kb_ptrs is not None and vb_ptrs is not None and s_kh_ptrs is not None
                K.dspark_qk_norm_rope_scatter(
                    qkv, lay["q_norm"], lay["k_norm"], self.inv_freq, d_pos0, d_ctx_len,
                    ws["q"], B=B, blk=7, eps=eps,
                    kb_ptrs=kb_ptrs[i], vb_ptrs=vb_ptrs[i], s_kh_ptrs=s_kh_ptrs[i],
                )
                a_out = K.dspark_gqa_attn_sm121(
                    ws["q"], d_ctx_len, ws, B=B, ns=ns_attn,
                    out_fp8=o_is_fp8, out_nv4=o_is_nv4,
                    kb_ptrs=kb_ptrs[i], vb_ptrs=vb_ptrs[i], s_kh_ptrs=s_kh_ptrs[i],
                )
            if o_is_fp8:
                o_proj = o_lin.call_prequant(a_out[0], a_out[1])
            elif o_is_nv4:
                o_proj = o_lin.call_prequant(a_out[0], a_out[1], a_out[2])
            else:
                o_proj = o_lin(a_out)

            gu_lin = lay["gate_up"]
            gu_is_fp8 = isinstance(gu_lin, _DraftFP8Linear)
            gu_is_nv4 = isinstance(gu_lin, _DraftNVFP4Linear)
            h, x = K.add_rms_cuda(
                h, o_proj, lay["post_norm"], eps,
                out_fp8=(fp8_h if gu_is_fp8 else None),
                out_nv4=(nv4_h if gu_is_nv4 else None),
            )
            if gu_is_fp8 and gu_lin.interleaved:
                act = gu_lin.call_prequant(fp8_h[0], fp8_h[1], silu_inter=True)
            elif gu_is_nv4 and gu_lin.interleaved:
                act = gu_lin.call_prequant(nv4_h[0], nv4_h[1], nv4_h[2], silu_inter=True)
            else:
                gu = gu_lin(x)
                gate, up = gu.split((self.inter, self.inter), dim=-1)
                act = F.silu(gate) * up
            d_out = lay["down"](act)

            if i + 1 < L:
                nxt_lin = self.layers[i + 1]["qkv"]
                nxt_w = self.layers[i + 1]["in_norm"]
                nxt_fp8 = fp8_h if isinstance(nxt_lin, _DraftFP8Linear) else None
                nxt_nv4 = nv4_h if isinstance(nxt_lin, _DraftNVFP4Linear) else None
            else:
                nxt_w = self.final_norm_w
                nxt_fp8 = fp8_h if (c.sample_from_anchor and isinstance(self.head_lin, _DraftFP8Linear)) else None
                nxt_nv4 = nv4_h if (c.sample_from_anchor and isinstance(self.head_lin, _DraftNVFP4Linear)) else None
            h, x = K.add_rms_cuda(h, d_out, nxt_w, eps, out_fp8=nxt_fp8, out_nv4=nxt_nv4)

        if c.sample_from_anchor:
            K.set_last_norm(x, nxt_fp8, nxt_nv4)
            return x
        return x.view(B, 7, -1)[:, 1:].reshape(B * 6, -1).contiguous()

    @torch.no_grad()
    def forward_block_device(self, d_ids: torch.Tensor, d_pos0: torch.Tensor, d_ctx_len: torch.Tensor,
                             k_bufs: list[torch.Tensor], v_bufs: list[torch.Tensor]) -> torch.Tensor:
        """Graph-safe, zero-copy 5-layer draft block forward reading `d_ids [blk]`, `d_pos0 [1]`, `d_ctx_len [1]`."""
        if self._use_sm121:
            return self.forward_block_sm121(d_ids, d_pos0, d_ctx_len, 1, k_bufs=k_bufs, v_bufs=v_bufs)
        c = self.cfg
        blk = c.block_size
        nh, nkv, D, eps = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        rep = nh // nkv
        scale_log2 = (D ** -0.5) * 1.4426950408889634
        bm = 16 if rep <= 16 else (32 if rep <= 32 else 64)

        h = F.embedding(d_ids, self.embed_w)
        positions = d_pos0 + self._blk_offs
        cos, sin = self._rope(positions, h.dtype)
        cos3 = cos.unsqueeze(0)  # [1, blk, D]
        sin3 = sin.unsqueeze(0)

        for i, lay in enumerate(self.layers):
            x = _rms(h, lay["in_norm"], eps)
            qkv = lay["qkv"](x)
            qf, kf, vf = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = _rms(qf.view(blk, nh, D), lay["q_norm"], eps).transpose(0, 1).contiguous()   # [nh, blk, D]
            k = _rms(kf.view(blk, nkv, D), lay["k_norm"], eps).transpose(0, 1).contiguous()  # [nkv, blk, D]
            v = vf.view(blk, nkv, D).transpose(0, 1).contiguous()                            # [nkv, blk, D]
            q = _apply_rope(q, cos3, sin3).contiguous()
            k = _apply_rope(k, cos3, sin3).contiguous()

            kb, vb = k_bufs[i], v_bufs[i]
            _scatter_block_kv_kernel[(nkv, blk)](
                k, v, kb, vb, d_ctx_len,
                k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                kb.stride(0), kb.stride(1), vb.stride(0), vb.stride(1),
                D=D, num_warps=2,
            )
            o_t = torch.empty((blk, nh, D), dtype=torch.bfloat16, device=self.device)
            _dspark_gqa_attn_kernel[(nkv, blk)](
                q, kb, vb, d_ctx_len, o_t,
                q.stride(0), q.stride(1), kb.stride(0), kb.stride(1), vb.stride(0), vb.stride(1),
                o_t.stride(0), o_t.stride(1),
                SCALE_LOG2=scale_log2, HQ=nh, BLK=blk, REP=rep, D=D, BM=bm, BN=64,
                num_warps=4, num_stages=2,
            )
            h = h + lay["o"](o_t.reshape(blk, -1))

            x = _rms(h, lay["post_norm"], eps)
            gu_lin = lay["gate_up"]
            if getattr(gu_lin, "interleaved", False):
                gu = gu_lin(x)
                gate, up = gu[..., 0::2], gu[..., 1::2]
            else:
                gu = gu_lin(x)
                gate, up = gu.split((self.inter, self.inter), dim=-1)
            h = h + lay["down"](F.silu(gate) * up)

        h = _rms(h, self.final_norm_w, eps)
        return h if c.sample_from_anchor else h[1:]

    @torch.no_grad()
    def forward_block(self, anchor: int, pos0: int, k_ctx: list[torch.Tensor], v_ctx: list[torch.Tensor],
                      ctx_len: int) -> torch.Tensor:
        """Run the 5 non-causal draft layers on `[anchor, MASK, ..., MASK]` -> hidden states `[depth, H]`."""
        c = self.cfg
        blk = c.block_size
        nh, nkv, D, eps = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        rep = nh // nkv

        ids = torch.full((blk,), c.mask_token_id, dtype=torch.long, device=self.device)
        ids[0] = int(anchor)
        if _HAVE_TRITON and self.device.type == "cuda" and self.dtype == torch.bfloat16 and D in (64, 128):
            d_pos0 = torch.tensor([int(pos0)], dtype=torch.int64, device=self.device)
            d_ctx = torch.tensor([int(ctx_len)], dtype=torch.int32, device=self.device)
            return self.forward_block_device(ids, d_pos0, d_ctx, k_ctx, v_ctx)

        h = F.embedding(ids, self.embed_w)
        positions = torch.arange(pos0, pos0 + blk, dtype=torch.long, device=self.device)
        cos, sin = self._rope(positions, h.dtype)
        cos4 = cos.view(1, 1, blk, D)
        sin4 = sin.view(1, 1, blk, D)

        for i, lay in enumerate(self.layers):
            x = _rms(h, lay["in_norm"], eps)
            qkv = lay["qkv"](x)
            qf, kf, vf = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = _rms(qf.view(blk, nh, D), lay["q_norm"], eps).transpose(0, 1).unsqueeze(0)
            k = _rms(kf.view(blk, nkv, D), lay["k_norm"], eps).transpose(0, 1).unsqueeze(0)
            v = vf.view(blk, nkv, D).transpose(0, 1).unsqueeze(0)
            q = _apply_rope(q, cos4, sin4)
            k = _apply_rope(k, cos4, sin4)
            if ctx_len > 0:
                k_all = torch.cat((k_ctx[i][:, :ctx_len].unsqueeze(0).to(q.dtype), k), dim=2)
                v_all = torch.cat((v_ctx[i][:, :ctx_len].unsqueeze(0).to(q.dtype), v), dim=2)
            else:
                k_all, v_all = k, v
            if q.is_cuda:
                o = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, enable_gqa=True)
            else:
                o = F.scaled_dot_product_attention(
                    q, k_all.repeat_interleave(rep, dim=1), v_all.repeat_interleave(rep, dim=1), is_causal=False
                )
            h = h + lay["o"](o[0].transpose(0, 1).reshape(blk, -1))

            x = _rms(h, lay["post_norm"], eps)
            gu_lin = lay["gate_up"]
            if getattr(gu_lin, "interleaved", False):
                gu = gu_lin(x)
                gate, up = gu[..., 0::2], gu[..., 1::2]
            else:
                gu = gu_lin(x)
                gate, up = gu.split((self.inter, self.inter), dim=-1)
            h = h + lay["down"](F.silu(gate) * up)

        h = _rms(h, self.final_norm_w, eps)
        return h if c.sample_from_anchor else h[1:]

    @torch.no_grad()
    def _cs_top1_tensors(self, base_logits: torch.Tensor, latent: torch.Tensor,
                         k_seed: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact greedy argmax of `base_logits + markov_w2 @ latent` returning `(best_id_t, prob_t)` with zero sync."""
        w2 = self.markov_w2_f32
        if w2 is None and self.markov_w2 is not None:
            w2 = self.markov_w2.float().contiguous()
        norms = self.markov_w2_norms
        assert w2 is not None and norms is not None
        s0 = base_logits.float()
        u = latent.float()
        u_norm = torch.linalg.vector_norm(u)
        k_use = min(k_seed, s0.numel())
        top_idx = torch.topk(s0, k_use, sorted=False).indices
        seed_vals = s0.index_select(0, top_idx) + torch.mv(w2.index_select(0, top_idx), u)
        best_pos = seed_vals.argmax().view(1)
        best_id = top_idx.index_select(0, best_pos).squeeze(0)
        best_val = seed_vals.index_select(0, best_pos).squeeze(0)

        if s0.is_cuda:
            from tools.k_nvfp4_moe import cs_prune_top1_fast
            seed_val = best_val
            best_id, best_val = cs_prune_top1_fast(s0, w2, norms, u, best_id, seed_val, u_norm)
            lse = torch.logsumexp(seed_vals, dim=-1)
            lse = torch.where(best_val > seed_val, torch.logaddexp(lse, best_val), lse)
            best_prob = torch.exp(best_val - lse).clamp(min=1e-6, max=1.0)
            return best_id, best_prob

        upper = s0 + norms * u_norm
        cand = torch.nonzero(upper >= (best_val - 1e-4), as_tuple=False).reshape(-1)
        if cand.numel() > 0:
            c_vals = s0.index_select(0, cand) + torch.mv(w2.index_select(0, cand), u)
            c_best_pos = c_vals.argmax()
            c_best_val = c_vals[c_best_pos]
            better = c_best_val > best_val
            best_val = torch.where(better, c_best_val, best_val)
            best_id = torch.where(better, cand[c_best_pos], best_id)
        lse = torch.logsumexp(s0, dim=-1)
        best_prob = torch.exp(best_val - lse).clamp(min=1e-6, max=1.0)
        return best_id, best_prob

    @torch.no_grad()
    def _cs_top1_exact(self, base_logits: torch.Tensor, latent: torch.Tensor,
                       k_seed: int = 128) -> tuple[int, float]:
        """Host convenience wrapper returning `(int(best_id), float(prob))`."""
        tid, pt = self._cs_top1_tensors(base_logits, latent, k_seed=k_seed)
        return int(tid.item()), float(pt.item())

    @torch.no_grad()
    def decode_proposals_sm121_cs(
        self, pred_hidden: torch.Tensor, anchors_t: torch.Tensor, B: int,
        out_toks: torch.Tensor, out_probs: torch.Tensor,
        out_conf: torch.Tensor | None = None, u_buf: torch.Tensor | None = None,
    ) -> None:
        """Graph-safe SM121a batched FP8 Cauchy-Schwarz Markov unroll (1 shared w2 scan across all B=1..8 lanes!)."""
        depth = self.cfg.depth
        M = B * depth
        assert (
            self.markov_w1 is not None
            and self.markov_w2_fp8_u8 is not None
            and self.markov_w2_fp8_sc is not None
            and self.markov_w2_norms is not None
        )
        base_logits = self.head_lin(pred_hidden, f32=True)  # [B*depth, V] fp32 directly!
        if u_buf is None:
            u_buf = torch.empty((M, 256), dtype=torch.float32, device=pred_hidden.device)
        for j in range(depth):
            prev_ids = anchors_t if j == 0 else out_toks[j - 1:]
            prev_stride = 1 if j == 0 else depth
            K.dspark_markov_cs_fp8_batch_step(
                base_logits, self.markov_w1,
                self.markov_w2_fp8_u8, self.markov_w2_fp8_sc, self.markov_w2_norms,
                prev_ids, u_buf, out_toks, out_probs,
                B=B, depth=depth, step_j=j, prev_stride=prev_stride,
            )
        if out_conf is not None and self.conf_w_f32 is not None:
            feats = (
                torch.cat((pred_hidden.float(), u_buf), dim=-1)
                if self.cfg.confidence_head_with_markov else pred_hidden.float()
            )
            z = F.linear(feats, self.conf_w_f32, self.conf_b_f32)
            out_conf.copy_(torch.sigmoid(z[:, 0]))

    @torch.no_grad()
    def decode_proposals_device_cs(
        self, pred_hidden: torch.Tensor, anchor_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Graph-safe exact Cauchy-Schwarz Markov unroll + confidence head returning device tensors `[depth]`."""
        depth = int(pred_hidden.shape[0])
        if self._use_sm121_cs:
            dev = pred_hidden.device
            toks_t = torch.empty((depth,), dtype=torch.int64, device=dev)
            probs_t = torch.empty((depth,), dtype=torch.float32, device=dev)
            conf_t = torch.empty((depth,), dtype=torch.float32, device=dev) if self.conf_w_f32 is not None else None
            u_buf = torch.empty((depth, 256), dtype=torch.float32, device=dev)
            self.decode_proposals_sm121_cs(pred_hidden, anchor_t.view(1), 1, toks_t, probs_t, conf_t, u_buf)
            return toks_t, probs_t, conf_t
        base_logits = self.head_lin(pred_hidden, f32=True)
        tok_ts, prob_ts, latents = [], [], []
        prev_t = anchor_t.view(1)
        for j in range(depth):
            lat_j = self.markov_w1.index_select(0, prev_t)[0]
            latents.append(lat_j)
            tid, pt = self._cs_top1_tensors(base_logits[j], lat_j)
            tok_ts.append(tid)
            prob_ts.append(pt)
            prev_t = tid.view(1)
        toks_t = torch.stack(tok_ts, dim=0)
        probs_t = torch.stack(prob_ts, dim=0)
        conf_t = None
        if self.conf_w_f32 is not None:
            lat_t = torch.stack(latents, dim=0)
            feats = torch.cat((pred_hidden.float(), lat_t.float()), dim=-1) if self.cfg.confidence_head_with_markov else pred_hidden.float()
            z = F.linear(feats, self.conf_w_f32, self.conf_b_f32)
            conf_t = torch.sigmoid(z[:, 0])
        return toks_t, probs_t, conf_t

    @torch.no_grad()
    def decode_proposals(self, pred_hidden: torch.Tensor, anchor: int,
                         markov_mode: str = "cs") -> tuple[list[int], list[float], list[float] | None]:
        """Convert draft hidden states `[depth, H]` into `(tokens, softmax_probs, confidence_probs)`."""
        if markov_mode == "cs" and self.markov_w1 is not None and (self.markov_w2_f32 is not None or self._use_sm121_cs):
            anchor_t = torch.tensor(int(anchor), dtype=torch.long, device=pred_hidden.device)
            toks_t, probs_t, conf_t = self.decode_proposals_device_cs(pred_hidden, anchor_t)
            return (
                [int(t) for t in toks_t.tolist()],
                [float(p) for p in probs_t.tolist()],
                None if conf_t is None else [float(x) for x in conf_t.tolist()],
            )

        base_logits = self.head_lin(pred_hidden, f32=True)
        has_w2 = (self.markov_w2 is not None) or (self.markov_w2_fp8_u8 is not None)
        if markov_mode == "off" or self.markov_w1 is None or not has_w2:
            probs_all = torch.softmax(base_logits, dim=-1)
            p_vals, tok_ids = probs_all.max(dim=-1)
            toks = [int(t) for t in tok_ids.tolist()]
            probs = [float(p) for p in p_vals.tolist()]
            if self.markov_w1 is not None:
                prev_ids = torch.tensor([int(anchor)] + toks[:-1], dtype=torch.long, device=pred_hidden.device)
                lat_t = F.embedding(prev_ids, self.markov_w1)
            else:
                lat_t = None
        else:
            unbiased = base_logits.argmax(dim=-1)
            prev_ids = torch.cat((
                torch.tensor([int(anchor)], dtype=torch.long, device=pred_hidden.device),
                unbiased[:-1],
            ))
            lat_t = F.embedding(prev_ids, self.markov_w1)
            w2_eff = (
                self.markov_w2
                if self.markov_w2 is not None
                else (self.markov_w2_fp8_u8.view(torch.float8_e4m3fn).float() * self.markov_w2_fp8_sc[:, None]).to(lat_t.dtype)
            )
            refined = base_logits + F.linear(lat_t, w2_eff).float()
            probs_all = torch.softmax(refined, dim=-1)
            p_vals, tok_ids = probs_all.max(dim=-1)
            toks = [int(t) for t in tok_ids.tolist()]
            probs = [float(p) for p in p_vals.tolist()]

        conf_list: list[float] | None = None
        if self.conf_w_f32 is not None:
            if self.cfg.confidence_head_with_markov and lat_t is not None:
                feats = torch.cat((pred_hidden.float(), lat_t.float()), dim=-1)
            else:
                feats = pred_hidden.float()
            z = F.linear(feats, self.conf_w_f32, self.conf_b_f32)
            conf_list = [float(x) for x in torch.sigmoid(z[:, 0]).tolist()]
        return toks, probs, conf_list


def _combine_conf_probs(probs: list[float], conf: list[float] | None, use_conf: bool, depth: int) -> list[float]:
    """Use DSpark's per-position confidence head directly as calibrated step probabilities for StairCut.

    OpenBMB's confidence head outputs per-position marginal match probability (decreasing with depth from ~0.83..0.57
    on code and ~0.52..0.23 on prose). Treating it as cumulative and dividing `conf[k]/conf[k-1]` inverted low-confidence
    prose tails (`0.31/0.33 -> 0.94`) into fake high-confidence deciles, preventing StairCut from trimming prose blocks.
    """
    p_raw = [float(p) for p in probs[:depth]]
    if not use_conf or conf is None:
        return p_raw
    return [min(0.99, max(0.01, float(conf[k]))) for k in range(depth)]


class _DSparkStepGraph:
    """Single full-step CUDA graph for DSpark (`forward_block` + `lm_head` + 7x `cs_prune_top1` + `confidence_head`)."""

    def __init__(self, model: MiniCPM5DSparkModel, k_bufs: list[torch.Tensor], v_bufs: list[torch.Tensor]):
        self.model = model
        self.k_bufs = k_bufs
        self.v_bufs = v_bufs
        dev = model.device
        blk = model.cfg.block_size
        depth = model.cfg.depth
        self.d_ids = torch.full((blk,), model.cfg.mask_token_id, dtype=torch.int64, device=dev)
        self.d_pos0 = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.d_ctx = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.h_meta = torch.zeros((3,), dtype=torch.int64, pin_memory=True)
        self.d_meta = torch.zeros((3,), dtype=torch.int64, device=dev)
        self.u_buf = torch.zeros((depth, 256), dtype=torch.float32, device=dev) if model._use_sm121_cs else None
        self.out_toks = torch.zeros((depth,), dtype=torch.int64, device=dev)
        self.out_probs = torch.zeros((depth,), dtype=torch.float32, device=dev)
        self.out_conf = torch.zeros((depth,), dtype=torch.float32, device=dev) if model.conf_w_f32 is not None else None
        self.h_toks = torch.zeros((depth,), dtype=torch.int64, pin_memory=True)
        self.h_probs = torch.zeros((depth,), dtype=torch.float32, pin_memory=True)
        self.h_conf = torch.zeros((depth,), dtype=torch.float32, pin_memory=True) if self.out_conf is not None else None
        self.graph: torch.cuda.CUDAGraph | None = None

    def _body(self) -> None:
        self.d_ids[0:1].copy_(self.d_meta[0:1])
        self.d_pos0.copy_(self.d_meta[1:2])
        self.d_ctx.copy_(self.d_meta[2:3].to(torch.int32))
        pred_h = self.model.forward_block_device(self.d_ids, self.d_pos0, self.d_ctx, self.k_bufs, self.v_bufs)
        if self.model._use_sm121_cs:
            self.model.decode_proposals_sm121_cs(
                pred_h, self.d_ids[0:1], 1, self.out_toks, self.out_probs, self.out_conf, self.u_buf,
            )
            return
        toks_t, probs_t, conf_t = self.model.decode_proposals_device_cs(pred_h, self.d_ids[0])
        self.out_toks.copy_(toks_t)
        self.out_probs.copy_(probs_t)
        if self.out_conf is not None and conf_t is not None:
            self.out_conf.copy_(conf_t)

    def capture(self, safe_ctx: int = 0) -> None:
        from engine import capture_lock
        # Warmup and capture writing at `safe_ctx` (past live prompt KV) so valid cached KV is never overwritten.
        self.h_meta[0] = 0
        self.h_meta[1] = int(safe_ctx)
        self.h_meta[2] = int(safe_ctx)
        self.d_meta.copy_(self.h_meta)
        self._body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with capture_lock.LOCK, torch.cuda.graph(g):
            self._body()
        self.graph = g

    def run(self, anchor: int, pos0: int, ctx_len: int) -> tuple[list[int], list[float], list[float] | None]:
        if self.graph is None:
            self.capture(safe_ctx=ctx_len)
        self.h_meta[0] = int(anchor)
        self.h_meta[1] = int(pos0)
        self.h_meta[2] = int(ctx_len)
        self.d_meta.copy_(self.h_meta, non_blocking=True)
        assert self.graph is not None
        self.graph.replay()
        self.h_toks.copy_(self.out_toks, non_blocking=True)
        self.h_probs.copy_(self.out_probs, non_blocking=True)
        if self.h_conf is not None and self.out_conf is not None:
            self.h_conf.copy_(self.out_conf, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        toks = self.h_toks.tolist()
        probs = self.h_probs.tolist()
        conf = None if self.h_conf is None else self.h_conf.tolist()
        return toks, probs, conf

    def release(self) -> None:
        self.graph = None


class _DSparkPackedGraph:
    """Multi-lane (`B=2..8`) full-step CUDA graph for DSpark across any subset of active slots."""

    def __init__(self, model: MiniCPM5DSparkModel, B: int):
        self.model = model
        self.B = int(B)
        dev = model.device
        L = model.cfg.num_hidden_layers
        blk = model.cfg.block_size
        depth = model.cfg.depth
        M = self.B * depth
        self.d_ids = torch.full((self.B, blk), model.cfg.mask_token_id, dtype=torch.int64, device=dev)
        self.h_anchors = torch.zeros((self.B,), dtype=torch.int64, pin_memory=True)
        self.d_anchors = torch.zeros((self.B,), dtype=torch.int64, device=dev)
        self.h_pos0 = torch.zeros((self.B,), dtype=torch.int64, pin_memory=True)
        self.d_pos0 = torch.zeros((self.B,), dtype=torch.int64, device=dev)
        self.h_ctx = torch.zeros((self.B,), dtype=torch.int32, pin_memory=True)
        self.d_ctx = torch.zeros((self.B,), dtype=torch.int32, device=dev)
        self.h_ptrs = torch.zeros((3, L, self.B), dtype=torch.int64, pin_memory=True)
        self.d_ptrs = torch.zeros((3, L, self.B), dtype=torch.int64, device=dev)
        self.u_buf = torch.zeros((M, 256), dtype=torch.float32, device=dev)
        self.out_toks = torch.zeros((M,), dtype=torch.int64, device=dev)
        self.out_probs = torch.zeros((M,), dtype=torch.float32, device=dev)
        self.out_conf = torch.zeros((M,), dtype=torch.float32, device=dev) if model.conf_w_f32 is not None else None
        self.h_toks = torch.zeros((M,), dtype=torch.int64, pin_memory=True)
        self.h_probs = torch.zeros((M,), dtype=torch.float32, pin_memory=True)
        self.h_conf = torch.zeros((M,), dtype=torch.float32, pin_memory=True) if self.out_conf is not None else None
        self.graph: torch.cuda.CUDAGraph | None = None

    def _stage(self, heads: list["MiniCPM5DSparkHead"], anchors: list[int], pos0s: list[int], ctxs: list[int]) -> None:
        L = self.model.cfg.num_hidden_layers
        for b, h in enumerate(heads):
            self.h_anchors[b] = int(anchors[b])
            self.h_pos0[b] = int(pos0s[b])
            self.h_ctx[b] = int(ctxs[b])
            for li in range(L):
                self.h_ptrs[0, li, b] = int(h._k_bufs[li].data_ptr())
                self.h_ptrs[1, li, b] = int(h._v_bufs[li].data_ptr())
                self.h_ptrs[2, li, b] = int(h._k_bufs[li].stride(0))
        self.d_anchors.copy_(self.h_anchors, non_blocking=True)
        self.d_pos0.copy_(self.h_pos0, non_blocking=True)
        self.d_ctx.copy_(self.h_ctx, non_blocking=True)
        self.d_ptrs.copy_(self.h_ptrs, non_blocking=True)

    def _body(self) -> None:
        self.d_ids[:, 0].copy_(self.d_anchors)
        pred_h = self.model.forward_block_sm121(
            self.d_ids.view(-1), self.d_pos0, self.d_ctx, self.B,
            kb_ptrs=self.d_ptrs[0], vb_ptrs=self.d_ptrs[1], s_kh_ptrs=self.d_ptrs[2],
        )
        self.model.decode_proposals_sm121_cs(
            pred_h, self.d_anchors, self.B, self.out_toks, self.out_probs, self.out_conf, self.u_buf,
        )

    def capture(self, heads: list["MiniCPM5DSparkHead"], safe_ctxs: list[int]) -> None:
        from engine import capture_lock
        self._stage(heads, [0] * self.B, safe_ctxs, safe_ctxs)
        self._body()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with capture_lock.LOCK, torch.cuda.graph(g):
            self._body()
        self.graph = g

    def run(
        self, heads: list["MiniCPM5DSparkHead"], anchors: list[int], pos0s: list[int], ctxs: list[int]
    ) -> tuple[list[int], list[float], list[float] | None]:
        if self.graph is None:
            self.capture(heads, ctxs)
        self._stage(heads, anchors, pos0s, ctxs)
        assert self.graph is not None
        self.graph.replay()
        self.h_toks.copy_(self.out_toks, non_blocking=True)
        self.h_probs.copy_(self.out_probs, non_blocking=True)
        if self.h_conf is not None and self.out_conf is not None:
            self.h_conf.copy_(self.out_conf, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        toks = self.h_toks.tolist()
        probs = self.h_probs.tolist()
        conf = None if self.h_conf is None else self.h_conf.tolist()
        return toks, probs, conf


class MiniCPM5DSparkHead:
    """Per-slot DSpark draft head compatible with TandemEngine's `MTPTreeDrafter`."""

    def __init__(self, srv, model: MiniCPM5DSparkModel, tap_keys: tuple[int, ...],
                 markov_mode: str = "cs", use_conf: bool = False):
        self.srv = srv
        self.model = model
        self.fn = model
        self.cfg = model.cfg
        self.tap_keys = tap_keys
        self.markov_mode = markov_mode
        self.use_conf = bool(use_conf)
        self.depth = self.cfg.depth
        self.ignores_streams = True
        self.captures = 0
        self.stats = {"stale": 0}
        self.st = type("DSparkHeadState", (), {"length": 0})()
        self.last_conf: list[float] | None = None
        self._last_tokens: list[list[int]] = []
        self._last_probs: list[list[float]] = []
        self._pend: tuple[int, int, int] | None = None
        self._pos = 0
        self._primed_to = 0
        self._step_graph: _DSparkStepGraph | None = None
        self._use_graph = (
            (_HAVE_TRITON or model._use_sm121)
            and model.device.type == "cuda"
            and model.dtype == torch.bfloat16
            and self.cfg.head_dim in (64, 128)
            and (_S.get("MINICPM5_GRAPHS", "1") == "1")
        )

        L = self.cfg.num_hidden_layers
        hk, hd = self.cfg.num_key_value_heads, self.cfg.head_dim
        dev, dt = model.device, model.dtype
        self._k_bufs: list[torch.Tensor] = []
        self._v_bufs: list[torch.Tensor] = []
        self._kv_cap = 0
        self._paged = False

        pages = None if srv is None else getattr(srv.st, "pages", None)
        if pages is not None:
            from engine import kvpool as _kvp
            max_cap = int(srv.max_len)
            for i in range(L):
                pk = _kvp.PagedBuffer((hk, max_cap, hd), 1, dt, dev, owner=pages.owner, name=f"draft.k.{i}")
                pv = _kvp.PagedBuffer((hk, max_cap, hd), 1, dt, dev, owner=pages.owner, name=f"draft.v.{i}")
                self._k_bufs.append(pages.add(pk).tensor)
                self._v_bufs.append(pages.add(pv).tensor)
            self._kv_cap = max_cap
            self._paged = True
        else:
            cap = min(int(getattr(srv, "max_len", 4096) or 4096), 8192)
            self._k_bufs = [torch.zeros((hk, cap, hd), dtype=dt, device=dev) for _ in range(L)]
            self._v_bufs = [torch.zeros((hk, cap, hd), dtype=dt, device=dev) for _ in range(L)]
            self._kv_cap = cap

    def _ensure_kv_cap(self, need: int) -> None:
        pages = None if self.srv is None else getattr(self.srv.st, "pages", None)
        if self._paged and pages is not None:
            from engine.methods.side_slot import ensure_rows
            ensure_rows(pages, int(need), self._kv_cap)
            return
        if need <= self._kv_cap:
            return
        new_cap = max(int(need) + 256, self._kv_cap * 2)
        if self.srv is not None and int(getattr(self.srv, "max_len", 0)) > 0:
            new_cap = min(max(int(need), new_cap), int(self.srv.max_len))
        L = self.cfg.num_hidden_layers
        hk, hd = self.cfg.num_key_value_heads, self.cfg.head_dim
        dev, dt = self.model.device, self.model.dtype
        for i in range(L):
            nk = torch.zeros((hk, new_cap, hd), dtype=dt, device=dev)
            nv = torch.zeros((hk, new_cap, hd), dtype=dt, device=dev)
            nk[:, :self._kv_cap].copy_(self._k_bufs[i])
            nv[:, :self._kv_cap].copy_(self._v_bufs[i])
            self._k_bufs[i], self._v_bufs[i] = nk, nv
        self._kv_cap = new_cap
        if self._step_graph is not None:
            self._step_graph.release()
            self._step_graph = None

    def reset(self) -> None:
        self._pos = 0
        self._primed_to = 0
        self.st.length = 0
        self._pend = None
        self._last_tokens = []
        self._last_probs = []
        self.last_conf = None
        sink = None if self.srv is None else getattr(self.srv.st, "taps", None)
        if sink is not None:
            sink.reset()
        cut = getattr(self, "_cut_ref", None)
        if cut is not None and not getattr(cut, "frozen", False):
            # Do not let a prior low-acceptance prose turn leave short-context StairCut.skip()
            # latched (PROBE up to 256) across a fresh request (e.g. code after sampled prose).
            for cls in list(cut.spec.keys()):
                if cls <= 72:
                    plain = cut.plain_ms(cls)
                    if plain is not None and cut.spec[cls] > plain:
                        prior = cut.prices.prior(1, "spec", cls)
                        m = cut.rounds.get(cls)
                        if prior is not None and m is not None:
                            m[0] = 0.5 * m[0] + 0.5 * prior * m[1]
                            cut.spec[cls] = m[0] / m[1]
                        cut.skipped.pop(cls, None)
                        cut.probe.pop(cls, None)

    def release(self) -> None:
        if self._step_graph is not None:
            self._step_graph.release()
            self._step_graph = None

    def resume(self, n: int) -> None:
        n = int(n)
        sink = None if self.srv is None else getattr(self.srv.st, "taps", None)
        if n > self._primed_to and sink is not None and all(sink.hi.get(k, 0) >= n for k in self.tap_keys):
            gap = n - self._primed_to
            if not getattr(sink, "ring", False) or gap <= sink.cap:
                self.prime_range(self._primed_to, n)
        self._pos = n
        self._primed_to = n
        self.st.length = n

    def views(self) -> list:
        if not self._k_bufs:
            return []
        return [(kb, 1) for kb in self._k_bufs] + [(vb, 1) for vb in self._v_bufs]

    def capture_all(self) -> None:
        if self._use_graph and self.markov_mode == "cs" and self.model.markov_w1 is not None:
            self._ensure_kv_cap(self.cfg.block_size + 16)
            if self._step_graph is None:
                self._step_graph = _DSparkStepGraph(self.model, self._k_bufs, self._v_bufs)
                self._step_graph.capture()
                self.captures += 1

    def pre_commit(self, path: list[int]) -> None:
        if self.srv is not None and hasattr(self.srv, "pre_commit_tree"):
            self.srv.pre_commit_tree(path)

    @torch.no_grad()
    def _prime_taps(self, start: int, taps: torch.Tensor) -> None:
        n = int(taps.shape[0])
        if n <= 0:
            return
        end = start + n
        self._ensure_kv_cap(end + self.cfg.block_size)
        positions = torch.arange(start, end, dtype=torch.long, device=self.model.device)
        keys, vals = self.model.project_context(taps.to(self.model.device), positions)
        for i in range(self.cfg.num_hidden_layers):
            self._k_bufs[i][:, start:end].copy_(keys[i])
            self._v_bufs[i][:, start:end].copy_(vals[i])
        self._primed_to = max(self._primed_to, end)

    @torch.no_grad()
    def prime_range(self, start: int, end: int) -> None:
        sink = None if self.srv is None else getattr(self.srv.st, "taps", None)
        a = max(int(start), self._primed_to)
        b = int(end)
        if sink is None or b <= a:
            return
        if sink.ring and (b - a) > sink.cap:
            a = b - sink.cap
        taps = torch.stack([sink.get_range(k, a, b) for k in self.tap_keys], dim=1)
        self._prime_taps(a, taps)

    @torch.no_grad()
    def prime(self, rows: torch.Tensor, nexts: list[int]) -> None:
        if not nexts:
            return
        n = len(nexts)
        p0, p1 = self._pos, self._pos + n
        if p1 > self._primed_to:
            self.prime_range(max(p0, self._primed_to), p1)
        self._pos = p1
        self.st.length = p1

    @torch.no_grad()
    def draft_step(self, anchor: int, pos0: int, ctx_len: int) -> tuple[list[int], list[float], list[float] | None]:
        """Run one draft step (CUDA-graphed in `cs` mode on GPU, else zero-copy SM121a/Triton/eager)."""
        self._ensure_kv_cap(ctx_len + self.cfg.block_size)
        if self._use_graph and self.markov_mode == "cs" and self.model.markov_w1 is not None:
            if self._step_graph is None:
                self._step_graph = _DSparkStepGraph(self.model, self._k_bufs, self._v_bufs)
                self._step_graph.capture(safe_ctx=ctx_len)
                self.captures += 1
            return self._step_graph.run(anchor, pos0, ctx_len)
        pred_h = self.model.forward_block(anchor, pos0, self._k_bufs, self._v_bufs, ctx_len=ctx_len)
        return self.model.decode_proposals(pred_h, anchor, markov_mode=self.markov_mode)

    def _store_result(self, toks: list[int], probs: list[float], conf: list[float] | None) -> None:
        self.last_conf = conf
        use_p = _combine_conf_probs(probs, conf, self.use_conf, self.depth)
        self._last_tokens = [[int(t)] for t in toks[:self.depth]]
        self._last_probs = [[float(p)] for p in use_p[:self.depth]]

    @torch.no_grad()
    def _run_pending(self) -> None:
        pend = self._pend
        self._pend = None
        if pend is None:
            return
        anchor, p0, p1 = pend
        if p1 > self._primed_to:
            self.prime_range(max(p0, self._primed_to), p1)
        toks, probs, conf = self.draft_step(anchor, p1, p1)
        self._store_result(toks, probs, conf)

    @torch.no_grad()
    def launch(self, rows: torch.Tensor, nexts: list[int]) -> None:
        if not nexts:
            return
        anchor = int(nexts[-1])
        n = len(nexts)
        p0, p1 = self._pos, self._pos + n
        self._pos = p1
        self.st.length = p1
        self._pend = (anchor, p0, p1)
        if draft_meet.MEET is not None and draft_meet.MEET(self):
            return
        self._run_pending()

    @staticmethod
    @torch.no_grad()
    def _prime_multi(heads: list["MiniCPM5DSparkHead"]) -> None:
        """Batch all active lanes' unprojected context taps into ONE `project_context` call."""
        jobs = []
        for h in heads:
            if h._pend is None:
                continue
            _, p0, p1 = h._pend
            sink = None if h.srv is None else getattr(h.srv.st, "taps", None)
            a = max(int(p0), h._primed_to)
            b = int(p1)
            if sink is None or b <= a:
                continue
            if sink.ring and (b - a) > sink.cap:
                a = b - sink.cap
            h._ensure_kv_cap(b + h.cfg.block_size)
            jobs.append((h, sink, a, b))
        if not jobs:
            return
        model = heads[0].model
        dev = model.device
        taps = torch.cat(
            [torch.stack([sink.get_range(k, a, b) for k in h.tap_keys], dim=1) for h, sink, a, b in jobs],
            dim=0,
        ).to(dev)
        pos = torch.cat([torch.arange(a, b, dtype=torch.long) for _, _, a, b in jobs]).to(dev)
        keys, vals = model.project_context(taps, pos)
        off = 0
        L = model.cfg.num_hidden_layers
        for h, _, a, b in jobs:
            cnt = b - a
            for li in range(L):
                h._k_bufs[li][:, a:b].copy_(keys[li, :, off:off + cnt])
                h._v_bufs[li][:, a:b].copy_(vals[li, :, off:off + cnt])
            h._primed_to = max(h._primed_to, b)
            off += cnt

    @staticmethod
    @torch.no_grad()
    def run_packed(heads: list["MiniCPM5DSparkHead"]) -> None:
        """SPD-235: batch context priming + ONE `_DSparkPackedGraph` replay + ONE D2H sync across `B=2..8` lanes."""
        active = [h for h in heads if h._pend is not None]
        if not active:
            return
        if len(active) == 1:
            active[0]._run_pending()
            return
        MiniCPM5DSparkHead._prime_multi(active)
        model = active[0].model
        B = len(active)
        can_pack = (
            model._use_sm121_cs
            and B <= 8
            and all(h._use_graph and h.markov_mode == "cs" and h.model is model for h in active)
        )
        if not can_pack:
            for h in active:
                h._run_pending()
            return
        anchors, pos0s, ctxs = [], [], []
        for h in active:
            anchor, _, p1 = h._pend
            h._pend = None
            h._ensure_kv_cap(p1 + h.cfg.block_size)
            anchors.append(anchor)
            pos0s.append(p1)
            ctxs.append(p1)
        pg = model._packed_graphs.get(B)
        if pg is None:
            pg = _DSparkPackedGraph(model, B)
            pg.capture(active, ctxs)
            model._packed_graphs[B] = pg
            for h in active:
                h.captures += 1
        toks_all, probs_all, conf_all = pg.run(active, anchors, pos0s, ctxs)
        depth = model.cfg.depth
        for b, h in enumerate(active):
            s0, s1 = b * depth, (b + 1) * depth
            c_slice = None if conf_all is None else conf_all[s0:s1]
            h._store_result(toks_all[s0:s1], probs_all[s0:s1], c_slice)

    def read(self) -> tuple[list, list]:
        return self._last_tokens, self._last_probs


def _attach_taps(srv, tap_keys: tuple[int, ...], hidden: int, device, dtype) -> None:
    if getattr(srv.st, "taps", None) is None:
        cap = min(int(srv.max_len) + 64, _RING_TAP_CAP)
        srv.st.taps = TapSink(tap_keys, cap=cap, hidden=hidden, device=device, dtype=dtype, ring=True)
    if getattr(srv, "_minicpm5_dspark_wrapped", False):
        return
    orig_commit = srv.commit_tree
    orig_restart = srv.restart
    orig_forward = srv.forward
    srv._minicpm5_pre_committed = None

    def commit_with_taps(path: list) -> None:
        p_list = [int(x) for x in path]
        key = tuple(p_list)
        if srv._minicpm5_pre_committed is not None:
            prev, srv._minicpm5_pre_committed = srv._minicpm5_pre_committed, None
            if prev == key:
                return
            raise RuntimeError(f"commit_tree({p_list}) does not match pre_commit_tree({list(prev)})")
        sink = getattr(srv.st, "taps", None)
        base = int(srv.st.length)
        if sink is not None and p_list:
            n = len(p_list)
            if p_list != list(range(n)):
                tdev = next(iter(sink.rows.values())).device
                if sink.ring:
                    src = torch.tensor([(base + i) % sink.cap for i in p_list], dtype=torch.long, device=tdev)
                    dst = torch.tensor([(base + j) % sink.cap for j in range(n)], dtype=torch.long, device=tdev)
                    for k in tap_keys:
                        buf = sink.rows[k]
                        buf.index_copy_(0, dst, buf.index_select(0, src))
                else:
                    src = torch.tensor([base + i for i in p_list], dtype=torch.long, device=tdev)
                    for k in tap_keys:
                        buf = sink.rows[k]
                        buf[base:base + n].copy_(buf.index_select(0, src))
            for k in tap_keys:
                sink.hi[k] = base + n
        orig_commit(p_list)
        srv.st.block = None

    def pre_commit_tree(path: list) -> None:
        p_list = [int(x) for x in path]
        if p_list and getattr(srv.st, "block", None) is not None:
            commit_with_taps(p_list)
            srv._minicpm5_pre_committed = tuple(p_list)

    def restart_with_taps() -> None:
        srv._minicpm5_pre_committed = None
        orig_restart()
        sink = getattr(srv.st, "taps", None)
        if sink is not None:
            sink.reset()
        for h in srv.heads.values():
            if hasattr(h, "reset"):
                h.reset()

    def forward_with_tap_drain(ids, start: int, last_only: bool = True, prompt: bool = False):
        out = orig_forward(ids, start, last_only=last_only, prompt=prompt)
        sink = getattr(srv.st, "taps", None)
        head = srv.heads.get("dspark")
        if sink is not None and head is not None and sink.ring:
            hi = int(srv.st.length)
            if (hi - head._primed_to) >= (sink.cap // 3):
                head.prime_range(head._primed_to, hi)
        return out

    srv.commit_tree = commit_with_taps
    srv.pre_commit_tree = pre_commit_tree
    srv.restart = restart_with_taps
    srv.forward = forward_with_tap_drain
    srv._minicpm5_dspark_wrapped = True


def _load_dspark_weights(path: str, device) -> tuple[MiniCPM5DSparkConfig, dict[str, torch.Tensor]]:
    from safetensors import safe_open
    with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
        dcfg = MiniCPM5DSparkConfig(json.load(f))
    W: dict[str, torch.Tensor] = {}
    ip = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(ip):
        with open(ip, encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    for s in shards:
        with safe_open(os.path.join(path, s), framework="pt", device=str(device)) as f:
            for k in f.keys():
                W[k] = f.get_tensor(k)
    return dcfg, W


def build_dspark_head(srv, cfg, loaded, ckpt_path: str, log=print) -> tuple[str, MiniCPM5DSparkHead]:
    """Build or reuse shared DSpark weights and attach a per-slot `MiniCPM5DSparkHead`."""
    emb = loaded.W["embed_tokens.weight"]
    dev = str(emb.device)
    proj_mode = (_S.get("MINICPM5_DSPARK_PROJ", "fp8") or "fp8").strip().lower() if dev.startswith("cuda") else "bf16"
    head_mode = (_S.get("MINICPM5_DSPARK_HEAD", "nvfp4") or "nvfp4").strip().lower() if dev.startswith("cuda") else "bf16"
    markov_mode = (_S.get("MINICPM5_DSPARK_MARKOV", "cs") or "cs").strip().lower()
    use_conf = (_S.get("MINICPM5_DSPARK_CONF", "0") or "0").strip().lower() in ("1", "true", "auto")

    cache_key = (os.path.abspath(ckpt_path), dev, proj_mode, head_mode, id(loaded))
    cached = _SHARED_DSPARK.get(cache_key)
    if cached is None:
        dcfg, W = _load_dspark_weights(ckpt_path, dev)
        if dcfg.hidden_size != cfg.hidden_size:
            raise ValueError(f"DSpark hidden {dcfg.hidden_size} != target {cfg.hidden_size}")
        if dcfg.vocab_size != cfg.vocab_size:
            raise ValueError(f"DSpark vocab {dcfg.vocab_size} != target {cfg.vocab_size}")
        lm_w = loaded.W["lm_head.weight"]
        if not torch.is_tensor(lm_w) and hasattr(lm_w, "dequant"):
            lm_w = lm_w.dequant(dtype=emb.dtype)
        model = MiniCPM5DSparkModel(dcfg, W, emb, lm_w, proj_mode=proj_mode, head_mode=head_mode)
        tap_keys = dcfg.target_layer_ids
        if log:
            log(
                f"[dspark] MiniCPM5 {ckpt_path}: {dcfg.num_hidden_layers}L, block={dcfg.block_size} (depth={dcfg.depth}), "
                f"taps={list(tap_keys)}, markov={markov_mode} (rank={dcfg.markov_rank}), "
                f"conf={use_conf}, proj={proj_mode}, head={head_mode}"
            )
        cached = (model, tap_keys)
        _SHARED_DSPARK[cache_key] = cached

    model, tap_keys = cached
    _attach_taps(srv, tap_keys, cfg.hidden_size, emb.device, emb.dtype)
    head = MiniCPM5DSparkHead(srv, model, tap_keys, markov_mode=markov_mode, use_conf=use_conf)
    if getattr(srv.st, "taps", None) is not None:
        srv.st.taps.on_chunk = head.prime_range
    return "dspark", head
