"""SM121a pure NoPE Grouped-Query Attention (`HQ=32, HK=2, REP=16, D=128`) with 1M-safe canonical split-K.

Zero RoPE, zero QK norm, zero output gate (`BLOCK_ROWS=64`, `anc` width `65`).

Canonical Binary Reduction Tree (parity-safe across `1..1,048,576` contexts):
  - Fixed logical KV subsegment width: `SUBSEG = 512` tokens.
  - Bounded physical split-K CTAs: `MAX_GLOBAL_NS = 512` (`<= 520 MiB` shared scratch reused across layers):
      * `cap <= 262,144`             -> `subsegs_per_cta = 1` (`ns <= 512`)
      * `262,144 < cap <= 524,288`   -> `subsegs_per_cta = 2` (`ns <= 512`)
      * `524,288 < cap <= 1,048,576` -> `subsegs_per_cta = 4` (`ns <= 512`)
  - Every logical `512`-token subsegment computes its own independent `(m_s, l_s, acc_s)` and merges
    bottom-up through the exact same canonical binary tree inside each CTA and in `nope_gqa_combine`,
    guaranteeing 0-bit identical outputs across `subsegs_per_cta in {1, 2, 4}`, across `ns`,
    across `M in 1..64`, and across multi-lane packing `E in 1..8`.
"""

from __future__ import annotations

import functools
import math
import os
import sys

import torch
import torch.nn.functional as F

from tools import gpu as _gpu

#: Fixed logical KV subsegment width (tokens).
SUBSEG = 512
#: Maximum physical split-K CTA partitions (`<= 520 MiB` scratch at `M_tot=64, HQ=32, D=128`).
MAX_GLOBAL_NS = 512
#: Cascade-3 attention geometry defaults.
DEFAULT_HQ = 32
DEFAULT_HK = 2
DEFAULT_D = 128
DEFAULT_SCALE = DEFAULT_D ** -0.5

_NEG_INF_SENTINEL = -1e38


def _ensure_toolchain_on_path() -> None:
    cur = os.environ.get("PATH", "")
    parts = cur.split(os.pathsep) if cur else []
    for d in (
        os.path.dirname(sys.executable),
        os.path.dirname(os.path.realpath(sys.executable)),
        "/usr/local/cuda/bin",
    ):
        if d and os.path.isdir(d) and d not in parts:
            parts.insert(0, d)
    os.environ["PATH"] = os.pathsep.join(parts)


@functools.lru_cache(maxsize=1)
def _cuda_ext():
    _ensure_toolchain_on_path()
    from engine import native_build as nb

    cu = nb.source(__file__, "nope_gqa.cu")
    cpp = nb.source(__file__, "nope_gqa.cpp")
    tag = nb.tag(cpp, cu)
    return nb.load(
        f"cascade3_nope_gqa_{tag}",
        cpp_sources=[cpp],
        cuda_sources=[cu],
        functions=[
            "nope_gqa_prep_multi",
            "nope_gqa_rows_multi",
            "nope_gqa_combine",
            "nope_gqa_kv_commit_layers_multi",
        ],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("fn_seq_kernels")],
        verbose=False,
    )


def _next_pow2(n: int) -> int:
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


def subsegs_per_cta_of(cap: int) -> int:
    """Logical 512-token subsegments folded per physical split-K CTA for cache capacity `cap`."""
    cap_i = max(1, int(cap))
    span_1 = MAX_GLOBAL_NS * SUBSEG  # 262,144
    if cap_i <= span_1:
        return 1
    if cap_i <= 2 * span_1:
        return 2
    if cap_i <= 4 * span_1:
        return 4
    need = (cap_i + span_1 - 1) // span_1
    return _next_pow2(need)


def class_of(rows: int, cap: int) -> int:
    """Power-of-two physical split-K CTA count `ns in 1..MAX_GLOBAL_NS` for `(rows, cap)`."""
    spc = subsegs_per_cta_of(cap)
    cta_span = SUBSEG * spc
    need = max(1, (max(1, int(rows)) + cta_span - 1) // cta_span)
    ns = _next_pow2(need)
    return min(ns, MAX_GLOBAL_NS)


def _resolve_split_plan(cap: int, ns: int, subsegs_per_cta: int | None) -> tuple[int, int]:
    """Normalize `(ns, subsegs_per_cta)` so `ns <= MAX_GLOBAL_NS` and `spc` is a power of 2."""
    ns_i = max(1, int(ns))
    spc = subsegs_per_cta_of(cap) if subsegs_per_cta is None else int(subsegs_per_cta)
    if spc < 1 or (spc & (spc - 1)) != 0:
        raise ValueError(f"subsegs_per_cta must be a power of 2, got {spc}")
    while ns_i > MAX_GLOBAL_NS:
        if ns_i % 2 != 0:
            ns_i = _next_pow2(ns_i)
        ns_i //= 2
        spc *= 2
    return ns_i, spc


def _ensure_scratch(
    bufs: dict | None,
    M_tot: int,
    hq: int,
    ns: int,
    d: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if ns <= 1:
        empty = torch.empty(0, dtype=torch.float32, device=device)
        return empty, empty, empty
    if bufs is not None:
        pm = bufs.get("pm")
        pl = bufs.get("pl")
        pacc = bufs.get("pacc")
        need = M_tot * hq * ns
        if (
            pm is not None
            and pl is not None
            and pacc is not None
            and pm.device == device
            and pm.numel() >= need
            and pl.numel() >= need
            and pacc.numel() >= need * d
        ):
            return pm, pl, pacc
    pm = torch.empty((M_tot, hq, ns), dtype=torch.float32, device=device)
    pl = torch.empty((M_tot, hq, ns), dtype=torch.float32, device=device)
    pacc = torch.empty((M_tot, hq, ns, d), dtype=torch.float32, device=device)
    if bufs is not None:
        bufs["pm"] = pm
        bufs["pl"] = pl
        bufs["pacc"] = pacc
    return pm, pl, pacc


# ------------------------------------------------------------------ Canonical Tree Reference (CPU)
def _f32(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32).item())


def canonical_merge_pair_f32(
    left: tuple[float, float, torch.Tensor],
    right: tuple[float, float, torch.Tensor],
) -> tuple[float, float, torch.Tensor]:
    """Exact FP32 canonical binary softmax merge matching the CUDA kernel's `canonical_blend`."""
    mA, lA, aA_t = left
    mB, lB, aB_t = right
    if lA == 0.0:
        return (float(mB), float(lB), aB_t)
    if lB == 0.0:
        return (float(mA), float(lA), aA_t)
    mn = mA if mA >= mB else mB
    wA = 1.0 if mA == mn else _f32(math.pow(2.0, _f32(mA - mn)))
    wB = 1.0 if mB == mn else _f32(math.pow(2.0, _f32(mB - mn)))
    lOut = _f32(_f32(lA * wA) + _f32(lB * wB))
    wA_t = torch.tensor(wA, dtype=torch.float32, device=aA_t.device)
    wB_t = torch.tensor(wB, dtype=torch.float32, device=aB_t.device)
    accOut = (aA_t.float() * wA_t) + (aB_t.float() * wB_t)
    return (float(mn), lOut, accOut)


def canonical_tree_reduce_f32(
    subseg_partials: list[tuple[float, float, torch.Tensor]],
    *,
    ns: int,
    subsegs_per_cta: int,
) -> tuple[float, float, torch.Tensor]:
    """Simulate the exact two-stage (in-CTA binary carry + combine binary carry) reduction on CPU.

    `subseg_partials` holds one `(m_s, l_s, acc_s)` tuple per logical 512-token subsegment `s`.
    Returns `(m_tot, l_tot, acc_tot)` bit-identical across all valid `(ns, subsegs_per_cta)` plans
    that cover `len(subseg_partials)` (i.e. `ns * subsegs_per_cta >= len(subseg_partials)`).
    """
    spc = int(subsegs_per_cta)
    ns_i = int(ns)
    if spc < 1 or (spc & (spc - 1)) != 0:
        raise ValueError(f"subsegs_per_cta must be power of 2, got {spc}")
    if ns_i < 1:
        raise ValueError(f"ns must be >= 1, got {ns_i}")
    if not subseg_partials:
        raise ValueError("subseg_partials must be non-empty")
    zero_acc = torch.zeros_like(subseg_partials[0][2], dtype=torch.float32)
    empty = (_NEG_INF_SENTINEL, 0.0, zero_acc)

    # Stage 1: in-CTA binary carry reduction over `spc` logical subsegments per physical CTA.
    cta_partials: list[tuple[float, float, torch.Tensor]] = []
    for s_phys in range(ns_i):
        stack: dict[int, tuple[float, float, torch.Tensor]] = {}
        cur = empty
        for sub in range(spc):
            idx = s_phys * spc + sub
            cur = subseg_partials[idx] if idx < len(subseg_partials) else empty
            bit = sub
            lvl = 0
            while bit & 1:
                cur = canonical_merge_pair_f32(stack[lvl], cur)
                bit >>= 1
                lvl += 1
            if sub + 1 < spc:
                stack[lvl] = cur
        cta_partials.append(cur)

    if ns_i == 1:
        return cta_partials[0]

    # Stage 2: combine binary carry reduction over `ns` physical CTA partials.
    comb_stack: dict[int, tuple[float, float, torch.Tensor]] = {}
    for s in range(ns_i):
        cur = cta_partials[s]
        bit = s
        lvl = 0
        while bit & 1:
            cur = canonical_merge_pair_f32(comb_stack[lvl], cur)
            bit >>= 1
            lvl += 1
        comb_stack[lvl] = cur

    fin = empty
    max_lvl = ns_i.bit_length()
    for lvl in range(max_lvl):
        if (ns_i >> lvl) & 1:
            fin = canonical_merge_pair_f32(comb_stack[lvl], fin)
    return fin


# ------------------------------------------------------------------ Public CUDA API
def nope_gqa_prep_multi(
    qkv: torch.Tensor,
    kcs: list[torch.Tensor],
    vcs: list[torch.Tensor],
    slots: list[torch.Tensor],
    m_lens: list[int],
    *,
    hq: int = DEFAULT_HQ,
    hk: int = DEFAULT_HK,
    d: int = DEFAULT_D,
) -> None:
    """1-launch multi-lane (`E=1..8`) NoPE KV cache scatter (zero RoPE, zero QK norm)."""
    if qkv.stride(1) != 1 or qkv.stride(0) % 8 != 0 or qkv.data_ptr() % 16 != 0:
        qkv = qkv.contiguous()
    slots_i64 = [s if (s.dtype == torch.int64 and s.is_contiguous()) else s.to(torch.int64).contiguous() for s in slots]
    _cuda_ext().nope_gqa_prep_multi(qkv, list(kcs), list(vcs), slots_i64, [int(m) for m in m_lens], int(hq), int(hk), int(d))


def nope_gqa_rows_multi(
    q: torch.Tensor,
    kcs: list[torch.Tensor],
    vcs: list[torch.Tensor],
    ctls: list[torch.Tensor],
    ancs: list[torch.Tensor],
    m_lens: list[int],
    ns: int,
    *,
    bufs: dict | None = None,
    out: torch.Tensor | None = None,
    scale: float | None = None,
    subsegs_per_cta: int | None = None,
) -> torch.Tensor:
    """Packed `Ptr8` multi-lane (`E=1..8`) split-K NoPE GQA with canonical binary reduction tree."""
    if q.dim() != 3:
        raise ValueError(f"Expected 3D Q [M_tot, Hq, D], got {tuple(q.shape)}")
    M_tot, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if q.stride(2) != 1:
        q = q.contiguous()
    sc = (d ** -0.5) if scale is None else float(scale)
    max_cap = max(int(kc.shape[1]) for kc in kcs)
    ns_phys, spc = _resolve_split_plan(max_cap, ns, subsegs_per_cta)
    if out is None:
        out = torch.empty((M_tot, hq, d), dtype=q.dtype, device=q.device)
    if M_tot == 0:
        return out
    pm, pl, pacc = _ensure_scratch(bufs, M_tot, hq, ns_phys, d, q.device)
    ctls_i32 = [c if (c.dtype == torch.int32 and c.stride(1) == 1) else c.to(torch.int32).contiguous() for c in ctls]
    ancs_i32 = [a if (a.dtype == torch.int32 and a.stride(1) == 1) else a.to(torch.int32).contiguous() for a in ancs]
    _cuda_ext().nope_gqa_rows_multi(
        q, list(kcs), list(vcs), ctls_i32, ancs_i32, [int(m) for m in m_lens],
        pm, pl, pacc, out, int(ns_phys), int(spc), sc,
    )
    return out


def nope_gqa_rows(
    q: torch.Tensor,
    kc: torch.Tensor,
    vc: torch.Tensor,
    ctl: torch.Tensor,
    anc: torch.Tensor,
    ns: int,
    *,
    bufs: dict | None = None,
    out: torch.Tensor | None = None,
    scale: float | None = None,
    subsegs_per_cta: int | None = None,
) -> torch.Tensor:
    """Single-lane split-K NoPE GQA matching `Cascade3NoPEAttn`'s `attn_rows` hook signature."""
    M = int(q.shape[0])
    return nope_gqa_rows_multi(
        q, [kc], [vc], [ctl], [anc], [M], ns,
        bufs=bufs, out=out, scale=scale, subsegs_per_cta=subsegs_per_cta,
    )


def nope_gqa_combine(
    pm: torch.Tensor,
    pl: torch.Tensor,
    pacc: torch.Tensor,
    out: torch.Tensor,
    ns: int,
) -> torch.Tensor:
    """Standalone canonical binary reduction combine over `[M_tot, Hq, ns]` partials."""
    _cuda_ext().nope_gqa_combine(pm, pl, pacc, out, int(ns))
    return out


def nope_gqa_kv_commit_layers_multi(
    kcs: list[torch.Tensor],
    vcs: list[torch.Tensor],
    srcs: list[torch.Tensor],
    dsts: list[torch.Tensor],
    L: int,
    E: int,
) -> None:
    """1-launch overlap-safe KV move commit across `L <= 8` attention layers x `E <= 8` lanes."""
    srcs_i64 = [s if (s.dtype == torch.int64 and s.is_contiguous()) else s.to(torch.int64).contiguous() for s in srcs]
    dsts_i64 = [d if (d.dtype == torch.int64 and d.is_contiguous()) else d.to(torch.int64).contiguous() for d in dsts]
    _cuda_ext().nope_gqa_kv_commit_layers_multi(list(kcs), list(vcs), srcs_i64, dsts_i64, int(L), int(E))


def nope_gqa_chunk(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    *,
    prefix_len: int = 0,
    scale: float | None = None,
) -> torch.Tensor:
    """Native causal GQA SDPA (`[1, Hq, T, D]`, `[1, Hk, L+T, D]`) with lower-right causal mask for `prefix_len > 0`."""
    T = int(qh.shape[2])
    L = int(prefix_len)
    sc = (int(qh.shape[-1]) ** -0.5) if scale is None else float(scale)
    if L == 0:
        return F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=sc, enable_gqa=True)
    from torch.nn.attention.bias import causal_lower_right

    return F.scaled_dot_product_attention(
        qh, kh, vh, attn_mask=causal_lower_right(T, L + T), scale=sc, enable_gqa=True,
    )


def _canon_device(dev: str | torch.device) -> torch.device:
    """Canonicalize `cuda` (index=None) to `cuda:<idx>` so init and runtime always share one workspace key."""
    d = torch.device(dev)
    if d.type == "cuda" and d.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return d


class NoPEGQAKernels:
    """Hook bundle matching `engine/models/cascade3/attn.py`'s `kernels=` interface (+ bounded shared workspace)."""

    def __init__(
        self,
        *,
        hq: int = DEFAULT_HQ,
        hk: int = DEFAULT_HK,
        d: int = DEFAULT_D,
        max_rows: int = 64,
        max_len: int = 32768,
        device: str | torch.device | None = None,
    ):
        self.hq = int(hq)
        self.hk = int(hk)
        self.d = int(d)
        self.scale = self.d ** -0.5
        self.max_rows = max(1, int(max_rows))
        self.max_len = max(1, int(max_len))
        self.max_ns = min(MAX_GLOBAL_NS, class_of(self.max_len, self.max_len))
        self._ws: dict[torch.device, tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if device is not None:
            dev = _canon_device(device)
            if dev.type == "cuda" and torch.cuda.is_available() and self.max_ns > 1:
                self._ensure_device_workspace(dev, self.max_rows * self.hq * self.max_ns)

    def workspace_bytes(self) -> int:
        """Bytes of the single bounded split-K scratch buffer shared across all attention layers."""
        if self.max_ns <= 1:
            return 0
        return int(self.max_rows * self.hq * self.max_ns * (self.d + 2) * 4)

    def _ensure_device_workspace(
        self, dev: str | torch.device, min_elems: int
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        cdev = _canon_device(dev)
        rec = self._ws.get(cdev)
        if rec is not None:
            if rec[0] >= min_elems:
                return rec
            raise RuntimeError(
                f"NoPEGQAKernels shared workspace ({rec[0]} elems on {cdev}) exceeded by request "
                f"({min_elems} elems); refusing to reallocate graph-referenced storage"
            )
        if cdev.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"NoPEGQAKernels shared workspace on {cdev} was not preallocated before CUDA graph capture"
            )
        alloc_elems = max(int(min_elems), self.max_rows * self.hq * max(2, self.max_ns))
        ws = torch.empty(alloc_elems * (self.d + 2), dtype=torch.float32, device=cdev)
        pm = ws[:alloc_elems]
        pl = ws[alloc_elems : 2 * alloc_elems]
        pacc = ws[2 * alloc_elems :]
        rec = (alloc_elems, pm, pl, pacc)
        self._ws[cdev] = rec
        return rec

    def get_workspace(self, M_tot: int, ns: int, device: str | torch.device) -> dict[str, torch.Tensor]:
        """Return stable zero-allocation views into the single bounded per-device split-K workspace."""
        ns_i = int(ns)
        M_i = int(M_tot)
        if ns_i <= 1 or M_i <= 0:
            return {}
        need = M_i * self.hq * ns_i
        _, pm, pl, pacc = self._ensure_device_workspace(device, need)
        return {
            "pm": pm[:need],
            "pl": pl[:need],
            "pacc": pacc[: need * self.d],
        }

    @staticmethod
    def subsegs_per_cta(cap: int) -> int:
        return subsegs_per_cta_of(cap)

    @staticmethod
    def class_of(rows: int, cap: int) -> int:
        return class_of(rows, cap)

    def attn_rows(
        self,
        q: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
        ctl: torch.Tensor,
        anc: torch.Tensor,
        ns: int,
        *,
        bufs: dict | None = None,
        out: torch.Tensor | None = None,
        subsegs_per_cta: int | None = None,
    ) -> torch.Tensor:
        return nope_gqa_rows(
            q, kc, vc, ctl, anc, ns,
            bufs=bufs, out=out, scale=self.scale, subsegs_per_cta=subsegs_per_cta,
        )

    def attn_rows_multi(
        self,
        q: torch.Tensor,
        kcs: list[torch.Tensor],
        vcs: list[torch.Tensor],
        ctls: list[torch.Tensor],
        ancs: list[torch.Tensor],
        m_lens: list[int],
        ns: int,
        *,
        bufs: dict | None = None,
        out: torch.Tensor | None = None,
        subsegs_per_cta: int | None = None,
    ) -> torch.Tensor:
        return nope_gqa_rows_multi(
            q, kcs, vcs, ctls, ancs, m_lens, ns,
            bufs=bufs, out=out, scale=self.scale, subsegs_per_cta=subsegs_per_cta,
        )

    def prep_multi(
        self,
        qkv: torch.Tensor,
        kcs: list[torch.Tensor],
        vcs: list[torch.Tensor],
        slots: list[torch.Tensor],
        m_lens: list[int],
    ) -> None:
        nope_gqa_prep_multi(qkv, kcs, vcs, slots, m_lens, hq=self.hq, hk=self.hk, d=self.d)

    @staticmethod
    def kv_commit_layers_multi(
        kcs: list[torch.Tensor],
        vcs: list[torch.Tensor],
        srcs: list[torch.Tensor],
        dsts: list[torch.Tensor],
        L: int,
        E: int,
    ) -> None:
        nope_gqa_kv_commit_layers_multi(kcs, vcs, srcs, dsts, L, E)

    @staticmethod
    def attn_chunk(
        qh: torch.Tensor,
        kh: torch.Tensor,
        vh: torch.Tensor,
        *,
        prefix_len: int = 0,
        scale: float | None = None,
    ) -> torch.Tensor:
        return nope_gqa_chunk(qh, kh, vh, prefix_len=prefix_len, scale=scale)


__all__ = [
    "DEFAULT_D",
    "DEFAULT_HK",
    "DEFAULT_HQ",
    "DEFAULT_SCALE",
    "MAX_GLOBAL_NS",
    "NoPEGQAKernels",
    "SUBSEG",
    "canonical_merge_pair_f32",
    "canonical_tree_reduce_f32",
    "class_of",
    "nope_gqa_chunk",
    "nope_gqa_combine",
    "nope_gqa_kv_commit_layers_multi",
    "nope_gqa_prep_multi",
    "nope_gqa_rows",
    "nope_gqa_rows_multi",
    "subsegs_per_cta_of",
]
