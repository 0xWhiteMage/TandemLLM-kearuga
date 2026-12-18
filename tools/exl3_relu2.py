"""EXL3 experts with a non-gated relu^2 MLP (NemotronH: up, down, no gate) on the board, row-invariant (ENG-E12).

The SwiGLU bank of tools/fn_kernels.py (`moe_gu` / `moe_down`) reads a gate and an up projection and
forms bf16(bf16(silu(g)) * u); NemotronH's experts have no gate and take bf16(relu(bf16(u))^2). These
two kernels are that bank's for the relu^2 shape, with the same parts: a CTA owns one (row, slot) pair
and one 128-column block, rotates the pair's input with the expert's own suh into shared memory, runs
`RowGemm` (the trellis GEMV over its K range in contiguous warp slices, the warps added in warp order)
and applies the output rotation and svh:

  up      a[p] = bf16(relu(bf16(u))^2),   u = up_e(x[p / S])            bf16 [P, I]
  down    yd[p] = bf16-rounded fp32 of down_e(a[p])                     fp32 [P, X]

which are the roundings of the BF16 experts and the IQ2_XXS bank (engine/models/nemotron_h/kernels.py
`moe_relu2`, tools/iq2_linear.py `IQ2Bank.moe_relu2`): the combine weights and adds them in fp32. A pair's
arithmetic does not depend on the other pairs or on M, so a verify block's row is the decode step's.
The trellis decode, the Hadamard, the GEMV body (`RowGemm`, `red_rot`) and `MoEArgs` are
tools/fn_kernels.py's (exllamav3's bit extraction and codebook, MIT, Copyright (c) 2025 Turboderp; the
notice travels with tools/csrc/exl3_linear/exl3.cu). Built on first use for sm_121a.

On the CPU (the tests) `Relu2Bank.moe_relu2` runs the same arithmetic in torch, each projection through
tools/exl3_linear.py `reference_matmul` (the kernels' yardstick).
"""

from __future__ import annotations

import os
import sys

if os.path.dirname(os.path.dirname(os.path.abspath(__file__))) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from engine import native_build as nb  # noqa: E402
from tools import gpu as _gpu  # noqa: E402
from tools import exl3_linear as X  # noqa: E402
from tools import fn_kernels as FK  # noqa: E402

# fn_kernels' device code up to and including MoEArgs: the helpers, RowGemm, red_rot (inside the
# anonymous namespace that tools/exl3_linear.py's helpers open)
_BASE = FK._CUDA[: FK._CUDA.index("template <int KB, int MOE_ST, int WARPS>\n__device__ __forceinline__ void moe_gu_body")]
# and its grouping (SPD-125): MOE_GR, moe_groups_kernel, RowGemmG, red_rot_row
_GROUPS = FK._CUDA[FK._CUDA.index("#define MOE_GR 8"):
                   FK._CUDA.index("template <int KB, int MOE_ST, int WARPS>\n__device__ __forceinline__ void moe_gu_group_body")]

_CUDA = nb.source(__file__, "relu2.cu")

_CPP = nb.source(__file__, "relu2.cpp")

_MOD = None

#: SPD-125: a verify block's pairs that share an expert decode its tiles once (a group of up to
#: `gr <= tools/fn_kernels.MOE_GR` pairs a CTA); "off" = one CTA a pair
GROUP = os.environ.get("QSE_NH_BANK_GROUP", "on") != "off"
#: Default active group size for contiguous slab banks (GR=4 halves down-proj SMEM from 78 to 46 KiB -> 2x occupancy)
SLAB_GR = max(1, min(FK.MOE_GR, int(os.environ.get("QWEN38_EXL3_RELU2_GR", "4"))))
#: Prefill crossover between row-invariant grouped GEMV (`T <= CHUNK_CUT`) and Tensor-Core grouped prefill (`fn_prefill_kernels`).
#: Default 0 keeps fixed `rows=64` Tensor-Core prefill strictly 0-bit cut-invariant (`Props(True, "R", False)`) across all
#: chunk sizes `T = 1..4096` so windowed prefill batches all 4x1024 chunks into one bank pass (~1.6x faster 8k-64k prefill).
CHUNK_CUT = int(os.environ.get("QWEN38_EXL3_RELU2_CHUNK_CUT", "0"))


def source() -> str:
    return "#define EXL3_ST 3\n" + FK._HELPERS + _BASE + _GROUPS + _CUDA


def _module():
    global _MOD
    if _MOD is None:
        src = source()
        tag = nb.tag(_CPP, src)
        _MOD = nb.load(f"exl3_relu2_{tag}", cpp_sources=[_CPP], cuda_sources=[src],
                       functions=["nh_relu2_up", "nh_relu2_down", "nh_relu2_groups", "nh_relu2_groups_fast",
                                  "nh_relu2_up_group", "nh_relu2_down_group", "nh_pair_act_rot"],
                       extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("exl3_relu2")],
                       verbose=False)
    return _MOD


class Relu2Bank:
    """Routed experts of a non-gated relu^2 / clamped_relu^2 MoE layer as EXL3 blocks: up [I, X] and down [X, I]
    of each expert (engine orientation), their pointers for the kernels ([E, 2]: up, down; and lazy [E, 3]: up,
    up, down for `fn_prefill_kernels.moe_relu2_grouped`), supporting both per-block lists and contiguous slabs."""

    def __init__(
        self,
        blocks: list,
        *,
        activation: str = "relu2",
        clamp_scale: float | None = None,
        out_f32: bool = False,
        gr: int | None = None,
    ):
        """blocks: [(up EXL3Block, down EXL3Block)] in expert order."""
        if activation not in ("relu2", "clamped_relu2"):
            raise ValueError(f"Relu2Bank activation must be 'relu2' or 'clamped_relu2', got {activation!r}")
        if activation == "clamped_relu2" and (clamp_scale is None or float(clamp_scale) <= 0.0):
            raise ValueError(f"clamped_relu2 requires clamp_scale > 0, got {clamp_scale!r}")
        self.blocks = blocks
        self._slabs = None
        self.E = len(blocks)
        up, down = blocks[0]
        self.I, self.X = up.N, up.K
        self.intermediate_size, self.out_size = self.I, self.X
        self.gated = False
        self.activation = activation
        self.clamp_scale = float(clamp_scale) if activation == "clamped_relu2" else None
        self.out_f32 = bool(out_f32)
        self.gr = int(FK.MOE_GR if gr is None else max(1, min(FK.MOE_GR, int(gr))))
        for e, (u, d) in enumerate(blocks):
            if (u.N, u.K, d.N, d.K) != (self.I, self.X, self.X, self.I):
                raise ValueError(f"expert {e}: up {u.shape}, down {d.shape}; the bank wants [{self.I}, {self.X}] and its transpose")
        self._dev = None
        self._dev3 = None

    @classmethod
    def from_slabs(
        cls,
        up_tr: torch.Tensor,
        up_suh: torch.Tensor,
        up_svh: torch.Tensor,
        dn_tr: torch.Tensor,
        dn_suh: torch.Tensor,
        dn_svh: torch.Tensor,
        *,
        activation: str = "clamped_relu2",
        clamp_scale: float | None = 16.0,
        out_f32: bool = True,
        gr: int | None = None,
    ) -> "Relu2Bank":
        """Build a Relu2Bank directly from 6 contiguous `[E, ...]` slabs (zero per-expert tensor allocation storm)."""
        if activation not in ("relu2", "clamped_relu2"):
            raise ValueError(f"Relu2Bank activation must be 'relu2' or 'clamped_relu2', got {activation!r}")
        if activation == "clamped_relu2" and (clamp_scale is None or float(clamp_scale) <= 0.0):
            raise ValueError(f"clamped_relu2 requires clamp_scale > 0, got {clamp_scale!r}")
        up_tr = up_tr.contiguous()
        up_suh = up_suh.to(torch.float16).contiguous()
        up_svh = up_svh.to(torch.float16).contiguous()
        dn_tr = dn_tr.contiguous()
        dn_suh = dn_suh.to(torch.float16).contiguous()
        dn_svh = dn_svh.to(torch.float16).contiguous()
        E, kx, ki, tw_u = up_tr.shape
        E2, di, dx, tw_d = dn_tr.shape
        assert E == E2 and kx == dx and ki == di, (up_tr.shape, dn_tr.shape)
        X_dim, I_dim = kx * 16, ki * 16
        assert X_dim % 128 == 0 and I_dim % 128 == 0, (X_dim, I_dim)
        assert up_suh.shape == (E, X_dim) and up_svh.shape == (E, I_dim)
        assert dn_suh.shape == (E, I_dim) and dn_svh.shape == (E, X_dim)
        kb_u, kb_d = X.kb_of(tw_u), X.kb_of(tw_d)
        if not ({kb_u, kb_d} <= set(FK.MOE_K)):
            raise ValueError(f"expert K {(kb_u, kb_d)}: the kernels take K 2..8, 1.5, 2.5 and 3.5")

        obj = cls.__new__(cls)
        obj.blocks = None
        obj._slabs = (up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh)
        obj._kb_pair = (kb_u, kb_d)
        obj.E = int(E)
        obj.I = int(I_dim)
        obj.X = int(X_dim)
        obj.intermediate_size = int(I_dim)
        obj.out_size = int(X_dim)
        obj.gated = False
        obj.activation = activation
        obj.clamp_scale = float(clamp_scale) if activation == "clamped_relu2" else None
        obj.out_f32 = bool(out_f32)
        obj.gr = int(SLAB_GR if gr is None else max(1, min(FK.MOE_GR, int(gr))))
        obj._dev = None
        obj._dev3 = None
        return obj

    @property
    def nbytes(self) -> int:
        if self._slabs is not None:
            return sum(int(t.numel()) * int(t.element_size()) for t in self._slabs)
        return sum(b.nbytes for e in self.blocks for b in e)

    def expert(self, e: int):
        if self.blocks is not None:
            return self.blocks[e]
        up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh = self._slabs
        return (
            X.EXL3Block(up_tr[e], up_suh[e], up_svh[e]),
            X.EXL3Block(dn_tr[e], dn_suh[e], dn_svh[e], out_fp32=self.out_f32),
        )

    def dequant_expert(self, e: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        up, dn = self.expert(e)
        return up.dequant().to(dtype), dn.dequant().to(dtype)

    def _pointers(self):
        if self._dev is None:
            if self._slabs is not None:
                up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh = self._slabs
                kb_u, kb_d = self._kb_pair
                dev = up_tr.device
                u_tr_base, u_tr_st = up_tr.data_ptr(), up_tr.stride(0) * up_tr.element_size()
                d_tr_base, d_tr_st = dn_tr.data_ptr(), dn_tr.stride(0) * dn_tr.element_size()
                u_su_base, u_su_st = up_suh.data_ptr(), up_suh.stride(0) * up_suh.element_size()
                d_su_base, d_su_st = dn_suh.data_ptr(), dn_suh.stride(0) * dn_suh.element_size()
                u_sv_base, u_sv_st = up_svh.data_ptr(), up_svh.stride(0) * up_svh.element_size()
                d_sv_base, d_sv_st = dn_svh.data_ptr(), dn_svh.stride(0) * dn_svh.element_size()
                assert u_tr_base % 16 == 0 and u_tr_st % 16 == 0 and d_tr_base % 16 == 0 and d_tr_st % 16 == 0
                tr, kb, su, sv = [], [], [], []
                for e in range(self.E):
                    tr.append(u_tr_base + e * u_tr_st)
                    tr.append(d_tr_base + e * d_tr_st)
                    kb.append(kb_u)
                    kb.append(kb_d)
                    su.append(u_su_base + e * u_su_st)
                    su.append(d_su_base + e * d_su_st)
                    sv.append(u_sv_base + e * u_sv_st)
                    sv.append(d_sv_base + e * d_sv_st)
                kbmax = max((kb_u, kb_d), key=X.tile_width)
                self._dev = (
                    torch.tensor(tr, dtype=torch.int64, device=dev),
                    torch.tensor(kb, dtype=torch.int32, device=dev),
                    torch.tensor(su, dtype=torch.int64, device=dev),
                    torch.tensor(sv, dtype=torch.int64, device=dev),
                    kbmax,
                )
            else:
                tr, kb, su, sv = [], [], [], []
                for blks in self.blocks:
                    for b in blks:
                        assert b.t.is_contiguous() and b.t.data_ptr() % 16 == 0 and b.suh.shape[0] == 1
                        tr.append(b.t.data_ptr())
                        kb.append(b.kb)
                        su.append(b.suh[0].data_ptr())
                        sv.append(b.svh.data_ptr())
                dev = self.blocks[0][0].t.device
                ks = set(kb)
                if not ks <= set(FK.MOE_K):
                    raise ValueError(f"expert K {sorted(ks)}: the kernels take K 2..8, 1.5, 2.5 and 3.5")
                self._dev = (
                    torch.tensor(tr, dtype=torch.int64, device=dev),
                    torch.tensor(kb, dtype=torch.int32, device=dev),
                    torch.tensor(su, dtype=torch.int64, device=dev),
                    torch.tensor(sv, dtype=torch.int64, device=dev),
                    max(ks, key=X.tile_width),
                )
        return self._dev

    def _prefill_pointers(self):
        """[E, 3] pointer table `(up, up, down)` matching `fn_prefill_kernels.Bank` stride-3 layout."""
        if self._dev3 is None:
            tr2, kb2, su2, sv2, kbmax = self._pointers()
            tr_m = tr2.view(self.E, 2)
            kb_m = kb2.view(self.E, 2)
            su_m = su2.view(self.E, 2)
            sv_m = sv2.view(self.E, 2)
            idx3 = torch.tensor([0, 0, 1], dtype=torch.long, device=tr2.device)
            self._dev3 = (
                tr_m.index_select(1, idx3).reshape(-1).contiguous(),
                kb_m.index_select(1, idx3).reshape(-1).contiguous(),
                su_m.index_select(1, idx3).reshape(-1).contiguous(),
                sv_m.index_select(1, idx3).reshape(-1).contiguous(),
                kbmax,
            )
        return self._dev3

    def moe_relu2(self, x: torch.Tensor, ids: torch.Tensor, *, gr: int | None = None) -> torch.Tensor:
        """x [M, X] bf16, ids int32 [M, S] -> yd [M S, X] fp32 (unweighted, pair order, strictly row-invariant)."""
        M, S = ids.shape
        P = M * S
        if P == 0:
            return torch.empty(0, self.X, dtype=torch.float32, device=x.device)
        flat = ids.reshape(-1).to(torch.int32).contiguous()
        cs = float(self.clamp_scale) if self.clamp_scale is not None else 0.0
        if not x.is_cuda:
            yd = torch.zeros(P, self.X, dtype=torch.float32)
            for p, e in enumerate(flat.tolist()):
                if e < 0 or e >= self.E:
                    continue
                up, down = self.expert(e)
                if cs > 0.0:
                    up_f32 = X.EXL3Block(up.t, up.suh, up.svh, out_fp32=True)
                    u = X.reference_matmul(x[p // S:p // S + 1], up_f32).float()
                    clamped = (cs * torch.tanh(u * (1.0 / cs))).to(torch.bfloat16).float()
                    a = torch.where(u > 0.0, clamped * clamped, torch.zeros_like(clamped)).to(torch.bfloat16)
                else:
                    a = torch.relu(X.reference_matmul(x[p // S:p // S + 1], up)).square().to(torch.bfloat16)
                if self.out_f32:
                    dn_f32 = X.EXL3Block(down.t, down.suh, down.svh, out_fp32=True)
                    yd[p] = X.reference_matmul(a, dn_f32)[0].float()
                else:
                    yd[p] = X.reference_matmul(a, down)[0].float()
            return yd
        tr, kb, su, sv, kbmax = self._pointers()
        if x.stride(1) != 1 or x.stride(0) % 4:
            x = x.contiguous()
        a = torch.empty(P, self.I, dtype=torch.bfloat16, device=x.device)
        yd = torch.empty(P, self.X, dtype=torch.float32, device=x.device)
        mod = _module()
        active_gr = int(self.gr if gr is None else max(1, min(FK.MOE_GR, int(gr))))
        if M > 1 and GROUP:
            # SPD-125: a verify block's pairs of one expert share its tile decode (each pair's bits its lone call's)
            g = torch.empty(P, 2 + FK.MOE_GR, dtype=torch.int32, device=x.device)
            ng = torch.empty(1, dtype=torch.int32, device=x.device)
            if self.E <= 2048:
                mod.nh_relu2_groups_fast(flat, g, ng, self.E, active_gr, yd)
            else:
                mod.nh_relu2_groups(flat, FK.expert_order(flat), g, ng, self.E, active_gr, yd)
            mod.nh_relu2_up_group(x, g, ng, S, tr, kb, su, sv, a, kbmax, cs, active_gr)
            mod.nh_relu2_down_group(a, g, ng, tr, kb, su, sv, yd, kbmax, self.out_f32, active_gr)
            return yd
        mod.nh_relu2_up(x, flat, tr, kb, su, sv, a, kbmax, cs)
        mod.nh_relu2_down(a, flat, tr, kb, su, sv, yd, kbmax, self.out_f32)
        return yd

    def moe_relu2_chunk(self, x: torch.Tensor, ids: torch.Tensor, *, rows: int | None = None) -> torch.Tensor:
        """Prefill chunk dispatch: strictly 0-bit cut-invariant `moe_relu2_grouped(..., rows=64)` on CUDA
        (so windowed prefill batches all chunks in one pass), with optional `CHUNK_CUT > 0` GEMV override."""
        T, S = ids.shape
        if T * S == 0:
            return torch.empty(0, self.X, dtype=torch.float32, device=x.device)
        if not x.is_cuda or (CHUNK_CUT > 0 and T <= CHUNK_CUT):
            return self.moe_relu2(x, ids)
        r = int(rows) if rows is not None else 64
        return moe_relu2_grouped(x, ids, self, rows=r)


def moe_relu2_grouped(x: torch.Tensor, ids: torch.Tensor, bank: Relu2Bank, rows: int | None = None) -> torch.Tensor:
    """Tensor-Core grouped EXL3 prefill for non-gated `Relu2Bank` (`relu2` / `clamped_relu2`):
    x [M, X] bf16, ids int32 [M, S] -> yd [M S, X] fp32 in original pair order (invalid ids zeroed)."""
    M, S = ids.shape
    P = M * S
    if P == 0:
        return torch.empty(0, bank.X, dtype=torch.float32, device=x.device)
    if not x.is_cuda or not _gpu.profile(x.device).inline("fn_prefill_kernels"):
        return bank.moe_relu2(x, ids)
    from tools import fn_prefill_kernels as PK
    if rows is None:
        rows = PK.GROUP_ROWS
    if x.stride(1) != 1 or x.stride(0) % 4:
        x = x.contiguous()
    flat = ids.reshape(-1).to(torch.int32).contiguous()
    valid_mask = (flat >= 0) & (flat < bank.E)
    valid_pairs = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
    n_valid = int(valid_pairs.numel())
    if n_valid == 0:
        return torch.zeros(P, bank.X, dtype=torch.float32, device=x.device)
    all_valid = (n_valid == P)
    valid_ids = flat if all_valid else flat.index_select(0, valid_pairs)

    pk_mod = PK._module()
    r2_mod = _module()
    tr2, kb2, su2, sv2, _ = bank._pointers()
    tr3, kb3, su3, sv3, kbmax = bank._prefill_pointers()
    g = PK.group_plan(valid_ids, bank.E, rows)
    R, prow = g["R"], g["prow"]
    orig_pairs = g["order"] if all_valid else valid_pairs.index_select(0, g["order"])
    row = torch.div(orig_pairs, S, rounding_mode="floor").to(torch.int32)

    xh = torch.empty(1, R, bank.X, dtype=torch.float16, device=x.device)
    pk_mod.pre_pair_rot(x, row, g["eid"], prow, tr3, kb3, su3, sv3, 0, xh)

    clamped = bank.activation == "clamped_relu2" and bank.clamp_scale is not None
    y_up = torch.empty(R, bank.I, dtype=torch.float32 if clamped else torch.bfloat16, device=x.device)
    pk_mod.pre_group_gemm(xh, g["cnt"], g["pstart"], g["iend"], tr3, kb3, su3, sv3, 0, bank.I, y_up, None,
                          g["items"], rows // 16, kbmax)
    del xh

    xd = torch.empty(1, R, bank.I, dtype=torch.float16, device=x.device)
    act_kind = 2 if clamped else 1
    cs = float(bank.clamp_scale) if clamped else 0.0
    r2_mod.nh_pair_act_rot(y_up, g["eid"], prow, tr2, kb2, su2, sv2, xd, act_kind, cs)
    del y_up

    dst = torch.empty(R, dtype=torch.int32, device=x.device)
    dst.index_copy_(0, prow.long(), orig_pairs.to(torch.int32))
    yd = torch.empty(P, bank.X, dtype=torch.float32, device=x.device) if all_valid else torch.zeros(
        P, bank.X, dtype=torch.float32, device=x.device
    )
    pk_mod.pre_group_gemm(xd, g["cnt"], g["pstart"], g["iend"], tr3, kb3, su3, sv3, 2, bank.X, yd, dst,
                          g["items"], rows // 16, kbmax)
    if not bank.out_f32:
        yd = yd.to(torch.bfloat16).float()
    return yd
