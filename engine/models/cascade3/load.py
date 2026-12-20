"""Sequential shard-streaming weight loader for Cascade-3 (BF16 source and EXL3-SC `mul1` checkpoints).

Streams safetensors shards in strict ascending byte-offset order via `readinto` + `posix_fadvise`
(`POSIX_FADV_SEQUENTIAL` / `POSIX_FADV_DONTNEED` on Linux), validating a complete header-only
coverage map indexed by `(layer, expert, projection, component)` BEFORE allocating any slabs,
then assembling the 6 contiguous `[E, ...]` EXL3 slabs (or 2 BF16 slabs) per MoE layer on CPU
before bulk transfer to `device`.
"""

from __future__ import annotations

import glob
import json
import logging
import math
import os
import re
import struct
import time
from dataclasses import dataclass, field

import torch

from engine.config import resolve_snapshot
from engine.models.cascade3.config import Cascade3Config, load_cascade3_config
from engine.models.cascade3.exl3_format import MUL1, Cascade3Exl3Weight
from engine.models.cascade3.moe import Cascade3Exl3Relu2Bank, Cascade3PlainRelu2Bank
from engine.settings import SETTINGS as _S
from tools import exl3_linear as _X

_LOG = logging.getLogger(__name__)

_ST_DTYPE = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.int16,
    "I32": torch.int32,
    "U32": torch.int32,
    "I64": torch.int64,
    "U64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}

_ST_ELEM_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

_FLOAT_ST_DTYPES = frozenset(("BF16", "F16", "F32"))
_TRELLIS_ST_DTYPES = frozenset(("I16", "U16"))
_SIGN_PACKED_ST_DTYPES = frozenset(("I16", "U16", "I32", "U32"))
_MUL1_ST_DTYPES = frozenset(("I32", "U32"))
_VALID_TILE_WIDTHS = frozenset(_X.tile_width(k) for k in (*_X.KS, *_X.HALF_KS))

_EXPERT_RE = re.compile(r"^layers\.(\d+)\.mixer\.experts\.(\d+)\.(up_proj|down_proj)\.(.+)$")
_STACKED_EXPERT_RE = re.compile(r"^layers\.(\d+)\.mixer\.experts\.(up_proj|down_proj)\.(.+)$")
_EXL3_PARTS = ("trellis", "suh", "svh", "su", "sv", "mul1", "mcg")
_EXL3_PARTS_SET = frozenset(_EXL3_PARTS)
_FP32_SUFFIXES = (
    "mixer.A_log",
    "mixer.dt_bias",
    "mixer.D",
    "mixer.gate.e_score_correction_bias",
    "mixer.gate.weight",
)


@dataclass
class LoadedCascade3:
    """Loaded Cascade-3 weights and per-layer MoE expert banks."""

    W: dict
    experts: dict = field(default_factory=dict)
    notes: str = "bf16"


def _canonical_key(key: str) -> str:
    if key.startswith("backbone."):
        return key[len("backbone.") :]
    return key


def _pad128(n: int) -> int:
    return ((int(n) + 127) // 128) * 128


def _fadvise(fd: int, offset: int, length: int, advice: int) -> None:
    fn = getattr(os, "posix_fadvise", None)
    if fn is not None:
        try:
            fn(fd, offset, length, advice)
        except OSError:
            pass


def _read_exact_into(f, dst_u8: memoryview) -> None:
    n = len(dst_u8)
    pos = 0
    while pos < n:
        r = f.readinto(dst_u8[pos:])
        if not r:
            raise EOFError(f"Unexpected EOF reading safetensors shard ({pos}/{n} bytes)")
        pos += r


def _read_tensor_bytes(f, nbytes: int, shape: list[int], dtype: torch.dtype) -> torch.Tensor:
    buf = torch.empty(nbytes, dtype=torch.uint8)
    _read_exact_into(f, memoryview(buf.numpy()))
    return buf.view(dtype).reshape(shape)


def _reject_dup_json_keys(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key {k!r} in safetensors header")
        out[k] = v
    return out


def _read_header(path: str) -> tuple[int, dict, int]:
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        if 8 + hdr_len > file_size:
            raise ValueError(f"{path}: safetensors header length {hdr_len} exceeds file size {file_size}")
        hdr = json.loads(f.read(hdr_len), object_pairs_hook=_reject_dup_json_keys)
    hdr.pop("__metadata__", None)
    return 8 + hdr_len, hdr, file_size


def _discover_shards(snap: str) -> tuple[list[str], dict[str, str] | None]:
    idx_path = os.path.join(snap, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            wmap = dict(json.load(f)["weight_map"])
        return sorted(set(wmap.values())), wmap
    single = os.path.join(snap, "model.safetensors")
    if os.path.isfile(single):
        return ["model.safetensors"], None
    shards = sorted(os.path.basename(p) for p in glob.glob(os.path.join(snap, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {snap}")
    return shards, None


def _check_mul1(t: torch.Tensor, name: str) -> int:
    """Validate EVERY 32-bit word in `.mul1` (scalar or stacked `[E]` / `[E, 1]`) equals `MUL1`."""
    if t.element_size() != 4 or t.numel() == 0:
        raise ValueError(f"{name}: invalid mul1 tensor dtype={t.dtype} shape={tuple(t.shape)}")
    words = t.contiguous().view(torch.int32).reshape(-1)
    expected_i32 = MUL1 - (1 << 32) if MUL1 >= (1 << 31) else MUL1
    bad = torch.nonzero(words != expected_i32, as_tuple=False).reshape(-1)
    if bad.numel() > 0:
        idx0 = int(bad[0].item())
        val0 = int(words[idx0].item()) & 0xFFFFFFFF
        raise ValueError(f"{name}[{idx0}]: mul1={val0:#x} != expected {MUL1:#x}")
    return MUL1


def _exact_copy(dst: torch.Tensor, src: torch.Tensor, name: str) -> None:
    """Copy `src` into `dst` without silent broadcasting."""
    if tuple(src.shape) != tuple(dst.shape):
        raise ValueError(f"{name}: shape {tuple(src.shape)} != expected {tuple(dst.shape)}")
    dst.copy_(src)


def _unpack_signs_tensor(t: torch.Tensor, expected_shape: tuple[int, ...], name: str) -> torch.Tensor:
    """Unpack exllamav3 packed signs (`.su` / `.sv`) for 1D unstacked or 2D stacked `[E, ...]` layouts."""
    if len(expected_shape) == 1:
        out = _X.unpack_signs(t.contiguous())
        if tuple(out.shape) != expected_shape:
            raise ValueError(f"{name}: unpacked sign shape {tuple(out.shape)} != expected {expected_shape}")
        return out
    if len(expected_shape) == 2:
        E, D = expected_shape
        if t.ndim != 2 or int(t.shape[0]) != E:
            raise ValueError(f"{name}: stacked packed sign shape {tuple(t.shape)} does not match E={E}")
        out = torch.stack([_X.unpack_signs(t[e].contiguous()) for e in range(E)], dim=0).contiguous()
        if tuple(out.shape) != expected_shape:
            raise ValueError(f"{name}: unpacked stacked sign shape {tuple(out.shape)} != expected {expected_shape}")
        return out
    raise ValueError(f"{name}: unsupported sign shape {expected_shape}")


def _squeeze_sign_1d(t: torch.Tensor, expected_len: int, name: str) -> torch.Tensor:
    if t.ndim == 2 and int(t.shape[0]) == 1 and int(t.shape[1]) == expected_len:
        t = t[0]
    if tuple(t.shape) != (expected_len,):
        raise ValueError(f"{name}: sign shape {tuple(t.shape)} != expected ({expected_len},)")
    return t.to(torch.float16).contiguous()


def _unpack_if_needed(store: dict, base: str, full_key: str, packed_key: str, expected_len: int) -> torch.Tensor:
    has_full = f"{base}.{full_key}" in store
    has_packed = f"{base}.{packed_key}" in store
    if has_full and has_packed:
        raise ValueError(f"{base}: duplicate sign aliases (.{full_key} and .{packed_key})")
    if has_full:
        return _squeeze_sign_1d(store.pop(f"{base}.{full_key}"), expected_len, f"{base}.{full_key}")
    if has_packed:
        return _unpack_signs_tensor(store.pop(f"{base}.{packed_key}"), (expected_len,), f"{base}.{packed_key}")
    raise KeyError(f"{base}: missing both .{full_key} and .{packed_key}")


def _expected_dense_dims(cfg: Cascade3Config) -> dict[str, tuple[int, int]]:
    """Map every expected dense projection base -> `(out_logical, in_logical)`."""
    H = cfg.hidden_size
    dims: dict[str, tuple[int, int]] = {"lm_head": (cfg.vocab_size, H)}
    for li, lt in enumerate(cfg.layer_types):
        m = f"layers.{li}.mixer."
        if lt == "mamba":
            dims[m + "in_proj"] = (cfg.in_proj_dim, H)
            dims[m + "out_proj"] = (H, cfg.intermediate)
        elif lt == "attention":
            dims[m + "q_proj"] = (cfg.q_dim, H)
            dims[m + "k_proj"] = (cfg.kv_dim, H)
            dims[m + "v_proj"] = (cfg.kv_dim, H)
            dims[m + "o_proj"] = (H, cfg.q_dim)
        elif lt == "moe":
            dims[m + "shared_experts.up_proj"] = (cfg.moe_shared_expert_intermediate_size, H)
            dims[m + "shared_experts.down_proj"] = (H, cfg.moe_shared_expert_intermediate_size)
    return dims


def _validate_plain_tensor_meta(
    ck: str,
    header_meta: dict[str, tuple[str, str, dict]],
    valid_shapes: tuple[tuple[int, ...], ...],
    valid_dtypes: frozenset[str] = _FLOAT_ST_DTYPES,
) -> tuple[int, ...]:
    entry = header_meta.get(ck)
    if entry is None:
        raise ValueError(f"Missing required tensor {ck!r} in checkpoint")
    meta = entry[2]
    sh = tuple(int(d) for d in meta["shape"])
    dt = meta["dtype"]
    if dt not in valid_dtypes:
        raise ValueError(f"{ck}: unsupported dtype {dt!r}; expected one of {sorted(valid_dtypes)}")
    if sh not in valid_shapes:
        raise ValueError(f"{ck}: shape {sh} does not match expected {valid_shapes}")
    return sh


def _validate_exl3_component_map(
    base: str,
    comps: dict[str, tuple[tuple[int, ...], str]],
    in_dim: int,
    out_dim: int,
    *,
    stacked_E: int | None = None,
) -> tuple[int, int, int]:
    """Validate an EXL3 block's header metadata strictly before any tensor allocation.

    Returns `(K_pad, N_pad, tile_width)`.
    """
    if "mcg" in comps:
        raise ValueError(f"{base}: mcg codebook is not supported (mul1 only)")
    if "weight" in comps:
        raise ValueError(f"{base}: duplicate plain .weight and EXL3 components")
    unknown = set(comps) - _EXL3_PARTS_SET
    if unknown:
        raise ValueError(f"{base}: unsupported EXL3 component(s) {sorted(unknown)}")
    if "trellis" not in comps:
        raise ValueError(f"{base}: incomplete EXL3 block (missing .trellis)")
    if "mul1" not in comps:
        raise ValueError(f"{base}: missing .mul1 codebook tensor (mul1 only)")

    has_suh, has_su = "suh" in comps, "su" in comps
    has_svh, has_sv = "svh" in comps, "sv" in comps
    if has_suh and has_su:
        raise ValueError(f"{base}: duplicate input sign aliases (.suh and .su)")
    if not (has_suh or has_su):
        raise ValueError(f"{base}: incomplete EXL3 block (missing .suh/.su)")
    if has_svh and has_sv:
        raise ValueError(f"{base}: duplicate output sign aliases (.svh and .sv)")
    if not (has_svh or has_sv):
        raise ValueError(f"{base}: incomplete EXL3 block (missing .svh/.sv)")

    K_pad = _pad128(in_dim)
    N_pad = _pad128(out_dim)
    tr_sh, tr_dt = comps["trellis"]
    if tr_dt not in _TRELLIS_ST_DTYPES:
        raise ValueError(f"{base}.trellis: dtype {tr_dt!r} not in {sorted(_TRELLIS_ST_DTYPES)}")

    if stacked_E is None:
        if len(tr_sh) != 3 or tr_sh[0] * 16 != K_pad or tr_sh[1] * 16 != N_pad:
            raise ValueError(
                f"{base}.trellis: shape {tr_sh} does not match expected ({K_pad // 16}, {N_pad // 16}, tw)"
            )
        tw = tr_sh[2]
    else:
        if len(tr_sh) != 4 or tr_sh[0] != stacked_E or tr_sh[1] * 16 != K_pad or tr_sh[2] * 16 != N_pad:
            raise ValueError(
                f"{base}.trellis: stacked shape {tr_sh} does not match expected "
                f"({stacked_E}, {K_pad // 16}, {N_pad // 16}, tw)"
            )
        tw = tr_sh[3]

    if tw not in _VALID_TILE_WIDTHS:
        raise ValueError(f"{base}.trellis: unsupported tile width {tw} (valid: {sorted(_VALID_TILE_WIDTHS)})")

    for full_k, pack_k, dim_pad in (("suh", "su", K_pad), ("svh", "sv", N_pad)):
        if full_k in comps:
            s_sh, s_dt = comps[full_k]
            if s_dt not in _FLOAT_ST_DTYPES:
                raise ValueError(f"{base}.{full_k}: dtype {s_dt!r} not float")
            valid_s = ((dim_pad,), (1, dim_pad)) if stacked_E is None else ((stacked_E, dim_pad),)
            if s_sh not in valid_s:
                raise ValueError(f"{base}.{full_k}: shape {s_sh} != expected {valid_s}")
        else:
            p_sh, p_dt = comps[pack_k]
            if p_dt not in _SIGN_PACKED_ST_DTYPES:
                raise ValueError(f"{base}.{pack_k}: packed sign dtype {p_dt!r} unsupported")
            ebits = _ST_ELEM_BYTES[p_dt] * 8
            if dim_pad % ebits != 0:
                raise ValueError(f"{base}.{pack_k}: dim {dim_pad} not divisible by {ebits}")
            want_n = dim_pad // ebits
            valid_p = ((want_n,),) if stacked_E is None else ((stacked_E, want_n),)
            if p_sh not in valid_p:
                raise ValueError(f"{base}.{pack_k}: packed sign shape {p_sh} != expected {valid_p}")

    m_sh, m_dt = comps["mul1"]
    if m_dt not in _MUL1_ST_DTYPES:
        raise ValueError(f"{base}.mul1: dtype {m_dt!r} not in {sorted(_MUL1_ST_DTYPES)}")
    valid_m = ((), (1,)) if stacked_E is None else ((), (1,), (stacked_E,), (stacked_E, 1))
    if m_sh not in valid_m:
        raise ValueError(f"{base}.mul1: shape {m_sh} != expected {valid_m}")

    return K_pad, N_pad, tw


def _build_dense_exl3(
    raw_exl3: dict,
    base: str,
    logical_in: int,
    logical_out: int,
    dev: torch.device,
    *,
    out_fp32: bool = False,
) -> Cascade3Exl3Weight:
    if f"{base}.mcg" in raw_exl3:
        raise ValueError(f"{base}: mcg codebook is not supported (mul1 only)")
    if f"{base}.mul1" not in raw_exl3:
        raise ValueError(f"{base}: missing .mul1 codebook tensor")
    mval = _check_mul1(raw_exl3.pop(f"{base}.mul1"), f"{base}.mul1")
    trellis = raw_exl3.pop(f"{base}.trellis").to(dev, non_blocking=True).contiguous()
    in_f = int(trellis.shape[0]) * 16
    out_f = int(trellis.shape[1]) * 16
    if in_f != _pad128(logical_in) or out_f != _pad128(logical_out):
        raise ValueError(
            f"{base}: trellis dims ({out_f}, {in_f}) do not match logical ({logical_out}, {logical_in})"
        )
    suh = _unpack_if_needed(raw_exl3, base, "suh", "su", in_f).to(dev, non_blocking=True)
    svh = _unpack_if_needed(raw_exl3, base, "svh", "sv", out_f).to(dev, non_blocking=True)
    out_unpadded = logical_out if logical_out > 0 else out_f
    if out_unpadded < out_f:
        tail_svh = svh[out_unpadded:]
        if bool((tail_svh != 0).any().item()) or bool((~torch.isfinite(tail_svh)).any().item()):
            _LOG.warning(
                "[cascade3] %s svh[%d:%d] has non-zero/non-finite padded tail; runtime v_cut/slice active",
                base, out_unpadded, out_f,
            )
    return Cascade3Exl3Weight(
        trellis=trellis,
        suh=suh,
        svh=svh,
        mul1=mval,
        in_features=in_f,
        out_features=out_f,
        out_unpadded=out_unpadded,
        out_fp32=out_fp32,
    )


def load_cascade3_weights(
    path: str,
    device: str = "cuda",
    log=print,
    *,
    cfg: Cascade3Config | None = None,
) -> tuple[Cascade3Config, LoadedCascade3, dict]:
    """Load Cascade-3 BF16 or EXL3-SC `mul1` checkpoint via sequential shard streaming."""
    t0 = time.perf_counter()
    snap = resolve_snapshot(path)
    cfg = cfg or load_cascade3_config(snap)
    dev = torch.device(device)
    exl3_gr = max(1, min(8, int(_S.get("CASCADE3_EXL3_GR") or "4")))
    shards, wmap = _discover_shards(snap)

    # ------------------------------------------------------------------ Pass 1: Strict header-only coverage audit
    shard_plans: list[tuple[str, int, list[tuple[str, str, dict]]]] = []
    header_meta: dict[str, tuple[str, str, dict]] = {}
    moe_layers = set(cfg.moe_layers)
    E = cfg.n_routed_experts
    H = cfg.hidden_size
    I_log = cfg.moe_intermediate_size

    # Coverage maps indexed by (layer, expert, projection, component) and stacked (layer, projection, component).
    expert_cov: dict[tuple[int, int, str], dict[str, tuple[tuple[int, ...], str]]] = {}
    stacked_cov: dict[tuple[int, str], dict[str, tuple[tuple[int, ...], str]]] = {}
    dense_comp_cov: dict[str, dict[str, tuple[tuple[int, ...], str]]] = {}

    for sh in shards:
        fp = os.path.join(snap, sh)
        data_base, hdr, file_size = _read_header(fp)
        data_limit = file_size - data_base

        # Validate byte bounds and non-overlapping spans across EVERY tensor in this shard header.
        shard_spans: list[tuple[int, int, str]] = []
        for hk, hmeta in hdr.items():
            offsets = hmeta.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"{sh}: {hk} has malformed data_offsets {offsets!r}")
            s_off, e_off = int(offsets[0]), int(offsets[1])
            if s_off < 0 or e_off < s_off or e_off > data_limit:
                raise ValueError(
                    f"{sh}: {hk} byte range [{s_off}, {e_off}) out of shard data bounds [0, {data_limit})"
                )
            shard_spans.append((s_off, e_off, hk))
        shard_spans.sort(key=lambda item: (item[0], item[1]))
        prev_end = 0
        prev_k = ""
        for s_off, e_off, hk in shard_spans:
            if s_off < prev_end:
                raise ValueError(
                    f"{sh}: overlapping tensor byte ranges between {prev_k!r} (end={prev_end}) and {hk!r} (start={s_off})"
                )
            prev_end, prev_k = e_off, hk

        listed = {k for k, v in wmap.items() if v == sh} if wmap is not None else set(hdr)
        entries: list[tuple[str, str, dict]] = []
        for raw_k in listed:
            if raw_k not in hdr:
                raise ValueError(f"{sh}: index references {raw_k}, absent from shard header")
            meta = hdr[raw_k]
            st_dt = meta["dtype"]
            if st_dt not in _ST_DTYPE:
                raise ValueError(f"{sh}: {raw_k} has unsupported safetensors dtype {st_dt!r}")
            sh_tup = tuple(int(d) for d in meta["shape"])
            start_off, end_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            want_bytes = math.prod(sh_tup) * _ST_ELEM_BYTES[st_dt]
            if (end_off - start_off) != want_bytes:
                raise ValueError(
                    f"{sh}: {raw_k} byte span {end_off - start_off} != shape {sh_tup} * {st_dt} ({want_bytes})"
                )

            ck = _canonical_key(raw_k)
            if ck in header_meta:
                prev_sh, prev_raw, _ = header_meta[ck]
                raise ValueError(
                    f"Duplicate canonical tensor key {ck!r} ({raw_k!r} in {sh} vs {prev_raw!r} in {prev_sh})"
                )
            header_meta[ck] = (sh, raw_k, meta)
            entries.append((raw_k, ck, meta))

            if ck.endswith(".mcg"):
                raise ValueError(f"{ck}: mcg codebook is not supported (mul1 only)")

            m_exp = _EXPERT_RE.match(ck)
            if m_exp is not None:
                li = int(m_exp.group(1))
                ex = int(m_exp.group(2))
                proj = m_exp.group(3)
                part = m_exp.group(4)
                if li not in moe_layers:
                    raise ValueError(f"{ck}: expert tensor references non-MoE layer {li}")
                if not (0 <= ex < E):
                    raise ValueError(f"{ck}: expert index {ex} out of bounds [0, {E})")
                if part != "weight" and part not in _EXL3_PARTS_SET:
                    raise ValueError(f"{ck}: unsupported expert component {part!r}")
                slot_cov = expert_cov.setdefault((li, ex, proj), {})
                if part in slot_cov:
                    raise ValueError(
                        f"{ck}: duplicate normalized expert component (layer={li}, expert={ex}, proj={proj}, part={part})"
                    )
                slot_cov[part] = (sh_tup, st_dt)
                continue

            m_stk = _STACKED_EXPERT_RE.match(ck)
            if m_stk is not None:
                li = int(m_stk.group(1))
                proj = m_stk.group(2)
                part = m_stk.group(3)
                if li not in moe_layers:
                    raise ValueError(f"{ck}: stacked expert tensor references non-MoE layer {li}")
                if part != "weight" and part not in _EXL3_PARTS_SET:
                    raise ValueError(f"{ck}: unsupported stacked expert component {part!r}")
                stk_slot = stacked_cov.setdefault((li, proj), {})
                if part in stk_slot:
                    raise ValueError(
                        f"{ck}: duplicate normalized stacked expert component (layer={li}, proj={proj}, part={part})"
                    )
                stk_slot[part] = (sh_tup, st_dt)
                continue

            dot = ck.rfind(".")
            if dot > 0:
                suffix = ck[dot + 1 :]
                if suffix in _EXL3_PARTS_SET or suffix == "weight":
                    dense_comp_cov.setdefault(ck[:dot], {})[suffix] = (sh_tup, st_dt)

        entries.sort(key=lambda item: item[2]["data_offsets"][0])
        shard_plans.append((fp, data_base, entries))

    # Validate global plain tensors and dense projections (117 dense blocks on 52L Cascade-3).
    _validate_plain_tensor_meta("embeddings.weight", header_meta, ((cfg.vocab_size, H),))
    _validate_plain_tensor_meta("norm_f.weight", header_meta, ((H,),))

    expected_dense = _expected_dense_dims(cfg)
    dense_exl3_bases: set[str] = set()
    for base, (out_dim, in_dim) in expected_dense.items():
        comps = dense_comp_cov.get(base, {})
        if base == "lm_head" and not comps and cfg.tie_word_embeddings:
            continue
        if not comps:
            raise ValueError(f"Missing required dense projection {base!r} in checkpoint")
        has_exl3_part = any(k in _EXL3_PARTS_SET for k in comps)
        has_weight = "weight" in comps
        if has_exl3_part and has_weight:
            raise ValueError(f"{base}: duplicate plain .weight and EXL3 components")
        if has_exl3_part:
            _validate_exl3_component_map(base, comps, in_dim, out_dim)
            dense_exl3_bases.add(base)
        else:
            _validate_plain_tensor_meta(f"{base}.weight", header_meta, ((out_dim, in_dim),))

    # Reject any orphan/partial EXL3 parts on unexpected dense bases.
    for base, comps in dense_comp_cov.items():
        if base not in expected_dense and any(k in _EXL3_PARTS_SET for k in comps):
            raise ValueError(f"{base}: unexpected EXL3 tensor components {sorted(comps)}")

    # Validate per-layer non-expert plain tensors.
    for li, lt in enumerate(cfg.layer_types):
        lp = f"layers.{li}."
        m = lp + "mixer."
        _validate_plain_tensor_meta(lp + "norm.weight", header_meta, ((H,),))
        if lt == "mamba":
            _validate_plain_tensor_meta(
                m + "conv1d.weight",
                header_meta,
                ((cfg.conv_dim, 1, cfg.conv_kernel), (cfg.conv_dim, cfg.conv_kernel)),
            )
            _validate_plain_tensor_meta(m + "conv1d.bias", header_meta, ((cfg.conv_dim,),))
            _validate_plain_tensor_meta(m + "dt_bias", header_meta, ((cfg.mamba_num_heads,),))
            _validate_plain_tensor_meta(m + "A_log", header_meta, ((cfg.mamba_num_heads,),))
            _validate_plain_tensor_meta(m + "D", header_meta, ((cfg.mamba_num_heads,),))
            _validate_plain_tensor_meta(m + "norm.weight", header_meta, ((cfg.intermediate,),))
        elif lt == "moe":
            _validate_plain_tensor_meta(m + "gate.weight", header_meta, ((E, H),))
            _validate_plain_tensor_meta(m + "gate.e_score_correction_bias", header_meta, ((E,),))

    # Validate EVERY MoE layer's complete routed expert coverage BEFORE allocating any slabs!
    expert_mode: dict[int, str] = {}
    expert_slab_spec: dict[int, dict[str, tuple[int, ...]]] = {}
    expert_remaining: dict[int, int] = {}

    for li in sorted(moe_layers):
        has_per_exp = any(k[0] == li for k in expert_cov)
        has_stacked = any(k[0] == li for k in stacked_cov)
        if has_per_exp and has_stacked:
            raise ValueError(f"MoE layer {li}: cannot mix per-expert and stacked expert layouts")
        if not has_per_exp and not has_stacked:
            raise ValueError(f"MoE layer {li}: missing all routed expert tensors")

        if has_stacked:
            up_c = stacked_cov.get((li, "up_proj"))
            dn_c = stacked_cov.get((li, "down_proj"))
            if not up_c or not dn_c:
                raise ValueError(f"MoE layer {li}: stacked experts require both up_proj and down_proj")
            up_is_exl3 = any(k in _EXL3_PARTS_SET for k in up_c)
            dn_is_exl3 = any(k in _EXL3_PARTS_SET for k in dn_c)
            if up_is_exl3 != dn_is_exl3:
                raise ValueError(f"MoE layer {li}: stacked experts mix BF16 and EXL3 between up_proj and down_proj")
            if up_is_exl3:
                k_u, n_u, tw_u = _validate_exl3_component_map(
                    f"layers.{li}.mixer.experts.up_proj", up_c, H, I_log, stacked_E=E
                )
                k_d, n_d, tw_d = _validate_exl3_component_map(
                    f"layers.{li}.mixer.experts.down_proj", dn_c, I_log, H, stacked_E=E
                )
                if k_u != n_d or n_u != k_d:
                    raise ValueError(
                        f"MoE layer {li}: stacked EXL3 up ({n_u}, {k_u}) and down ({n_d}, {k_d}) dims mismatch"
                    )
                expert_mode[li] = "exl3_stacked"
                expert_slab_spec[li] = {
                    "up_tr": (E, k_u // 16, n_u // 16, tw_u),
                    "dn_tr": (E, k_d // 16, n_d // 16, tw_d),
                    "up_suh": (E, k_u),
                    "up_svh": (E, n_u),
                    "dn_suh": (E, k_d),
                    "dn_svh": (E, n_d),
                }
            else:
                if set(up_c) != {"weight"} or set(dn_c) != {"weight"}:
                    raise ValueError(f"MoE layer {li}: unexpected stacked BF16 components")
                up_sh, up_dt = up_c["weight"]
                dn_sh, dn_dt = dn_c["weight"]
                if up_dt not in _FLOAT_ST_DTYPES or dn_dt not in _FLOAT_ST_DTYPES:
                    raise ValueError(f"MoE layer {li}: stacked BF16 expert weights must be float")
                if len(up_sh) != 3 or len(dn_sh) != 3 or up_sh[0] != E or dn_sh[0] != E:
                    raise ValueError(f"MoE layer {li}: stacked expert shapes up={up_sh}, dn={dn_sh} mismatch E={E}")
                I_exp = up_sh[1]
                if up_sh != (E, I_exp, H) or dn_sh != (E, H, I_exp) or I_exp < I_log:
                    raise ValueError(
                        f"MoE layer {li}: stacked expert shapes up={up_sh}, dn={dn_sh} mismatch H={H}, I>={I_log}"
                    )
                expert_mode[li] = "bf16_stacked"
                expert_slab_spec[li] = {"up_w": up_sh, "dn_w": dn_sh}
            expert_remaining[li] = len(up_c) + len(dn_c)
            continue

        # Per-expert layout: validate EVERY (ex, proj) in 0..E-1 x (up_proj, down_proj).
        layer_is_exl3: bool | None = None
        up_ref_spec: tuple[int, int, int] | None = None
        dn_ref_spec: tuple[int, int, int] | None = None
        bf16_I_exp: int | None = None
        rem = 0

        for ex in range(E):
            for proj in ("up_proj", "down_proj"):
                comps = expert_cov.get((li, ex, proj))
                if not comps:
                    raise ValueError(
                        f"MoE layer {li}: missing routed expert {ex} {proj} (complete coverage of 0..{E - 1} required)"
                    )
                base = f"layers.{li}.mixer.experts.{ex}.{proj}"
                has_exl3 = any(k in _EXL3_PARTS_SET for k in comps)
                has_w = "weight" in comps
                if has_exl3 and has_w:
                    raise ValueError(f"{base}: duplicate plain .weight and EXL3 components")
                if layer_is_exl3 is None:
                    layer_is_exl3 = has_exl3
                elif layer_is_exl3 != has_exl3:
                    raise ValueError(f"MoE layer {li}: mixed BF16 and EXL3 experts at expert {ex} {proj}")

                if has_exl3:
                    in_d, out_d = (H, I_log) if proj == "up_proj" else (I_log, H)
                    spec = _validate_exl3_component_map(base, comps, in_d, out_d)
                    if proj == "up_proj":
                        if up_ref_spec is None:
                            up_ref_spec = spec
                        elif spec != up_ref_spec:
                            raise ValueError(
                                f"{base}: EXL3 geometry/rate {spec} differs from expert 0 {up_ref_spec}"
                            )
                    else:
                        if dn_ref_spec is None:
                            dn_ref_spec = spec
                        elif spec != dn_ref_spec:
                            raise ValueError(
                                f"{base}: EXL3 geometry/rate {spec} differs from expert 0 {dn_ref_spec}"
                            )
                else:
                    if set(comps) != {"weight"}:
                        raise ValueError(f"{base}: unexpected BF16 expert components {sorted(comps)}")
                    w_sh, w_dt = comps["weight"]
                    if w_dt not in _FLOAT_ST_DTYPES:
                        raise ValueError(f"{base}.weight: dtype {w_dt!r} not float")
                    if len(w_sh) != 2:
                        raise ValueError(f"{base}.weight: expected 2D tensor, got {w_sh}")
                    if proj == "up_proj":
                        if w_sh[1] != H or w_sh[0] < I_log:
                            raise ValueError(f"{base}.weight: shape {w_sh} mismatch expected (>={I_log}, {H})")
                        I_cur = w_sh[0]
                    else:
                        if w_sh[0] != H or w_sh[1] < I_log:
                            raise ValueError(f"{base}.weight: shape {w_sh} mismatch expected ({H}, >={I_log})")
                        I_cur = w_sh[1]
                    if bf16_I_exp is None:
                        bf16_I_exp = I_cur
                    elif I_cur != bf16_I_exp:
                        raise ValueError(f"{base}.weight: intermediate {I_cur} != layer expert intermediate {bf16_I_exp}")
                rem += len(comps)

        if layer_is_exl3:
            assert up_ref_spec is not None and dn_ref_spec is not None
            k_u, n_u, tw_u = up_ref_spec
            k_d, n_d, tw_d = dn_ref_spec
            if k_u != n_d or n_u != k_d:
                raise ValueError(
                    f"MoE layer {li}: EXL3 up ({n_u}, {k_u}) and down ({n_d}, {k_d}) dims mismatch"
                )
            expert_mode[li] = "exl3"
            expert_slab_spec[li] = {
                "up_tr": (E, k_u // 16, n_u // 16, tw_u),
                "dn_tr": (E, k_d // 16, n_d // 16, tw_d),
                "up_suh": (E, k_u),
                "up_svh": (E, n_u),
                "dn_suh": (E, k_d),
                "dn_svh": (E, n_d),
            }
        else:
            assert bf16_I_exp is not None
            expert_mode[li] = "bf16"
            expert_slab_spec[li] = {
                "up_w": (E, bf16_I_exp, H),
                "dn_w": (E, H, bf16_I_exp),
            }
        expert_remaining[li] = rem

    # ------------------------------------------------------------------ Pass 2: Sequential shard streaming
    raw_plain: dict[str, torch.Tensor] = {}
    raw_exl3: dict[str, torch.Tensor] = {}
    cpu_expert_slabs: dict[int, dict[str, torch.Tensor]] = {}
    experts: dict[int, object] = {}

    def _ensure_expert_slabs(li: int) -> dict[str, torch.Tensor]:
        slabs = cpu_expert_slabs.get(li)
        if slabs is not None:
            return slabs
        mode = expert_mode[li]
        spec = expert_slab_spec[li]
        slabs = {}
        if mode == "bf16":
            slabs["up_w"] = torch.empty(spec["up_w"], dtype=torch.bfloat16)
            slabs["dn_w"] = torch.empty(spec["dn_w"], dtype=torch.bfloat16)
        elif mode == "exl3":
            slabs["up_tr"] = torch.empty(spec["up_tr"], dtype=torch.int16)
            slabs["up_suh"] = torch.empty(spec["up_suh"], dtype=torch.float16)
            slabs["up_svh"] = torch.empty(spec["up_svh"], dtype=torch.float16)
            slabs["dn_tr"] = torch.empty(spec["dn_tr"], dtype=torch.int16)
            slabs["dn_suh"] = torch.empty(spec["dn_suh"], dtype=torch.float16)
            slabs["dn_svh"] = torch.empty(spec["dn_svh"], dtype=torch.float16)
        cpu_expert_slabs[li] = slabs
        return slabs

    def _finalize_expert_layer(li: int) -> None:
        slabs = cpu_expert_slabs.pop(li)
        mode = expert_mode[li]
        if mode in ("bf16", "bf16_stacked"):
            up_w = slabs["up_w"].to(device=dev, dtype=torch.bfloat16, non_blocking=True)
            dn_w = slabs["dn_w"].to(device=dev, dtype=torch.bfloat16, non_blocking=True)
            experts[li] = Cascade3PlainRelu2Bank(up_w, dn_w, logical_intermediate=I_log)
        elif mode in ("exl3", "exl3_stacked"):
            experts[li] = Cascade3Exl3Relu2Bank.from_slabs(
                slabs["up_tr"].to(dev, non_blocking=True),
                slabs["up_suh"].to(dev, non_blocking=True),
                slabs["up_svh"].to(dev, non_blocking=True),
                slabs["dn_tr"].to(dev, non_blocking=True),
                slabs["dn_suh"].to(dev, non_blocking=True),
                slabs["dn_svh"].to(dev, non_blocking=True),
                logical_intermediate=I_log,
                gr=exl3_gr,
                layer=li,
            )
        else:
            raise ValueError(f"Unsupported expert mode {mode!r} at layer {li}")

    seq_adv = getattr(os, "POSIX_FADV_SEQUENTIAL", 2)
    dontneed_adv = getattr(os, "POSIX_FADV_DONTNEED", 4)

    for fp, data_base, entries in shard_plans:
        with open(fp, "rb") as sf:
            fd = sf.fileno()
            _fadvise(fd, 0, 0, seq_adv)
            cur_pos = sf.tell()
            for _, ck, meta in entries:
                start, end = meta["data_offsets"]
                abs_start = data_base + start
                if abs_start != cur_pos:
                    sf.seek(abs_start)
                    cur_pos = abs_start
                nbytes = end - start
                t = _read_tensor_bytes(sf, nbytes, meta["shape"], _ST_DTYPE[meta["dtype"]])
                cur_pos += nbytes

                m_exp = _EXPERT_RE.match(ck)
                if m_exp is not None:
                    li = int(m_exp.group(1))
                    ex = int(m_exp.group(2))
                    proj = m_exp.group(3)
                    part = m_exp.group(4)
                    slabs = _ensure_expert_slabs(li)
                    prefix = "up" if proj == "up_proj" else "dn"
                    if part == "weight":
                        _exact_copy(slabs[f"{prefix}_w"][ex], t.to(torch.bfloat16), ck)
                    elif part == "trellis":
                        _exact_copy(slabs[f"{prefix}_tr"][ex], t, ck)
                    elif part == "suh":
                        dst = slabs[f"{prefix}_suh"][ex]
                        _exact_copy(dst, _squeeze_sign_1d(t, int(dst.shape[0]), ck), ck)
                    elif part == "svh":
                        dst = slabs[f"{prefix}_svh"][ex]
                        _exact_copy(dst, _squeeze_sign_1d(t, int(dst.shape[0]), ck), ck)
                    elif part == "su":
                        dst = slabs[f"{prefix}_suh"][ex]
                        _exact_copy(dst, _unpack_signs_tensor(t, (int(dst.shape[0]),), ck), ck)
                    elif part == "sv":
                        dst = slabs[f"{prefix}_svh"][ex]
                        _exact_copy(dst, _unpack_signs_tensor(t, (int(dst.shape[0]),), ck), ck)
                    elif part == "mul1":
                        _check_mul1(t, ck)
                    else:
                        raise ValueError(f"{ck}: unexpected expert component {part!r}")
                    expert_remaining[li] -= 1
                    if expert_remaining[li] == 0:
                        _finalize_expert_layer(li)
                    continue

                m_stk = _STACKED_EXPERT_RE.match(ck)
                if m_stk is not None:
                    li = int(m_stk.group(1))
                    proj = m_stk.group(2)
                    part = m_stk.group(3)
                    slabs = cpu_expert_slabs.setdefault(li, {})
                    spec = expert_slab_spec[li]
                    prefix = "up" if proj == "up_proj" else "dn"
                    if part == "weight":
                        if tuple(t.shape) != spec[f"{prefix}_w"]:
                            raise ValueError(f"{ck}: shape {tuple(t.shape)} != expected {spec[f'{prefix}_w']}")
                        slabs[f"{prefix}_w"] = t.to(torch.bfloat16).contiguous()
                    elif part == "trellis":
                        if tuple(t.shape) != spec[f"{prefix}_tr"]:
                            raise ValueError(f"{ck}: shape {tuple(t.shape)} != expected {spec[f'{prefix}_tr']}")
                        slabs[f"{prefix}_tr"] = t.contiguous()
                    elif part == "suh":
                        if tuple(t.shape) != spec[f"{prefix}_suh"]:
                            raise ValueError(f"{ck}: shape {tuple(t.shape)} != expected {spec[f'{prefix}_suh']}")
                        slabs[f"{prefix}_suh"] = t.to(torch.float16).contiguous()
                    elif part == "svh":
                        if tuple(t.shape) != spec[f"{prefix}_svh"]:
                            raise ValueError(f"{ck}: shape {tuple(t.shape)} != expected {spec[f'{prefix}_svh']}")
                        slabs[f"{prefix}_svh"] = t.to(torch.float16).contiguous()
                    elif part == "su":
                        slabs[f"{prefix}_suh"] = _unpack_signs_tensor(t, spec[f"{prefix}_suh"], ck)
                    elif part == "sv":
                        slabs[f"{prefix}_svh"] = _unpack_signs_tensor(t, spec[f"{prefix}_svh"], ck)
                    elif part == "mul1":
                        _check_mul1(t, ck)
                    else:
                        raise ValueError(f"{ck}: unexpected stacked expert component {part!r}")
                    expert_remaining[li] -= 1
                    if expert_remaining[li] == 0:
                        _finalize_expert_layer(li)
                    continue

                # Non-expert tensor (dense EXL3 part or plain tensor).
                dot = ck.rfind(".")
                if dot > 0 and ck[dot + 1 :] in _EXL3_PARTS_SET and ck[:dot] in dense_exl3_bases:
                    raw_exl3[ck] = t
                else:
                    want_dt = torch.float32 if ck.endswith(_FP32_SUFFIXES) else torch.bfloat16
                    raw_plain[ck] = t.to(device=dev, dtype=want_dt).contiguous()

            _fadvise(fd, 0, 0, dontneed_adv)

    if cpu_expert_slabs or any(v != 0 for v in expert_remaining.values()):
        incomplete = {li: rem for li, rem in expert_remaining.items() if rem != 0}
        raise RuntimeError(f"Incomplete MoE expert slabs after streaming: {incomplete}")

    # Assemble dense EXL3 projections.
    W: dict = {}
    for base in sorted(dense_exl3_bases):
        out_dim, in_dim = expected_dense[base]
        W[base] = _build_dense_exl3(
            raw_exl3, base, in_dim, out_dim, dev, out_fp32=(base == "lm_head")
        )

    # Assemble canonical plain weights into W.
    W["embeddings.weight"] = raw_plain.pop("embeddings.weight")
    W["norm_f.weight"] = raw_plain.pop("norm_f.weight")
    if "lm_head" not in W:
        if "lm_head.weight" in raw_plain:
            W["lm_head"] = raw_plain.pop("lm_head.weight")
        elif cfg.tie_word_embeddings:
            W["lm_head"] = W["embeddings.weight"]
        else:
            raise KeyError("lm_head weight missing from checkpoint")
    else:
        raw_plain.pop("lm_head.weight", None)

    for li, lt in enumerate(cfg.layer_types):
        lp = f"layers.{li}."
        m = lp + "mixer."
        W[lp + "norm.weight"] = raw_plain.pop(lp + "norm.weight")

        if lt == "mamba":
            for pname in ("in_proj", "out_proj"):
                base = m + pname
                if base not in W:
                    W[base] = raw_plain.pop(base + ".weight")
            for sname in ("conv1d.weight", "conv1d.bias", "dt_bias", "A_log", "D", "norm.weight"):
                W[m + sname] = raw_plain.pop(m + sname)
        elif lt == "attention":
            qkv_parts = []
            for pname in ("q_proj", "k_proj", "v_proj"):
                base = m + pname
                w = W.pop(base) if base in W else raw_plain.pop(base + ".weight")
                qkv_parts.append(w)
            if all(torch.is_tensor(w) for w in qkv_parts):
                W[m + "qkv"] = torch.cat(qkv_parts, dim=0).contiguous()
            elif (
                all(isinstance(w, Cascade3Exl3Weight) for w in qkv_parts)
                and len({w.kb for w in qkv_parts}) == 1
                and len({w.in_features for w in qkv_parts}) == 1
                and all(w.out_unpadded == w.out_features for w in qkv_parts)
            ):
                W[m + "qkv"] = Cascade3Exl3Weight.group(qkv_parts, ["q_proj", "k_proj", "v_proj"])
            else:
                W[m + "qkv"] = qkv_parts
            if m + "o_proj" not in W:
                W[m + "o_proj"] = raw_plain.pop(m + "o_proj.weight")
        elif lt == "moe":
            W[m + "gate.weight"] = raw_plain.pop(m + "gate.weight")
            W[m + "gate.e_score_correction_bias"] = raw_plain.pop(m + "gate.e_score_correction_bias")
            for pname in ("shared_experts.up_proj", "shared_experts.down_proj"):
                base = m + pname
                if base not in W:
                    W[base] = raw_plain.pop(base + ".weight")
            if li not in experts:
                raise KeyError(f"MoE layer {li} experts missing from checkpoint")

    dt_s = round(time.perf_counter() - t0, 2)
    has_exl3_dense = bool(dense_exl3_bases)
    has_exl3_exp = any(isinstance(b, Cascade3Exl3Relu2Bank) for b in experts.values())
    fmt_tag = "exl3" if (has_exl3_dense or has_exl3_exp) else "bf16"
    notes = f"{fmt_tag} ({len(cfg.mamba_layers)}M/{len(cfg.attention_layers)}*/{len(cfg.moe_layers)}E, {dt_s:.2f}s)"
    loaded = LoadedCascade3(W=W, experts=experts, notes=notes)
    timing = {"total_s": dt_s, "format": fmt_tag, "notes": notes}
    if log:
        log(f"[cascade3] loaded {snap}: {notes}")
    return cfg, loaded, timing


__all__ = ["LoadedCascade3", "load_cascade3_weights"]
