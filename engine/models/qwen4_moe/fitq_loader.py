"""FITQ 1.0 reader and GPU decoder for Qwen4-MoE checkpoints.

The engine's other loaders read Hugging Face / ModelOpt / FP8 safetensors.  This module reads a
single-file `model.fitq` pack, verifies the container header and decodes its tensors on the load
device into the same canonical tensors the existing packing code consumes.  The numeric reference is
the FITQ 1.0 format specification (``FORMAT.md``): split-trellis rings, per-row scales, Hadamard
rotations and sign vectors are reconstructed in the original basis before packing.

The PLE n-gram table stays in its stored ``int8row`` form: one signed byte and one fp16 row scale
per row.  ``FitqInt8RowTable`` gathers and scales rows on the device, so the 20.5 B-value table is
never expanded to BF16.  Expert banks can be re-packed into the engine's native MXFP8/NVFP4 banks
through the existing ``QWEN4_EXPERTS_FMT`` path.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
import time
from typing import Iterable

import numpy as np
import torch

_FORMAT_MAGIC = b"FITQ"
_HEADER_VERSION = 1

# Format §6: name -> (V, L, kS, W, centre256, split, kS_c, f_bits, is_q2, sc, delta)
_CODE_TYPES = {
    "t2": dict(V=4, L=32, kS=8, W=16, c256=32347, split=False),
    "t2p5": dict(V=4, L=32, kS=10, W=20, c256=32347, split=False),
    "t3": dict(V=4, L=32, kS=12, W=24, c256=32347, split=False),
    "t3p5": dict(V=4, L=24, kS=14, W=28, c256=5376, split=True, kS_c=6, f_bits=2, is_q2=True, sc=1, delta=4),
    "t4": dict(V=4, L=32, kS=16, W=32, c256=7296, split=True, kS_c=8, f_bits=2, is_q2=False, sc=1, delta=4),
    "t5": dict(V=4, L=32, kS=20, W=40, c256=29312, split=True, kS_c=8, f_bits=3, is_q2=False, sc=4, delta=7),
    "t6": dict(V=4, L=32, kS=24, W=48, c256=28800, split=True, kS_c=8, f_bits=4, is_q2=False, sc=4, delta=3),
}
_SYA_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
_FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

_EXACT_NUMPY_DTYPES = {
    "BOOL": "u1",
    "U8": "u1",
    "I8": "i1",
    "U16": "<u2",
    "I16": "<i2",
    "U32": "<u4",
    "I32": "<i4",
    "U64": "<u8",
    "I64": "<i8",
    "F16": "<f2",
    "F32": "<f4",
    "F64": "<f8",
    "F8_E4M3": "u1",
    "F8_E5M2": "u1",
}


class FitqFormatError(ValueError):
    """A FITQ container or record that this decoder cannot read."""


def _align64(x: int) -> int:
    return (x + 63) & ~63


class FitqPack:
    """Memory-mapped FITQ 1.0 file with lightweight JSON header and part accessors."""

    def __init__(self, path: str):
        fitqs = []
        if os.path.isdir(path):
            fitqs = sorted(
                os.path.join(path, f)
                for f in os.listdir(path)
                if f.endswith(".fitq") and os.path.isfile(os.path.join(path, f))
            )
            if len(fitqs) != 1:
                raise FitqFormatError(f"expected exactly one .fitq in {path}, found {len(fitqs)}")
            path = fitqs[0]
        self.path = path
        self.size = os.path.getsize(path)
        self._fd = os.open(path, os.O_RDONLY)
        self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        try:
            pre = self._mm[:16]
            if len(pre) < 16 or pre[:4] != _FORMAT_MAGIC:
                raise FitqFormatError(f"{path}: not a FITQ 1.0 container")
            (cver,) = struct.unpack("<I", pre[4:8])
            (hbytes,) = struct.unpack("<Q", pre[8:16])
            if cver != 1 or (16 + hbytes) % 64 != 0 or 16 + hbytes > self.size:
                raise FitqFormatError(f"{path}: bad FITQ container header (version={cver}, H={hbytes})")
            text = self._mm[16:16 + hbytes].rstrip(b" ")
            if _align64(16 + len(text)) - 16 != hbytes:
                raise FitqFormatError(f"{path}: non-minimal FITQ header padding")
            header = json.loads(text.decode("utf-8"))
        except Exception:
            self.close()
            raise
        if set(header) != {"format", "meta", "tensors", "version"} or header["format"] != "FITQ" or header["version"] != 1:
            self.close()
            raise FitqFormatError(f"{path}: unsupported FITQ header")
        self.header = header
        self.meta = header["meta"]
        self.records = header["tensors"]
        self.payload0 = 16 + hbytes
        self._sign_cache: dict[str, np.ndarray] = {}

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
            self._mm = None
        fd = getattr(self, "_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except Exception:
                pass
            self._fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _part(self, name: str, part: str) -> tuple[int, int]:
        rec = self.records.get(name)
        if rec is None:
            raise FitqFormatError(f"missing FITQ tensor {name!r}")
        span = rec.get("parts", {}).get(part)
        if span is None:
            raise FitqFormatError(f"{name!r} has no part {part!r}")
        off, nbytes = int(span[0]), int(span[1])
        if off < 0 or nbytes < 0 or self.payload0 + off + nbytes > self.size:
            raise FitqFormatError(f"{name!r}.{part}: extent outside file")
        return self.payload0 + off, nbytes

    def part_numpy(self, name: str, part: str, dtype: str, count: int | None = None) -> np.ndarray:
        abs_off, nbytes = self._part(name, part)
        itemsize = np.dtype(dtype).itemsize
        if nbytes % itemsize:
            raise FitqFormatError(f"{name!r}.{part}: {nbytes} bytes not a multiple of {itemsize}")
        n = nbytes // itemsize
        if count is not None and count != n:
            raise FitqFormatError(f"{name!r}.{part}: expected {count} elements, found {n}")
        return np.frombuffer(self._mm, dtype=dtype, count=n, offset=abs_off)

    def part_tensor(self, name: str, part: str, dtype: torch.dtype, device, shape=None) -> torch.Tensor:
        arr = self.part_numpy(name, part, _TORCH_NP_DTYPES[dtype])
        t = torch.from_numpy(arr).to(device=device)
        if shape is not None:
            t = t.reshape(shape)
        return t

    def sign_bits(self, name: str) -> np.ndarray:
        cached = self._sign_cache.get(name)
        if cached is not None:
            return cached
        rec = self.records.get(name)
        if rec is None or rec.get("kind") != "signs":
            raise FitqFormatError(f"{name!r} is not a FITQ signs record")
        n = int(rec["n"])
        words = self.part_numpy(name, "bits", "<u4")
        idx = np.arange(n, dtype=np.int64)
        bits = ((words[idx >> 5] >> (idx & 31)) & np.uint32(1)).astype(np.uint8)
        self._sign_cache[name] = bits
        return bits

    def sign_vector(self, name: str | None, n: int, device) -> torch.Tensor | None:
        if name is None:
            return None
        bits = self.sign_bits(name)
        if bits.size != n:
            raise FitqFormatError(f"{name!r}: sign vector length {bits.size} != {n}")
        t = torch.from_numpy(bits).to(device=device)
        return torch.where(t.bool(), -1.0, 1.0).float()


_TORCH_NP_DTYPES = {
    torch.uint8: "u1",
    torch.int8: "i1",
    torch.int16: "<i2",
    torch.int32: "<i4",
    torch.int64: "<i8",
    torch.float16: "<f2",
    torch.float32: "<f4",
    torch.float64: "<f8",
}


def _code_cfg(code: str) -> dict:
    ct = _CODE_TYPES.get(code)
    if ct is None:
        raise FitqFormatError(f"unsupported FITQ code type {code!r}")
    return ct


def _windows(words: torch.Tensor, ns: int, kS: int, L: int) -> torch.Tensor:
    """FITQ §6.1: L-bit tail-biting windows ending before each step boundary.

    `words` has shape [..., nw] with each word holding 32 MSB-first stream bits; the stream has
    `ns * kS` bits and is circular.
    """
    B = ns * kS
    dev = words.device
    t = torch.arange(ns, device=dev, dtype=torch.int64)
    s0 = torch.remainder((t + 1) * kS - L, B)
    j = s0 >> 5
    off = s0 & 31
    w = words.to(torch.int64) & 0xFFFFFFFF
    wext = torch.cat((w, w[..., :1]), dim=-1)
    hi = wext[..., j]
    lo = wext[..., j + 1]
    comb = (hi << 32) | lo
    shift = 64 - off - L
    return (comb >> shift) & ((1 << L) - 1)


def _fine_words(wf: torch.Tensor, ns: int, f_bits: int) -> torch.Tensor:
    dev = wf.device
    t = torch.arange(ns, device=dev, dtype=torch.int64)
    w = wf.to(torch.int64) & 0xFFFFFFFF
    if f_bits == 2:
        vals = w[..., t >> 2]
        return (vals >> (2 * (t & 3))) & 0x03030303
    if f_bits == 4:
        vals = w[..., t >> 1]
        return (vals >> (4 * (t & 1))) & 0x0F0F0F0F
    if f_bits == 3:
        out = torch.empty(w.shape[:-1] + (ns,), dtype=torch.int64, device=dev)
        for s in range(8):
            pos = t[(t & 7) == s]
            g = pos >> 3
            if s == 0:
                vals = w[..., 3 * g] & 0x07070707
            elif s == 1:
                vals = (w[..., 3 * g] >> 3) & 0x07070707
            elif s == 2:
                vals = w[..., 3 * g + 1] & 0x07070707
            elif s == 3:
                vals = (w[..., 3 * g + 1] >> 3) & 0x07070707
            elif s == 4:
                vals = w[..., 3 * g + 2] & 0x07070707
            elif s == 5:
                vals = (w[..., 3 * g + 2] >> 3) & 0x07070707
            elif s == 6:
                vals = ((w[..., 3 * g] >> 6) & 0x03030303) | ((w[..., 3 * g + 1] >> 4) & 0x04040404)
            else:
                vals = ((w[..., 3 * g + 1] >> 7) & 0x01010101) | ((w[..., 3 * g + 2] >> 5) & 0x06060606)
            out[..., pos] = vals
        return out
    raise FitqFormatError(f"unsupported fine bit count {f_bits}")


def decode_rings(words: torch.Tensor, nvals: int, code: str) -> torch.Tensor:
    """Decode `words [..., nvals/V * kS bits]` into uint8 values `[..., nvals]` (§6.1-§6.3)."""
    ct = _code_cfg(code)
    V = int(ct["V"])
    if nvals % V:
        raise FitqFormatError(f"{code}: nvals {nvals} not divisible by {V}")
    ns = nvals // V
    dev = words.device
    t = torch.arange(ns, device=dev, dtype=torch.int64)
    if ct["split"]:
        kS_c = int(ct["kS_c"])
        B_c = ns * kS_c
        W_c = (B_c + 31) // 32
        if words.shape[-1] != int(ct["W"]):
            raise FitqFormatError(f"{code}: expected {ct['W']} words per {nvals}-value ring, got {words.shape[-1]}")
        state = _windows(words[..., :W_c], ns, kS_c, int(ct["L"]))
        K0 = torch.tensor(_FITQ_K0, device=dev, dtype=torch.int64)[t & 3]
        A = (state * K0) & 0xFFFFFFFF
        c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F)
        if not ct["is_q2"]:
            K1 = torch.tensor(_FITQ_K1, device=dev, dtype=torch.int64)[t & 3]
            B_ = (state * K1) & 0xFFFFFFFF
            c = c + (B_ & 0x0F0F0F0F)
        fine = _fine_words(words[..., W_c:], ns, int(ct["f_bits"]))
        r = (int(ct["sc"]) * c + int(ct["delta"]) * fine) & 0xFFFFFFFF
    else:
        if words.shape[-1] != int(ct["W"]):
            raise FitqFormatError(f"{code}: expected {ct['W']} words per {nvals}-value ring, got {words.shape[-1]}")
        state = _windows(words, ns, int(ct["kS"]), int(ct["L"]))
        K = torch.tensor(_SYA_K, device=dev, dtype=torch.int64)[t & 3]
        r1 = (state * K) & 0xFFFFFFFF
        r = (((r1 & 0x87878787) * 0x11) + r1) & 0xFFFFFFFF
    out = torch.empty(words.shape[:-1] + (ns, V), dtype=torch.uint8, device=dev)
    for v in range(V):
        out[..., v] = ((r >> (8 * v)) & 0xFF).to(torch.uint8)
    return out.reshape(words.shape[:-1] + (nvals,))


def _fwht(x: torch.Tensor, block: int) -> torch.Tensor:
    """Block-wise Sylvester Hadamard (normalised by 1/sqrt(block)) on the last dimension."""
    if block <= 1:
        return x
    n = int(x.shape[-1])
    if n % block:
        raise FitqFormatError(f"Hadamard block {block} does not divide {n}")
    lead = x.shape[:-1]
    y = x.reshape(-1, n // block, block)
    h = 1
    while h < block:
        y = y.reshape(-1, n // block, block // (2 * h), 2, h)
        a = y[..., 0, :]
        c = y[..., 1, :]
        y = torch.stack((a + c, a - c), dim=-2).reshape(-1, n // block, block)
        h *= 2
    return (y.reshape(*lead, n) * (1.0 / math.sqrt(block))).to(x.dtype)


def unrotate(
    w_rot: torch.Tensor,
    sign_in: torch.Tensor | None,
    rot_in: int,
    sign_out: torch.Tensor | None,
    rot_out: int,
) -> torch.Tensor:
    """Original-basis weights from the FITQ stored (rotated) basis (§7.2)."""
    x = w_rot.float()
    if rot_in > 1:
        x = _fwht(x, rot_in)
        if sign_in is not None:
            x = x * sign_in
    if rot_out > 1:
        xt = x.transpose(-1, -2)
        xt = _fwht(xt, rot_out)
        x = xt.transpose(-1, -2)
        if sign_out is not None:
            x = x * sign_out.unsqueeze(-1)
    elif sign_out is not None:
        x = x * sign_out.unsqueeze(-1)
    return x


def _signs_from_bits(bits_words: torch.Tensor, n: int) -> torch.Tensor:
    dev = bits_words.device
    idx = torch.arange(n, device=dev, dtype=torch.int64)
    w = bits_words.to(torch.int64) & 0xFFFFFFFF
    bits = (w[..., idx >> 5] >> (idx & 31)) & 1
    return torch.where(bits.bool(), -1.0, 1.0).float()


def _group_key(rec: dict) -> tuple:
    return (
        rec["kind"],
        rec.get("code"),
        tuple(rec["shape"]),
        float(rec.get("unit", 0.0)),
        int(rec.get("rot_in", 1)),
        int(rec.get("rot_out", 1)),
    )


def decode_matrix_group(
    pack: FitqPack,
    entries: list[tuple[str, dict]],
    device,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode records that share shape, kind/code, unit and rotation into `[B, R, d]` original basis."""
    if not entries:
        raise FitqFormatError("empty decode group")
    name0, rec0 = entries[0]
    key = _group_key(rec0)
    for name, rec in entries[1:]:
        if _group_key(rec) != key:
            raise FitqFormatError(f"decode group mixes {name0!r} and {name!r}")
    kind, code, shape, unit, rot_in, rot_out = key
    if len(shape) != 2:
        raise FitqFormatError(f"{name0!r}: matrix shape {shape}")
    R, d = int(shape[0]), int(shape[1])
    B = len(entries)
    dev = device

    if kind == "packed":
        ct = _code_cfg(code)
        tiles = (R // 16) * (d // 16)
        if R % 16 or d % 16:
            raise FitqFormatError(f"{name0!r}: packed shape {shape} not 16-aligned")
        words = torch.empty((B, tiles, int(ct["W"])), dtype=torch.int32, device=dev)
        for i, (name, rec) in enumerate(entries):
            arr = pack.part_numpy(name, "streams", "<u4", count=tiles * int(ct["W"]))
            words[i].copy_(torch.from_numpy(arr.reshape(tiles, int(ct["W"]))).to(dev))
        q = decode_rings(words.reshape(B * tiles, int(ct["W"])), 256, code)
        q = q.reshape(B, R // 16, d // 16, 16, 16).permute(0, 1, 3, 2, 4).reshape(B, R, d)
        srow = torch.empty((B, R), dtype=torch.float32, device=dev)
        for i, (name, rec) in enumerate(entries):
            arr = pack.part_numpy(name, "s_row", "<f2", count=R)
            srow[i].copy_(torch.from_numpy(arr).float().to(dev))
        w_rot = ((q.float() - float(ct["c256"]) / 256.0) * unit) * srow.unsqueeze(-1)
    elif kind == "plain8":
        q = torch.empty((B, R, d), dtype=torch.uint8, device=dev)
        srow = torch.empty((B, R), dtype=torch.float32, device=dev)
        for i, (name, rec) in enumerate(entries):
            arr = pack.part_numpy(name, "u8", "u1", count=R * d)
            q[i].copy_(torch.from_numpy(arr.reshape(R, d)).to(dev))
            arr = pack.part_numpy(name, "s_row", "<f2", count=R)
            srow[i].copy_(torch.from_numpy(arr).float().to(dev))
        w_rot = srow.unsqueeze(-1) * (q.float() - 128.0)
    else:
        raise FitqFormatError(f"unsupported matrix kind {kind!r} for {name0!r}")

    # Out signs are a part of each matrix record (only stored for rot_out > 1).
    sign_out = None
    if rot_out > 1:
        out_words = np.empty((B, max(1, (R + 31) // 32)), dtype=np.uint32)
        for i, (name, rec) in enumerate(entries):
            w = pack.part_numpy(name, "out_signs", "<u4", count=out_words.shape[1])
            out_words[i] = w
        out_bits = torch.from_numpy(out_words).to(dev)
        sign_out = _signs_from_bits(out_bits, R)

    # Input signs: a record can share a sign vector with its group; load per record when needed.
    sign_in = None
    if rot_in > 1:
        names = [rec.get("sign_in") for _, rec in entries]
        if all(n == names[0] for n in names):
            sign_in = pack.sign_vector(names[0], d, dev)
            if sign_in is not None:
                sign_in = sign_in.view(1, 1, d)
        else:
            rows = []
            for n in names:
                v = pack.sign_vector(n, d, dev)
                if v is None:
                    rows.append(torch.ones(d, device=dev, dtype=torch.float32))
                else:
                    rows.append(v)
            sign_in = torch.stack(rows, dim=0).view(B, 1, d)

    w = unrotate(w_rot, sign_in, rot_in, sign_out, rot_out)
    return w.to(dtype).contiguous()


def decode_exact(pack: FitqPack, name: str, device) -> torch.Tensor:
    rec = pack.records[name]
    if rec["kind"] != "exact":
        raise FitqFormatError(f"{name!r}: not an exact record")
    dtype_name = rec.get("dtype")
    shape = tuple(int(x) for x in rec["shape"])
    if dtype_name == "BF16":
        arr = pack.part_numpy(name, "data", "<u2")
        t = torch.from_numpy(arr).view(torch.bfloat16).to(device=device)
    elif dtype_name == "F16":
        t = torch.from_numpy(pack.part_numpy(name, "data", "<f2")).to(device=device)
    elif dtype_name == "F32":
        t = torch.from_numpy(pack.part_numpy(name, "data", "<f4")).to(device=device)
    elif dtype_name == "F64":
        t = torch.from_numpy(pack.part_numpy(name, "data", "<f8")).to(device=device)
    elif dtype_name in ("I64", "U64", "I32", "U32", "I16", "U16", "I8", "U8", "BOOL"):
        arr = pack.part_numpy(name, "data", _EXACT_NUMPY_DTYPES[dtype_name])
        if dtype_name == "BOOL":
            t = torch.from_numpy(arr.astype(np.bool_)).to(device=device)
        else:
            t = torch.from_numpy(arr).to(device=device)
    elif dtype_name in ("F8_E4M3", "F8_E5M2"):
        # Raw FP8 bytes; only used for informational/vision records.  Keep as uint8 bytes.
        t = torch.from_numpy(pack.part_numpy(name, "data", "u1")).to(device=device)
    else:
        raise FitqFormatError(f"{name!r}: unsupported exact dtype {dtype_name!r}")
    return t.reshape(shape).contiguous()


class FitqInt8RowTable:
    """In-memory FITQ ``int8row`` lookup table: uint8 codes stored as value + 128, fp16 row scales."""

    def __init__(self, weight_u8: torch.Tensor, row_scale_f16: torch.Tensor):
        if weight_u8.ndim != 2:
            raise FitqFormatError("int8row table weight must be 2D")
        if row_scale_f16.ndim != 1 or row_scale_f16.shape[0] != weight_u8.shape[0]:
            raise FitqFormatError("int8row table row scale length mismatch")
        self.weight = weight_u8.contiguous()
        self.row_scale = row_scale_f16.contiguous()
        self.total_rows = int(weight_u8.shape[0])
        self.row_dim = int(weight_u8.shape[1])
        self.device_resident = True
        self.scale = None

    @property
    def device(self) -> torch.device:
        return self.weight.device

    def fetch_device(self, row_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        idx = row_ids.to(self.weight.device).reshape(-1)
        rows = self.weight.index_select(0, idx).float()
        sc = self.row_scale.index_select(0, idx).float()
        out = (rows - 128.0) * sc.unsqueeze(-1)
        return out.to(dtype).view(*row_ids.shape, self.row_dim).flatten(-2).contiguous()

    def fetch(self, row_ids, device, dtype: torch.dtype) -> torch.Tensor:
        idx = row_ids if torch.is_tensor(row_ids) else torch.as_tensor(row_ids, dtype=torch.long)
        idx = idx.to(dtype=torch.long, device=self.weight.device)
        out = self.fetch_device(idx, dtype)
        return out if out.device == torch.device(device) else out.to(device=device)

    def resident_files(self) -> list[str]:
        return []

    def resident_bytes(self) -> int:
        return 0

    def close(self) -> None:
        pass


def _load_int8row_table(pack: FitqPack, layer: int, device) -> FitqInt8RowTable:
    prefix = f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding."
    shards: dict[int, str] = {}
    for name, rec in pack.records.items():
        if not name.startswith(prefix + "shard_") or not name.endswith(".weight"):
            continue
        sid = int(name[len(prefix + "shard_"):-len(".weight")])
        if rec["kind"] != "int8row":
            raise FitqFormatError(f"{name!r}: expected int8row table shard, got {rec['kind']!r}")
        shards[sid] = name
    if not shards:
        raise FitqFormatError(f"no PLE table shards for layer {layer}")
    ordered = [shards[i] for i in sorted(shards)]
    row_dim = int(pack.records[ordered[0]]["shape"][1])
    total = sum(int(pack.records[n]["shape"][0]) for n in ordered)
    u8 = torch.empty((total, row_dim), dtype=torch.uint8, device=device)
    scale = torch.empty((total,), dtype=torch.float16, device=device)
    at = 0
    for name in ordered:
        rec = pack.records[name]
        rows, cols = int(rec["shape"][0]), int(rec["shape"][1])
        if cols != row_dim:
            raise FitqFormatError(f"{name!r}: inconsistent row width {cols} != {row_dim}")
        arr = pack.part_numpy(name, "u8", "u1", count=rows * cols)
        u8[at:at + rows].copy_(torch.from_numpy(arr.reshape(rows, cols)).to(device))
        arr = pack.part_numpy(name, "scale", "<f2", count=rows)
        scale[at:at + rows].copy_(torch.from_numpy(arr).to(device))
        at += rows
    return FitqInt8RowTable(u8, scale)


def _record_layer(name: str) -> int | None:
    pre = "model.language_model.layers."
    if not name.startswith(pre):
        return None
    rest = name[len(pre):]
    head = rest.split(".", 1)[0]
    try:
        return int(head)
    except ValueError:
        return None


def _expert_part(name: str, layer: int) -> tuple[int, str] | None:
    pre = f"model.language_model.layers.{layer}.mlp.experts."
    if not name.startswith(pre):
        return None
    rest = name[len(pre):]
    try:
        e_s, part = rest.split(".", 1)
        e = int(e_s)
    except ValueError:
        return None
    if part.endswith(".weight"):
        part = part[:-len(".weight")]
    if part not in ("gate_up", "down"):
        return None
    return e, part


def load_fitq(
    cfg,
    snap: str,
    device,
    log=print,
    t0: float | None = None,
    experts_fmt: str | None = None,
    hc_int8: bool | None = None,
):
    """Load a FITQ folder into TandemEngine's canonical `LoadedQwen4Moe` (see `names.load`)."""
    # Imports are local so `names.py` can lazily import this module without a cycle.
    from engine.models.qwen4_moe import names as N
    from engine.models.qwen4_moe.ple import NGramHash
    from engine.settings import SETTINGS as _S

    if t0 is None:
        t0 = time.perf_counter()
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    experts_fmt = (_S.get("QWEN4_EXPERTS_FMT", "auto") if experts_fmt is None else experts_fmt) or "auto"
    experts_fmt = experts_fmt.strip().lower()
    if experts_fmt == "auto":
        # BF16 experts are ~64 GiB for this model and do not fit the serving profile.  MXFP8 is the
        # closest 8-bit representation to the FITQ t6 body; callers can override with nvfp4/bf16.
        experts_fmt = "mxfp8"
    if hc_int8 is None:
        hc_int8 = (_S.get("QWEN4_HC_INT8", "0") or "0").strip() == "1"
    keep_fp32 = False

    pack = FitqPack(snap)
    kinds: set[str] = {"fitq"}
    W: dict = {}
    experts: dict[int, object] = {}
    ple_tables: dict[int, object] = {}
    ple_hashes: dict[int, object] = {}
    trace = os.environ.get("QWEN4_FITQ_TRACE", "0") == "1"

    def decode_one(name: str, rec: dict, target_dtype=torch.bfloat16):
        kind = rec["kind"]
        if kind == "exact":
            return decode_exact(pack, name, dev)
        if kind in ("plain8", "packed"):
            return decode_matrix_group(pack, [(name, rec)], dev, target_dtype)[0]
        raise FitqFormatError(f"unsupported record kind {kind!r} for {name!r}")

    try:
        # Non-layer text tensors (embedding, final mixer, head).  Vision/MTP are intentionally
        # left undecoded: the text-serving path does not use them.
        for name, rec in pack.records.items():
            if rec["kind"] == "signs":
                continue
            if name.startswith(("model.visual.", "visual.", "vision_tower.", "mtp.", "MTP.")):
                continue
            if name.startswith("model.language_model.layers."):
                continue
            if name == "model.language_model.embed_tokens.weight":
                W["embed_tokens.weight"] = decode_one(name, rec)
            elif name == "lm_head.weight":
                W["lm_head.weight"] = decode_one(name, rec)
            elif name.startswith("model.language_model.hyper_connection_mixer."):
                key = name[len("model.language_model."):]
                W[key] = decode_one(name, rec)
            elif name.startswith("model.language_model."):
                key = name[len("model.language_model."):]
                W[key] = decode_one(name, rec)

        # Decode and pack one decoder layer at a time.  Experts are decoded in groups of identical
        # code/shape/rotation, then placed into the 3D gate_up_proj/down_proj tensors the existing
        # `_pack_experts` path already consumes.
        for li in range(cfg.num_hidden_layers):
            layer_pre = f"model.language_model.layers.{li}."
            layer_records: list[tuple[str, dict]] = []
            expert_groups: dict[tuple, list[tuple[int, str, dict]]] = {}
            for name, rec in pack.records.items():
                if not name.startswith(layer_pre):
                    continue
                if rec["kind"] == "signs":
                    continue
                ep = _expert_part(name, li)
                if ep is not None:
                    e, part = ep
                    key = (part,) + _group_key(rec)
                    expert_groups.setdefault(key, []).append((e, name, rec))
                    continue
                # Table shards and their exact constants are handled below by the PLE path.
                if ".ple.ple_embedding.ngram_embedding." in name or ".ple.ple_embedding.layer_multipliers" in name \
                        or ".ple.ple_embedding.ngram_heads_" in name:
                    continue
                layer_records.append((name, rec))

            # Dense/exact layer tensors.
            for name, rec in layer_records:
                key = "layers." + name[len(f"model.language_model.layers."):]
                W[key] = decode_one(name, rec)

            # Routed experts: each group decodes in chunks of 32 records into a contiguous [E, ...]
            # bf16 tensor.  Every expert must appear once per part.
            if expert_groups:
                for part in ("gate_up", "down"):
                    sel_keys = [k for k in expert_groups if k[0] == part]
                    if not sel_keys:
                        continue
                    shape = None
                    total_e = 0
                    for k in sel_keys:
                        rec0 = expert_groups[k][0][2]
                        shp = tuple(int(x) for x in rec0["shape"])
                        shape = shp if shape is None else shape
                        if shp != shape:
                            raise FitqFormatError(f"layer {li} {part}: inconsistent expert shapes {shp} vs {shape}")
                        total_e += len(expert_groups[k])
                    if total_e != cfg.num_experts:
                        raise FitqFormatError(f"layer {li} {part}: found {total_e} experts, expected {cfg.num_experts}")
                    out = torch.empty((cfg.num_experts,) + shape, dtype=torch.bfloat16, device=dev)
                    seen = 0
                    for k in sorted(sel_keys, key=lambda x: str(x)):
                        entries = expert_groups[k]
                        entries.sort(key=lambda t: t[0])
                        for start in range(0, len(entries), 32):
                            chunk = entries[start:start + 32]
                            decoded = decode_matrix_group(pack, [(n, r) for _, n, r in chunk], dev, torch.bfloat16)
                            ids = torch.tensor([e for e, _, _ in chunk], dtype=torch.long, device=dev)
                            out.index_copy_(0, ids, decoded)
                            seen += len(chunk)
                    if part == "gate_up":
                        W[f"layers.{li}.mlp.experts.gate_up_proj"] = out.contiguous()
                    else:
                        W[f"layers.{li}.mlp.experts.down_proj"] = out.contiguous()
            N._pack_layer(
                cfg, W, experts, kinds, f"layers.{li}.", li, cfg.is_full(li),
                experts_fmt, cuda, hc_int8, keep_fp32,
            )
            if trace and log:
                log(f"[fitq] layer {li + 1}/{cfg.num_hidden_layers} decoded in {time.perf_counter() - t0:.1f}s")
            if cuda:
                torch.cuda.empty_cache()

        N._pack_hc(W, "hyper_connection_mixer.", False, cuda, hc_int8, keep_fp32)

        # PLE tables and hash constants (one PLE site in the reference Qwen4 layout).
        for li in cfg.ple_zero_layers:
            prefix = f"model.language_model.layers.{li}.ple.ple_embedding."
            stored: dict[str, torch.Tensor] = {}
            for leaf, key in (
                ("layer_multipliers", "layer_multipliers"),
                ("ngram_heads_vocab_sizes", "ngram_heads_vocab_sizes"),
                ("ngram_heads_offsets", "ngram_heads_offsets"),
            ):
                rname = prefix + leaf
                if rname in pack.records:
                    stored[key] = decode_exact(pack, rname, "cpu")
            ple_hashes[li] = NGramHash.from_config(cfg, ple_index=cfg.ple_index(li), stored=stored)
            ple_tables[li] = _load_int8row_table(pack, li, dev)
            if trace and log:
                log(f"[fitq] PLE table layer {li} loaded in {time.perf_counter() - t0:.1f}s")
    finally:
        pack.close()

    loaded = N.LoadedQwen4Moe(
        W=W,
        experts=experts,
        ple_tables=ple_tables,
        ple_hashes=ple_hashes,
        mtp={},
        mtp_experts={},
        has_vision=False,
        notes="+".join(sorted(kinds)),
    )
    dt = time.perf_counter() - t0
    if log:
        log(f"[load] Qwen4-MoE ({loaded.notes}): FITQ 1.0 in {dt:.2f}s")
    return cfg, loaded, {"total_s": round(dt, 3), "notes": loaded.notes}
