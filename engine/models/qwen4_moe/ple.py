"""Per-Layer N-Gram Embedding (PLE) hashing and table backends for Qwen4-MoE.

Implements the exact `Qwen4MoeTextNGramEmbedding` hashing algorithm (64-bit SplitMix64
multipliers, prime per-head vocabulary sizes, EOS segment boundaries) and three table
backends parameterized by `row_dim` (`ple_embed_dim // ngram_heads`, 128 for Qwen4-35B-A3B):

  - `InMemoryNGramTable`: direct tensor lookup (BF16, FP32, or FP8 E4M3 + scalar scale) for
    small checkpoints and CPU unit tests.
  - `ShardedSafetensorsNGramTable`: zero-copy mmap (`warm`) or `os.pread` + CLOCK hot-row
    cache (`cold`) reader over sharded safetensors PLE weights (`shard_0..shard_{S-1}.weight`,
    BF16 or FP8 E4M3 + scalar `weight_scale`). Never copies the 19+ GiB table to GPU.
  - `EXL3NGramTable`: tail-biting trellis decoder over `exl3_ngram_trellis` (`mul1` codebook)
    parameterized by `row_dim` and `K`.
"""

from __future__ import annotations

import bisect
import json
import math
import mmap
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from engine.settings import SETTINGS as _S

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007
_MUL1 = 0x83DCD12D


def _read_safetensors_header(fh, path: str) -> tuple[int, dict]:
    size = os.fstat(fh.fileno()).st_size
    raw = fh.read(8)
    if len(raw) != 8:
        raise ValueError(f"{path}: truncated safetensors header length")
    hlen = struct.unpack("<Q", raw)[0]
    if hlen > size - 8:
        raise ValueError(f"{path}: safetensors header length {hlen} exceeds file size {size}")
    hdr_raw = fh.read(hlen)
    if len(hdr_raw) != hlen:
        raise ValueError(f"{path}: truncated safetensors header")
    return hlen, json.loads(hdr_raw.decode("utf-8"))


def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def layer_multipliers(vocab_size: int, ngram_size: int, ple_index: int, seed: int) -> list[int]:
    multiplier_max = ((1 << 63) - 1) // max(vocab_size, 1)
    half = max(1, multiplier_max // 2)
    base = seed + _PRIME_1 * ple_index
    return [2 * (_splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)]


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def head_sizes(base: int, n_heads: int, ple_index: int) -> tuple[list[int], list[int], int]:
    """Return `(sizes, offsets, total_rows)` for all n-gram hash heads of PLE layer `ple_index`."""
    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    p = base - 1
    for _ in range(ple_index * n_heads):
        p += 1
        while not _is_prime(p):
            p += 1
    for _ in range(n_heads):
        p += 1
        while not _is_prime(p):
            p += 1
        sizes.append(p)
        offsets.append(total)
        total += p
    return sizes, offsets, total


class NGramHash:
    """Stateless n-gram row-id hasher matching `Qwen4MoeTextNGramEmbedding` bit-for-bit."""

    def __init__(
        self,
        vocab_size: int,
        ngram_size: int,
        heads_per_ngram: int,
        eos: int,
        multipliers: list[int],
        sizes: list[int],
        offsets: list[int],
    ):
        self.vocab_size = int(vocab_size)
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.n_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos = int(eos)
        self.mult = torch.tensor(multipliers, dtype=torch.long)
        self.sizes = torch.tensor(sizes, dtype=torch.long)
        self.offsets = torch.tensor(offsets, dtype=torch.long)
        self._lists = (list(multipliers), list(sizes), list(offsets))

    @classmethod
    def from_config(cls, cfg, ple_index: int = 0, stored: dict | None = None) -> "NGramHash":
        """Build from `Qwen4MoeConfig`, verifying against checkpoint buffers when provided."""
        mult = layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_index, cfg.seed)
        sizes, offsets, _ = head_sizes(cfg.ngram_vocab_size_base, cfg.ngram_heads, ple_index)
        if stored:
            for name, mine in (
                ("layer_multipliers", mult),
                ("ngram_heads_vocab_sizes", sizes),
                ("ngram_heads_offsets", offsets),
            ):
                if name in stored and stored[name].tolist() != mine:
                    raise ValueError(f"PLE {name} in checkpoint differs from config-derived values")
        return cls(
            cfg.vocab_size,
            cfg.ngram_size,
            cfg.heads_per_ngram,
            cfg.ple_eos_token_id,
            mult,
            sizes,
            offsets,
        )

    @property
    def context_len(self) -> int:
        return self.ngram_size - 1

    def _shift(self, hist: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return hist
        B, L = hist.shape
        pos = torch.arange(L, device=hist.device, dtype=torch.long)
        eos_pos = torch.where(hist == self.eos, pos, -1)
        prev_incl = torch.cummax(eos_pos, dim=1).values
        prev = torch.cat([eos_pos.new_full((B, 1), -1), prev_incl[:, :-1]], dim=1)
        pos_in_seg = pos.unsqueeze(0) - (prev + 1)
        src = pos - shift
        shifted = hist.gather(1, src.clamp_min(0).unsqueeze(0).expand(B, -1))
        valid = (pos_in_seg >= shift) & (src.unsqueeze(0) >= 0)
        return torch.where(valid, shifted, hist.new_full((), self.eos))

    def ids(self, tokens: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """`tokens [B, T]`, `context [B, ngram_size - 1]` -> row ids `[B, T, n_heads]` (int64)."""
        tokens = tokens.long()
        hist = torch.cat([context.long(), tokens], dim=-1)
        mult = self.mult.to(hist.device)
        sizes = self.sizes.to(hist.device)
        offs = self.offsets.to(hist.device)
        shifted = [self._shift(hist, s) for s in range(self.ngram_size)]
        blocks = []
        for n in range(2, self.ngram_size + 1):
            a = (n - 2) * self.heads_per_ngram
            b = a + self.heads_per_ngram
            mixed = shifted[0] * mult[0]
            for p in range(1, n):
                mixed = torch.bitwise_xor(mixed, shifted[p] * mult[p])
            rids = torch.remainder(mixed.unsqueeze(-1), sizes[a:b].view(1, 1, -1))
            blocks.append(rids + offs[a:b].view(1, 1, -1))
        return torch.cat(blocks, dim=-1)[:, -tokens.shape[1]:]

    def ids_one(self, token: int, context: list[int]) -> list[int]:
        """Exact int64 wrap-around hash for one token in pure Python ints (zero torch overhead)."""
        hist = list(context) + [int(token)]
        t = len(hist) - 1
        seg = 0
        for i in range(t):
            if hist[i] == self.eos:
                seg = i + 1
        shifted = [hist[t - s] if t - seg >= s else self.eos for s in range(self.ngram_size)]
        mult, sizes, offs = self._lists

        def wrap(v: int) -> int:
            v &= _MASK64
            return v - (1 << 64) if (v >> 63) else v

        out: list[int] = []
        for n in range(2, self.ngram_size + 1):
            mixed = wrap(shifted[0] * mult[0])
            for p in range(1, n):
                mixed ^= wrap(shifted[p] * mult[p])
            a = (n - 2) * self.heads_per_ngram
            out.extend(mixed % sizes[h] + offs[h] for h in range(a, a + self.heads_per_ngram))
        return out

    def ids_tree(self, tokens: list[int], parents: list[int], context: list[int]) -> list[list[int]]:
        """Compute per-row n-gram row ids over a verify tree (`parents[i]` = parent row or -1)."""
        clen = self.context_len
        base_ctx = [int(x) for x in context][-clen:]
        if len(base_ctx) < clen:
            base_ctx = [self.eos] * (clen - len(base_ctx)) + base_ctx
        out: list[list[int]] = []
        row_ctx: list[list[int]] = []
        for i, tok in enumerate(tokens):
            p = int(parents[i])
            ctx = base_ctx if p < 0 else row_ctx[p]
            out.append(self.ids_one(int(tok), ctx))
            row_ctx.append((ctx + [int(tok)])[-clen:])
        return out


# ------------------------------------------------------------------ Table backends
class InMemoryNGramTable:
    """In-memory PLE table (`[total_rows, row_dim]` BF16/FP32 or FP8 E4M3 + scalar `weight_scale`)."""

    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor | float | None = None):
        self.weight = weight.contiguous()
        self.row_dim = int(self.weight.shape[1])
        self.total_rows = int(self.weight.shape[0])
        self.is_fp8 = self.weight.dtype == torch.float8_e4m3fn
        if weight_scale is None:
            self.scale: float | None = None
        elif torch.is_tensor(weight_scale):
            self.scale = float(weight_scale.float().item())
        else:
            self.scale = float(weight_scale)

    @property
    def device_resident(self) -> bool:
        return True

    def fetch_device(self, row_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Pure tensor lookup on `self.weight.device` (zero host sync, CUDA-graph-capturable)."""
        idx = row_ids if row_ids.device == self.weight.device else row_ids.to(self.weight.device)
        rows = self.weight.index_select(0, idx.reshape(-1)).view(*idx.shape, self.row_dim)
        if self.is_fp8:
            rows = rows.float()
            if self.scale is not None:
                rows = rows * self.scale
        if rows.dtype != dtype:
            rows = rows.to(dtype)
        return rows.flatten(-2).contiguous()

    def fetch(self, row_ids, device, dtype: torch.dtype) -> torch.Tensor:
        """`row_ids` `[M, H]` int64/list -> embeddings `[M, H * row_dim]` in `dtype` on `device`."""
        idx = row_ids if (torch.is_tensor(row_ids) and row_ids.dtype == torch.long) else torch.as_tensor(
            row_ids, dtype=torch.long, device=self.weight.device
        )
        out = self.fetch_device(idx, dtype)
        return out if out.device == torch.device(device) else out.to(device=device)

    def resident_files(self) -> list[str]:
        return []

    def resident_bytes(self) -> int:
        return 0

    def close(self) -> None:
        pass


_ST_DTYPE_INFO = {
    "F8_E4M3": (1, "fp8"),
    "BF16": (2, "bf16"),
    "F16": (2, "fp16"),
    "F32": (4, "fp32"),
}


class _HotRowCache:
    """Thread-safe CLOCK-evicting cache of raw row byte slices for `cold` PLE reads."""

    def __init__(self, capacity_rows: int, row_bytes: int):
        self.cap = max(1024, int(capacity_rows))
        self.row_bytes = int(row_bytes)
        self.buf = np.empty((self.cap, self.row_bytes), dtype=np.uint8)
        self.keys = np.full(self.cap, -1, dtype=np.int64)
        self.ref = np.zeros(self.cap, dtype=np.uint8)
        self.index: dict[int, int] = {}
        self.hand = 0
        self.lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get_many(self, rids: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """Return `(out_bytes [N, row_bytes], miss_positions)`."""
        n = int(rids.shape[0])
        out = np.empty((n, self.row_bytes), dtype=np.uint8)
        misses: list[int] = []
        with self.lock:
            idx_map = self.index
            for i in range(n):
                rid = int(rids[i])
                slot = idx_map.get(rid)
                if slot is not None:
                    out[i] = self.buf[slot]
                    self.ref[slot] = 1
                    self.hits += 1
                else:
                    misses.append(i)
                    self.misses += 1
        return out, misses

    def put_many(self, rids: list[int], rows: list[bytes]) -> None:
        with self.lock:
            idx_map = self.index
            cap = self.cap
            hand = self.hand
            for rid, raw in zip(rids, rows):
                if rid in idx_map:
                    slot = idx_map[rid]
                    self.ref[slot] = 1
                    continue
                while self.ref[hand]:
                    self.ref[hand] = 0
                    hand = (hand + 1) % cap
                old = int(self.keys[hand])
                if old >= 0:
                    idx_map.pop(old, None)
                self.keys[hand] = rid
                self.buf[hand] = np.frombuffer(raw, dtype=np.uint8)
                self.ref[hand] = 1
                idx_map[rid] = hand
                hand = (hand + 1) % cap
            self.hand = hand


class ShardedSafetensorsNGramTable:
    """Zero-copy mmap (`warm`) or `pread` + CLOCK cache (`cold`) reader over sharded safetensors PLE weights.

    Supports both FP8 E4M3 (`F8_E4M3` + scalar `weight_scale`) and BF16/FP16/FP32 shards.
    """

    def __init__(
        self,
        shards: list[tuple[str, str]],
        weight_scale: float | None = None,
        mode: str | None = None,
        cache_gb: float | None = None,
    ):
        """`shards`: ordered list of `(safetensors_file_path, tensor_key)` for `shard_0 .. shard_{S-1}`."""
        if not shards:
            raise ValueError("ShardedSafetensorsNGramTable requires at least one shard")
        self.mode = (mode or _S.get("QWEN4_PLE_MODE", "warm") or "warm").strip().lower()
        if self.mode not in ("warm", "cold"):
            self.mode = "warm"
        self.scale = None if weight_scale is None else float(weight_scale)

        # Parse safetensors headers once per unique file.
        file_headers: dict[str, tuple[int, dict]] = {}
        file_list: list[str] = []
        file_to_idx: dict[str, int] = {}
        for fpath, _ in shards:
            if fpath not in file_to_idx:
                file_to_idx[fpath] = len(file_list)
                file_list.append(fpath)
                with open(fpath, "rb") as fh:
                    hlen, hdr = _read_safetensors_header(fh, fpath)
                file_headers[fpath] = (8 + hlen, hdr)

        self.files = file_list
        self._fds: list[int] = []
        self._mmaps: list[mmap.mmap | None] = []
        self._views: list[np.ndarray | None] = []
        for fpath in file_list:
            fd = os.open(fpath, os.O_RDONLY)
            self._fds.append(fd)
            if self.mode == "warm":
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                self._mmaps.append(mm)
                self._views.append(np.frombuffer(mm, dtype=np.uint8))
            else:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                self._mmaps.append(None)
                self._views.append(None)

        # Build shard descriptors: (file_idx, data_byte_offset, n_rows)
        self._shard_meta: list[tuple[int, int, int]] = []
        self._shard_starts: list[int] = []
        self._shard_arrays: list[np.ndarray | None] = []
        total = 0
        row_dim: int | None = None
        kind: str | None = None
        elem_bytes: int | None = None

        for fpath, tkey in shards:
            fidx = file_to_idx[fpath]
            data_base, hdr = file_headers[fpath]
            info = hdr[tkey]
            st_dtype = info["dtype"]
            if st_dtype not in _ST_DTYPE_INFO:
                raise ValueError(f"unsupported PLE shard dtype {st_dtype!r} in {tkey}")
            eb, kd = _ST_DTYPE_INFO[st_dtype]
            shape = info["shape"]
            if len(shape) != 2:
                raise ValueError(f"expected 2D PLE shard tensor, got {shape} for {tkey}")
            nrows, rdim = int(shape[0]), int(shape[1])
            if row_dim is None:
                row_dim, kind, elem_bytes = rdim, kd, eb
            elif row_dim != rdim or kind != kd:
                raise ValueError(f"inconsistent PLE shard {tkey}: ({rdim}, {kd}) != ({row_dim}, {kind})")
            off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            byte_off = data_base + off0
            expected_bytes = nrows * rdim * eb
            if (off1 - off0) != expected_bytes:
                raise ValueError(f"PLE shard {tkey} byte length {off1 - off0} != {expected_bytes}")
            self._shard_starts.append(total)
            self._shard_meta.append((fidx, byte_off, nrows))
            if self.mode == "warm":
                view = self._views[fidx]
                assert view is not None
                arr = view[byte_off:byte_off + expected_bytes].reshape(nrows, rdim * eb)
                self._shard_arrays.append(arr)
            else:
                self._shard_arrays.append(None)
            total += nrows

        assert row_dim is not None and kind is not None and elem_bytes is not None
        self.row_dim = row_dim
        self.kind = kind
        self.elem_bytes = elem_bytes
        self.row_bytes = row_dim * elem_bytes
        self.total_rows = total
        # Fast O(1) division when all non-final shards share identical row count.
        counts = [m[2] for m in self._shard_meta]
        self._uniform_rows = counts[0] if (len(counts) == 1 or len(set(counts[:-1])) == 1 and counts[-1] <= counts[0]) else 0

        self._cache: _HotRowCache | None = None
        if self.mode == "cold":
            gb = float(cache_gb if cache_gb is not None else (_S.get("QWEN4_PLE_CACHE_GB", "2") or "2"))
            cap_rows = max(1024, int((gb * (1 << 30)) // max(1, self.row_bytes)))
            self._cache = _HotRowCache(cap_rows, self.row_bytes)
        self._pool: ThreadPoolExecutor | None = None

    def _locate(self, rid: int) -> tuple[int, int]:
        if rid < 0 or rid >= self.total_rows:
            raise IndexError(f"PLE row id {rid} out of range 0..{self.total_rows - 1}")
        if self._uniform_rows > 0:
            sidx = rid // self._uniform_rows
            local = rid - sidx * self._uniform_rows
            return sidx, local
        sidx = bisect.bisect_right(self._shard_starts, rid) - 1
        return sidx, rid - self._shard_starts[sidx]

    def _read_raw(self, flat_ids: np.ndarray) -> np.ndarray:
        n = int(flat_ids.shape[0])
        if self.mode == "warm":
            out = np.empty((n, self.row_bytes), dtype=np.uint8)
            uni = self._uniform_rows
            arrs = self._shard_arrays
            if uni > 0:
                sids = flat_ids // uni
                locs = flat_ids - sids * uni
                # Vectorized per unique shard when large; direct loop for tiny decode batches (<= 256 rows).
                if n <= 256:
                    for i in range(n):
                        out[i] = arrs[int(sids[i])][int(locs[i])]
                else:
                    order = np.argsort(sids, kind="mergesort")
                    ss = sids[order]
                    cuts = np.flatnonzero(np.diff(ss)) + 1
                    starts = np.concatenate(([0], cuts))
                    ends = np.concatenate((cuts, [n]))
                    for a, b in zip(starts.tolist(), ends.tolist()):
                        si = int(ss[a])
                        pos = order[a:b]
                        out[pos] = arrs[si][locs[pos]]
            else:
                for i in range(n):
                    si, loc = self._locate(int(flat_ids[i]))
                    out[i] = arrs[si][loc]
            return out

        # Cold mode: CLOCK cache + pread
        assert self._cache is not None
        out, misses = self._cache.get_many(flat_ids)
        if not misses:
            return out
        rb = self.row_bytes
        miss_rids: list[int] = []
        miss_raw: list[bytes] = []
        for pos in misses:
            rid = int(flat_ids[pos])
            si, loc = self._locate(rid)
            fidx, byte_off, _ = self._shard_meta[si]
            raw = os.pread(self._fds[fidx], rb, byte_off + loc * rb)
            out[pos] = np.frombuffer(raw, dtype=np.uint8)
            miss_rids.append(rid)
            miss_raw.append(raw)
        self._cache.put_many(miss_rids, miss_raw)
        return out

    def _bytes_to_tensor(self, raw_u8: np.ndarray, shape_prefix: tuple[int, ...], device, dtype: torch.dtype) -> torch.Tensor:
        t_u8 = torch.from_numpy(raw_u8)
        if self.kind == "fp8":
            t = t_u8.view(torch.float8_e4m3fn).to(device=device, non_blocking=False)
            tf = t.float()
            if self.scale is not None:
                tf = tf * self.scale
            out = tf.to(dtype)
        elif self.kind == "bf16":
            out = t_u8.view(torch.bfloat16).to(device=device, dtype=dtype)
        elif self.kind == "fp16":
            out = t_u8.view(torch.float16).to(device=device, dtype=dtype)
        else:
            out = t_u8.view(torch.float32).to(device=device, dtype=dtype)
        return out.view(*shape_prefix, self.row_dim).flatten(-2).contiguous()

    def fetch(self, row_ids, device, dtype: torch.dtype) -> torch.Tensor:
        """`row_ids` `[M, H]` -> embeddings `[M, H * row_dim]` in `dtype` on `device`."""
        arr = row_ids.detach().cpu().numpy() if torch.is_tensor(row_ids) else np.asarray(row_ids, dtype=np.int64)
        arr = np.asarray(arr, dtype=np.int64)
        raw_u8 = self._read_raw(arr.reshape(-1))
        return self._bytes_to_tensor(raw_u8, arr.shape, device, dtype)

    def resident_files(self) -> list[str]:
        return list(self.files) if self.mode == "warm" else []

    def resident_bytes(self) -> int:
        if self.mode == "warm":
            return int(self.total_rows * self.row_bytes)
        if self._cache is not None:
            return int(self._cache.buf.nbytes)
        return 0

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        for mm in self._mmaps:
            if mm is not None:
                try:
                    mm.close()
                except Exception:  # noqa: BLE001
                    pass
        self._mmaps.clear()
        self._views.clear()
        self._shard_arrays.clear()
        for fd in self._fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __del__(self) -> None:
        self.close()


# ------------------------------------------------------------------ EXL3-K trellis PLE decoder (general row_dim)
def mul1_codebook(device=None) -> torch.Tensor:
    """All 65,536 ExLlamaV3 `mul1` codebook values (fp16)."""
    s = torch.arange(65536, dtype=torch.int64, device=device)
    prod = (s * _MUL1) & 0xFFFFFFFF
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    k_inv = torch.tensor([0x1EEE], dtype=torch.int16).view(torch.float16).float().item()
    k_bias = torch.tensor([0xC931 - 0x10000], dtype=torch.int16).view(torch.float16).float().item()
    return ((1024 + bsum).float() * k_inv + k_bias).to(torch.float16)


_RING_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _ring_src(row_dim: int, K: int, device) -> torch.Tensor:
    key = (int(row_dim), int(K), str(device))
    got = _RING_CACHE.get(key)
    if got is None:
        i = torch.arange(row_dim).view(-1, 1)
        m = torch.arange(16).view(1, -1)
        got = (((i - m // K) % row_dim) * K + m % K).to(device)
        _RING_CACHE[key] = got
    return got


def decode_exl3_ngram_rows(
    packed_i16: torch.Tensor,
    K: int,
    row_dim: int,
    head_bias: torch.Tensor | None,
    codebook: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Decode EXL3 tail-biting trellis PLE rows `[M, H, 1 + row_dim*K//16]` int16 -> `[M, H * row_dim]`."""
    M, H, W = packed_i16.shape
    ring_words = (row_dim * K) // 16
    if W != 1 + ring_words:
        raise ValueError(f"expected {1 + ring_words} int16 words per row for row_dim={row_dim}, K={K}, got {W}")
    scales = packed_i16[..., 0].view(torch.float16).float()  # [M, H]
    ring = packed_i16[..., 1:].to(torch.int32) & 0xFFFF  # [M, H, ring_words]
    # Unpack ring bits [M, H, row_dim * K]
    bits = ((ring.unsqueeze(-1) >> torch.arange(16, device=packed_i16.device, dtype=torch.int32)) & 1).reshape(
        M, H, ring_words * 16
    )
    src = _ring_src(row_dim, K, packed_i16.device)  # [row_dim, 16]
    # Gather 16-bit trellis state per element
    st_bits = bits[:, :, src]  # [M, H, row_dim, 16]
    shifts = torch.arange(16, device=packed_i16.device, dtype=torch.int32)
    states = (st_bits << shifts).sum(dim=-1)  # [M, H, row_dim]
    vals = codebook[states.long()].float() * scales.unsqueeze(-1)
    if head_bias is not None:
        vals = vals + head_bias.to(device=vals.device, dtype=torch.float32).unsqueeze(0)
    return vals.to(dtype).flatten(-2).contiguous()


class EXL3NGramTable:
    """Reader + trellis decoder for `ngram_embedding.safetensors` (`exl3_ngram_trellis`, `row_dim=128`, `K=4`)."""

    def __init__(self, path: str, K: int, row_dim: int, n_heads: int, tensor_key: str, bias_key: str | None = None):
        self.path = path
        self.K = int(K)
        self.row_dim = int(row_dim)
        self.n_heads = int(n_heads)
        self.words_per_row = 1 + (self.row_dim * self.K) // 16
        self.row_bytes = self.words_per_row * 2

        with open(path, "rb") as fh:
            hlen, hdr = _read_safetensors_header(fh, path)
        data_base = 8 + hlen
        info = hdr[tensor_key]
        self.total_rows = int(info["shape"][0])
        if int(info["shape"][1]) != self.words_per_row:
            raise ValueError(f"{tensor_key} width {info['shape'][1]} != {self.words_per_row}")
        self._byte_off = data_base + int(info["data_offsets"][0])
        self._fd = os.open(path, os.O_RDONLY)
        self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_READ)
        self._arr = np.frombuffer(
            self._mm,
            dtype=np.int16,
            count=self.total_rows * self.words_per_row,
            offset=self._byte_off,
        ).reshape(self.total_rows, self.words_per_row)

        self.head_bias: torch.Tensor | None = None
        if bias_key and bias_key in hdr:
            from safetensors import safe_open
            with safe_open(path, framework="pt", device="cpu") as f:
                self.head_bias = f.get_tensor(bias_key).float().contiguous()
        self._codebooks: dict[str, torch.Tensor] = {}

    def _cb(self, device) -> torch.Tensor:
        k = str(device)
        cb = self._codebooks.get(k)
        if cb is None:
            cb = self._codebooks[k] = mul1_codebook(device)
        return cb

    def fetch(self, row_ids, device, dtype: torch.dtype) -> torch.Tensor:
        arr = row_ids.detach().cpu().numpy() if torch.is_tensor(row_ids) else np.asarray(row_ids, dtype=np.int64)
        arr = np.asarray(arr, dtype=np.int64)
        packed = torch.from_numpy(self._arr[arr].copy()).to(device=device)
        return decode_exl3_ngram_rows(packed, self.K, self.row_dim, self.head_bias, self._cb(device), dtype=dtype)

    def resident_files(self) -> list[str]:
        return [self.path]

    def resident_bytes(self) -> int:
        return int(self.total_rows * self.row_bytes)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except Exception:  # noqa: BLE001
                pass
            self._mm = None
        if getattr(self, "_fd", None) is not None and self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __del__(self) -> None:
        self.close()
