"""Fast sequential streaming weight loader for NemoChonk (native MXFP4/MXFP8/BF16 & EXL3-SC packs).

Reads safetensors shards in strict ascending byte-offset order via `readinto` + `posix_fadvise(FADV_DONTNEED)`,
eliminating 57,344 individual CUDA allocations and preventing Linux page-cache thrashing on unified-memory GPUs:
  1. Mistral consolidated checkpoints (`consolidated.safetensors.index.json` / `consolidated.safetensors`):
     - Maps `layers.<sublayer>.*` to decoder blocks `0..39` via `cfg.sublayer_blocks`.
     - Streams all 57,344 MXFP4 expert slices directly into per-block contiguous CPU buffers via `readinto`,
       moving each completed block bank to `device` in 4 bulk transfers (zero 2x RAM spike).
     - Converts BF16 + `qscale_weight` linear layers on-the-fly into `[1, 32]` `MXFP8Weight` (controlled by
       `NEMOCHONK_MXFP8_CONVERT`, default `"1"`).
  2. EXL3-SC hybrid (`H1`/`H2`) and compact (`E3`) packs (`model.safetensors.index.json` or overlay shards):
     - Recognizes EXL3 trellis triples (`*.trellis`, `*.suh`, `*.svh`) as `EXL3Block` transparently alongside
       native `MXFP4MoEBank`, `MXFP8Weight`, and `BF16` tensors.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from safetensors import safe_open

from engine.methods.formats.mxfp4 import MXFP4MoEBank
from engine.methods.formats.mxfp8 import MXFP8Weight, quantize_weight_to_mxfp8
from engine.models.nemochonk.config import NemoChonkConfig, load_nemochonk_config
from engine.settings import SETTINGS as _S

_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$")

DENSE_SPLITS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "ops",
    "nemochonk-dense-splits.json",
)
OTHER_SPLITS = ("fn-dense-splits.json", "lfm25-dense-splits.json", "flint-dense-splits.json", "hy4-dense-splits.json")
_APPLIED_SPLITS: set[tuple[int, int, int]] = set()


def apply_splits(path: str = DENSE_SPLITS) -> int:
    """Apply measured GB10 `DENSE_SPLIT` entries without touching shapes owned by other families."""
    if not os.path.isfile(path):
        return 0
    from tools import fn_kernels as FK

    taken: set[str] = set()
    for name in OTHER_SPLITS:
        f = os.path.join(os.path.dirname(path), name)
        if os.path.isfile(f):
            taken |= {k for k in json.load(open(f)) if not k.startswith("_")}
    n = 0
    for k, v in json.load(open(path)).items():
        if k.startswith("_") or k in taken:
            continue
        key = tuple(int(x) for x in k.split("x"))
        if key in FK.DENSE_SPLIT and key not in _APPLIED_SPLITS:
            continue
        FK.DENSE_SPLIT[key] = (int(v["S"]), int(v["warps"]))
        _APPLIED_SPLITS.add(key)
        n += 1
    return n
_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)

_ST_DTYPE = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
}


@dataclass
class LoadedNemoChonk:
    """Loaded text-backbone weights organized by decoder block `0..39`, plus optional MTP weights."""

    embed: torch.Tensor
    norm: torch.Tensor
    readout_logit: torch.Tensor
    head: object  # BF16 tensor or EXL3Block
    blocks: list[dict] = field(default_factory=list)
    mtp: dict | None = None
    draft_head: tuple | None = None
    notes: dict = field(default_factory=dict)

    def tensors(self):
        """Yield every underlying tensor/weight object for `weights_bytes` accounting."""
        yield self.embed
        yield self.norm
        yield self.readout_logit
        yield self.head
        for blk in self.blocks:
            for v in blk.values():
                if isinstance(v, (list, tuple)):
                    yield from v
                elif v is not None:
                    yield v
        if self.mtp:
            for v in self.mtp.values():
                if isinstance(v, (list, tuple)):
                    yield from v
                elif v is not None:
                    yield v
        if self.draft_head is not None:
            yield self.draft_head[0]
            yield self.draft_head[1]


def _resolve_weight_map(path: str) -> tuple[dict[str, str], list[str]]:
    """Find shard index (`consolidated.safetensors.index.json` or `model.safetensors.index.json` or single file)."""
    for idx_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        idx_path = os.path.join(path, idx_name)
        if os.path.isfile(idx_path):
            with open(idx_path) as f:
                wm = json.load(f)["weight_map"]
            shards = sorted(set(wm.values()))
            return wm, shards
    for single in ("consolidated.safetensors", "model.safetensors"):
        p = os.path.join(path, single)
        if os.path.isfile(p):
            with safe_open(p, framework="pt", device="cpu") as sf:
                keys = list(sf.keys())
            return {k: single for k in keys}, [single]
    raise FileNotFoundError(f"No safetensors index or weights found in {path}")


def _maybe_fuse_qkv_mxfp8(wq, wk, wv):
    """Fuse 3 projections (`[Nq, K]`, `[Nk, K]`, `[Nv, K]`) along dim 0 when all share MXFP8, BF16, or EXL3 rate."""
    if isinstance(wq, MXFP8Weight) and isinstance(wk, MXFP8Weight) and isinstance(wv, MXFP8Weight):
        w = torch.cat((wq.weight, wk.weight, wv.weight), dim=0).contiguous()
        sc = torch.cat((wq.scale_inv, wk.scale_inv, wv.scale_inv), dim=0).contiguous()
        return MXFP8Weight(w, sc)
    if torch.is_tensor(wq) and torch.is_tensor(wk) and torch.is_tensor(wv):
        return torch.cat((wq, wk, wv), dim=0).contiguous()
    return _maybe_fuse_linear_list([wq, wk, wv])


def _maybe_fuse_linear_list(items: list):
    """Fuse contiguous compatible projections: plain BF16 via `cat`, or adjacent same-rate EXL3 via `EXL3Block.group` (<=3)."""
    if all(torch.is_tensor(x) and x.dtype == items[0].dtype for x in items):
        return torch.cat(items, dim=0).contiguous()
    # Group maximal contiguous runs of <=3 EXL3Blocks sharing `(kb, K)` while preserving exact column order
    out = []
    i = 0
    n = len(items)
    while i < n:
        cur = items[i]
        if type(cur).__name__ == "EXL3Block":
            run = [cur]
            j = i + 1
            while j < n and len(run) < 3 and type(items[j]).__name__ == "EXL3Block" and items[j].kb == cur.kb and items[j].K == cur.K:
                run.append(items[j])
                j += 1
            if len(run) > 1:
                from tools.exl3_linear import EXL3Block

                out.append(EXL3Block.group(run, [f"p{k}" for k in range(len(run))]))
            else:
                out.append(cur)
            i = j
        else:
            out.append(cur)
            i += 1
    return out[0] if len(out) == 1 else out


def _pack_exl3_if_present(store: dict, prefix: str, *, out_fp32: bool = False):
    """Build an `EXL3Block` if `prefix.trellis` exists in `store`, removing raw parts."""
    tk = f"{prefix}.trellis"
    if tk not in store:
        return None
    from tools.exl3_linear import EXL3Block

    t = store.pop(tk)
    suh = store.pop(f"{prefix}.suh")
    svh = store.pop(f"{prefix}.svh")
    store.pop(f"{prefix}.mcg", None)
    store.pop(f"{prefix}.mul1", None)
    return EXL3Block(t, suh, svh, out_fp32=out_fp32)


def _extract_linear(store: dict, prefix: str, *, mxfp8_convert: bool, out_fp32: bool = False, device="cuda"):
    """Extract one linear weight from `store`: EXL3Block, MXFP8Weight (if qscale_weight present), or BF16 tensor."""
    ex = _pack_exl3_if_present(store, prefix, out_fp32=out_fp32)
    if ex is not None:
        return ex
    w = store.pop(f"{prefix}.weight")
    qs = store.pop(f"{prefix}.qscale_weight", None)
    if qs is not None and mxfp8_convert:
        qw, e8m0 = quantize_weight_to_mxfp8(w, qs)
        return MXFP8Weight(qw, e8m0)
    return w


def _fadvise(fd: int, offset: int, length: int, advice: int) -> None:
    fn = getattr(os, "posix_fadvise", None)
    if fn is not None:
        try:
            fn(fd, offset, length, advice)
        except OSError:
            pass


def _remaining_bytes(f) -> int:
    return os.fstat(f.fileno()).st_size - f.tell()


def _read_bounded(f, n: int, what: str) -> bytes:
    if n < 0 or n > _remaining_bytes(f):
        raise ValueError(f"{what} length {n} exceeds the remaining shard bytes")
    data = f.read(n)
    if len(data) != n:
        raise EOFError(f"Unexpected EOF reading {what} ({len(data)}/{n} bytes)")
    return data


def _read_safetensors_header(f, path: str) -> tuple[int, dict]:
    raw = _read_bounded(f, 8, f"{path} header length")
    hdr_len = struct.unpack("<Q", raw)[0]
    hdr_raw = _read_bounded(f, hdr_len, f"{path} header")
    return hdr_len, json.loads(hdr_raw)


def _read_exact_into(f, dst_u8: memoryview) -> None:
    n = len(dst_u8)
    if n > _remaining_bytes(f):
        raise EOFError(f"Unexpected EOF reading safetensors shard ({_remaining_bytes(f)}/{n} bytes)")
    pos = 0
    while pos < n:
        r = f.readinto(dst_u8[pos:])
        if not r:
            raise EOFError(f"Unexpected EOF reading safetensors shard ({pos}/{n} bytes)")
        pos += r


def _tensor_from_bytes(f, nbytes: int, shape: list[int], dtype: torch.dtype) -> torch.Tensor:
    dims = tuple(int(d) for d in shape)
    if nbytes < 0 or any(d < 0 for d in dims):
        raise ValueError(f"Invalid safetensors tensor byte count {nbytes} or shape {shape}")
    element_size = torch.empty(0, dtype=dtype).element_size()
    expected = math.prod(dims) * element_size
    if nbytes != expected:
        raise ValueError(f"Safetensors tensor byte count {nbytes} != shape {shape} * dtype size {element_size}")
    if nbytes > _remaining_bytes(f):
        raise ValueError(f"Safetensors tensor needs {nbytes} bytes, only {_remaining_bytes(f)} remain")
    buf = torch.empty(nbytes, dtype=torch.uint8)
    _read_exact_into(f, memoryview(buf.numpy()))
    return buf.view(dtype).reshape(dims)


def _load_exl3_overlays(overlay_spec: str, cfg: NemoChonkConfig, dev: torch.device, log=print):
    """Load optional comma-separated EXL3 overlay `.safetensors` files into `(ov_top, ov_blocks, replaced_prefixes)`."""
    ov_top: dict[str, torch.Tensor] = {}
    ov_blocks: list[dict[str, torch.Tensor]] = [{} for _ in range(cfg.num_hidden_layers)]
    replaced: set[str] = set()
    if not overlay_spec:
        return ov_top, ov_blocks, replaced
    paths = [os.path.expanduser(p.strip()) for p in overlay_spec.split(",") if p.strip()]
    for ov_path in paths:
        if not os.path.isfile(ov_path):
            raise FileNotFoundError(f"NEMOCHONK_EXL3 overlay not found: {ov_path}")
        t0 = time.time()
        n_t = 0
        with safe_open(ov_path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.endswith(".trellis"):
                    replaced.add(k[: -len(".trellis")])
                t = sf.get_tensor(k)
                if k.endswith((".mul1", ".mcg")):
                    # Scalar metadata stays on CPU
                    t_dev = t
                else:
                    t_dev = t.to(dev)
                m = _LAYER_RE.match(k)
                if m is not None:
                    bi = cfg.sublayer_blocks[int(m.group(1))]
                    ov_blocks[bi][m.group(2)] = t_dev
                else:
                    ov_top[k] = t_dev
                n_t += 1
        if log is not None:
            log(f"[nemochonk] loaded EXL3 overlay {os.path.basename(ov_path)} ({len(replaced)} projections, {n_t} tensors) in {time.time() - t0:.1f}s")
    return ov_top, ov_blocks, replaced


def _load_exl3_expert_banks(manifest_path: str, cfg: NemoChonkConfig, dev: torch.device, log=print):
    """Load optional per-layer EXL3 `Relu2Bank` routed-expert pack from a JSON manifest.

    Returns `(banks_by_block_idx, replaced_block_indices)` so base MXFP4 shards for those layers are skipped.
    """
    if not manifest_path:
        return {}, set()
    mp = os.path.expanduser(manifest_path)
    if not os.path.isfile(mp):
        raise FileNotFoundError(f"NEMOCHONK_EXL3_EXPERTS manifest not found: {mp}")
    from tools.exl3_linear import MUL1
    from tools.exl3_relu2 import Relu2Bank

    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(mp))
    with open(mp) as f:
        man = json.load(f)
    banks: dict[int, Relu2Bank] = {}
    tot_bytes = 0
    rates: dict[float, int] = {}
    for bi_str, info in sorted(man.get("layers", {}).items(), key=lambda kv: int(kv[0])):
        bi = int(bi_str)
        sh_path = info["file"]
        if not os.path.isabs(sh_path):
            sh_path = os.path.join(base_dir, sh_path)
        if not os.path.isfile(sh_path):
            raise FileNotFoundError(f"EXL3 expert shard for block {bi} not found: {sh_path}")
        tensors: dict[str, torch.Tensor] = {}
        with open(sh_path, "rb") as sf_f:
            fd = sf_f.fileno()
            _fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_SEQUENTIAL", 2))
            hdr_len, hdr = _read_safetensors_header(sf_f, sh_path)
            data_base = 8 + hdr_len
            want = [k for k in ("mul1", "up.trellis", "up.suh", "up.svh", "dn.trellis", "dn.suh", "dn.svh") if k in hdr]
            ordered = sorted(want, key=lambda k: hdr[k]["data_offsets"][0])
            cur_pos = data_base
            for k in ordered:
                meta = hdr[k]
                start, end = meta["data_offsets"]
                abs_start = data_base + start
                if abs_start != cur_pos:
                    sf_f.seek(abs_start)
                    cur_pos = abs_start
                nbytes = end - start
                t = _tensor_from_bytes(sf_f, nbytes, meta["shape"], _ST_DTYPE[meta["dtype"]])
                cur_pos += nbytes
                tensors[k] = t if k == "mul1" else t.to(dev)
            _fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
        if "mul1" in tensors:
            mval = int(tensors["mul1"].item())
            if (mval & 0xFFFFFFFF) != MUL1:
                raise ValueError(f"EXL3 expert shard {sh_path}: mul1={hex(mval)} != {hex(MUL1)}")
        up_tr, up_suh, up_svh = tensors["up.trellis"], tensors["up.suh"], tensors["up.svh"]
        dn_tr, dn_suh, dn_svh = tensors["dn.trellis"], tensors["dn.suh"], tensors["dn.svh"]
        bank = Relu2Bank.from_slabs(
            up_tr, up_suh, up_svh, dn_tr, dn_suh, dn_svh,
            activation="clamped_relu2",
            clamp_scale=cfg.activation_clamp_scale,
            out_f32=True,
        )
        banks[bi] = bank
        tot_bytes += bank.nbytes
        r = float(info.get("rate", 0.0))
        rates[r] = rates.get(r, 0) + 1
    if log is not None:
        rate_str = ", ".join(f"{cnt}x{r:.1f}b" for r, cnt in sorted(rates.items(), reverse=True))
        log(f"[nemochonk] loaded {len(banks)} EXL3 Relu2Bank layers ({rate_str}, {tot_bytes / (1 << 30):.2f} GiB) in {time.time() - t0:.1f}s")
    return banks, set(banks.keys())


def _resolve_knob_or_bundle(model_dir: str, raw_val: str | None, candidates: tuple[str, ...]) -> str:
    """Resolve an optional pack asset from its knob value, or auto-detect a bundled file inside `model_dir`."""
    val = (raw_val or "").strip()
    if val.lower() in ("0", "off", "none"):
        return ""
    if val:
        return val
    if model_dir and os.path.isdir(model_dir):
        for rel in candidates:
            p = os.path.join(model_dir, rel)
            if os.path.isfile(p):
                return p
    return ""


def resolve_pack_paths(path: str) -> tuple[str, str, str, str]:
    """Return `(exl3_overlay, lm_head, exl3_experts, draft_head)` paths from knobs or standalone pack files."""
    return (
        _resolve_knob_or_bundle(
            path, _S.get("NEMOCHONK_EXL3"), ("exl3_h2_full.safetensors", "exl3_h1_full.safetensors", "exl3_overlay.safetensors")
        ),
        _resolve_knob_or_bundle(path, _S.get("NEMOCHONK_LM_HEAD"), ("lm_head_5b.safetensors", "lm_head_exl3.safetensors")),
        _resolve_knob_or_bundle(path, _S.get("NEMOCHONK_EXL3_EXPERTS"), ("experts_exl3/pack.json",)),
        _resolve_knob_or_bundle(path, _S.get("NEMOCHONK_DRAFT_HEAD"), ("draft_head_48k.safetensors", "draft_head_32k.safetensors")),
    )


def load_nemochonk_weights(
    path: str,
    device: str = "cuda",
    log=print,
    *,
    cfg: NemoChonkConfig | None = None,
) -> tuple[NemoChonkConfig, LoadedNemoChonk, dict]:
    """Load NemoChonk text backbone (+ optional MTP layer & EXL3 overlays) via sequential `readinto` + `FADV_DONTNEED`."""
    t0 = time.time()
    cfg = cfg or load_nemochonk_config(path)
    dev = torch.device(device)
    mxfp8_convert = _S.get("NEMOCHONK_MXFP8_CONVERT") != "0"
    want_mtp = _S.get("NEMOCHONK_MTP") != "0" and bool(cfg.mtp)
    exl3_spec, lm_head_path, exl3_exp_spec, dh_path = resolve_pack_paths(path)
    if exl3_spec:
        n_sp = apply_splits()
        if log is not None and n_sp:
            log(f"[nemochonk] applied {n_sp} measured EXL3 dense splits from {os.path.basename(DENSE_SPLITS)}")

    ov_top, ov_blocks, replaced_prefixes = _load_exl3_overlays(exl3_spec, cfg, dev, log=log)

    # Optional standalone EXL3 lm_head override (e.g. 5b output head swap on top of H2 overlay)
    if lm_head_path:
        lh_p = os.path.expanduser(lm_head_path)
        if not os.path.isfile(lh_p):
            raise FileNotFoundError(f"NEMOCHONK_LM_HEAD file not found: {lh_p}")
        with safe_open(lh_p, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.endswith(".trellis"):
                    replaced_prefixes.add(k[: -len(".trellis")])
                t = sf.get_tensor(k)
                ov_top[k] = t if k.endswith((".mul1", ".mcg")) else t.to(dev)
        if log is not None:
            log(f"[nemochonk] applied EXL3 lm_head override from {os.path.basename(lh_p)}")

    # Optional EXL3 routed-expert pack (skips those layers' native MXFP4 expert shards during base streaming!)
    exl3_expert_banks, exl3_expert_blocks = _load_exl3_expert_banks(exl3_exp_spec, cfg, dev, log=log)

    wm, shards = _resolve_weight_map(path)
    has_mtp_weights = want_mtp and ("mtp_linear.weight" in wm)
    by_shard: dict[str, list[str]] = {s: [] for s in shards}
    for k, sh in wm.items():
        if k.startswith(_VISION_PREFIXES) or ".image_tokens_fake_quantizer" in k:
            continue
        if k.startswith("mtp_") and not has_mtp_weights:
            continue
        if exl3_expert_blocks and ".experts." in k and k.startswith("layers."):
            m = _LAYER_RE.match(k)
            if m is not None and cfg.sublayer_blocks[int(m.group(1))] in exl3_expert_blocks:
                continue
        # Skip base BF16 weights/qscales superseded by EXL3 overlay
        if replaced_prefixes:
            if k.endswith(".weight") and k[: -len(".weight")] in replaced_prefixes:
                continue
            if k.endswith(".qscale_weight") and k[: -len(".qscale_weight")] in replaced_prefixes:
                continue
        by_shard[sh].append(k)

    E = cfg.moe_num_experts
    L_dim = cfg.moe_expert_latent_dim
    I_exp = cfg.moe_expert_hidden_dim
    expected_per_bank = E * 4

    # Lazy per-block CPU staging for MXFP4 banks (-1 reserved for MTP layer 0 bank)
    cpu_banks: dict[int, dict[str, torch.Tensor]] = {}
    bank_counts: dict[int, int] = {}
    expert_banks: dict[int, object] = dict(exl3_expert_banks)

    def _get_cpu_bank(bi: int) -> dict[str, torch.Tensor]:
        b = cpu_banks.get(bi)
        if b is None:
            b = {
                "w1_w": torch.empty((E, I_exp, L_dim // 2), dtype=torch.uint8),
                "w1_s": torch.empty((E, I_exp, L_dim // 32), dtype=torch.uint8),
                "w2_w": torch.empty((E, L_dim, I_exp // 2), dtype=torch.uint8),
                "w2_s": torch.empty((E, L_dim, I_exp // 32), dtype=torch.uint8),
            }
            cpu_banks[bi] = b
            bank_counts[bi] = 0
        return b

    def _finalize_bank(bi: int) -> None:
        b = cpu_banks.pop(bi)
        expert_banks[bi] = MXFP4MoEBank(
            w1=b["w1_w"].to(dev),
            w1_scale=b["w1_s"].to(dev),
            w2=b["w2_w"].to(dev),
            w2_scale=b["w2_s"].to(dev),
            E=E,
            gated=False,
            activation="clamped_relu2",
            clamp_scale=cfg.activation_clamp_scale,
        )

    raw_top: dict[str, torch.Tensor] = dict(ov_top)
    raw_blocks: list[dict[str, torch.Tensor]] = [dict(b) for b in ov_blocks]
    raw_mtp: dict[str, torch.Tensor] = {}
    mxfp4_loaded = 0
    non_expert_loaded = 0
    evict_stride = 512 << 20  # evict Linux page cache every 512 MiB read

    for sh_idx, sh in enumerate(shards):
        keys = by_shard[sh]
        if not keys:
            continue
        sh_t0 = time.time()
        sh_path = os.path.join(path, sh)
        with open(sh_path, "rb") as f:
            fd = f.fileno()
            _fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_SEQUENTIAL", 2))
            hdr_len, header = _read_safetensors_header(f, sh_path)
            data_base = 8 + hdr_len
            # Strict ascending byte-offset order -> pure sequential disk streaming!
            ordered = sorted(keys, key=lambda k: header[k]["data_offsets"][0])
            last_evict = 0
            cur_pos = data_base
            for k in ordered:
                meta = header[k]
                start, end = meta["data_offsets"]
                abs_start = data_base + start
                nbytes = end - start
                if abs_start != cur_pos:
                    f.seek(abs_start)
                    cur_pos = abs_start
                m = _LAYER_RE.match(k)
                if m is not None:
                    sub_idx = int(m.group(1))
                    rest = m.group(2)
                    bi = cfg.sublayer_blocks[sub_idx]
                    em = _EXPERT_RE.match(rest)
                    if em is not None:
                        ex = int(em.group(1))
                        slot_key = ("w1_" if em.group(2) == "w1" else "w2_") + ("w" if em.group(3) == "weight" else "s")
                        b = _get_cpu_bank(bi)
                        dst = b[slot_key][ex]
                        _read_exact_into(f, memoryview(dst.numpy()).cast("B"))
                        cur_pos += nbytes
                        mxfp4_loaded += 1
                        bank_counts[bi] += 1
                        if bank_counts[bi] == expected_per_bank:
                            _finalize_bank(bi)
                        if cur_pos - last_evict >= evict_stride:
                            _fadvise(fd, last_evict, cur_pos - last_evict, getattr(os, "POSIX_FADV_DONTNEED", 4))
                            last_evict = cur_pos
                        continue
                    t = _tensor_from_bytes(f, nbytes, meta["shape"], _ST_DTYPE[meta["dtype"]])
                    cur_pos += nbytes
                    raw_blocks[bi][rest] = t.to(dev)
                    non_expert_loaded += 1
                elif k.startswith("mtp_"):
                    mm = _MTP_LAYER_RE.match(k)
                    if mm is not None:
                        rest = mm.group(2)
                        em = _EXPERT_RE.match(rest)
                        if em is not None:
                            ex = int(em.group(1))
                            slot_key = ("w1_" if em.group(2) == "w1" else "w2_") + ("w" if em.group(3) == "weight" else "s")
                            b = _get_cpu_bank(-1)
                            dst = b[slot_key][ex]
                            _read_exact_into(f, memoryview(dst.numpy()).cast("B"))
                            cur_pos += nbytes
                            mxfp4_loaded += 1
                            bank_counts[-1] += 1
                            if bank_counts[-1] == expected_per_bank:
                                _finalize_bank(-1)
                            if cur_pos - last_evict >= evict_stride:
                                _fadvise(fd, last_evict, cur_pos - last_evict, getattr(os, "POSIX_FADV_DONTNEED", 4))
                                last_evict = cur_pos
                            continue
                        t = _tensor_from_bytes(f, nbytes, meta["shape"], _ST_DTYPE[meta["dtype"]])
                        cur_pos += nbytes
                        raw_mtp[rest] = t.to(dev)
                        non_expert_loaded += 1
                    else:
                        t = _tensor_from_bytes(f, nbytes, meta["shape"], _ST_DTYPE[meta["dtype"]])
                        cur_pos += nbytes
                        raw_mtp[k] = t.to(dev)
                        non_expert_loaded += 1
                else:
                    t = _tensor_from_bytes(f, nbytes, meta["shape"], _ST_DTYPE[meta["dtype"]])
                    cur_pos += nbytes
                    raw_top[k] = t.to(dev)
                    non_expert_loaded += 1
                if cur_pos - last_evict >= evict_stride:
                    _fadvise(fd, last_evict, cur_pos - last_evict, getattr(os, "POSIX_FADV_DONTNEED", 4))
                    last_evict = cur_pos
            _fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
        if log is not None:
            log(
                f"[nemochonk] loaded shard {sh_idx + 1}/{len(shards)} ({sh}) in {time.time() - sh_t0:.1f}s: "
                f"{mxfp4_loaded} expert tensors, {non_expert_loaded} trunk tensors"
            )

    for bi in list(cpu_banks.keys()):
        _finalize_bank(bi)

    # Assemble top-level weights
    embed = raw_top.pop("tok_embeddings.weight", None)
    if embed is None:
        embed = raw_top.pop("mm_embeddings.tok_embeddings.weight")
    norm = raw_top.pop("norm.weight")
    readout_logit = raw_top.pop("wide_residual_readout.read_logit").float().contiguous()
    head = _extract_linear(raw_top, "output", mxfp8_convert=False, out_fp32=cfg.unemb_logits_in_fp32, device=dev)

    # Assemble per-block structured weights
    blocks: list[dict] = []
    n_mxfp8 = 0
    n_exl3 = 0

    def _track(w):
        nonlocal n_mxfp8, n_exl3
        if isinstance(w, MXFP8Weight):
            n_mxfp8 += 1
        elif type(w).__name__ == "EXL3Block":
            n_exl3 += 1
        elif isinstance(w, list):
            for x in w:
                _track(x)
        return w

    for spec in cfg.block_specs:
        bi = spec.block_idx
        rb = raw_blocks[bi]
        blk: dict = {
            "attn_read_logit": rb.pop("attention_connection.reader.read_logit").float().contiguous(),
            "attn_write_logit": rb.pop("attention_connection.writer.write_logit").float().contiguous(),
            "attn_ret_logit": rb.pop("attention_connection.writer.discount.retention_logit").float().contiguous(),
            "attn_norm": rb.pop("attention_norm.weight").contiguous(),
        }
        if spec.is_linear_attention:
            wq = _track(_extract_linear(rb, "attention.wq", mxfp8_convert=mxfp8_convert, device=dev))
            wk = _track(_extract_linear(rb, "attention.wk", mxfp8_convert=mxfp8_convert, device=dev))
            wv = _track(_extract_linear(rb, "attention.wv", mxfp8_convert=mxfp8_convert, device=dev))
            wog = _track(_extract_linear(rb, "attention.wo_gate", mxfp8_convert=mxfp8_convert, device=dev))
            wd = _track(_extract_linear(rb, "attention.w_decay", mxfp8_convert=False, device=dev))
            wb = _track(_extract_linear(rb, "attention.w_beta", mxfp8_convert=False, device=dev))
            wo = _track(_extract_linear(rb, "attention.wo", mxfp8_convert=mxfp8_convert, device=dev))
            qc = rb.pop("attention.q_conv1d.weight")
            kc = rb.pop("attention.k_conv1d.weight")
            vc = rb.pop("attention.v_conv1d.weight")
            blk["gdp_qkv_gate"] = _maybe_fuse_linear_list([wq, wk, wv, wog])
            blk["gdp_decay_beta"] = _maybe_fuse_linear_list([wd, wb])
            blk["gdp_wo"] = wo
            blk["gdp_conv"] = torch.cat((qc, kc, vc), dim=0).contiguous()
            blk["gdp_a_log"] = rb.pop("attention.decay.A_log").float().contiguous()
            blk["gdp_dt_bias"] = rb.pop("attention.decay.dt_bias").float().contiguous()
            blk["gdp_o_norm"] = rb.pop("attention.o_norm.weight").contiguous()
        else:
            wq = _track(_extract_linear(rb, "attention.wq", mxfp8_convert=mxfp8_convert, device=dev))
            wk = _track(_extract_linear(rb, "attention.wk", mxfp8_convert=mxfp8_convert, device=dev))
            wv = _track(_extract_linear(rb, "attention.wv", mxfp8_convert=mxfp8_convert, device=dev))
            wo = _track(_extract_linear(rb, "attention.wo", mxfp8_convert=mxfp8_convert, device=dev))
            blk["smqa_qkv"] = _maybe_fuse_qkv_mxfp8(wq, wk, wv)
            blk["smqa_wo"] = wo
            if spec.has_indexer:
                blk["idx_q_in_w"] = rb.pop("attention.indexer.q_input_norm.weight").contiguous()
                blk["idx_q_in_b"] = rb.pop("attention.indexer.q_input_norm.bias").contiguous()
                blk["idx_wq_b"] = _track(_extract_linear(rb, "attention.indexer.wq_b", mxfp8_convert=mxfp8_convert, device=dev))
                blk["idx_wk"] = _track(_extract_linear(rb, "attention.indexer.wk", mxfp8_convert=False, device=dev))
                blk["idx_weights_proj"] = _track(_extract_linear(rb, "attention.indexer.weights_proj", mxfp8_convert=False, device=dev))
                blk["idx_k_norm_w"] = rb.pop("attention.indexer.k_norm.weight").contiguous()
                blk["idx_k_norm_b"] = rb.pop("attention.indexer.k_norm.bias").contiguous()

        if spec.has_ffn:
            blk["ffn_read_logit"] = rb.pop("ffn_connection.reader.read_logit").float().contiguous()
            blk["ffn_write_logit"] = rb.pop("ffn_connection.writer.write_logit").float().contiguous()
            blk["ffn_ret_logit"] = rb.pop("ffn_connection.writer.discount.retention_logit").float().contiguous()
            blk["ffn_norm"] = rb.pop("ffn_norm.weight").contiguous()
            if spec.is_moe:
                blk["sc_read_logit"] = rb.pop("shortcut_moe_reader.read_logit").float().contiguous()
                blk["sc_norm"] = rb.pop("shortcut_moe_pre_norm.weight").contiguous()
                blk["moe_gate"] = _track(_extract_linear(rb, "gate", mxfp8_convert=False, device=dev))
                blk["moe_router_bias"] = rb.pop("router_biases").float().contiguous()
                blk["moe_down"] = _track(_extract_linear(rb, "routed_expert_down_proj", mxfp8_convert=False, device=dev))
                blk["moe_latent_norm"] = rb.pop("routed_expert_norm.weight").contiguous()
                blk["moe_up"] = _track(_extract_linear(rb, "routed_expert_up_proj", mxfp8_convert=False, device=dev))
                blk["moe_bank"] = expert_banks[bi]
                blk["shared_w1"] = _track(_extract_linear(rb, "shared_experts.w1", mxfp8_convert=mxfp8_convert, device=dev))
                blk["shared_w2"] = _track(_extract_linear(rb, "shared_experts.w2", mxfp8_convert=mxfp8_convert, device=dev))
            else:
                blk["dense_w1"] = _track(_extract_linear(rb, "ffn.ffn.w1", mxfp8_convert=mxfp8_convert, device=dev))
                blk["dense_w2"] = _track(_extract_linear(rb, "ffn.ffn.w2", mxfp8_convert=mxfp8_convert, device=dev))

        blocks.append(blk)

    # Assemble optional sequential MTP weights (layer 0)
    mtp_dict = None
    if has_mtp_weights and -1 in expert_banks:
        rm = raw_mtp
        mwq = _track(_extract_linear(rm, "attention.wq", mxfp8_convert=mxfp8_convert, device=dev))
        mwk = _track(_extract_linear(rm, "attention.wk", mxfp8_convert=mxfp8_convert, device=dev))
        mwv = _track(_extract_linear(rm, "attention.wv", mxfp8_convert=mxfp8_convert, device=dev))
        mtp_dict = {
            "mtp_norm_e": rm.pop("mtp_norm_e.weight").contiguous(),
            "mtp_norm_h": rm.pop("mtp_norm_h.weight").contiguous(),
            "mtp_linear": _track(_extract_linear(rm, "mtp_linear", mxfp8_convert=mxfp8_convert, device=dev)),
            "mtp_norm": rm.pop("mtp_norm.weight").contiguous(),
            "attn_norm": rm.pop("attention_norm.weight").contiguous(),
            "smqa_qkv": _maybe_fuse_qkv_mxfp8(mwq, mwk, mwv),
            "smqa_wo": _track(_extract_linear(rm, "attention.wo", mxfp8_convert=mxfp8_convert, device=dev)),
            "idx_q_in_w": rm.pop("attention.indexer.q_input_norm.weight").contiguous(),
            "idx_q_in_b": rm.pop("attention.indexer.q_input_norm.bias").contiguous(),
            "idx_wq_b": _track(_extract_linear(rm, "attention.indexer.wq_b", mxfp8_convert=mxfp8_convert, device=dev)),
            "idx_wk": _track(_extract_linear(rm, "attention.indexer.wk", mxfp8_convert=False, device=dev)),
            "idx_weights_proj": _track(_extract_linear(rm, "attention.indexer.weights_proj", mxfp8_convert=False, device=dev)),
            "idx_k_norm_w": rm.pop("attention.indexer.k_norm.weight").contiguous(),
            "idx_k_norm_b": rm.pop("attention.indexer.k_norm.bias").contiguous(),
            "ffn_norm": rm.pop("ffn_norm.weight").contiguous(),
            "sc_norm": rm.pop("shortcut_moe_pre_norm.weight").contiguous(),
            "moe_gate": _track(_extract_linear(rm, "gate", mxfp8_convert=False, device=dev)),
            "moe_router_bias": rm.pop("router_biases").float().contiguous(),
            "moe_down": _track(_extract_linear(rm, "routed_expert_down_proj", mxfp8_convert=False, device=dev)),
            "moe_latent_norm": rm.pop("routed_expert_norm.weight").contiguous(),
            "moe_up": _track(_extract_linear(rm, "routed_expert_up_proj", mxfp8_convert=False, device=dev)),
            "moe_bank": expert_banks[-1],
            "shared_w1": _track(_extract_linear(rm, "shared_experts.w1", mxfp8_convert=mxfp8_convert, device=dev)),
            "shared_w2": _track(_extract_linear(rm, "shared_experts.w2", mxfp8_convert=mxfp8_convert, device=dev)),
        }

    # Optional reduced-vocab NVFP4 draft head for MTP (cached once and shared by all side slots)
    draft_head = None
    if mtp_dict is not None and dh_path and os.path.isfile(os.path.expanduser(dh_path)):
        from tools.draft_head import load_draft_head

        draft_head = load_draft_head(dh_path, device=str(dev))
        if log is not None:
            log(f"[nemochonk] loaded NVFP4 draft_head ({draft_head[1].numel()} rows, {draft_head[0].nbytes / 1e6:.1f} MB) from {dh_path}")

    dt_s = round(time.time() - t0, 2)
    notes = {
        "mxfp4_expert_banks": sum(1 for b in expert_banks.values() if isinstance(b, MXFP4MoEBank)),
        "exl3_expert_banks": len(exl3_expert_banks),
        "mxfp8_linears": n_mxfp8,
        "exl3_linears": n_exl3,
        "mxfp8_convert": mxfp8_convert,
        "mtp_loaded": mtp_dict is not None,
        "draft_head_vocab": int(draft_head[1].numel()) if draft_head is not None else 0,
        "exl3_overlay": bool(exl3_spec),
        "lm_head_override": bool(lm_head_path),
    }
    loaded = LoadedNemoChonk(
        embed=embed,
        norm=norm,
        readout_logit=readout_logit,
        head=head,
        blocks=blocks,
        mtp=mtp_dict,
        draft_head=draft_head,
        notes=notes,
    )
    if log is not None:
        log(f"[nemochonk] loaded {cfg.num_hidden_layers} blocks in {dt_s}s ({notes})")
    return cfg, loaded, {"total_s": dt_s, "notes": notes}
