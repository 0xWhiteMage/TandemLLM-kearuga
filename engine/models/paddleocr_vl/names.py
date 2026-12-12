"""PaddleOCR-VL-1.8 checkpoint loader and tensor canonicalizer.

Loads the text backbone (`model.*`, `lm_head.weight`) from Hugging Face safetensors checkpoints
(single `model.safetensors` or sharded `model.safetensors.index.json`), skipping the vision tower
(`visual.*`, `mlp_AR.*`) which is loaded by `engine/models/paddleocr_vl/vision.py`.

Fuses per-layer attention projections (`q_proj`, `k_proj`, `v_proj` -> `qkv.weight`) and SwiGLU
projections (`gate_proj`, `up_proj` -> `gate_up.weight`) once at load time for minimal kernel launches.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import torch

from engine.models.paddleocr_vl.config import PaddleOCRVLConfig, load_paddleocr_vl_config

PREFIX = "model."
VISION_PREFIXES = ("visual.", "model.visual.", "mlp_AR.", "model.mlp_AR.")


def canonical(key: str) -> str | None:
    """Strip `model.` prefix for LLM tensors; return None for vision tower / projector weights."""
    if key.startswith(VISION_PREFIXES):
        return None
    if key.startswith(PREFIX):
        return key[len(PREFIX):]
    return key


@dataclass
class LoadedPaddleOCRVL:
    W: dict[str, torch.Tensor]
    idx: object = None
    notes: str = "bf16"


def fuse_projections(W: dict[str, torch.Tensor], cfg: PaddleOCRVLConfig) -> dict[str, torch.Tensor]:
    """Fuse per-layer Q/K/V into `qkv.weight` and gate/up into `gate_up.weight` in place."""
    if "lm_head.weight" not in W:
        if cfg.tie_word_embeddings and "embed_tokens.weight" in W:
            W["lm_head.weight"] = W["embed_tokens.weight"]
        else:
            raise ValueError("PaddleOCR-VL checkpoint missing lm_head.weight")

    for li in range(cfg.num_hidden_layers):
        sa = f"layers.{li}.self_attn."
        if sa + "qkv.weight" not in W:
            q = W.pop(sa + "q_proj.weight")
            k = W.pop(sa + "k_proj.weight")
            v = W.pop(sa + "v_proj.weight")
            W[sa + "qkv.weight"] = torch.cat((q, k, v), dim=0).contiguous()
            del q, k, v

        mlp = f"layers.{li}.mlp."
        if mlp + "gate_up.weight" not in W:
            g = W.pop(mlp + "gate_proj.weight")
            u = W.pop(mlp + "up_proj.weight")
            W[mlp + "gate_up.weight"] = torch.cat((g, u), dim=0).contiguous()
            del g, u

    _validate_loaded(W, cfg)
    return W


def _validate_loaded(W: dict[str, torch.Tensor], cfg: PaddleOCRVLConfig) -> None:
    req = ["embed_tokens.weight", "norm.weight", "lm_head.weight"]
    for li in range(cfg.num_hidden_layers):
        p = f"layers.{li}."
        req.extend([
            p + "input_layernorm.weight",
            p + "post_attention_layernorm.weight",
            p + "self_attn.qkv.weight",
            p + "self_attn.o_proj.weight",
            p + "mlp.gate_up.weight",
            p + "mlp.down_proj.weight",
        ])
    missing = [k for k in req if k not in W]
    if missing:
        raise ValueError(f"PaddleOCR-VL missing {len(missing)} required tensor(s), e.g. {missing[:4]}")


def host_loaded(cfg: PaddleOCRVLConfig, tensors: dict[str, torch.Tensor],
                dtype: torch.dtype | None = None) -> LoadedPaddleOCRVL:
    """Build `LoadedPaddleOCRVL` from a raw Hugging Face state dict on host (tests / parity)."""
    W: dict[str, torch.Tensor] = {}
    for raw_k, t in tensors.items():
        ck = canonical(raw_k)
        if ck is None:
            continue
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        W[ck] = t.contiguous()
    fuse_projections(W, cfg)
    dt_name = str(dtype).replace("torch.", "") if dtype is not None else "bf16"
    return LoadedPaddleOCRVL(W=W, idx=None, notes=dt_name)


def _safetensors_files(path: str) -> list[str]:
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        return sorted({v for k, v in wm.items() if canonical(k) is not None})
    return sorted(n for n in os.listdir(path) if n.endswith(".safetensors"))


def load(path: str, device: str = "cuda", log=print) -> tuple[PaddleOCRVLConfig, LoadedPaddleOCRVL, dict]:
    """Load PaddleOCR-VL-1.8 LLM weights onto `device` in BF16 and fuse QKV / gate_up."""
    from safetensors import safe_open

    t0 = time.perf_counter()
    cfg = load_paddleocr_vl_config(path)
    dev = torch.device(device)
    target_dtype = torch.bfloat16
    files = _safetensors_files(cfg.path)
    if not files:
        raise FileNotFoundError(f"{cfg.path}: no safetensors files found")

    W: dict[str, torch.Tensor] = {}
    for fname in files:
        with safe_open(os.path.join(cfg.path, fname), framework="pt", device="cpu") as f:
            for key in f.keys():
                ck = canonical(key)
                if ck is None:
                    continue
                t = f.get_tensor(key)
                if t.is_floating_point() and t.dtype != target_dtype:
                    t = t.to(target_dtype)
                W[ck] = t.to(device=dev).contiguous()

    fuse_projections(W, cfg)
    dt_s = round(time.perf_counter() - t0, 3)
    total_bytes = sum(t.numel() * t.element_size() for t in W.values())
    if log is not None:
        log(f"[paddleocr_vl] loaded {len(W)} LLM tensors ({total_bytes / 1e9:.2f} GB BF16) in {dt_s:.2f}s")
    loaded = LoadedPaddleOCRVL(W=W, idx=None, notes="bf16")
    return cfg, loaded, {"total_s": dt_s, "notes": "bf16", "bytes": total_bytes}
