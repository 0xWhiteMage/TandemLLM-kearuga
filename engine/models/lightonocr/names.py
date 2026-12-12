"""Weight loader for LightOnOCR-3-1B language backbone (Qwen3-0.6B dense BF16, tied embeddings).

Skips vision tower (`model.vision_encoder.*`, `model.vision_projection.*`) because
`engine/models/lightonocr/vision.py` loads them independently when `--vision on`.
Fuses `q_proj`/`k_proj`/`v_proj` into `qkv` and `gate_proj`/`up_proj` into `gate_up`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import torch
from safetensors import safe_open

from engine.models.lightonocr.config import LightOnOCRConfig, load_lightonocr_config

LM_PREFIXES = ("language_model.model.", "model.language_model.", "language_model.", "model.")
VISION_PREFIXES = ("model.vision_encoder.", "model.vision_projection.", "vision_encoder.", "vision_projection.")
VISION_SUBSTRINGS = (".vision_encoder.", ".vision_projection.")


def canonical_lm_key(key: str) -> str | None:
    """Map a checkpoint tensor name to its canonical LM name, or None for vision tensors."""
    if key.startswith(VISION_PREFIXES) or any(sub in key for sub in VISION_SUBSTRINGS):
        return None
    for pre in LM_PREFIXES:
        if key.startswith(pre):
            return key[len(pre):]
    return key


@dataclass
class LayerWeights:
    """Device/host BF16 weights for one Qwen3 decoder layer."""

    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    qkv: torch.Tensor          # [q_dim + 2 * kv_dim, H]
    q_norm: torch.Tensor       # [head_dim]
    k_norm: torch.Tensor       # [head_dim]
    o_proj: torch.Tensor       # [H, q_dim]
    gate_up: torch.Tensor      # [2 * I, H]
    down_proj: torch.Tensor    # [H, I]


@dataclass
class Loaded:
    """All language-model tensors for LightOnOCR-3-1B."""

    cfg: LightOnOCRConfig
    embed: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    layers: list[LayerWeights]
    nbytes: int = 0
    notes: str = "bf16"
    idx: object = None
    extra: dict[str, torch.Tensor] = field(default_factory=dict)

    @property
    def W(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            "embed_tokens.weight": self.embed,
            "norm.weight": self.norm,
        }
        if self.head.data_ptr() != self.embed.data_ptr():
            out["lm_head.weight"] = self.head
        for i, lw in enumerate(self.layers):
            p = f"layers.{i}"
            out[f"{p}.input_layernorm.weight"] = lw.input_layernorm
            out[f"{p}.post_attention_layernorm.weight"] = lw.post_attention_layernorm
            out[f"{p}.self_attn.qkv.weight"] = lw.qkv
            out[f"{p}.self_attn.q_norm.weight"] = lw.q_norm
            out[f"{p}.self_attn.k_norm.weight"] = lw.k_norm
            out[f"{p}.self_attn.o_proj.weight"] = lw.o_proj
            out[f"{p}.mlp.gate_up.weight"] = lw.gate_up
            out[f"{p}.mlp.down_proj.weight"] = lw.down_proj
        return out

    @property
    def report_str(self) -> str:
        tied = " (tied)" if self.head.data_ptr() == self.embed.data_ptr() else ""
        return (
            f"lightonocr bf16{tied}: {len(self.layers)} layers, "
            f"{self.nbytes / (1 << 30):.2f} GiB resident"
        )

    def report(self) -> str:
        return self.report_str


def _assemble(cfg: LightOnOCRConfig, raw: dict[str, torch.Tensor], device: torch.device,
              dtype: torch.dtype) -> Loaded:
    def take(name: str) -> torch.Tensor:
        if name not in raw:
            raise KeyError(f"LightOnOCR checkpoint missing required LM tensor {name!r}")
        return raw.pop(name).to(device=device, dtype=dtype).contiguous()

    embed = take("embed_tokens.weight")
    norm = take("norm.weight")
    if "lm_head.weight" in raw:
        head = take("lm_head.weight")
    elif cfg.tie_word_embeddings:
        head = embed
    else:
        raise KeyError("LightOnOCR checkpoint missing 'lm_head.weight' and tie_word_embeddings=False")

    layers: list[LayerWeights] = []
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}"
        q = take(f"{p}.self_attn.q_proj.weight")
        k = take(f"{p}.self_attn.k_proj.weight")
        v = take(f"{p}.self_attn.v_proj.weight")
        qkv = torch.cat((q, k, v), dim=0).contiguous()
        del q, k, v

        g = take(f"{p}.mlp.gate_proj.weight")
        u = take(f"{p}.mlp.up_proj.weight")
        gate_up = torch.cat((g, u), dim=0).contiguous()
        del g, u

        layers.append(LayerWeights(
            input_layernorm=take(f"{p}.input_layernorm.weight"),
            post_attention_layernorm=take(f"{p}.post_attention_layernorm.weight"),
            qkv=qkv,
            q_norm=take(f"{p}.self_attn.q_norm.weight"),
            k_norm=take(f"{p}.self_attn.k_norm.weight"),
            o_proj=take(f"{p}.self_attn.o_proj.weight"),
            gate_up=gate_up,
            down_proj=take(f"{p}.mlp.down_proj.weight"),
        ))

    seen_ptrs: set[int] = set()
    total_bytes = 0
    for t in [embed, norm, head]:
        if t.data_ptr() not in seen_ptrs:
            seen_ptrs.add(t.data_ptr())
            total_bytes += t.numel() * t.element_size()
    for lw in layers:
        for t in (lw.input_layernorm, lw.post_attention_layernorm, lw.qkv, lw.q_norm, lw.k_norm,
                  lw.o_proj, lw.gate_up, lw.down_proj):
            if t.data_ptr() not in seen_ptrs:
                seen_ptrs.add(t.data_ptr())
                total_bytes += t.numel() * t.element_size()

    return Loaded(cfg=cfg, embed=embed, norm=norm, head=head, layers=layers, nbytes=total_bytes, extra=raw)


def load(path: str | LightOnOCRConfig, device: str | torch.device = "cuda",
         log=print, *, dtype: torch.dtype = torch.bfloat16) -> tuple[LightOnOCRConfig, Loaded, dict]:
    """Load LightOnOCR-3-1B language-model safetensors onto `device` (`build.Family.load` contract)."""
    t0 = time.perf_counter()
    cfg = path if isinstance(path, LightOnOCRConfig) else load_lightonocr_config(str(path))
    dev = torch.device(device)
    files = sorted(f for f in os.listdir(cfg.path) if f.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"{cfg.path}: no .safetensors files found")
    raw: dict[str, torch.Tensor] = {}
    for fname in files:
        fpath = os.path.join(cfg.path, fname)
        with safe_open(fpath, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                cname = canonical_lm_key(key)
                if cname is None:
                    continue
                raw[cname] = sf.get_tensor(key)
    loaded = _assemble(cfg, raw, dev, dtype)
    dt_s = round(time.perf_counter() - t0, 3)
    if log is not None:
        log(f"[lightonocr] loaded {len(loaded.layers)} layers ({loaded.nbytes / 1e9:.2f} GB BF16) in {dt_s:.2f}s")
    return cfg, loaded, {"total_s": dt_s, "notes": "bf16", "bytes": loaded.nbytes}


def host_loaded(cfg: LightOnOCRConfig, tensors: dict[str, torch.Tensor],
                dtype: torch.dtype = torch.bfloat16) -> Loaded:
    """Build a CPU `Loaded` bundle from raw checkpoint-keyed tensors (for unit tests)."""
    raw: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        cname = canonical_lm_key(k)
        if cname is not None:
            raw[cname] = v
    return _assemble(cfg, raw, torch.device("cpu"), dtype)
