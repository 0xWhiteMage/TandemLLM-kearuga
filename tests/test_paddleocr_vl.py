"""Unit and host-reference parity tests for the `paddleocr_vl` model family (PaddleOCR-VL-1.8).

Covers:
  1. Registry discovery and strict config validation (`engine.models.paddleocr_vl.config`)
  2. OpenAI message normalization and upstream Jinja template rendering (`tokenizer.py`)
  3. `smart_resize`, raster patch layout, normalization, and content digest (`vision.py`)
  4. 3D contiguous `[16, 24, 24]` M-RoPE coordinates, delta, and cos/sin parity vs upstream (`vision.py`)
  5. Vision tower + `mlp_AR` projector parity against inline upstream `PaddleOCRVisionModel` + `Projector`
  6. Full LLM `Runtime` + `Serving` parity vs inline upstream `PaddleOCRVLForConditionalGeneration` across:
       - text-only prefill + autoregressive decode
       - multimodal multi-image prefill (single chunk AND split across image boundaries with `delta < 0`) + decode
       - row-invariance twin checks (`M=1` decode == `M=K` verify == tree verify + commit)
       - 2-lane `verify_multi` parity & `Serving` protocol check

Run: python tests/test_paddleocr_vl.py
"""

from __future__ import annotations

import math
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving import protocol  # noqa: E402
from engine.methods.serving.serving import JointServing  # noqa: E402
from engine.models import REGISTRY, architecture  # noqa: E402
from engine.models.paddleocr_vl import config as C  # noqa: E402
from engine.models.paddleocr_vl import describe as D  # noqa: E402
from engine.models.paddleocr_vl import names as N  # noqa: E402
from engine.models.paddleocr_vl import tokenizer as T  # noqa: E402
from engine.models.paddleocr_vl import vision as V  # noqa: E402
from engine.vision import Image, Span, expand, mrope_cos_sin  # noqa: E402


# ------------------------------------------------------------------ Helpers: upstream reference math
def _upstream_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _upstream_apply_mrope(q, k, cos, sin, mrope_section):
    """Verbatim `modeling_paddleocr_vl.apply_multimodal_rotary_pos_emb`."""
    sec = mrope_section * 2
    cos_m = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1).unsqueeze(1)
    sin_m = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1).unsqueeze(1)
    return (q * cos_m) + (_upstream_rotate_half(q) * sin_m), (k * cos_m) + (_upstream_rotate_half(k) * sin_m)


def _upstream_vision_reference(vcfg: V.PaddleOCRVisionConfig, raw_sd: dict[str, torch.Tensor],
                               pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
    """Clean inline reference of upstream `PaddleOCRVisionModel` + `Projector` (`mlp_AR`)."""
    t, h, w = grid
    n = t * h * w
    d = vcfg.hidden_size
    nh = vcfg.num_heads
    hd = vcfg.head_dim
    m = vcfg.spatial_merge_size

    # Patch embedding Conv2d(3, d, 14, 14)
    x = F.conv2d(
        pixel_values.float(),
        raw_sd["visual.vision_model.embeddings.patch_embedding.weight"].float(),
        raw_sd["visual.vision_model.embeddings.patch_embedding.bias"].float(),
        stride=vcfg.patch_size,
    ).flatten(-2).squeeze(-1)  # [N, d]

    # Bilinear position embedding interpolation
    pe = raw_sd["visual.vision_model.embeddings.position_embedding.weight"].float()
    side = int(round(pe.shape[0] ** 0.5))
    pe = pe.reshape(1, side, side, d).permute(0, 3, 1, 2)
    pe = F.interpolate(pe, size=(h, w), mode="bilinear", align_corners=False)
    pe = pe.permute(0, 2, 3, 1).reshape(h * w, d).repeat(t, 1)
    x = x + pe

    # 2D SigLIP RoPE
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd // 2, 2, dtype=torch.float32) / (hd // 2)))
    pids_flat = torch.arange(n) % (h * w)
    hids = pids_flat // w
    wids = pids_flat % w
    pids = torch.stack((hids, wids), dim=-1)
    freqs_max = torch.outer(torch.arange(max(h, w), dtype=torch.float32), inv_freq)
    rope = freqs_max[pids].flatten(1).repeat(1, 2)
    cos, sin = rope.cos(), rope.sin()

    for li in range(vcfg.depth):
        p = f"visual.vision_model.encoder.layers.{li}."
        res = x
        h1 = F.layer_norm(x, (d,), raw_sd[p + "layer_norm1.weight"].float(),
                          raw_sd[p + "layer_norm1.bias"].float(), vcfg.layer_norm_eps)
        q = F.linear(h1, raw_sd[p + "self_attn.q_proj.weight"].float(),
                     raw_sd[p + "self_attn.q_proj.bias"].float()).view(n, nh, hd)
        k = F.linear(h1, raw_sd[p + "self_attn.k_proj.weight"].float(),
                     raw_sd[p + "self_attn.k_proj.bias"].float()).view(n, nh, hd)
        v = F.linear(h1, raw_sd[p + "self_attn.v_proj.weight"].float(),
                     raw_sd[p + "self_attn.v_proj.bias"].float()).view(n, nh, hd)
        q = q * cos.unsqueeze(-2) + _upstream_rotate_half(q) * sin.unsqueeze(-2)
        k = k * cos.unsqueeze(-2) + _upstream_rotate_half(k) * sin.unsqueeze(-2)
        qh, kh, vh = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        ao = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False, scale=hd ** -0.5)
        ao = ao.transpose(1, 2).reshape(n, d)
        x = res + F.linear(ao, raw_sd[p + "self_attn.out_proj.weight"].float(),
                           raw_sd[p + "self_attn.out_proj.bias"].float())

        res = x
        h2 = F.layer_norm(x, (d,), raw_sd[p + "layer_norm2.weight"].float(),
                          raw_sd[p + "layer_norm2.bias"].float(), vcfg.layer_norm_eps)
        mlp = F.gelu(F.linear(h2, raw_sd[p + "mlp.fc1.weight"].float(), raw_sd[p + "mlp.fc1.bias"].float()),
                     approximate="tanh")
        x = res + F.linear(mlp, raw_sd[p + "mlp.fc2.weight"].float(), raw_sd[p + "mlp.fc2.bias"].float())

    x = F.layer_norm(x, (d,), raw_sd["visual.vision_model.post_layernorm.weight"].float(),
                     raw_sd["visual.vision_model.post_layernorm.bias"].float(), vcfg.layer_norm_eps)
    # mlp_AR Projector
    x = F.layer_norm(x, (d,), raw_sd["mlp_AR.pre_norm.weight"].float(),
                     raw_sd["mlp_AR.pre_norm.bias"].float(), 1e-5)
    x = x.reshape(t, h // m, m, w // m, m, d).permute(0, 1, 3, 2, 4, 5).reshape(t * (h // m) * (w // m), m * m * d)
    x = F.linear(x, raw_sd["mlp_AR.linear_1.weight"].float(), raw_sd["mlp_AR.linear_1.bias"].float())
    x = F.gelu(x)
    x = F.linear(x, raw_sd["mlp_AR.linear_2.weight"].float(), raw_sd["mlp_AR.linear_2.bias"].float())
    return x


def _upstream_llm_reference(cfg: C.PaddleOCRVLConfig, raw_sd: dict[str, torch.Tensor],
                            input_ids: torch.Tensor, pos3: torch.Tensor,
                            image_embeds: dict[int, torch.Tensor] | None = None,
                            spans: list[Span] | None = None) -> torch.Tensor:
    """Clean FP32 reference of upstream `Ernie4_5Model` + `lm_head` with 3D M-RoPE."""
    h = F.embedding(input_ids, raw_sd["model.embed_tokens.weight"].float())  # [T, H]
    if image_embeds and spans:
        h = h.clone()
        for s in spans:
            h[s.start:s.start + s.n] = image_embeds[s.image].float()
    T_len = h.shape[0]
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
    # [3, 1, T, D]
    freqs = torch.einsum("f,ct->ctf", inv, pos3.float()).unsqueeze(1)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()

    x = h.unsqueeze(0)  # [1, T, H]
    rep = cfg.num_attention_heads // cfg.num_key_value_heads
    for li in range(cfg.num_hidden_layers):
        p = f"model.layers.{li}."
        res = x
        nw = raw_sd[p + "input_layernorm.weight"].float()
        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * nw
        q = F.linear(xn, raw_sd[p + "self_attn.q_proj.weight"].float()).view(1, T_len, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
        k = F.linear(xn, raw_sd[p + "self_attn.k_proj.weight"].float()).view(1, T_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        v = F.linear(xn, raw_sd[p + "self_attn.v_proj.weight"].float()).view(1, T_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
        q, k = _upstream_apply_mrope(q, k, cos, sin, cfg.mrope_section)
        kr = k.repeat_interleave(rep, dim=1)
        vr = v.repeat_interleave(rep, dim=1)
        ao = F.scaled_dot_product_attention(q, kr, vr, is_causal=True, scale=cfg.head_dim ** -0.5)
        ao = ao.transpose(1, 2).reshape(1, T_len, -1)
        x = res + F.linear(ao, raw_sd[p + "self_attn.o_proj.weight"].float())

        res = x
        pw = raw_sd[p + "post_attention_layernorm.weight"].float()
        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * pw
        g = F.linear(xn, raw_sd[p + "mlp.gate_proj.weight"].float())
        u = F.linear(xn, raw_sd[p + "mlp.up_proj.weight"].float())
        m = F.linear(F.silu(g) * u, raw_sd[p + "mlp.down_proj.weight"].float())
        x = res + m

    nw = raw_sd["model.norm.weight"].float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps) * nw
    return F.linear(x[0], raw_sd["lm_head.weight"].float())


def _tiny_cfg_and_weights(seed: int = 1234):
    gen = torch.Generator().manual_seed(seed)
    cfg = C.PaddleOCRVLConfig(
        path="",
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        max_position_embeddings=512,
        eos_token_id=2,
        mrope_section=[2, 3, 3],
        image_token_id=250,
        vision_start_token_id=251,
        vision_end_token_id=252,
        vision_config={
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "num_channels": 3,
            "image_size": 28,
            "layer_norm_eps": 1e-6,
            "hidden_act": "gelu_pytorch_tanh",
        },
        eos_token_ids=[2],
    )
    sd: dict[str, torch.Tensor] = {}

    def r(*shape, scale=0.05):
        return (torch.randn(*shape, generator=gen, dtype=torch.float32) * scale).contiguous()

    H, I, Hq, Hk, D_ = cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    sd["model.embed_tokens.weight"] = r(cfg.vocab_size, H)
    sd["model.norm.weight"] = torch.ones(H) + r(H, scale=0.02)
    sd["lm_head.weight"] = r(cfg.vocab_size, H)
    for li in range(cfg.num_hidden_layers):
        p = f"model.layers.{li}."
        sd[p + "input_layernorm.weight"] = torch.ones(H) + r(H, scale=0.02)
        sd[p + "post_attention_layernorm.weight"] = torch.ones(H) + r(H, scale=0.02)
        sd[p + "self_attn.q_proj.weight"] = r(Hq * D_, H)
        sd[p + "self_attn.k_proj.weight"] = r(Hk * D_, H)
        sd[p + "self_attn.v_proj.weight"] = r(Hk * D_, H)
        sd[p + "self_attn.o_proj.weight"] = r(H, Hq * D_)
        sd[p + "mlp.gate_proj.weight"] = r(I, H)
        sd[p + "mlp.up_proj.weight"] = r(I, H)
        sd[p + "mlp.down_proj.weight"] = r(H, I)

    # Vision + mlp_AR weights
    vd, vi = 32, 64
    sd["visual.vision_model.embeddings.patch_embedding.weight"] = r(vd, 3, 14, 14)
    sd["visual.vision_model.embeddings.patch_embedding.bias"] = r(vd)
    sd["visual.vision_model.embeddings.position_embedding.weight"] = r(4, vd)
    sd["visual.vision_model.embeddings.packing_position_embedding.weight"] = r(32, vd)
    for li in range(2):
        p = f"visual.vision_model.encoder.layers.{li}."
        sd[p + "layer_norm1.weight"] = torch.ones(vd) + r(vd, scale=0.02)
        sd[p + "layer_norm1.bias"] = r(vd)
        sd[p + "layer_norm2.weight"] = torch.ones(vd) + r(vd, scale=0.02)
        sd[p + "layer_norm2.bias"] = r(vd)
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            sd[p + f"self_attn.{proj}.weight"] = r(vd, vd)
            sd[p + f"self_attn.{proj}.bias"] = r(vd)
        sd[p + "mlp.fc1.weight"] = r(vi, vd)
        sd[p + "mlp.fc1.bias"] = r(vi)
        sd[p + "mlp.fc2.weight"] = r(vd, vi)
        sd[p + "mlp.fc2.bias"] = r(vd)
    sd["visual.vision_model.post_layernorm.weight"] = torch.ones(vd) + r(vd, scale=0.02)
    sd["visual.vision_model.post_layernorm.bias"] = r(vd)
    sd["visual.vision_model.head.probe"] = r(1, 1, vd)  # unused, must be ignored cleanly
    sd["mlp_AR.pre_norm.weight"] = torch.ones(vd) + r(vd, scale=0.02)
    sd["mlp_AR.pre_norm.bias"] = r(vd)
    sd["mlp_AR.linear_1.weight"] = r(4 * vd, 4 * vd)
    sd["mlp_AR.linear_1.bias"] = r(4 * vd)
    sd["mlp_AR.linear_2.weight"] = r(H, 4 * vd)
    sd["mlp_AR.linear_2.bias"] = r(H)
    return cfg, sd


# ------------------------------------------------------------------ 1: Registry & Config
def test_registry_discovery_and_config_validation():
    raw = {
        "architectures": ["PaddleOCRVLForConditionalGeneration"],
        "model_type": "paddleocr_vl",
        "vocab_size": 103424,
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 18,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000,
        "rope_is_neox_style": True,
        "use_3d_rope": True,
        "rope_scaling": {"mrope_section": [16, 24, 24], "rope_type": "default", "type": "default"},
        "max_position_embeddings": 131072,
        "hidden_act": "silu",
        "use_bias": False,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "pad_token_id": 0,
        "image_token_id": 100295,
        "vision_start_token_id": 101305,
        "vision_end_token_id": 101306,
        "video_token_id": 101307,
        "vision_config": {
            "hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27,
            "num_attention_heads": 16, "patch_size": 14, "spatial_merge_size": 2,
            "image_size": 384, "num_channels": 3, "layer_norm_eps": 1e-6, "hidden_act": "gelu_pytorch_tanh",
        },
    }
    a = architecture(raw)
    assert a is REGISTRY["paddleocr_vl"] and a.package == "models/paddleocr_vl"
    cfg = C.config_from_dict(raw, path="/fake", gen={"eos_token_id": 2})
    assert cfg.kv_bytes_per_token() == 18432
    assert cfg.mrope_section == [16, 24, 24] and cfg.eos_token_ids == [2]

    # Strict refusals
    for bad_patch in ({"unknown_field": 1}, {"use_bias": True}, {"hidden_act": "gelu"},
                      {"rope_scaling": {"mrope_section": [10, 10, 10]}}):
        bad = {**raw, **bad_patch}
        try:
            C.config_from_dict(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad_patch}")
    return "paddleocr_vl registered, kv=18432 B/tok, 4 bad configs refused"


# ------------------------------------------------------------------ 2: Tokenizer normalization
def test_tokenizer_normalization_and_template():
    from jinja2 import Template

    tpl_src = (
        '{%- if not add_generation_prompt is defined -%}{%- set add_generation_prompt = true -%}{%- endif -%}'
        '{%- set cls_token = "<|begin_of_sentence|>" -%}{%- set eos_token = "</s>" -%}'
        '{{- cls_token -}}'
        '{%- for message in messages -%}'
        '{%- if message["role"] == "user" -%}{{- "User: " -}}'
        '{%- for content in message["content"] -%}{%- if content["type"] == "image" -%}'
        '{{ "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" }}{%- endif -%}{%- endfor -%}'
        '{%- for content in message["content"] -%}{%- if content["type"] == "text" -%}'
        '{{ content["text"] }}{%- endif -%}{%- endfor -%}{{ "\\n" -}}'
        '{%- elif message["role"] == "assistant" -%}{{- "Assistant:\\n" -}}'
        '{%- for content in message["content"] -%}{%- if content["type"] == "text" -%}'
        '{{ content["text"] }}{%- endif -%}{%- endfor -%}{{ eos_token -}}'
        '{%- elif message["role"] == "system" -%}'
        '{%- for content in message["content"] -%}{%- if content["type"] == "text" -%}'
        '{{ content["text"] + "\\n" }}{%- endif -%}{%- endfor -%}'
        '{%- endif -%}{%- endfor -%}'
        '{%- if add_generation_prompt -%}{{- "Assistant:\\n" -}}{%- endif -%}'
    )
    tpl = Template(tpl_src)

    class FakeTok:
        def apply_chat_template(self, messages, add_generation_prompt=True, **_kw):
            return tpl.render(messages=messages, add_generation_prompt=add_generation_prompt)

    tok = T.PaddleOCRVLTokenizer(FakeTok())
    # OpenAI string content + developer role
    s1 = tok.apply_chat_template([
        {"role": "developer", "content": "Be exact."},
        {"role": "user", "content": "Hello"},
    ])
    assert s1 == "<|begin_of_sentence|>Be exact.\nUser: Hello\nAssistant:\n", repr(s1)

    # OpenAI image_url + text + multi-image
    s2 = tok.apply_chat_template([
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "input_image", "image_url": "https://example.com/b.png"},
                {"type": "text", "text": "Table Recognition:"},
            ],
        },
        {"role": "assistant", "content": "<table></table>"},
        {"role": "user", "content": "Verify"},
    ])
    want_imgs = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" * 2
    assert f"User: {want_imgs}Table Recognition:\nAssistant:\n<table></table></s>User: Verify\nAssistant:\n" in s2, repr(s2)
    return "plain text, developer role, multi-image image_url normalized cleanly"


# ------------------------------------------------------------------ 3: Preprocessor & raster layout
def test_smart_resize_and_preprocessor_raster_layout():
    from PIL import Image as PILImage

    assert V.smart_resize(14, 14) == (336, 336)  # upscaled to >= min_pixels=112896 (12*28=336 -> 112896)
    rh, rw = V.smart_resize(2400, 1800)
    assert rh % 28 == 0 and rw % 28 == 0 and rh * rw <= 1003520
    try:
        V.smart_resize(10, 5000)
    except ValueError:
        pass
    else:
        raise AssertionError("aspect ratio > 200 should raise")

    # Verify exact raster patch ordering and normalization on an exact multiple of 28 (56x84 -> gh=4, gw=6)
    H_img, W_img = 56, 84
    arr = np.zeros((H_img, W_img, 3), dtype=np.uint8)
    for r in range(H_img):
        for c in range(W_img):
            arr[r, c, 0] = (r * 3) % 256
            arr[r, c, 1] = (c * 2) % 256
            arr[r, c, 2] = (r + c) % 256
    pil = PILImage.fromarray(arr)
    pre = V.PaddleOCRVLPreprocessor(processing={**V.PROCESSING, "min_pixels": 28 * 28 * 4, "max_pixels": 28 * 28 * 100})
    im = pre(pil, source="data")
    assert im.grid == (1, 4, 6), im.grid
    assert tuple(im.pixel_values.shape) == (24, 3, 14, 14), im.pixel_values.shape
    # Check arbitrary pixel (r=31, c=61) -> patch row=2, col=4 -> raster index 2*6+4 = 16, local (3, 5)
    p_idx = (31 // 14) * 6 + (61 // 14)
    got_rgb = im.pixel_values[p_idx, :, 31 % 14, 61 % 14].numpy()
    want_rgb = (arr[31, 61].astype(np.float32) / 255.0 - 0.5) / 0.5
    assert np.allclose(got_rgb, want_rgb, atol=1e-6), (got_rgb, want_rgb)
    # Same image under different source gives identical digest
    assert pre(pil, source="https").digest == im.digest
    return f"grid={im.grid}, raster pixel check exact"


# ------------------------------------------------------------------ 4: 3D Contiguous M-RoPE
def test_rope_positions_and_contiguous_axes():
    axes = V.rope_axes(128, [16, 24, 24])
    assert axes == [0] * 16 + [1] * 24 + [2] * 24

    # Prompt: 3 text tokens, image (1, 4, 6) -> 2x3 = 6 merged tokens, 2 text tokens, image (1, 4, 4) -> 4 tokens, 2 text
    spans = [Span(start=3, n=6, image=0), Span(start=11, n=4, image=1)]
    grids = [(1, 4, 6), (1, 4, 4)]
    pos3, delta = V.rope_positions(17, spans, grids, merge=2)
    assert pos3.shape == (3, 17)
    # Image 0 starts at cur=3: t=[3]*6, h=[3,3,3,4,4,4], w=[3,4,5,3,4,5]; max=5 -> next cur=6
    assert pos3[:, 3:9].tolist() == [
        [3, 3, 3, 3, 3, 3],
        [3, 3, 3, 4, 4, 4],
        [3, 4, 5, 3, 4, 5],
    ], pos3[:, 3:9].tolist()
    # Text between images: positions 6, 7
    assert pos3[:, 9:11].tolist() == [[6, 7], [6, 7], [6, 7]]
    # Image 1 starts at cur=8: 2x2 -> max=9 -> next cur=10; final 2 text tokens at 10, 11 -> delta = 12 - 17 = -5
    assert pos3[:, 15:17].tolist() == [[10, 11], [10, 11], [10, 11]]
    assert delta == -5, delta

    # Verify mrope_cos_sin with contiguous axes matches upstream apply_multimodal_rotary_pos_emb bit-for-bit
    inv = 1.0 / (500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    c_ours, s_ours = mrope_cos_sin(pos3, inv, torch.tensor(axes, dtype=torch.long), dtype=torch.float32)
    q = torch.randn(1, 2, 17, 128, dtype=torch.float32)
    k = torch.randn(1, 2, 17, 128, dtype=torch.float32)
    freqs_ref = torch.einsum("f,ct->ctf", inv, pos3.float()).unsqueeze(1)
    emb_ref = torch.cat((freqs_ref, freqs_ref), dim=-1)
    q_ref, k_ref = _upstream_apply_mrope(q, k, emb_ref.cos(), emb_ref.sin(), [16, 24, 24])
    q_got = q * c_ours[None, None] + _upstream_rotate_half(q) * s_ours[None, None]
    k_got = k * c_ours[None, None] + _upstream_rotate_half(k) * s_ours[None, None]
    assert (q_got - q_ref).abs().max().item() < 1e-6
    assert (k_got - k_ref).abs().max().item() < 1e-6
    return f"pos3 shape={tuple(pos3.shape)}, delta={delta}, M-RoPE diff < 1e-6"


# ------------------------------------------------------------------ 5: Vision tower parity
def test_vision_tower_parity_vs_vendor_reference():
    cfg, sd = _tiny_cfg_and_weights(seed=42)
    vcfg = V.vision_config_from(cfg)
    assert vcfg is not None
    v_tensors = V.tower_tensors_from_state_dict(sd)
    assert not any("head." in k or "packing_position" in k for k in v_tensors)
    text_rope = types.SimpleNamespace(rotary_dim=cfg.rotary_dim, mrope_section=cfg.mrope_section)
    tower = V.PaddleOCRVisionTower(vcfg, v_tensors, device="cpu", dtype=torch.float32,
                                   out_dtype=torch.float32, text_rope=text_rope)
    assert tower.side_images is True

    gen = torch.Generator().manual_seed(99)
    max_diff = 0.0
    for grid in ((1, 4, 6), (1, 6, 4)):
        n = math.prod(grid)
        pv = torch.randn(n, 3, 14, 14, generator=gen, dtype=torch.float32)
        got = tower.encode(pv, grid)
        ref = _upstream_vision_reference(vcfg, sd, pv, grid)
        assert got.shape == ref.shape == (n // 4, cfg.hidden_size)
        diff = float((got - ref).abs().max().item())
        max_diff = max(max_diff, diff)
        assert diff < 1e-5, (grid, diff)

    # Verify tower.context() expansion + LayoutMM
    im = Image(pixel_values=torch.zeros(24, 3, 14, 14), grid=(1, 4, 6), digest=b"0" * 16, source="data")
    full, mm = tower.context([5, 251, 250, 252, 9], [im])
    assert len(full) == 10 and full[2:8] == [250] * 6
    assert mm.image_tokens == 6 and mm.delta == -3, (mm.image_tokens, mm.delta)
    return f"2 non-square grids max_diff={max_diff:.2e}, LayoutMM delta={mm.delta}"


# ------------------------------------------------------------------ 6: Full LLM + Multimodal Runtime parity
def test_llm_runtime_parity_text_and_multimodal():
    cfg, sd = _tiny_cfg_and_weights(seed=777)
    loaded = N.host_loaded(cfg, sd, dtype=torch.float32)
    model = D.describe(cfg, loaded, device="cpu", max_len=256, dtype=torch.float32, kv_fp8=False)
    rt = Runtime(model, "cpu", max_len=256)

    # --- A: Text-only prefill + decode parity ---
    prompt_ids = [10, 20, 30, 40, 50, 60, 70]
    st = rt.new_state()
    lg_prefill = rt.prompt(st, prompt_ids, head="last")
    pos_txt = torch.arange(len(prompt_ids), dtype=torch.long).view(1, -1).expand(3, -1)
    ref_all = _upstream_llm_reference(cfg, sd, torch.tensor(prompt_ids, dtype=torch.long), pos_txt)
    d_pre = float((lg_prefill[0] - ref_all[-1]).abs().max().item())
    assert d_pre < 1e-4, f"text prefill diff {d_pre}"

    # 3 autoregressive decode steps
    seq = list(prompt_ids)
    for step in range(3):
        nxt = int(lg_prefill[0].argmax().item()) if step == 0 else int(rb["logits"][0].argmax().item())
        rb = rt.decode(nxt, st)
        st.length += 1
        seq.append(nxt)
        pos_s = torch.arange(len(seq), dtype=torch.long).view(1, -1).expand(3, -1)
        ref_s = _upstream_llm_reference(cfg, sd, torch.tensor(seq, dtype=torch.long), pos_s)
        d_dec = float((rb["logits"][0] - ref_s[-1]).abs().max().item())
        assert d_dec < 1e-4, f"text decode step {step} diff {d_dec}"

    # --- B: Multimodal multi-image parity (single chunk AND multi-chunk split across images with delta < 0!) ---
    vcfg = V.vision_config_from(cfg)
    text_rope = types.SimpleNamespace(rotary_dim=cfg.rotary_dim, mrope_section=cfg.mrope_section)
    tower = V.PaddleOCRVisionTower(vcfg, V.tower_tensors_from_state_dict(sd), device="cpu",
                                   dtype=torch.float32, out_dtype=torch.float32, text_rope=text_rope)
    gen = torch.Generator().manual_seed(2026)
    im0_pv = torch.randn(24, 3, 14, 14, generator=gen)  # (1, 4, 6) -> 6 merged rows
    im1_pv = torch.randn(16, 3, 14, 14, generator=gen)  # (1, 4, 4) -> 4 merged rows
    im0 = Image(pixel_values=im0_pv, grid=(1, 4, 6), digest=b"a" * 16, source="data")
    im1 = Image(pixel_values=im1_pv, grid=(1, 4, 4), digest=b"b" * 16, source="data")
    raw_ids = [11, 251, 250, 252, 12, 13, 251, 250, 252, 14, 15, 16]
    full_ids, mm = tower.context(raw_ids, [im0, im1])
    assert mm.delta < 0, mm.delta

    # Reference logits for full prompt + 3 decode tokens
    img_emb_ref = {0: tower.encode(im0_pv, im0.grid), 1: tower.encode(im1_pv, im1.grid)}
    ref_mm = _upstream_llm_reference(cfg, sd, torch.tensor(full_ids, dtype=torch.long),
                                     mm.pos3, img_emb_ref, mm.spans)

    for chunk_sz in (len(full_ids), 5):  # full single chunk AND chunk=5 splitting across both images & delta<0 text!
        st_m = rt.new_state()
        st_m.mm = mm
        st_m.delta = mm.delta
        lg_m = rt.prompt(st_m, full_ids, head="last", chunk=chunk_sz)
        d_mm = float((lg_m[0] - ref_mm[-1]).abs().max().item())
        assert d_mm < 1e-4, f"multimodal chunk={chunk_sz} prefill diff {d_mm}"
        st_m.mm = None  # decode runs on text rows with st_m.delta preserved

        seq_m = list(full_ids)
        pos3_ext = mm.pos3
        cur_p = int(mm.pos3.max().item()) + 1
        last_lg = lg_m[0]
        for step in range(3):
            nxt = int(last_lg.argmax().item())
            rb_m = rt.decode(nxt, st_m)
            st_m.length += 1
            seq_m.append(nxt)
            p_new = torch.full((3, 1), cur_p, dtype=torch.long)
            assert cur_p == (len(seq_m) - 1) + mm.delta
            cur_p += 1
            pos3_ext = torch.cat((pos3_ext, p_new), dim=1)
            ref_step = _upstream_llm_reference(cfg, sd, torch.tensor(seq_m, dtype=torch.long),
                                               pos3_ext, img_emb_ref, mm.spans)
            d_step = float((rb_m["logits"][0] - ref_step[-1]).abs().max().item())
            assert d_step < 1e-4, f"multimodal chunk={chunk_sz} decode step {step} diff {d_step}"
            last_lg = rb_m["logits"][0]

    # --- C: Twin row-invariance (M=1 == verify chain == tree verify + commit) + 2-lane verify_multi ---
    st_a, st_b, st_c = rt.new_state(), rt.new_state(), rt.new_state()
    rt.prompt(st_a, [3, 4, 5, 6], head="last")
    rt.prompt(st_b, [3, 4, 5, 6], head="last")
    rt.prompt(st_c, [3, 4, 5, 6], head="last")

    # 3 serial decodes on st_a
    chain_toks = [17, 23, 31]
    serial_lgs = []
    for t_ in chain_toks:
        rb = rt.decode(t_, st_a)
        st_a.length += 1
        serial_lgs.append(rb["logits"][0].clone())
    # Chain verify on st_b
    rb_b = rt.verify(chain_toks, [-1, 0, 1], st_b)
    for j in range(3):
        assert torch.equal(rb_b["logits"][j], serial_lgs[j]), f"chain verify row {j} differed bitwise"
    rt.commit(st_b, [0, 1, 2])
    # Tree verify on st_c where branch [0, 2, 4] has the exact same tokens [17, 23, 31] (non-prefix moved path!)
    tree_toks = [17, 99, 23, 88, 31]
    tree_pars = [-1, 0, 0, 2, 2]
    rb_c = rt.verify(tree_toks, tree_pars, st_c)
    for j, row in enumerate((0, 2, 4)):
        assert torch.equal(rb_c["logits"][row], serial_lgs[j]), f"tree verify row {row} differed bitwise"
    rt.commit(st_c, [0, 2, 4])
    # Follow-up decode after moved commit matches serial st_a bitwise!
    lg_a_after = rt.decode(42, st_a)["logits"][0].clone()
    lg_c_after = rt.decode(42, st_c)["logits"][0].clone()
    assert torch.equal(lg_a_after, lg_c_after), "post-moved-commit decode differed bitwise"

    # 2-lane verify_multi equals each lane's lone verify bitwise
    st_l0, st_l1 = rt.new_state(), rt.new_state()
    rt.prompt(st_l0, [7, 8, 9], head="last")
    rt.prompt(st_l1, [12, 13, 14, 15], head="last")
    lone0 = rt.verify([17, 23], [-1, 0], st_l0)["logits"].clone()
    lone1 = rt.verify([31, 41, 51], [-1, 0, 1], st_l1)["logits"].clone()
    rbs = rt.verify_multi([([17, 23], [-1, 0], st_l0), ([31, 41, 51], [-1, 0, 1], st_l1)])
    assert torch.equal(rbs[0]["logits"], lone0) and torch.equal(rbs[1]["logits"], lone1)

    # Serving protocol check
    srv = JointServing(rt, 256, D.FAMILY, cfg)
    assert protocol.check(srv) == []
    assert srv._images is True and srv.caps.side_slots is True and srv.caps.joint_verify is True
    return f"text+multimodal(chunk=5,delta={mm.delta}) parity <1e-4, twin+tree+moved-commit+2-lane bitwise equal"


if __name__ == "__main__":
    from scriptmode import run

    run(globals())
