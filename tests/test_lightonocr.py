"""CPU unit and upstream HuggingFace reference parity tests for `engine/models/lightonocr/`."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from PIL import Image as PILImage

from engine.methods.passes.runtime import Runtime
from engine.methods.serving import protocol
from engine.methods.serving.serving import JointServing
from engine.models import REGISTRY, architecture
from engine.models.lightonocr import describe as D
from engine.models.lightonocr import names as N
from engine.models.lightonocr import vision as LV
from engine.models.lightonocr.config import LightOnOCRConfig, LightOnOCRVisionConfig, load_lightonocr_config
from engine.models.lightonocr.tokenizer import LightOnOCRTokenizer, normalize_messages


def _sample_config_dict() -> dict:
    return {
        "architectures": ["LightOnOCRForConditionalGeneration"],
        "dtype": "bfloat16",
        "eos_token_id": 151645,
        "image_token_id": 151655,
        "model_type": "mistral3",
        "multimodal_projector_bias": False,
        "pad_token_id": 151643,
        "projector_hidden_act": "gelu",
        "spatial_merge_size": 2,
        "text_config": {
            "architectures": ["Qwen3ForCausalLM"],
            "attention_bias": False,
            "attention_dropout": 0,
            "dtype": "bfloat16",
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "layer_types": ["full_attention"] * 28,
            "max_position_embeddings": 16384,
            "model_type": "qwen3",
            "num_attention_heads": 16,
            "num_hidden_layers": 28,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
            "rope_theta": 1000000,
            "sliding_window": None,
            "use_sliding_window": False,
            "tie_word_embeddings": True,
            "vocab_size": 151936,
            "use_qk_norm": True,
        },
        "vision_config": {
            "attention_dropout": 0,
            "dtype": "bfloat16",
            "head_dim": 64,
            "hidden_act": "silu",
            "hidden_size": 1024,
            "image_size": 1540,
            "intermediate_size": 4096,
            "model_type": "pixtral",
            "num_attention_heads": 16,
            "num_channels": 3,
            "num_hidden_layers": 24,
            "patch_size": 14,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
            "rope_theta": 10000,
        },
    }


def test_registry_discovery_and_config_validation(tmp_path: Path):
    assert "lightonocr" in REGISTRY
    raw = _sample_config_dict()
    assert architecture(raw).name == "lightonocr"
    # Unrelated mistral3 checkpoint must NOT be stolen by lightonocr
    other = dict(raw, architectures=["Mistral3ForConditionalGeneration"])
    try:
        got = architecture(other).name
    except ValueError:
        got = None
    assert got != "lightonocr"

    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 151643, "eos_token_id": [151645, 151643]}),
        encoding="utf-8",
    )
    cfg = load_lightonocr_config(str(tmp_path))
    assert cfg.num_hidden_layers == 28
    assert cfg.hidden_size == 1024
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.tie_word_embeddings is True
    assert cfg.eos_token_ids == [151645, 151643]
    assert cfg.kv_bytes_per_token(False) == 114_688
    assert cfg.kv_bytes_per_token(True) == 59_136
    assert cfg.vision is not None and cfg.vision.patch_size == 14 and cfg.vision.image_size == 1540


def test_preprocessor_pack_roundtrip_and_odd_patch_grid():
    # 600x800 -> 812x602 (58x43 patches, odd width!) -> 29*21 = 609 merged tokens
    assert LV.pixtral_resize_size(800, 600, 1540, 14) == (812, 602)
    assert LV.image_tokens((1, 58, 43), merge=2) == 609

    pre = LV.LightOnOCRPreprocessor(snapshot=None, patch_size=14, merge=2, longest_edge=1540)
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(800, 600, 3), dtype=np.uint8)
    img = pre(PILImage.fromarray(arr), source="data")
    assert img.grid == (1, 58, 43)
    assert img.pixel_values.shape == (58 * 43, 3, 14, 14)
    assert img.tokens(2) == 609

    # Lossless round-trip unpack -> pack
    chw = LV.unpack_patches_to_chw(img.pixel_values, img.grid)
    assert chw.shape == (1, 3, 812, 602)
    rep, g2 = LV.pack_chw_to_patches(chw, 14)
    assert g2 == img.grid
    assert torch.equal(rep, img.pixel_values)


def test_tokenizer_normalization_and_empty_text_transcription():
    msgs = [
        {"role": "developer", "content": "OCR system"},
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAA"},
                {"type": "text", "text": ""},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}},
                {"type": "input_text", "text": "grounding"},
            ],
        },
    ]
    norm = normalize_messages(msgs)
    assert norm[0]["role"] == "system"
    assert norm[1]["content"] == [{"type": "image"}]
    assert norm[2]["content"][1] == {"type": "text", "text": "grounding"}


def test_vision_tower_parity_vs_transformers_lighton_ocr():
    """Verify `LightOnOCRVisionTower` matches upstream `transformers` `LightOnOcrModel.get_image_features`."""
    from transformers import LightOnOcrConfig, LightOnOcrForConditionalGeneration

    torch.manual_seed(42)
    hf_cfg = LightOnOcrConfig(
        spatial_merge_size=2,
        image_token_id=15,
        tie_word_embeddings=True,
        vision_config={
            "model_type": "pixtral",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 8,
            "patch_size": 4,
            "image_size": 40,
            "num_channels": 3,
            "hidden_act": "silu",
            "rope_theta": 10000.0,
        },
        text_config={
            "model_type": "qwen3",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 128,
            "tie_word_embeddings": True,
            "use_qk_norm": True,
        },
    )
    hf_model = LightOnOcrForConditionalGeneration(hf_cfg).eval().float()
    sd = hf_model.state_dict()

    # Map HF state_dict keys into our vision tower's canonical keys
    v_tensors = {}
    for k, v in sd.items():
        if k.startswith("model.vision_encoder."):
            v_tensors["enc." + k[len("model.vision_encoder."):]] = v
        elif k.startswith("model.vision_projection."):
            v_tensors["proj." + k[len("model.vision_projection."):]] = v

    vcfg = LightOnOCRVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=8,
        patch_size=4,
        image_size=40,
        num_channels=3,
        hidden_act="silu",
        rope_theta=10000.0,
        spatial_merge_size=2,
        out_hidden_size=32,
        projector_norm_eps=1e-6,
    )
    tower = LV.LightOnOCRVisionTower(vcfg, v_tensors, device="cpu", out_dtype=torch.float32, fp32=True)

    # Test BOTH even grid (6x8 patches = 24x32 px) and odd grid (5x7 patches = 20x28 px)!
    for H, W in ((24, 32), (20, 28)):
        pv_chw = torch.randn(1, 3, H, W, dtype=torch.float32)
        image_sizes = torch.tensor([[H, W]], dtype=torch.long)
        with torch.no_grad():
            ref_feat = hf_model.get_image_features(pixel_values=pv_chw, image_sizes=image_sizes).pooler_output[0]
        patches, grid = LV.pack_chw_to_patches(pv_chw, 4)
        got_feat = tower.encode(patches, grid)
        assert got_feat.shape == ref_feat.shape, (got_feat.shape, ref_feat.shape)
        max_diff = (got_feat - ref_feat).abs().max().item()
        assert max_diff < 1e-5, f"vision mismatch on {H}x{W}: max_diff={max_diff}"


def test_full_vlm_llm_and_multimodal_parity_vs_transformers():
    """Verify full declarative `lightonocr` Runtime matches HF `LightOnOcrForConditionalGeneration`
    on text-only, multimodal, multi-chunk split across image boundary, and 2-lane `verify_multi`."""
    from transformers import LightOnOcrConfig, LightOnOcrForConditionalGeneration

    torch.manual_seed(123)
    hf_cfg = LightOnOcrConfig(
        spatial_merge_size=2,
        image_token_id=15,
        tie_word_embeddings=True,
        vision_config={
            "model_type": "pixtral",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 8,
            "patch_size": 4,
            "image_size": 40,
            "num_channels": 3,
            "hidden_act": "silu",
            "rope_theta": 10000.0,
        },
        text_config={
            "model_type": "qwen3",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 128,
            "tie_word_embeddings": True,
            "use_qk_norm": True,
        },
    )
    hf_model = LightOnOcrForConditionalGeneration(hf_cfg).eval().to(torch.bfloat16)
    sd = hf_model.state_dict()

    # Build LightOnOCRConfig + host Loaded + VisionTower from the exact HF state_dict
    vcfg = LightOnOCRVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, head_dim=8, patch_size=4, image_size=40,
        spatial_merge_size=2, out_hidden_size=32, projector_norm_eps=1e-6,
    )
    cfg = LightOnOCRConfig(
        path="", hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64,
        rms_norm_eps=1e-6, rope_theta=1000000.0, max_position_embeddings=128,
        tie_word_embeddings=True, use_qk_norm=True, image_token_id=15, vision=vcfg,
    )

    lm_tensors = {}
    v_tensors = {}
    for k, v in sd.items():
        if k.startswith("model.language_model."):
            lm_tensors["language_model.model." + k[len("model.language_model."):]] = v
        elif k.startswith("model.vision_encoder."):
            v_tensors["enc." + k[len("model.vision_encoder."):]] = v
        elif k.startswith("model.vision_projection."):
            v_tensors["proj." + k[len("model.vision_projection."):]] = v

    loaded = N.host_loaded(cfg, lm_tensors, dtype=torch.bfloat16)
    assert loaded.head.data_ptr() == loaded.embed.data_ptr()
    tower = LV.LightOnOCRVisionTower(vcfg, v_tensors, device="cpu", out_dtype=torch.bfloat16, fp32=False)

    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16, kv_fp8=False)
    rt = Runtime(model, device="cpu")

    # 1. Text-only logits parity vs HF
    text_ids = [1, 5, 12, 23, 7, 31, 4]
    with torch.no_grad():
        ref_logits = hf_model(input_ids=torch.tensor([text_ids])).logits[0, -1].float()
    st = rt.new_state()
    got_logits = rt.prompt(st, text_ids, head="last")[0].float()
    cos_sim = torch.nn.functional.cosine_similarity(ref_logits.unsqueeze(0), got_logits.unsqueeze(0)).item()
    assert cos_sim > 0.9995, f"text logits cosine={cos_sim}"
    assert int(got_logits.argmax()) == int(ref_logits.argmax())

    # 2. Multimodal prompt with odd-patch image (20x28 -> 5x7 patches -> 2*3 = 6 image tokens)
    pv_chw = torch.randn(1, 3, 20, 28, dtype=torch.bfloat16)
    patches, grid = LV.pack_chw_to_patches(pv_chw, 4)
    img = LV.LightOnOCRImage(pixel_values=patches, grid=grid, digest=LV.digest_of(patches, grid), source="data")
    assert img.tokens(2) == 6
    raw_ids = [1, 2, 15, 8, 9]
    exp_ids, spans = LV.expand(raw_ids, [img], 15, merge=2)
    assert len(exp_ids) == 10 and exp_ids[2:8] == [15] * 6

    with torch.no_grad():
        ref_mm = hf_model(
            input_ids=torch.tensor([exp_ids]),
            pixel_values=pv_chw,
            image_sizes=torch.tensor([[20, 28]]),
        ).logits[0, -1].float()

    mm = LV.MMContext(exp_ids, spans, [img], tower, cfg)
    assert mm.delta == 0
    st_mm = rt.new_state()
    st_mm.mm = mm
    got_mm = rt.prompt(st_mm, exp_ids, head="last")[0].float()
    cos_mm = torch.nn.functional.cosine_similarity(ref_mm.unsqueeze(0), got_mm.unsqueeze(0)).item()
    assert cos_mm > 0.999, f"multimodal logits cosine={cos_mm}"
    assert int(got_mm.argmax()) == int(ref_mm.argmax())

    # 3. Multi-chunk prefill split right across the image span (chunk=5) must match single-chunk
    st_chunk = rt.new_state()
    st_chunk.mm = LV.MMContext(exp_ids, spans, [img], tower, cfg)
    rt.prompt(st_chunk, exp_ids[:5], head="none")
    got_chunk = rt.prompt(st_chunk, exp_ids[5:], head="last")[0].float()
    assert torch.allclose(got_mm, got_chunk, atol=2e-2, rtol=2e-2)
    assert int(got_chunk.argmax()) == int(got_mm.argmax())

    # 4. Self-check: twin, chain verify, tree verify + moved commit, and 2-lane verify_multi bitwise equal
    st_a, st_b, st_c = rt.new_state(), rt.new_state(), rt.new_state()
    rt.prompt(st_a, [1, 5, 12, 23], head="last")
    rt.prompt(st_b, [1, 5, 12, 23], head="last")
    rt.prompt(st_c, [1, 5, 12, 23], head="last")

    chain_toks = [7, 31, 4]
    serial_lgs = []
    for t_ in chain_toks:
        rb = rt.decode(t_, st_a)
        st_a.length += 1
        serial_lgs.append(rb["logits"][0].clone())
    rb_b = rt.verify(chain_toks, [-1, 0, 1], st_b)
    for j in range(3):
        assert torch.equal(rb_b["logits"][j], serial_lgs[j])
    rt.commit(st_b, [0, 1, 2])
    rb_c = rt.verify([7, 55, 31, 44, 4], [-1, 0, 0, 2, 2], st_c)
    for j, row in enumerate((0, 2, 4)):
        assert torch.equal(rb_c["logits"][row], serial_lgs[j])
    rt.commit(st_c, [0, 2, 4])
    assert torch.equal(rt.decode(9, st_a)["logits"][0], rt.decode(9, st_c)["logits"][0])

    st_l0, st_l1 = rt.new_state(), rt.new_state()
    rt.prompt(st_l0, [1, 5, 12], head="last")
    rt.prompt(st_l1, [2, 9, 18, 27], head="last")
    lone0 = rt.verify([7, 8, 9], [-1, 0, 1], st_l0)["logits"].clone()
    lone1 = rt.verify([4, 5], [-1, 0], st_l1)["logits"].clone()
    rbs = rt.verify_multi([
        ([7, 8, 9], [-1, 0, 1], st_l0),
        ([4, 5], [-1, 0], st_l1),
    ])
    assert torch.equal(rbs[0]["logits"], lone0)
    assert torch.equal(rbs[1]["logits"], lone1)

    # 5. JointServing protocol check
    srv = JointServing(rt, 128, D.FAMILY, cfg)
    assert protocol.check(srv) == []
    assert srv._images is True and srv.caps.side_slots is True and srv.caps.joint_plain is True


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test_registry_discovery_and_config_validation(Path(td))
    test_preprocessor_pack_roundtrip_and_odd_patch_grid()
    test_tokenizer_normalization_and_empty_text_transcription()
    test_vision_tower_parity_vs_transformers_lighton_ocr()
    test_full_vlm_llm_and_multimodal_parity_vs_transformers()
    print("ALL lightonocr tests PASSED")
