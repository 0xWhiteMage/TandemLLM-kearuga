"""CPU unit tests for `llamaindex/OCRia-1` integration on the `qwen3_5` family."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from engine.config import load_config
from engine.models import architecture
from engine.vision import load_vision_config
from server import model_card
from server.api import thinking as thinking_mod


def _ocria_1_config() -> dict:
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "bos_token_id": None,
        "dtype": "float32",
        "eos_token_id": 248046,
        "image_token_id": 248056,
        "model_type": "qwen3_5",
        "pad_token_id": 248044,
        "tie_word_embeddings": True,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "video_token_id": 248057,
        "text_config": {
            "attention_bias": False,
            "attn_output_gate": True,
            "bos_token_id": None,
            "dtype": "float32",
            "eos_token_id": 248044,
            "full_attention_interval": 4,
            "head_dim": 256,
            "hidden_act": "silu",
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 8,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 262144,
            "model_type": "qwen3_5_text",
            "mtp_num_hidden_layers": 1,
            "num_attention_heads": 16,
            "num_hidden_layers": 32,
            "num_key_value_heads": 4,
            "partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "tie_word_embeddings": True,
            "vocab_size": 248320,
        },
        "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 24,
            "dtype": "float32",
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1024,
            "in_channels": 3,
            "intermediate_size": 4096,
            "model_type": "qwen3_5",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2560,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }


def test_ocria_1_routes_to_qwen3_5_and_loads_config(tmp_path: Path):
    raw = _ocria_1_config()
    assert architecture(raw).name == "qwen3_5"

    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": 248046, "pad_token_id": 248044}),
        encoding="utf-8",
    )

    tcfg = load_config(str(tmp_path))
    assert tcfg.num_hidden_layers == 32
    assert len(tcfg.attention_layers) == 8
    assert len(tcfg.linear_layers) == 24
    assert tcfg.hidden_size == 2560
    assert tcfg.eos_token_ids == [248046]

    vcfg = load_vision_config(str(tmp_path))
    assert vcfg is not None and vcfg.depth == 24 and vcfg.out_hidden_size == 2560


def test_ocria_1_card_and_thinking_default_off():
    c = model_card.card({
        "pack": "ocria-1-bf16",
        "max_len": 32768,
        "max_output": 4096,
        "vision": True,
        "effort_caps": {"low": 1024, "medium": 8192},
        "label": "ocria-1",
        "loaded": True,
        "max_images": 16,
    })
    assert c["model"] == "ocria-1"
    assert c["label"] == "OCRia-1"
    assert c["capabilities"]["vision"] is True
    assert c["capabilities"]["thinking"] is False
    assert c["capabilities"]["tools"] is False

    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}, {"type": "text", "text": "Parse this page."}]}]}
    off_body = thinking_mod.server_default_off(body)
    assert thinking_mod.read(off_body, strict=False).off is True


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        test_ocria_1_routes_to_qwen3_5_and_loads_config(Path(td))
    test_ocria_1_card_and_thinking_default_off()
    print("ALL ocria-1 tests PASSED")
