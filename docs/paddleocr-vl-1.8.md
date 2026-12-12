# PaddleOCR-VL-1.8 in TandemEngine

TandemEngine provides native support for [`PaddlePaddle/PaddleOCR-VL-1.8`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) via the declarative `paddleocr_vl` model family (`engine/models/paddleocr_vl/`).

## Architecture

- **Language Backbone (ERNIE-4.5-0.3B):** 18 decoder layers, `hidden_size=1024`, dense SwiGLU MLP (`intermediate_size=3072`), 16Q/2KV GQA (`head_dim=128`, no QK-norm, no bias), standard RMSNorm (`eps=1e-5`), untied `103,424`-token vocabulary, `131,072`-token context window, `18 KiB/tok` BF16 KV cache.
- **3D Contiguous M-RoPE:** Full-head NeoX split-half rotary embeddings (`rope_theta=500000`) with contiguous axes (`mrope_section=[16, 24, 24]` mapping `[0]*16 + [1]*24 + [2]*24` across `(t, h, w)`).
- **Vision Tower & Projector:** 27-layer SigLIP/NaViT dynamic-resolution ViT (`hidden_size=1152`, `16` heads, `patch_size=14`, bilinearly interpolated `27x27` learned position embeddings, 2D RoPE at `theta=10000`, `gelu_pytorch_tanh`) followed by `mlp_AR` (`pre_norm` with `eps=1e-5`, 2x2 raster-to-block spatial merge `4608 -> 4608 -> 1024` with exact GELU).
- **Image Preprocessor:** Dynamic `smart_resize` (`factor=28`, `min_pixels=112896`, `max_pixels=1003520`), PIL bicubic resampling, `1/255` rescale, `0.5/0.5` mean/std normalization, `temporal_patch_size=1`, raster patch ordering.

## Serving

Use profile `paddleocr-vl-1.8-bf16` or launch directly against a downloaded checkpoint:

```bash
python -u server/app.py --host 127.0.0.1 --port 8100 \
  --model ~/models/paddleocr-vl-1.8 \
  --max-len 131072 --parallel 8 --kv-pool on --vision on --drafter mtp
```

Send standard OpenAI `/v1/chat/completions` requests with a document image (`data:image/...;base64,...` or `https://...`) and one of the official task prompts:

- `OCR:`
- `Table Recognition:`
- `Formula Recognition:`
- `Chart Recognition:`
- `Spotting:`
- `Seal Recognition:`

## Family Knobs

| Variable | Default | Description |
| :--- | :--- | :--- |
| `QWEN38_PADDLEOCR_VL_GRAPHS` | `1` | Enable CUDA graphs for decode, verify, and joint multi-lane steps. |
| `QWEN38_PADDLEOCR_VL_VISION_FP32` | `1` | Run the 27-layer vision tower + `mlp_AR` in FP32 with TF32 disabled (`0` selects BF16). |
| `QWEN38_PADDLEOCR_VL_KV_FP8` | `0` | Optional FP8 E4M3 KV cache (`0` keeps native BF16 KV at 18 KiB/token). |

## Verification & Benchmarks (DGX Spark GB10)

Measured on DGX Spark GB10 (co-resident beside a 35B primary chat model):

- **Upstream HF CUDA parity (synthetic invoice, `torch.bfloat16`):**
  - Preprocessor max abs diff: `1.19e-7`
  - Full multimodal logits cosine similarity vs upstream Hugging Face: `0.999864` (`top-1` exact match)
  - CUDA row-invariance (`self_check` + `M=1` vs `M=16` verify): bitwise identical (`PASS`)
  - Vision tower encode (`609` merged tokens): `658.3 ms` in strict FP32 (`allow_tf32=False`) vs `152.6 ms` in BF16
- **Throughput & memory (4 parallel lanes, `max_len=16,384`):**
  - Load time: `~15.2 s` (`2.79 GiB` allocated / `3.46 GiB` reserved)
  - 2,048-token prefill: `32,345 tok/s`
  - Single-page OCR decode: `194.6 tok/s` (`8.6 s` wall for 1,670 tokens)
  - 7-page multi-page PDF through `/v1/ocr`: `19.97 s` wall (`2.85 s/page`, `397.2 agg tok/s`)
