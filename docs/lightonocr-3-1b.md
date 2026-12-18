# LightOnOCR-3-1B in TandemEngine

TandemEngine serves `lightonai/LightOnOCR-3-1B` (`LightOnOCRForConditionalGeneration`, 1B BF16, Apache-2.0) natively through the declarative `lightonocr` family (`engine/models/lightonocr/`).

## Architecture

- **Language backbone (`Qwen3-0.6B`):** 28 full-attention GQA layers (`hidden_size=1024`, dense SwiGLU `intermediate_size=3072`, 16Q/8KV heads with `head_dim=128`, per-head QK-norm, RMSNorm `eps=1e-6`, standard 1D NeoX RoPE at `theta=1,000,000`, tied `151,936`-token vocabulary, `16,384` max context, 112 KiB/tok BF16 KV cache).
- **Vision tower (`Pixtral ViT` + 2x2 patch-merger projector):**
  - 24-layer Pixtral ViT (`hidden_size=1024`, `intermediate_size=4096` SwiGLU, `16` heads, `head_dim=64`, `patch_size=14`, `image_size=1540`, 2D Pixtral RoPE at `theta=10,000`, RMSNorm `eps=1e-5`, no bias).
  - Multimodal projector: RMSNorm (`eps=1e-6`) -> channel-first 2x2 `F.unfold` patch merger (`merging_layer` `4096 -> 1024`) -> `linear_1` (`1024 -> 1024`) -> exact GELU -> `linear_2` (`1024 -> 1024`).
  - Default FP32 vision execution with TF32 disabled (`LIGHTONOCR_VISION_FP32=1`).
- **Prompt modes:**
  - **Transcription mode:** send an image-only user message (`[{"type": "image_url", ...}]`, or empty text `""`) for full-page Markdown OCR.
  - **Grounding mode:** send `{"type": "text", "text": "grounding"}` alongside the image for bounding-box layout detection, image descriptions, and chart-to-HTML table extraction.

## Serving Profile

```bash
bash ops/use-profile.sh lightonocr-3-1b-bf16
```

For manual loopback testing:

```bash
python -u server/app.py \
  --host 127.0.0.1 --port 8100 \
  --model ~/models/lightonocr-3-1b \
  --drafter mtp \
  --vision on \
  --max-len 16384 --parallel 8 --kv-pool on
```

## Knobs

- `LIGHTONOCR_GRAPHS` (default `1`): enable CUDA graphs for decode, verify, and joint multi-lane passes.
- `LIGHTONOCR_VISION_FP32` (default `1`): run Pixtral ViT + projector in strict IEEE FP32 (TF32 disabled).
- `LIGHTONOCR_KV_FP8` (default `0`): opt-in e4m3 KV cache quantization.

## Verification & Benchmarks (DGX Spark GB10)

Measured on DGX Spark GB10 (co-resident beside a 35B primary chat model):

- **Upstream HF CUDA parity (synthetic invoice, `torch.bfloat16`, with HF `language_model.model.*` key remap):**
  - Preprocessor output: exact `torch.equal` match with `LightOnOcrProcessor`
  - Vision tower encode (`609` merged tokens): `514.6 ms` in strict FP32 (`allow_tf32=False`, cosine `0.999245` vs HF BF16) vs `136.0 ms` in BF16 (cosine `0.998686` vs HF BF16)
  - Full multimodal logits cosine similarity vs upstream Hugging Face: `0.999878` (`top-1` match, character-for-character greedy exact match over 64 generated tokens)
  - CUDA row-invariance (`self_check` 35/35 cases + `M=1` vs `M=16` verify): bitwise identical (`PASS`)
- **Throughput & memory (4 parallel lanes, `max_len=16,384`):**
  - Load time: `~15.4 s` (`2.93 GiB` allocated / `3.44 GiB` reserved)
  - 2,048-token prefill: `22,743 tok/s`
  - Single-page OCR decode: `109.4 tok/s` (`15.2 s` wall for 1,662 tokens)
  - 7-page multi-page PDF through `/v1/ocr`: `44.49 s` wall (`6.36 s/page`, `208.3 agg tok/s`)
