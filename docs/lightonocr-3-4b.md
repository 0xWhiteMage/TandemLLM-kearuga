# LightOnOCR-3-4B in TandemEngine

TandemEngine serves `lightonai/LightOnOCR-3-4B` (`Qwen3_5ForConditionalGeneration`, 4B BF16, Apache-2.0) natively through the `qwen3_5` engine with thinking disabled by default (`REASONING_EFFORT=off`).

## Architecture

- **Language backbone:** 32-layer Qwen3.5 hybrid architecture (24 Gated DeltaNet linear-attention layers + 8 full-attention 16Q/4KV layers with `head_dim=256`, output gates, QK-norm, interleaved 3D M-RoPE `[11, 11, 10]` at `theta=10,000,000`, `hidden_size=2560`, dense SwiGLU `intermediate_size=9216`, tied `248,320`-token embeddings, 32 KiB/tok BF16 KV cache).
- **Vision tower:** 24-layer Qwen3.5 ViT (`hidden_size=1024`, `intermediate_size=4096`, `16` heads, `patch_size=16`, `temporal_patch_size=2`, `spatial_merge_size=2`, `2304` learned `48x48` bilinear position embeddings, 2D RoPE, projecting to `2560`).
- **Prompt modes:**
  - **Transcription mode:** send an image-only user message (`[{"type": "image_url", ...}]`, or empty text `""`) to obtain full-page Markdown with HTML tables and LaTeX formulas.
  - **Grounding mode:** include `{"type": "text", "text": "grounding"}` to receive labeled bounding-box regions (`![title](x1,y1,x2,y2)`, `![table]`, `![image]`, `![chart]`, etc., normalized to 0–1000).

## Serving Profile

```bash
bash ops/use-profile.sh lightonocr-3-4b-bf16
```

For manual loopback testing:

```bash
python -u server/app.py \
  --host 127.0.0.1 --port 8100 \
  --model ~/models/lightonocr-3-4b \
  --drafter lookup --tree --sampled-tree det \
  --side-precapture off --side-slot-const-gb 0.5 \
  --reasoning-effort off \
  --vision on \
  --max-len 32768 --parallel 4 --kv-pool on
```

## Verification & Benchmarks (DGX Spark GB10)

Measured on DGX Spark GB10 (co-resident beside a 35B primary chat model, `--drafter lookup --tree --sampled-tree det` with fused GDN/attention/add-norm kernels):

- **Load & memory (4 parallel lanes, `max_len=16,384`, stateless OCR gateway mode):** `~22.9 s` (`9.87 GiB` allocated / `10.1 GiB` reserved; fits co-resident beside both a 35B primary model and a 1B OCR worker).
- **Steady & multi-page decode throughput:** `27.6–36.3 tok/s` (1 lane), `74.1 tok/s` (2 lanes), `130.1–132.0 tok/s` (4-lane synthetic 4-page PDF / steady decode — a `6.7x` improvement over unbatched eager `--drafter none` at `19.3 tok/s`, with lossless exact BF16 outputs).
- **End-to-end `/v1/ocr` throughput (including parallel JPEG PDF rendering + 2,894-token vision prefill per page):** `31.7 tok/s` single page, `63.4 agg tok/s` on a 7-page scanned PDF (`138.6 s` total, `19.8 s/page`).
