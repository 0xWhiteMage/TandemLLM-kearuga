# OCRia-1 in TandemEngine

TandemEngine serves `llamaindex/OCRia-1` (`Qwen3_5ForConditionalGeneration`, 4B BF16) natively through the `qwen3_5` engine with lossless local N-gram tree lookup (`--drafter lookup --tree --sampled-tree det`) and thinking disabled by default (`REASONING_EFFORT=off`).

## Architecture

- **Language backbone:** 32-layer Qwen3.5 hybrid causal backbone (24 Gated DeltaNet + 8 full-attention 16Q/4KV layers with `head_dim=256`, output gates, QK-norm, interleaved 3D M-RoPE `[11, 11, 10]` at `theta=10,000,000`, `hidden_size=2560`, dense SwiGLU `intermediate_size=9216`, explicit `lm_head.weight` `[248320, 2560]`, 32 KiB/tok BF16 KV cache).
- **Vision tower:** 24-layer Qwen3.5 ViT (`hidden_size=1024`, `intermediate_size=4096`, `16` heads, `patch_size=16`, `temporal_patch_size=2`, `spatial_merge_size=2`, `2304` learned bilinear position embeddings, projecting to `2560`).
- **Prompting:** Send a page image alongside the upstream OCRia-1 parsing prompt (`prompt.txt` bundled in the checkpoint, or a concise instruction such as `"Parse this page."`) for structured Markdown with HTML tables, chart-to-HTML tables, Mermaid diagrams, formatting tags, and LaTeX math.
- **Note on checkpoint metadata:** `config.json` declares `mtp_num_hidden_layers: 1`, while `model.safetensors` ships 724 BF16 tensors with zero `mtp.*` weights; serving uses `--drafter lookup --tree` (local per-request N-gram tree lookup with graphed 2-node fallback and 4-lane joint batching) instead of `--drafter mtp`. Optional attention-capture bounding-box extraction (`ocria_grounding/`) is not exposed via `/v1/chat/completions`.

## Serving Profile

```bash
bash ops/use-profile.sh ocria-1-bf16
```

## Verification & Benchmarks (DGX Spark GB10)

Measured on DGX Spark GB10 (co-resident beside a 35B primary chat model, `--drafter lookup --tree --sampled-tree det`, bundled `prompt.txt`, outer ```` ```markdown ```` fence stripped by the OCR gateway):

- **Load & memory (4 parallel lanes, `max_len=16,384`, stateless OCR gateway mode):** `~22.4 s` (`10.99 GiB` allocated; `>20 GiB` host `MemAvailable` remaining beside a 35B primary model).
- **End-to-end `/v1/ocr` throughput:** `28.8–36.9 tok/s` single page, `104.2–111.0 tok/s` on 4-page parallel synthetic PDFs/tables, `60.0 agg tok/s` on a dense 7-page scanned PDF (`143.7 s` total, `20.5 s/page`, including ~3,951-token prompt/vision prefill per page).
