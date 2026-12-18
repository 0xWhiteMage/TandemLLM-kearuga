# NemoChonk-Nano-95B-A7B

Mistral's NemoChonk-Nano-95B-A7B is a 100.2B multimodal mixture-of-experts model (95.2B text MoE with 6.7B active parameters per token, a 1-layer sequential MTP speculation head, and a 30-layer Pixtral vision tower). TandemEngine serves it across up to 8 concurrent 1,048,576-token (1M) lanes with paged KV pooling on one NVIDIA DGX Spark (GB10, 128 GB unified memory) through three public EXL3 packs: two standalone ALL-EXL3 packs that need no separate 60 GB base download, and one 3.27 GB EXL3 quality overlay over the official MXFP4 base checkpoint.

## Architecture

| part | NemoChonk-Nano-95B-A7B |
|-|-|
| backbone | 40 hybrid decoder layers on 3-stream wide residuals (`ResidualWide`) |
| mixers | 32 Gated Delta-Product (GDP-3 rank-3 Householder) linear-attention layers + 8 sparse MQA layers with DSA top-2,048 indexer and FP8 group-128 KV cache |
| MLP | 4 dense non-gated clamped-ReLU2 layers + 28 dual-input shortcut latent MoE layers (512 routed experts, top-10 active, plus 1 shared dense expert) + 8 mixer-only layers |
| state a token | 4,224 bytes (FP8 group-128 KV + DSA indexer keys across the 8 sparse MQA layers); GDP-3 linear state is constant per lane |
| context | 1,048,576 tokens (1M) in the checkpoint; shipped DGX Spark profiles default to the full 1,048,576-token window across 8 lanes with `QSE_KV_POOL=on` |
| speculation | native 1-layer sequential MTP head paired with a 49,152-vocabulary NVFP4 draft head and lookup drafter (`W=3` solo, `W=2` at 2 to 8 lanes) |
| tool calling | `bracket_args` (`[TOOL_CALLS]{fn}([CALL_ID]{id})?[ARGS]{json}`), supporting single, parallel, and streaming calls |
| images | 30-layer Pixtral vision tower + 2×2 patch merger (`engine/models/nemochonk/vision.py`) running in IEEE FP32 with TF32 off |

All shared engine additions live under `engine/methods/` and `tools/` without family-specific forks: `ResidualWide`, `MixGDP`, `IndexDSA`, `AttnSparseMQA`, `SequentialMTPHead`, `MXFP4MoEBank`, `Relu2Bank` with 1-CTA counting-sort grouping, split-V `dense_keyed_draws`, scalar-arg `Ptr8` multi-lane DSA/MQA kernels, and `bracket_args` tool-call parsing.

## Packs and collection

All three packs are public on Hugging Face with no token needed in [one Hugging Face collection](https://huggingface.co/collections/0xBakeer/nemochonk-nano-95b-a7b-exl3-for-tandemllm-6b255072b7c63ab4a5b0a106) (`NemoChonk-Nano-95B-A7B: EXL3 for TandemLLM`). Each standalone pack bundles the non-expert base trunk, MTP weights, 30-layer Pixtral vision tower, tokenizer, EXL3 trunk, 5-bit EXL3 output head, 48k NVFP4 draft head, and EXL3 routed experts so TandemEngine auto-detects and loads it directly from `--model`.

| profile | Hugging Face repository | packaging | GPU load / 64k peak | routed experts | mean 4-domain KL | 64k needles |
|-|-|-|-|-|-|-|
| `nemochonk-exl3-hybrid-3.14` (default) | `0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-Hybrid-3.14` | standalone ALL-EXL3 | 42.7 GB / 47.9 GB | 8 sensitive layers @ 3.5b + 20 @ 3.0b | 0.0437 | 4/4 |
| `nemochonk-exl3-3.0` | `0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-3.0` | standalone ALL-EXL3 | 41.1 GB / 46.3 GB | all 28 layers @ 3.0b | 0.0489 | 4/4 |
| `nemochonk-exl3-h2-mxfp4` | `0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-H2-MXFP4` + `mistralai/NemoChonk-Nano-95B-A7B-Preview` | 3.27 GB overlay + base | ~54.0 GB | native MXFP4 (4.25b) | 0.0182 | 4/4 |

Installing both standalone packs under `~/models` shares 35.6 GB of identical files via hard links in `ops/fetch_weights.py`.

## Benchmarks on DGX Spark GB10

Measured on one NVIDIA DGX Spark (GB10, 128 GB unified memory, 121.6 GiB usable) running live HTTP on port 8000 (`--max-len 131072 --parallel 8 --drafter mtp --vision on`, thinking on, `T=1.0`, `top_p=1.0`, `min_p=0.005`, prose 256 tokens unless noted, 627 of 627 requests with 0 errors, 35 of 35 load-time `self_check` cases bit-exact on every tier).

![NemoChonk-Nano-95B-A7B 3 EXL3 quant tiers overview](media/nemochonk-v0230-benchmarks.png)

### Decode and multi-lane concurrency

| profile | plain M=1 | verify M=32 | x1 Prose (A / B) | x1 Greedy | x1 Code | x2 | x3 | x4 Prose / Prose512 / Greedy | x8 Wall / Steady |
|-|-|-|-|-|-|-|-|-|-|
| `nemochonk-exl3-h2-mxfp4` | 48.9 tok/s | 65.6 ms | 70.8 / 69.4 | 70.5 | 78.9 | 103.3 | 125.2 | 142.2 / 138.7 / 147.7 | 180.6 / 226.1 |
| `nemochonk-exl3-hybrid-3.14` (default) | 50.9 tok/s | 43.2 ms | 72.3 / 71.4 | 77.0 | 80.2 | 107.9 | 137.3 | 151.5 / 157.6 / 160.5 | 208.4 / 247.9 |
| `nemochonk-exl3-3.0` | 51.4 tok/s | 42.7 ms | 74.9 / 78.2 | 81.4 | 78.8 | 109.9 | 137.5 (138.5 B) | 159.3 / 159.4 / 163.2 | 214.1 |

![Multi-lane decode scaling and verify latency](media/nemochonk-v0230-decode-scaling.png)

### Cold prefill and unified memory

`Relu2Bank` declares cut-invariant chunk batching (`Props(True, "R", False)`, verified 0-bit identical across `T=1..4096`), so `WindowJointServing` (`window=4`) processes 4,096 tokens per expert pass and holds 98.5 % of peak prefill throughput out to 65,536 tokens. Sequential `readinto` with `POSIX_FADV_SEQUENTIAL` and `POSIX_FADV_DONTNEED` replaces CPU `mmap` on unified memory, dropping cold 32 to 33 GiB expert load time from 214.8 s down to 13.7 to 17.1 s (12.6x faster).

| profile | prefill 512 | prefill 8,192 | prefill 32,768 | prefill 65,536 | GPU load | 64k peak | free unified RAM |
|-|-|-|-|-|-|-|-|
| `nemochonk-exl3-h2-mxfp4` | 2,106 tok/s | 3,431 tok/s | 3,447 tok/s | 3,376 tok/s | ~54.0 GB | ~59.2 GB | ~62.4 GB |
| `nemochonk-exl3-hybrid-3.14` (default) | 2,027 tok/s | 2,950 tok/s | 2,995 tok/s | 2,926 tok/s | 42.7 GB | 47.9 GB | 73.7 GB |
| `nemochonk-exl3-3.0` | 2,061 tok/s | 2,982 tok/s | 3,028 tok/s | 2,971 tok/s | 41.1 GB | 46.3 GB | 75.3 GB |

![Flat 64k prefill scaling and unified memory headroom](media/nemochonk-v0230-prefill-memory.png)

### Quality vs speed and per-layer sensitivity

Hessian-calibrated per-layer output NMSE across all 28 MoE layers shows eight layers (`L03`, `L04`, `L05`, `L07`, `L10`, `L12`, `L32`, `L33`) account for the sharpest 3.0-bit quantization error. Upgrading only those 8 layers to 3.5 bits cuts per-layer NMSE by 21 % to 50 % and reduces held-out code KL by 14.8 % (`0.0628` to `0.0535`) for 1.5 GiB of extra memory.

| profile | prose KL | code KL | think KL | multi KL | prose NLL delta | code NLL delta | think NLL delta | multi NLL delta | 64k needles |
|-|-|-|-|-|-|-|-|-|-|
| `nemochonk-exl3-h2-mxfp4` | 0.0165 | 0.0222 | 0.0218 | 0.0122 | +0.0052 | +0.0069 | +0.0063 | +0.0097 | 4/4 |
| `nemochonk-exl3-hybrid-3.14` (default) | 0.0437 | 0.0535 | 0.0447 | 0.0327 | +0.0225 | +0.0346 | +0.0201 | +0.0303 | 4/4 |
| `nemochonk-exl3-3.0` | 0.0469 | 0.0628 | 0.0492 | 0.0367 | +0.0238 | +0.0352 | +0.0154 | +0.0353 | 4/4 |

![Quality vs speed Pareto and all 28 MoE layers sensitivity](media/nemochonk-v0230-quality-sensitivity.png)

## Known limits

- Shipped profiles enable the checkpoint's full 1,048,576-token (1M) window across 8 pooled lanes (`4,224 B/tok`, `4.125 GiB` per full 1M lane); needle recall checks pass at 64k across all three tiers and past 210k live, while full 1M-token prompts remain untested.
- Structured JSON-schema output (`structured`) remains `false` on the model card until full live constrained-output verification completes.
- Standard `tools/parallel_card.py` (`card-v1`) JSON logs and a full 69-scenario `tool-eval-bench` run are not populated yet; the tables above and `models/nemochonk-nano-95b-a7b/model.yaml` record the live HTTP measurements.
