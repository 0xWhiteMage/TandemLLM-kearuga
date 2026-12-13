# MiniCPM5-15B-A2.5B

OpenBMB's MiniCPM5-15B-A2.5B is a 15B-parameter sparse mixture-of-experts model with 2.5B active parameters per token. TandemEngine serves it on one NVIDIA DGX Spark (GB10, `sm_121a`) across up to 8 concurrent chats at a 262,144-token context window, paired with OpenBMB's official 5-layer DSpark drafter. On the default calibrated NVFP4 profile (`minicpm5-15b-a2.5b-nvfp4`), all 8 lanes fit in 13.88 GiB of allocated GPU memory (15.49 GiB reserved, leaving about 98.5 GiB of free system memory), cold HTTP prefill reaches 9,634 tok/s at 2k, 10,175 tok/s at 8k, 7,502 to 7,695 tok/s at 32k, 5,618 tok/s at 64k, 3,576 tok/s at 128k, and 1,973 tok/s at 248k tokens, single-stream code decode reaches 176.0 tok/s (greedy) / 192.8 tok/s (sampled), single-stream prose decode reaches 107.5 to 108.7 tok/s, 8 simultaneous prose streams reach 353.5 tok/s (333.1 tok/s sampled), and long-context served decode reaches 106.6 tok/s at 32k, 76.4 tok/s at 64k, and 53.1 tok/s at 128k tokens.

## The model

| part | MiniCPM5-15B-A2.5B |
|-|-|
| layers | 28 decoder layers: layer 0 dense SwiGLU (`intermediate_size` 12,288), layers 1 to 27 sparse MoE |
| attention | 32 query heads, 2 KV heads (16:1 GQA), `head_dim` 128, sigmoid output gate, no QK-norm, full-head NeoX RoPE with YaRN |
| MLP | 160 routed experts per MoE layer, top-16 per token (`intermediate_size` 512), FP32 sigmoid-plus-bias router (scale 3.66), plus 1 shared expert (`intermediate_size` 1,024) |
| KV state per token | 28,672 bytes for the 28 target GQA layers, plus 5,120 bytes for the paged DSpark drafter KV cache (33,792 bytes total) |
| context | 524,288 native YaRN window; 262,144 tokens per lane across 8 lanes on the shared KV pool in shipped profiles |
| reasoning | `<think>...</think>` blocks opened by the chat template |
| tool calls | XML-attribute plus CDATA format (`<function name="..."><param name="...">...</param></function>`, `--tool-format xml_attr`) |
| drafter | official 5-layer non-causal DSpark drafter (`openbmb/MiniCPM5-15B-A2.5B-DSpark`, 0.86 GB, `block_size` 7, anchor-first depth 7, rank-256 Markov head with exact Cauchy-Schwarz top-1 pruning and confidence head) |
| vision | text only (`vision: false`) |

*MiniCPM5-15B-A2.5B as the engine runs it (`engine/models/minicpm5_moe`).*

## Profiles and quality

Three public profiles ship with TandemEngine, and all three fetch `openbmb/MiniCPM5-15B-A2.5B-DSpark` (`0.86 GB`) automatically without a Hugging Face token.

| profile | checkpoint | download | weights + drafter in memory | KL vs BF16 | top-1 vs BF16 |
|-|-|-|-|-|-|
| `minicpm5-15b-a2.5b-nvfp4` (default) | [`tuevuong/MiniCPM5-15B-A2.5B-NVFP4`](https://huggingface.co/tuevuong/MiniCPM5-15B-A2.5B-NVFP4) | 10.31 GB + 0.86 GB | 9.59 GiB + 2.09 GiB | 0.0353 | 96.9 % |
| `minicpm5-15b-a2.5b-mxfp8` | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 30.02 GB + 0.86 GB | 16.6 GiB + 2.09 GiB | 0.011 | 98.4 % |
| `minicpm5-15b-a2.5b-bf16` | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 30.02 GB + 0.86 GB | 29.8 GiB + 2.09 GiB | 0.0 | 100.0 % |

Quality numbers compare 96 teacher-forced positions across 3 domains against `openbmb/MiniCPM5-15B-A2.5B` in BF16 on DGX Spark GB10. On the default imatrix NVFP4 pack, math scores KL 0.0076 (100.0 % top-1), code scores KL 0.0189 (96.9 % top-1), and prose scores KL 0.0794 (93.8 % top-1). On the apples-to-apples 3-domain 96-position harness comparing `a8906296` against `v0.19.0`, `a8906296` scores KL 0.06295 / 95.8 % top-1 against 0.06666 / 95.8 % on `v0.19.0` (strictly lower KL on math, code, and prose). Full fidelity and long-context logs sit in [`2026-12-04-long-context.json`](../models/minicpm5-15b-a2.5b/measurements/2026-12-04-long-context.json).

`minicpm5-15b-a2.5b-nvfp4` reads the checkpoint's compressed-tensors NVFP4 experts directly and quantizes BF16 dense projections to per-channel FP8 during streaming per-layer load, finishing a cold load in 3.4 s. `minicpm5-15b-a2.5b-mxfp8` streams the official BF16 checkpoint and quantizes routed experts on the fly to MXFP8 with FP8 dense projections. `minicpm5-15b-a2.5b-bf16` serves the full BF16 checkpoint as the quality reference.

## How the engine runs it

`engine/models/minicpm5_moe` registers the family on TandemEngine's shared `engine/methods` runtime without duplicating the serving loop, backed by dedicated SM121a CUDA kernels (`engine/models/minicpm5_moe/csrc/kernels/minicpm5_sm121.cu`).

- **Attention (`MiniCPM5AttnOp`):** `qkv` and `q_gate` are fused into one projection reusing pre-quantized FP8 activations from fused `add_rms_cuda`. Long prefill chunks (`L + T >= 4096` and `T >= 192`) run a custom SM121a FP8 MMA causal 16:1 GQA FlashAttention kernel (24 KiB SMEM, occupancy 3, K-mean smoothing), while short chunks and tail chunks (`T < 192`) dispatch to FlashInfer HND FA2. Decode and multi-lane verify run single-launch NeoX `qk_rope_prep` and progressive split-K (`24..248` splits) SM121a GQA with fused `sigmoid(gate)` and FP8 output quantization.
- **MoE & MLP (`MiniCPM5MoEOp`):** Decode and verify (`M <= 64`) fuse the always-active shared expert into the NVFP4 bank as expert `#160` (`E=161, k=17`), use a dedicated `M=1` FP32 streaming router GEMV (`route_fp32_gemv_m1_kernel`), and dispatch hybrid zero-SMEM `__ldg` NVFP4 MoE GEMMs (`M=1`, `M=2..8`, and `M=9..64` heavy-first active expert scheduling). Prefill chunks (`M > 64`) keep Layer 0 dense MLP in BF16 and run routed experts (`E=160`) through SM121a NVFP4 grouped GEMM (`tile_k=256` on FC2 at `M >= 4096`) with fused shared-expert gather-reduce (`fi_gather_reduce_bf16_k32_kernel<HAS_SHARED>`). On CUDA with graphs on, the load-time `self_check` passes all 67 cases across rows 1 to 64 with `first difference None`.
- **DSpark speculation (`dspark_head.py`):** The 5-layer drafter taps target outputs at layers `[1, 7, 13, 19, 25]` and proposes 7 tokens per round inside a single CUDA graph (`2.36 ms` at 2k, `3.78 ms` at 60k, `5.06 ms` at 124k; packed `2.50 ms` at `B=2`, `3.14 ms` at `B=4`, `5.09 ms` at `B=8`) using zero-SMEM fused NVFP4 projections with fused interleaved SwiGLU (`QWEN38_MINICPM5_DSPARK_PROJ=nvfp4`), wave-aligned double-buffered split-K attention, exact FP64-modulo RoPE (preventing long-context phase drift past 2k tokens), and a batched per-row FP8 Cauchy-Schwarz Markov kernel (`dspark_markov_cs_fp8_batch_step_cuda`). The per-position confidence head feeds calibrated step probabilities directly into StairCut (`ops/prices/minicpm5-15b-a2.5b/minicpm5-15b-a2.5b-nvfp4.dgx-spark.json`), with a per-request short-context skip reset. A zero-launch GPU commit updates accepted KV slots in place.

OpenBMB's `tokenizer.json` marks the XML tool tags (`<function`, `</function>`, `<param`, `</param>`, `<tool_call>`, `</tool_call>`) as special tokens. `MiniCPM5Tokenizer` (`engine/models/minicpm5_moe/tokenizer.py`) keeps those tags when `skip_special_tokens=True` while still stripping control tokens such as `<|im_end|>`. `server/api/toolformats/xml_attr.py` rewrites `<function name="..."><param name="...">...</param></function>` blocks and `<![CDATA[...]]>` payloads into TandemEngine's tool-call pipeline across both batch and streaming responses. Its `forced_regex` uses compact `avoiding("</param>")` matching so constrained decoding stays inside the 20,000-state DFA cap even when joined with a `response_format` JSON schema.

Up to 8 concurrent lanes share the paged KV pool (`QSE_KV_POOL=on`, `QSE_ROUND_RUNNER=1`, `QSE_RUNNER_PIPE=0`, `QSE_RUNNER_LANE_PLAIN=0`). Both single-stream and concurrent `2..8` lanes run packed fused-NVFP4 DSpark speculation jointly under StairCut, lifting aggregate multi-lane throughput on both greedy and sampled workloads.

## Speed

![MiniCPM5-15B-A2.5B SM121a prefill and 8-lane decode speedups on one DGX Spark](media/minicpm5-v0200-benchmarks.png)

### Served HTTP benchmarks (`minicpm5-15b-a2.5b-nvfp4`)

Measured on one NVIDIA DGX Spark with `tools/parallel_card.py` against the live 8-lane server (`--max-len 262144`, `X-Tandem: raw`, `cache_prompt: false`, suffix store off, response cache off, thinking off, `bench/card-prompts-v1.json`, 256 output tokens, 3-run medians, 2026-12-13). Raw JSON files: [`parallel-2026-12-13-nvfp4-greedy.json`](../models/minicpm5-15b-a2.5b/measurements/parallel-2026-12-13-nvfp4-greedy.json), [`parallel-2026-12-13-nvfp4-sampled.json`](../models/minicpm5-15b-a2.5b/measurements/parallel-2026-12-13-nvfp4-sampled.json), and [`2026-12-13-long-context.json`](../models/minicpm5-15b-a2.5b/measurements/2026-12-13-long-context.json).

Cold HTTP prompt prefill (`cached=0`):

| context | prompt tokens | first token (TTFT) | prefill tok/s (`2026-12-04`) | prefill tok/s (`2026-12-13`) | gain |
|-|-|-|-|-|-|
| 2k | 2,055 | 0.21 s | 9,768 | 9,634 | parity |
| 8k | 8,198 | 0.81 s | 9,468 | 10,175 (peak 10,195) | +7.5 % |
| 32k | 32,772 | 4.37 s | 7,432 | 7,502 (30k diverse: 7,695) | +1.0 to +3.5 % |
| 64k | 60,338 | 10.74 s | 5,418 | 5,618 | +3.7 % |
| 128k | 120,648 | 33.74 s | 3,383 | 3,576 | +5.7 % |
| 248k | 253,946 | 128.7 s | 1,973 | — | — |

Single-stream and concurrent `card-v1` decode (`at_once == N` verified via `/health`):

| workload | greedy (`2026-12-04`) | greedy (`2026-12-13`) | sampled (`2026-12-04`) | sampled (`2026-12-13`) |
|-|-|-|-|-|
| single stream, code | 164.5 tok/s | 176.0 tok/s (+7.0 %) | 163.6 tok/s | 192.8 tok/s (+17.8 %) |
| single stream, prose (`decode`) | 105.8 to 110.0 tok/s | 107.5 to 108.7 tok/s | 96.5 to 102.4 tok/s | 100.0 to 103.3 tok/s (+7.0 % C1) |
| 2 concurrent prose streams (`decode` / `wall`) | 157.6 / 150.4 tok/s | 158.6 / 150.8 tok/s | 155.3 / 149.4 tok/s | 153.6 / 147.7 tok/s |
| 4 concurrent prose streams (`decode` / `wall`) | 226.5 / 213.0 tok/s | 236.9 / 222.8 tok/s (+4.6 %) | 217.2 / 205.3 tok/s | 224.9 / 212.3 tok/s (+3.5 %) |
| 8 concurrent prose streams (`decode` / `wall`) | 336.8 / 307.4 tok/s | 353.5 / 322.9 tok/s (+5.0 %) | 319.9 / 293.7 tok/s | 333.1 / 305.5 tok/s (+4.1 %) |

Steady long-context served HTTP decode (`max_tokens=128`, greedy, `2026-12-13` vs `2026-12-04`):

| context | served decode (`2026-12-04`) | served decode (`2026-12-13`) | standalone M=1 plain latency | gain |
|-|-|-|-|-|
| 32k | 76.1 tok/s | 106.6 tok/s | 13.62 ms/tok (73.4 tok/s) | +40.1 % |
| 64k | 49.1 tok/s | 76.4 tok/s | 18.26 ms/tok (54.8 tok/s) | +55.6 % |
| 128k | 35.6 tok/s | 53.1 tok/s | 26.90 ms/tok (37.2 tok/s) | +49.2 % |

### In-process profile comparison

Standalone single-stream benchmarks on DGX Spark GB10 (0 greedy token diffs out of 128 across all three profiles; in-process rates are separate from served HTTP rates):

| profile | plain decode | DSpark math | DSpark code | DSpark prose |
|-|-|-|-|-|
| `minicpm5-15b-a2.5b-nvfp4` | 97.4 to 100.8 tok/s | 203.0 to 266.5 tok/s | 184.0 to 230.8 tok/s | 101.2 to 106.1 tok/s |
| `minicpm5-15b-a2.5b-mxfp8` | 73.4 tok/s | 192.3 tok/s | 175.6 tok/s | 64.1 tok/s |
| `minicpm5-15b-a2.5b-bf16` | 40.2 tok/s | 99.6 tok/s | 106.9 tok/s | 40.3 tok/s |

### Tool calling (`tool-eval-bench`)

Measured against live `minicpm5-15b-a2.5b-nvfp4` (`--backend strata`, `X-Tandem: raw`, seed 42, temperature 0, parallel 1; structured raw log in [`2026-12-04-tool-eval-bench.json`](../models/minicpm5-15b-a2.5b/measurements/2026-12-04-tool-eval-bench.json)):

- **Full 69-scenario run (2026-12-03, pre-DFA compaction):** scored 89 / 100 (121 of 136 points, deployability 87, responsiveness 82, 10 of 15 categories at 90 to 100 %, median turn latency 1,094 ms).
- **Targeted 6-scenario DFA-cap retest (2026-12-03, `55b44b75`):** the 5 scenarios that initially returned HTTP 400 or partial on the 20,000-state DFA cap (`TC-45`, `TC-65`, `TC-66`, `TC-67`, `TC-69`) all passed 2/2 after compacting `xml_attr.py:forced_regex` (10 of 12 points; only `TC-68` failed; median turn latency 1,294.8 ms), lifting the combined pass count to 61 of 69 full passes (127 of 138 points, 92.0 %).
- **33-scenario stress-certification subset (2026-12-04, certified commit `5b29c7ba`):** scored 97 / 100 (64 of 66 points, deployability 92, responsiveness 80, 12 of 13 tested categories at 100 %, including 5/5 on `TC-45`, `TC-65`, `TC-66`, `TC-67`, `TC-69`; 1 fail `TC-57`).

## What is not measured yet

Served multi-lane `tools/parallel_card.py` tables for `minicpm5-15b-a2.5b-mxfp8` and `minicpm5-15b-a2.5b-bf16` are not populated yet; their numbers above come from standalone in-process runs. A fresh full 69-scenario `tool-eval-bench` run on commit `5b29c7ba` (beyond the 33-scenario stress subset) and full 524,288-token prefill/decode beyond 262,144 tokens are not run yet.
