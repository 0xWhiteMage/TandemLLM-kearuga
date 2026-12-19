# Muse-Glimmer-1.5-30B in TandemEngine

![Muse-Glimmer-1.5-30B in TandemEngine v0.24.0 and TandemApp v0.19.0](media/release-v0.24.0-hero.png)

Native TandemEngine support for the [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) family (`muse_glimmer` architecture) on NVIDIA DGX Spark GB10 (`sm_121a`, 128 GB unified LPDDR5x).

## Architecture summary

The text backbone is a 52-layer dense transformer (`H = 6656`, `I = 19968`, `vocab = 202048`) with 3:1 hybrid attention. Thirty-nine layers run sliding-window attention (`W = 2048`) with NeoX RoPE (`theta = 500000`) and bounded BF16 ring caches. Thirteen layers (`3, 7, 11, ..., 51`) run global NoPE attention with BF16 global KV at `13,312 B/tok` (`13.0 KiB/tok`, or `3.25 GiB` per `262,144`-token slot and `13.0 GiB` per `1,048,576`-token slot). Attention uses gated 32Q / 2KV GQA (`D = 128`, `qk_scale_factor = 3.87`) with sandwich RMSNorms (weightless FP32 `pow` embed and QK norms, centered FP32 `rsqrt` `1e-5` pre-norms and `1e-8` post-norms, uncentered FP32 `pow` final norm) and a true FP32 `lm_head` (`output_multiplier = 0.19611613513818404`, `final_logit_softcapping = 20.0`).

DFlash-2 speculative decoding pairs all three profiles with Meta's 5-layer assistant ([`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), `1.87 GB` W4A16). It uses physical `block_size = 16`, grouped dynamic causal convolutions (`taps = 2`, `group_size = 16`, block-isolated), bidirectional-in-block plus SWA-2048 context attention over 5 entry-of-layer target taps `(1, 13, 25, 37, 49)`, and a rank-256 top-16 `CandidateSelector` over the shared raw target `lm_head` (`output_multiplier = 1.0`, no softcap).

Vision runs through the bundled 50-layer ViT-G/14 tower (`H = 1536`, `use_ij_pos_encoding = True`, Lanczos smart resize, channel-first `2x2` pixel shuffle, GELU adapter, weightless `pow` projection norm). TandemEngine supports both the ModelOpt MXFP8/NVFP4 vision weights in Meta's NVFP4 checkpoint and exact BF16 vision weights in the standalone EXL3-SC packs.

Tool calling and recipient channels run through the native `atem_xml` parser and streaming recipient-channel automaton (`to=self`, `to=commentary`, `to=user`, `to=<tool_name>`), with multi-`self` `ThinkBudget` and `tool_choice="required"` / named-function constrained decoding.

SM121a kernels and serving runtime combine `BLOCK_ROWS = 64` CUDA graphs with joint multi-lane graphs and empirically tuned strict-DFS DFlash-2 tree schedules (`C1: tree16_12_3`, `C2..C4: tree16_8_3_2_d12`, `C5: tree12_9_2`, `C6: tree10_7_2`, `C7: tree9_6_2`, `C8: tree8_6_1`). Decode runs single-launch SM121a `dflash2_tree_walk_cuda` (greedy, unseeded q-aware, seeded coupled Philox), CUDA-graphed DFlash-2 Graph A (pooled context feed) and Graph B (dynamic W4A4 5-layer backbone + raw head + `CandidateSelector`), single-launch `M = 1..64` Muse EXL3 decode (`k_muse_exl3_rows` with 4-way fused `qkv_gate`, exact fused SwiGLU-WHT128, fused FP32 softcap `lm_head`), packed 3-launch multi-lane target attention (`1,248` down to `156` launches at C8), and 1-launch `commit_muse_all` CUDA commit. Prompt prefill uses direct `mul1` to FP8 E4M3 EXL3 reconstruction (`196` to `200 TFLOPS` scalar `torch._scaled_mm` plus zero-`gu` MLP bridge), cached row-wise FP8 NVFP4 attention, `prefill_window = 4` layer-major chunking, and `TapSink.contiguous_suffix_start()` + `ctx_floor` for prefix-cache speculative resumption.

## Supported profiles and quality (DGX Spark GB10)

All three profiles live in [one Hugging Face collection](https://huggingface.co/collections/0xBakeer/muse-glimmer-15-30b-exl3-sc-for-tandemllm-6b267bceebf8f90a44b796b8) and passed the 67-case load-time `self_check` (`rows = 64`, `chain 2..64`, `tree 5`, `lanes 32+32`, `image 64`) with `first_diff = None` (bit-exact across all rows).

| Profile | Hugging Face repository | Format | Disk / Decode weights | WikiText-2 PPL (BF16 `6.5249`) | Held-out PPL | KL(A, B) vs BF16 | Top-1 vs BF16 |
|-|-|-|-|-|-|-|-|
| `muse-glimmer-1.5-30b-nvfp4` | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | Official ModelOpt NVFP4 (W4A4 MLP + W4A16 attn/embed/head) | 17.43 / 14.91 GB | not measured | not measured | not measured | 91/100 tool-eval-bench |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` | [`0xBakeer/TandemLLM-Muse-Glimmer-1.5-30B-EXL3-3.25-H5`](https://huggingface.co/0xBakeer/TandemLLM-Muse-Glimmer-1.5-30B-EXL3-3.25-H5) | Standalone EXL3-SC `mul1` (K3 to K5, H5, BF16 embed + vision) | 17.61 / 11.08 GB (`-25.7 %`) | 6.7228 (`+0.1979`) | 2.1333 | 0.04442 | 92.23 % |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` | [`0xBakeer/TandemLLM-Muse-Glimmer-1.5-30B-EXL3-4.00-H6`](https://huggingface.co/0xBakeer/TandemLLM-Muse-Glimmer-1.5-30B-EXL3-4.00-H6) | Standalone EXL3-SC `mul1` (K3 to K6, H6, BF16 embed + vision) | 20.14 / 13.61 GB (`-8.7 %`) | 6.5944 (`+0.0695`) | 2.1292 | 0.02116 | 94.82 % |

## DGX Spark GB10 measurements (2026-12-19)

![Muse-Glimmer-1.5-30B three quant tiers benchmark overview](media/muse-glimmer-v0240-benchmarks.png)

### Canonical StairCut target step timings and prefill curve

| Profile | Class 1 (`256` tok) Plain / Chain-16 | Class 256 (`98k` tok) Plain / Chain-16 | prefill `8k` | prefill `32k` | prefill `128k` | Vision `560×392` PNG |
|-|-|-|-|-|-|-|
| `muse-glimmer-1.5-30b-nvfp4` | 72.65 / 74.68 ms | 79.67 / 88.84 ms | 3,322.2 tok/s (`+24.3 %`) | 2,954.3 tok/s (`+20.1 %`) | 2,101.5 tok/s (`+12.0 %`) | 1,233 ms (HTTP TTFT) |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` | 52.25 / 56.94 ms | 59.11 / 69.12 ms | 2,175.7 tok/s (`+84.5 %`) | 2,020.7 tok/s (`+65.1 %`) | 1,527.7 tok/s (`+45.6 %`) | 269.7 ms (tower) |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` | 64.18 / 68.83 ms | 72.18 / 81.04 ms | 2,093.7 tok/s (`+66.8 %`) | 1,949.4 tok/s (`+61.9 %`) | 1,489.6 tok/s (`+43.1 %`) | 253.6 ms (tower) |

NVFP4 prefill runs the 52 MLP blocks on GB10 FP4 Tensor Cores (`static_w4a4` stripped at `M = 4096`) and cached row-wise FP8 attention (`strip_m = 1024/4096`) under `prefill_window = 4` (`0.000000` snapshot parity). It reaches `3,322.2 tok/s` at `8k`, `2,954.3 tok/s` at `32k`, and `2,101.5 tok/s` at `128k`. EXL3-SC prefill reconstructs `mul1` weights straight into FP8 E4M3 (`scale = 128.0`) for `196` to `200 TFLOPS` scalar `torch._scaled_mm` with a zero-`gu` fused MLP bridge (`KL_33 = 0.000095`, `100 %` Top-1, `32k NIAH PASS`), lifting `8k` prefill by `+84.5 %` (`2,175.7 tok/s`) while single-launch 64-row EXL3 decode drops `3.25-h5` target steps to `52.25 ms` plain and `56.94 ms` chain-16 (`-28 %` vs NVFP4).

![Phase 2 kernel optimization gains across prefill and multi-lane decode](media/muse-glimmer-v0240-before-after.png)

### DFlash-2 decode and joint concurrency throughput

Locked DFlash-2 multi-sibling trees (lossless greedy and sampled `T=1.0, p=0.95, k=64`):

| Profile | C=1 Greedy avg (Code / Math / Prose) | C=1 Sampled avg | Joint C=4 Greedy / Sampled (`tree16_8_3_2_d12`) | Joint C=8 Greedy / Sampled (`tree8_6_1`) | Round time (C=8 Greedy) |
|-|-|-|-|-|-|
| `muse-glimmer-1.5-30b-nvfp4` | 52.4 to 54.3 tok/s (36.2 / 83.9 / 37.0) | 49.8 to 55.9 tok/s | 158.5 / 149.6 tok/s | 244.0 / 236.5 tok/s | 114.2 ms |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` | 73.0 tok/s (49.9 / 126.7 / 42.4) | 62.3 tok/s | 163.7 / 166.2 tok/s | 281.3 / 260.4 tok/s | 103.2 ms |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` | 54.6 tok/s (43.6 / 83.7 / 36.5) | 52.7 tok/s | 160.1 / 140.4 tok/s | 249.6 / 243.6 tok/s | 110.1 ms |

![Multi-lane decode scaling and 98k verify latency](media/muse-glimmer-v0240-decode-scaling.png)

### Live 8-lane serving, 1M context, and memory

Under live 8-slot `262k` stress testing (`kv_pool` on, vision on), `muse-glimmer-1.5-30b-nvfp4` holds `27.09 GiB` idle and `30.44 GiB` post-stress (`79.06 GiB` free; `0` KV pool reclaims, `0` refused). `muse-glimmer-1.5-30b-exl3-3.25-h5` holds `21.91 GiB` idle and `25.50 GiB` post-stress (`83.70 GiB` free; `0` reclaims, `0` refused).

On live served HTTP (`8 × 262k`), NVFP4 averages `54.6 tok/s` C=1 greedy (`93.8` math, `38.2` prose, `31.7` code) and `44.2 tok/s` sampled, scaling to `170.3 greedy / 154.9 sampled / 160.2 seeded` at C=4 and `285.1 greedy / 263.7 sampled / 268.4 seeded tok/s` steady at C=8 (`118.5` to `120.5 ms/round`, `between = 0.29 ms`, HTTP dec-agg `161.4` to `174.4 tok/s`), with 50L vision at `1,283 ms` TTFT (`45.5 tok/s`) single and `1,159 ms` TTFT (`70.7 tok/s`) dual.

On the same live served HTTP suite, EXL3-SC `3.25-h5` averages `66.7 tok/s` C=1 greedy (`114.4` math, `51.5` prose, `34.1` code) and `65.9 tok/s` sampled (`88.0` math, `54.9` prose, `54.8` code), scaling to `202.2 greedy / 187.7 sampled / 184.1 seeded` at C=4 and `323.3 greedy / 304.3 sampled / 305.1 seeded tok/s` steady at C=8 (`105.2` to `107.5 ms/round`, `between = 0.27 ms`, HTTP dec-agg `192.4` to `195.5 tok/s`), with 50L BF16 vision at `1,175 ms` TTFT (`52.5 tok/s`) single and `1,447 ms` TTFT (`105.2 tok/s`) dual.

Prefix-cache restoration (`TapSink.contiguous_suffix_start` + `ctx_floor` + `prefill_window=4`) after 8-slot churn cuts `4,096`-anchor TTFT by `3.74x` to `6.23x` on NVFP4 (`2,130 ms` cold to `342` to `569 ms` warm, `36.4 tok/s` speculative resume) and `4.55x` to `6.03x` on EXL3-SC `3.25-h5` (`3,766 ms` cold to `625` to `827 ms` warm, `49.8 tok/s` speculative resume) with `0` plain-decode fallbacks.

Default serving uses `MAX_LEN=1048576` (`8 × 1M` slots on `kv_pool`, `86.82 GiB` free at idle on NVFP4 with `self_check = True`). DFlash-2 RoPE tables size up to `max_len` with graph invalidation at `1M`, and `k_muse_glimmer.py` caps global split-K scratch at `MAX_GLOBAL_NS = 512`. Tests passed at `512k` and `1,048,576` positions alongside live `269,592`-token needle recall. Across `2,833` live served stress rounds (`0` plain fallbacks, `0` runner errors, `0` tracebacks), verification confirmed exact needle recall at `32k` (`2,932.5 tok/s` NVFP4 / `1,921.9 tok/s` EXL3-SC) and `64k` (`2,565.4 tok/s` NVFP4 / `1,785.2 tok/s` EXL3-SC). It also confirmed `7/7` ATEM XML tool modes with prompt-injection defense, streaming and non-streaming `reasoning_tokens` parity with strict JSON schema (`enable_thinking=False`), single and dual-image 50L ViT-G/14 vision, mid-stream `SO_LINGER` TCP RST recovery (`0` leaked slots), and 100 % bit-exact `T=0` and `seed=42` repeat determinism.

![Quantization quality, fidelity, and unified memory headroom](media/muse-glimmer-v0240-quality-memory.png)

### Official `tool-eval-bench 2.8.0` (`muse-glimmer-1.5-30b-nvfp4`)

Measured on bare TandemEngine (`X-Tandem: raw`, `reasoning_effort = xhigh`, `seed = 42`, `temperature = 0`, `--parallel 1`, all 69 of 69 scenarios with zero exclusions; raw log in `models/muse-glimmer-1.5-30b/measurements/2026-12-19-tool-eval-bench.json`).

Score is `91 / 100` (`125 / 138` points, `58` full pass, `9` partial, `2` fail on `TC-33` and `TC-43`, `11 / 15` categories at `100 %`, `0` safety warnings, `toolset_deltas = 0/0/0`). Four of the nine partial scores in Category O (`TC-65`, `TC-66`, `TC-67`, `TC-69`) come from the intentional `ENG-581` HTTP 400 refusal when `tools` and `response_format` combine while `opens_itself` thinking is active.

## Known limits and deferrals

- Global KV stays in exact BF16 (`13,312 B/tok`); unit-scale NVFP4 global KV compression is not implemented yet.
- Multi-image `ViT-G/14` input supports up to 16 images per request; video input is not supported yet.
- The `fractional_q4` INT4 checkpoint variant is not supported yet.
- Full 69-scenario `tool-eval-bench` runs on the two EXL3-SC packs are pending (measured on NVFP4 only).
