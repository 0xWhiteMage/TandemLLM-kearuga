# Muse Glimmer 1.5 30B in TandemEngine

Native TandemEngine support for the `meta-models/Muse-Glimmer-1.5-30B` family (`muse_glimmer` architecture) on NVIDIA DGX Spark GB10 (`sm_121a`, 128 GB unified LPDDR5x).

## Architecture Summary

- **Backbone:** 52-layer dense transformer (`H = 6656`, `I = 19968`, `vocab = 202048`), 3:1 hybrid attention:
  - 39 sliding-window layers (`W = 2048`) with NeoX RoPE (`theta = 500000`) and bounded BF16 ring caches.
  - 13 global NoPE layers (at layers `3, 7, 11, ..., 51`) with BF16 global KV at `13,312 B/tok` (`13.0 KiB/tok`; `3.25 GiB` per `262,144`-token slot).
  - Gated 32Q / 2KV GQA (`D = 128`, `qk_scale_factor = 3.87`), sandwich RMSNorms (weightless FP32 `pow` embed/QK norms, centered FP32 `rsqrt` `1e-5` pre-norms and `1e-8` post-norms, uncentered FP32 `pow` final norm), and a true FP32 `lm_head` with `output_multiplier = 0.19611613513818404` and `final_logit_softcapping = 20.0`.
- **Assistant Drafter:** Official companion 5-layer DFlash-2 assistant (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, `1.87 GB` W4A16): physical `block_size = 16`, grouped dynamic causal convolutions (`taps = 2`, `group_size = 16`, strictly block-isolated), bidirectional-in-block + SWA-2048 context attention over 5 entry-of-layer target taps `(1, 13, 25, 37, 49)`, and rank-256 top-16 `CandidateSelector` over the shared raw target `lm_head` (`output_multiplier = 1.0`, no softcap).
- **Vision:** 50-layer ViT-G/14 vision tower (`H = 1536`, `use_ij_pos_encoding = True`, Lanczos smart resize, channel-first `2x2` pixel shuffle, GELU adapter, and weightless `pow` projection norm). Supports both ModelOpt MXFP8/NVFP4 vision weights (NVFP4 checkpoint) and exact BF16 vision weights (standalone EXL3-SC packs).
- **Tool Calling & Recipient Channels:** Native `atem_xml` parser/rewriter and streaming recipient-channel automaton handling `to=self`, `to=commentary`, `to=user`, and `to=<tool_name>`, multi-`self` `ThinkBudget`, and `tool_choice="required"` / named-function constrained output.
- **SM121a Kernels & Runtime:** `BLOCK_ROWS = 64` CUDA graphs + joint multi-lane graphs with empirically tuned strict-DFS DFlash-2 tree schedules (`C1: tree16_12_3`, `C2..C4: tree16_8_3_2_d12`, `C5: tree12_9_2`, `C6: tree10_7_2`, `C7: tree9_6_2`, `C8: tree8_6_1`), 1-launch SM121a `dflash2_tree_walk_cuda` (greedy, unseeded q-aware, and seeded coupled Philox), CUDA-graphed DFlash-2 Graph A (pooled context feed) + Graph B (dynamic W4A4 5L backbone + raw head + CandidateSelector), single-launch `M = 1..64` Muse EXL3 decode (`k_muse_exl3_rows` with 4-way fused `qkv_gate`, exact fused SwiGLU-WHT128, and fused FP32 softcap `lm_head`), direct `mul1 -> FP8 E4M3` EXL3 prefill (`196–200 TFLOPS` scalar `torch._scaled_mm` + zero-`gu` MLP bridge), cached row-wise FP8 NVFP4 attention prefill + `prefill_window = 4` layer-major chunking, packed 3-launch multi-lane target attention (`1,248 -> 156` launches at C8), 1-launch `commit_muse_all` CUDA commit, and `TapSink.contiguous_suffix_start()` + `ctx_floor` for instant prefix-cache speculative resumption.

## Supported Profiles & Quality (DGX Spark GB10)

All three profiles passed the 67-case load-time `self_check` (`rows = 64`, `chain 2..64`, `tree 5`, `lanes 32+32`, `image 64`) with `first_diff = None` (bit-exact across all rows).

| Profile | Format | Disk (GB) | Decode Weights | WikiText-2 PPL (BF16 `6.5249`) | Heldout PPL | KL `(A,B)` vs BF16 | Top-1 vs BF16 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `muse-glimmer-1.5-30b-nvfp4` | Official ModelOpt NVFP4 (W4A4 MLP + W4A16 attn/embed/head) | 17.43 | 14.91 GB | — | — | — | — |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` | Standalone EXL3-SC `mul1` (K3–K5, H5, BF16 embed + vision) | 17.61 | 11.08 GB (`-25.7%`) | 6.7228 (`+0.1979`) | 2.1333 | 0.04442 | 92.23% |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` | Standalone EXL3-SC `mul1` (K3–K6, H6, BF16 embed + vision) | 20.14 | 13.61 GB (`-8.7%`) | 6.5944 (`+0.0695`) | 2.1292 | 0.02116 | 94.82% |

## DGX Spark GB10 Performance Measurements (2026-12-19)

### Canonical StairCut Target Step Timings & Prefill Curve

| Profile | Class 1 (`256` tok) Plain / Chain-16 | Class 256 (`98k` tok) Plain / Chain-16 | Prefill `8k` | Prefill `32k` | Prefill `128k` | Vision `560x392` PNG |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `muse-glimmer-1.5-30b-nvfp4` | 72.65 ms / 74.68 ms | 79.67 ms / 88.84 ms | 3,322.2 tok/s (`+24.3%`) | 2,954.3 tok/s (`+20.1%`) | 2,101.5 tok/s (`+12.0%`) | 1,233 ms (HTTP TTFT) |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` | 52.25 ms / 56.94 ms | 59.11 ms / 69.12 ms | 2,175.7 tok/s (`+84.5%`) | 2,020.7 tok/s (`+65.1%`) | 1,527.7 tok/s (`+45.6%`) | 269.7 ms (tower) |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` | 64.18 ms / 68.83 ms | 72.18 ms / 81.04 ms | 2,093.7 tok/s (`+66.8%`) | 1,949.4 tok/s (`+61.9%`) | 1,489.6 tok/s (`+43.1%`) | 253.6 ms (tower) |

NVFP4 prefill runs the 52 MLP blocks on GB10 FP4 Tensor Cores (`static_w4a4` stripped at `M = 4096`) and cached row-wise FP8 attention (`strip_m = 1024/4096`) under `prefill_window = 4` (`0.000000` snapshot parity), delivering `3.32k tok/s` at `8k`, `2.95k tok/s` at `32k`, and `2.10k tok/s` at `128k`. EXL3-SC prefill reconstructs `mul1` weights directly into FP8 E4M3 (`scale = 128.0`) for `196–200 TFLOPS` scalar `torch._scaled_mm` with a zero-`gu` fused MLP bridge (`KL_33 = 0.000095`, `100%` Top-1, `32k NIAH PASS`), lifting `8k` prefill by `+84.5%` (`2,175.7 tok/s`) while single-launch 64-row EXL3 decode drops `3.25-h5` target steps to `52.25 ms` plain / `56.94 ms` chain-16 (`-28%` vs NVFP4).

### Speculative Decode & Joint Concurrency Throughput (DFlash-2 Multi-Sibling Tree, Lossless Greedy & Sampled)

| Profile | C=1 Greedy Avg (Code / Math / Prose) | C=1 Sampled Avg (`T=1.0, p=0.95, k=64`) | Joint C=4 Greedy / Sampled (`tree16_8_3_2_d12`) | Joint C=8 Greedy / Sampled (`tree8_6_1`) | Round Time (C=8 Greedy) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `muse-glimmer-1.5-30b-nvfp4` | 52.4–54.3 tok/s (36.2 / 83.9 / 37.0) | 49.8–55.9 tok/s | 158.5 / 149.6 tok/s | 244.0 / 236.5 tok/s | 114.2 ms |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` | 73.0 tok/s (49.9 / 126.7 / 42.4) | 62.3 tok/s | 163.7 / 166.2 tok/s | 281.3 / 260.4 tok/s | 103.2 ms |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` | 54.6 tok/s (43.6 / 83.7 / 36.5) | 52.7 tok/s | 160.1 / 140.4 tok/s | 249.6 / 243.6 tok/s | 110.1 ms |

### Multi-Lane Concurrency, Stress Qualification & Memory (`8 x 262k` Slots)

- **Memory (`8 x 262k` slots, `kv_pool` on, vision on):** `muse-glimmer-1.5-30b-nvfp4` uses `27.09 GiB` idle / `30.44 GiB` post-stress (`79.06 GiB` free; `0` KV pool reclaims, `0` refused); `muse-glimmer-1.5-30b-exl3-3.25-h5` uses `21.91 GiB` idle / `25.50 GiB` post-stress (`83.70 GiB` free; `0` reclaims, `0` refused).
- **NVFP4 live served HTTP (`8 x 262k`, MXFP8/NVFP4 50L vision):** C=1 greedy mean `54.6 tok/s` (`93.8` math / `38.2` prose / `31.7` code), sampled `44.2 tok/s`; steady runner concurrency scales `C=4: 170.3 greedy / 154.9 sampled / 160.2 seeded` -> `C=8: 285.1 greedy / 263.7 sampled / 268.4 seeded tok/s` (`118.5–120.5 ms/round`, `between = 0.29 ms`; HTTP dec-agg `161.4–174.4 tok/s`); 50L vision `1,283 ms` TTFT (`45.5 tok/s`) single / `1,159 ms` TTFT (`70.7 tok/s`) dual.
- **EXL3-SC `3.25-h5` live served HTTP (`8 x 262k`, BF16 50L vision):** C=1 greedy mean `66.7 tok/s` (`114.4` math / `51.5` prose / `34.1` code), sampled `65.9 tok/s` (`88.0` math / `54.9` prose / `54.8` code); steady runner concurrency scales `C=4: 202.2 greedy / 187.7 sampled / 184.1 seeded` -> `C=8: 323.3 greedy / 304.3 sampled / 305.1 seeded tok/s` (`105.2–107.5 ms/round`, `between = 0.27 ms`; HTTP dec-agg `192.4–195.5 tok/s`); 50L BF16 vision `1,175 ms` TTFT (`52.5 tok/s`) single / `1,447 ms` TTFT (`105.2 tok/s`) dual.
- **4096-anchor prefix-cache restore (`TapSink.contiguous_suffix_start` + `ctx_floor` + `prefill_window=4`):** After 8-slot concurrent churn, restoring a `4,096`-token anchor with fresh suffix cuts TTFT by `3.74x–6.23x` on NVFP4 (`2,130 ms -> 342–569 ms`, `36.4 tok/s` speculative resume) and `4.55x–6.03x` on EXL3-SC `3.25-h5` (`3,766 ms -> 625–827 ms`, `49.8 tok/s` speculative resume) with `0` plain-decode fallbacks.
- **Long-context & edge-case stress gate:** Across `2,833` live served rounds on optimized NVFP4 and EXL3-SC `3.25-h5` (`0` plain fallbacks, `0` runner errors, `0` tracebacks), verified exact needle recall at `32k` (`2,932.5 tok/s` NVFP4 / `1,921.9 tok/s` EXL3-SC) and `64k` (`2,565.4 tok/s` NVFP4 / `1,785.2 tok/s` EXL3-SC), `7/7` ATEM XML tool modes + injection defense + streaming/non-streaming `reasoning_tokens` parity + strict JSON schema (`enable_thinking=False`), single/dual-image 50L ViT-G/14 vision, mid-stream `SO_LINGER` TCP RST recovery (`0` leaked slots), and 100% bit-exact `T=0` and `seed=42` repeat determinism.

### Official `tool-eval-bench 2.8.0` (`muse-glimmer-1.5-30b-nvfp4`)

Run on bare TandemEngine (`X-Tandem: raw`, `reasoning_effort = xhigh`, `seed = 42`, `temperature = 0`, `--parallel 1`, all 69/69 scenarios with zero exclusions; raw log in `models/muse-glimmer-1.5-30b/measurements/2026-12-19-tool-eval-bench.json`):

- **Overall Score:** **`91 / 100`** (`125 / 138` points, `★★★★★ Excellent`, `58` full pass / `9` partial / `2` fail [`TC-33`, `TC-43`], `11 / 15` categories at `100%`, `0` safety warnings, `toolset_deltas = 0/0/0`).
- **Note on Category O (`TC-65, TC-66, TC-67, TC-69`):** Four of the nine partial scores stem solely from the intentional `ENG-581` HTTP 400 refusal when `tools` and `response_format` are combined while `opens_itself` thinking is enabled.

## Phase 2 Deferrals

The following capabilities remain out of scope for Phase 1 and are tracked for Phase 2:
- Unit-scale NVFP4 global KV compression (Phase 1 uses exact BF16 global KV at `13,312 B/tok`).
- Video input support (Phase 1 supports multi-image `ViT-G/14` up to 16 images per request).
- `fractional_q4` INT4 checkpoint variant.
