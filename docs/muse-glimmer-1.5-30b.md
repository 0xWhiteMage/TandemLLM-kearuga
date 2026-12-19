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
- **SM121a Kernels & Runtime:** `BLOCK_ROWS = 64` CUDA graphs + joint multi-lane graphs (`C1..C8` schedules `{1:15, 2:15, 3:15, 4:15, 5:11, 6:9, 7:8, 8:7}`), L2-swizzled `WK = 16` row-invariant `w4a16` kernels (`M = 1..128`), 1-launch `commit_muse_all` CUDA commit across all 39 SWA rings + moved global KV + 5-tap `TapSink`, and `TapSink.contiguous_suffix_start()` + per-lane `ctx_floor` so `4096`-anchor prefix-cache restores resume speculative drafting immediately without falling back to plain decode.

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
| `muse-glimmer-1.5-30b-nvfp4` | 71.84 ms / 74.78 ms | 79.35 ms / 90.68 ms | 2,672.9 tok/s (3.06 s) | 2,460.4 tok/s (13.32 s) | 1,875.6 tok/s (69.88 s) | 1,233 ms (HTTP TTFT) |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` | 59.54 ms / 63.56 ms | 65.38 ms / 77.65 ms | 1,178.7 tok/s (6.95 s) | 1,223.5 tok/s (26.78 s) | 1,049.0 tok/s (124.95 s) | 269.7 ms (tower) |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` | 69.63 ms / 73.41 ms | 75.93 ms / 86.44 ms | 1,255.5 tok/s (6.52 s) | 1,204.4 tok/s (27.21 s) | 1,041.2 tok/s (125.88 s) | 253.6 ms (tower) |

NVFP4 prefill executes the 52 MLP blocks on GB10 FP4 Tensor Cores (`static_w4a4`), delivering `2.46k tok/s` at `32k` and `1.88k tok/s` at `128k`. EXL3-SC prefill runs on FP16/BF16 cuBLAS slabs and stays flat across `8k -> 32k -> 128k` (`~1.04k–1.26k tok/s`, ~70 TFLOPS sustained), while its smaller decode weight footprint makes target decode steps up to `21%` faster (`59.54 ms` plain / `63.56 ms` chain-16 at `3.25-h5`).

### Speculative Decode Throughput (DFlash-2 Assistant, Lossless Greedy & Sampled)

| Profile | Mode | Code | Math | Prose | Greedy Exactness |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `muse-glimmer-1.5-30b-nvfp4` | Standalone DFlash-2 greedy | 56.3 tok/s (5.18 tok/rnd) | 50.0 tok/s (4.56 tok/rnd) | 41.1 tok/s (4.03 tok/rnd) | 48/48 bit-exact |
| `muse-glimmer-1.5-30b-nvfp4` | Served HTTP C=1 greedy (`8 x 262k`) | 50.6 tok/s | 56.3 tok/s | 36.0 tok/s | bit-exact |
| `muse-glimmer-1.5-30b-nvfp4` | Served HTTP C=1 sampled (`T=1.0, p=0.95, k=64`) | 42.8 tok/s | 45.0 tok/s | — | coupled sampling |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` | Standalone DFlash-2 greedy | 45.5 tok/s (3.86 tok/rnd) | 69.4 tok/s (5.29 tok/rnd) | 42.0 tok/s (3.77 tok/rnd) | 48/48 bit-exact |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` | Standalone DFlash-2 greedy | 59.8 tok/s (5.12 tok/rnd) | 61.1 tok/s (5.29 tok/rnd) | 31.3 tok/s (3.17 tok/rnd) | 48/48 bit-exact |

### Multi-Lane Concurrency, Stress Qualification & Memory (`8 x 262k` Slots)

- **Memory (`muse-glimmer-1.5-30b-nvfp4`):** `22.78 GiB` allocated at idle (`90.81 GiB` `MemAvailable` free; `0` KV pool reclaims, `0` refused admissions; `100%` freed on shutdown).
- **NVFP4 served concurrency:** Steady runner decode scales `C=1: 55–67` -> `C=4: 138.9–141.7` -> `C=6: 165.9` -> `C=8: 176.7–189.7 tok/s` (`C=8` HTTP wall aggregate `98.1–122.8 tok/s`).
- **EXL3-SC `3.25-h5` live served HTTP (`8 x 262k`, BF16 50L vision):** C=1 greedy/sampled mean `41.8 tok/s` (`69.9 tok/s` math `low`, `98.8 tok/s` budget-capped), C=4 runner steady `84.5–91.3 tok/s`, C=8 runner steady `135.6–140.6 tok/s`, 50L BF16 vision `1,352 ms` HTTP TTFT / `81.0 tok/s` decode.
- **4096-anchor prefix-cache restore (`TapSink.contiguous_suffix_start` + `ctx_floor`):** After slot eviction, restoring a `4,096`-token anchor with `< 400` new tokens cuts TTFT by `6.5x` on NVFP4 (`1,785 ms -> 275 ms`, `44.2 tok/s` speculative decode) and `6.3x` on EXL3-SC `3.25-h5` (`3,912 ms -> 622 ms`, `57.2 tok/s` speculative decode) with `0` plain-decode fallbacks.
- **Long-context & edge-case stress gate:** Across `3,650` cumulative live rounds on NVFP4 and EXL3-SC (`0` plain fallbacks, `0` runner errors, `0` tracebacks), verified `4/4` exact needle recall at `32k` (`2,423 tok/s` prefill, `31.0 tok/s` decode) and `64k` (`2,158–2,176 tok/s` prefill), `5/5` ATEM XML tool modes + channel-isolation injection defense, `ENG-468` `answer_reserve` + exact `reasoning_tokens` accounting (streaming and non-streaming), concurrent landscape/portrait/multi-image vision, strict JSON Schema, hard TCP RST mid-stream abort recovery, and bit-exact `T=0` determinism.

### Official `tool-eval-bench 2.8.0` (`muse-glimmer-1.5-30b-nvfp4`)

Run on bare TandemEngine (`X-Tandem: raw`, `reasoning_effort = xhigh`, `seed = 42`, `temperature = 0`, `--parallel 1`, all 69/69 scenarios with zero exclusions; raw log in `models/muse-glimmer-1.5-30b/measurements/2026-12-19-tool-eval-bench.json`):

- **Overall Score:** **`91 / 100`** (`125 / 138` points, `★★★★★ Excellent`, `58` full pass / `9` partial / `2` fail [`TC-33`, `TC-43`], `11 / 15` categories at `100%`, `0` safety warnings, `toolset_deltas = 0/0/0`).
- **Note on Category O (`TC-65, TC-66, TC-67, TC-69`):** Four of the nine partial scores stem solely from the intentional `ENG-581` HTTP 400 refusal when `tools` and `response_format` are combined while `opens_itself` thinking is enabled.

## Phase 2 Deferrals

The following capabilities remain out of scope for Phase 1 and are tracked for Phase 2:
- Unit-scale NVFP4 global KV compression (Phase 1 uses exact BF16 global KV at `13,312 B/tok`).
- Video input support (Phase 1 supports multi-image `ViT-G/14` up to 16 images per request).
- `fractional_q4` INT4 checkpoint variant.
