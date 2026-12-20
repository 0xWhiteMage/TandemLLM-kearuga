# Nemotron-Labs-Cascade-3-30B-A3B in TandemEngine

![Nemotron-Labs-Cascade-3-30B-A3B in TandemEngine v0.25.0 and TandemApp v0.20.0](media/release-v0.25.0-hero.png)

Native TandemEngine support for [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (`cascade3` architecture, text-only) on NVIDIA DGX Spark GB10 (`sm_121a`, 128 GB unified LPDDR5x). Both public standalone EXL3-SC packs live in [one Hugging Face collection](https://huggingface.co/collections/0xBakeer/nemotron-labs-cascade-3-30b-a3b-exl3-sc-for-tandemllm-6b2830f1814d3f2c25b68f64).

## Architecture summary

The backbone is a 52-layer hybrid decoder (`H = 2,688`, `vocab = 131,072`, 31.6B total / 3.5B active parameters per token) with `1,048,576`-token (1M) context:

| Component | Configuration |
|-|-|
| Hybrid layout | 52 layers: 23 Mamba-2 (`M`), 6 global NoPE GQA (`*`), 23 MoE (`E`) |
| Mamba-2 (`MixMamba2`) | 64 heads, `head_dim = 64`, `state_size = 128`, 8 groups, causal conv1d (`K = 4`, bias + SiLU), grouped 512-channel gated RMSNorm (`eps = 1e-5`), `dt_limit = (0, inf)`, FP32 recurrent state (`49.1 MiB` total per lane across 23 layers) |
| Attention (`Cascade3NoPEAttn`) | 6 global NoPE GQA layers (`32Q / 2KV`, `head_dim = 128`, zero RoPE, zero QK norm, zero output gate); `6,144 B/tok` BF16 KV (`1.5 GiB` per 262k lane, `6.0 GiB` per 1M lane) |
| MoE (`Cascade3Experts`) | 128 routed experts, top-6 active (`I = 1,856`, padded to `1,920` in EXL3 with explicit post-`ReLU^2` tail zeroing) plus 1 shared dense expert (`I = 3,712`), non-gated `ReLU^2` activation |
| Router and residual seam | FP32 linear gate + FP32 sigmoid + bias-only selection with deterministic lower-index tie-break + unbiased renormalization (`eps = 1e-20`, `scale = 2.5`); exact two-rounding BF16 MoE residual seam (`BF16(h + BF16(routed + shared))`) |
| Speculation | lookup + StairCut (`ops/prices/nemotron-labs-cascade-3-30b-a3b/cascade3-exl3-k6mix-h8.dgx-spark.json` and `cascade3-exl3.dgx-spark.json`) |
| Reasoning and tools | `<think>...</think>` (`enable_thinking`, default on, `truncate_history_thinking = false`); lossless `xml_exact` tool calling (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`) |
| Card sampling defaults | `temperature = 1.0`, `top_p = 0.95`, `top_k = 0`, `min_p = 0.0` |

## Standalone EXL3-SC packs and held-out quality

TandemEngine serves Cascade-3 through standalone self-calibrated EXL3-SC `mul1` packs converted from `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` at revision `69f8b672dd1512d2c3025183798d2276ef400c52` (`OpenMDW-1.1`), requiring no separate base download:

- **Flagship (`cascade3-exl3-k6mix-h8`, recommended):** `25.313 GB` (`23.574 GiB`), `6.06` effective bpw, `6,005` `mul1` blocks (`{6: 5899, 7: 31, 8: 75}` — uniform `K6` routed experts, `K6/K7/K8` sensitivity-promoted dense projections, `K8` LM head) + `238` unquantized tensors, `0.000e+00` padded-tail max abs. Repository: [`0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-6.0`](https://huggingface.co/0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-6.0) (revision `79f4b15b79feec7b713fedb77d67a68f78e7dd4e`).
- **Compact (`cascade3-exl3`):** `17.151 GB` (`15.973 GiB`), `4.0413` effective bpw, `6,005` `mul1` blocks (`K4` routed experts, `K4/K5` dense, `K6` LM head) + `238` unquantized tensors, `0.000e+00` padded-tail max abs. Repository: [`0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.0`](https://huggingface.co/0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.0) (revision `3250f0fc796c56074dfb552d38179e817a126032`).

Held-out quantization fidelity against BF16 across four domains (`quality_report_k6mix_h8.json` and `quality_report.json`):

| Domain | BF16 PPL | K6mix-H8 PPL | K6mix-H8 KL | K6mix-H8 Top-1 | K4mix-H6 KL | K4mix-H6 Top-1 |
|-|-|-|-|-|-|-|
| Math reasoning | 3.6096 | 3.6146 | 0.0055 | 98.00 % | 0.0194 | 96.04 % |
| WikiText-2 prose | 9.0280 | 9.0385 | 0.0112 | 95.26 % | 0.0374 | 91.26 % |
| Code diffs | 3.6630 | 3.6600 | 0.0184 | 97.61 % | 0.0378 | 95.75 % |
| Agentic XML (synthetic, high-entropy) | 22.4697 | 22.7620 | 0.0893 | 89.84 % | 0.1335 | 89.26 % |
| Overall (4-domain) | 7.1965 | 7.2229 | 0.0311 | 95.18 % | 0.0570 | 93.08 % |

On the three real-world domains (`math`, `prose`, `code_diffs`), `K6mix-H8` cuts KL by `2.7x` (`0.0117` mean KL, `96.96 %` mean Top-1, `99.92 %` Top-5) and matches BF16 perplexity on code diffs (`3.6600` vs `3.6630`). Needle-in-a-haystack recall passes `6/6` exact at 8k and 16k (`start`, `middle`, `end`) on both packs.

![Nemotron-Labs-Cascade-3-30B-A3B quality vs BF16, memory headroom, and prefix cache speedup](media/cascade3-v0250-quality-memory.png)

## SM121a kernels and locked defaults

All Cascade-3 CUDA extensions live under `engine/models/cascade3/` and `tools/k_{exl3_rows128,mamba2_sm121,nope_gqa,exl3_relu2_fp8}.py` without altering shared frozen engine paths:

- Decode (`M = 1..64`): single-launch `exl3_rows128` (`K = 2..8`, including `K6/K7/K8`) with predicated BF16 `v_cut = 10304` and fused `relu2_rot_in`, packed `Ptr8` multi-lane Mamba-2 conv+dyn and persistent SSM tree walk, 1-launch `L = 23` Mamba-2 multi-lane commit (per-lane `n_tok` bounds), packed `Ptr8` NoPE GQA with canonical binary carry-tree split-K reduction (zero-bit invariant across `subsegs_per_cta = 1, 2, 4` up to 1M) over one bounded shared workspace, 1-launch 6-layer overlap-safe KV commit, and family-local deterministic `residual.cu` + `router.cu` compiled with `-O3 -lineinfo` (no `--use_fast_math`).
- Prompt prefill (`prefill_window = 4`, 16,384 tokens per layer-major MoE pass): direct compressed `mul1` to FP8 E4M3 routed MoE (`Cascade3Relu2FP8Bank`, sequential sorted write with `sorted_of_pair` gather-combine, executed once per 16k window = `23` calls across 23 MoE layers) paired with BF16 Tensor-Core chunked SSD (`CASCADE3_MAMBA_BF16_BMM = 1`, `92` fused Mamba calls per 16k window, `0` unfused).
- Locked default knobs: `CASCADE3_FP8_PREFILL = 0` and `CASCADE3_DENSE_FP8_CACHE = 0` (keeping dense EXL3 projections on the exact FP16/FP32 dequant path), while `CASCADE3_FP8_MOE_PREFILL = 1`, `CASCADE3_MAMBA_BF16_BMM = 1`, `CASCADE3_SM121_KERNELS = 1`, and `CASCADE3_EXL3_GR = 4`. A 4-way prefill drift audit (`00/10/01/11/exact00`) across `8k..131k` real non-repetitive coding tokens confirmed zero accumulating drift (`131k`: `mean_kl = 0.000753`, `100.0 %` Top-1, `0.73 %` top-p TV vs `00` control; `+53 %` faster at 8k and `+33 %` faster at 131k).
- Load-time `self_check`: `67/67` cases (`chain 2..64`, `tree 5`, `lanes 32+32`, `image 64`) pass with `first_diff = None` (0-bit exact across every row and branch) on both `K6mix-H8` and `K4mix-H6`.

## DGX Spark GB10 measurements (2026-12-20)

Measured on one NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified LPDDR5x) with locked defaults (`QWEN38_PREFILL_WINDOW = 16384`, `CASCADE3_EXL3_GR = 4`). Raw data: `models/nemotron-labs-cascade-3-30b-a3b/measurements/2026-12-20-gb10-k6mix-h8-summary.json` and `2026-12-20-gb10-summary.json`.

Memory footprint at `max_len = 1,048,576`: `K6mix-H8` allocates `30.30 GiB` (`30.87 GiB` reserved, `~90 GiB` free, `31.0 s` cold load including 67-case self-check); `K4mix-H6` allocates `22.72 GiB` (`22.81 GiB` reserved).

![Nemotron-Labs-Cascade-3-30B-A3B speed benchmarks on DGX Spark GB10](media/cascade3-v0250-speed-benchmarks.png)

### Flagship `cascade3-exl3-k6mix-h8` (6.06 bpw): prefill and single-lane decode (`2k` to `900k`)

| Context length | Cold prefill (s) | Cold prefill (tok/s) | Captured C1 decode (ms/tok) | Captured C1 decode (tok/s) |
|-|-|-|-|-|
| 2,048 | 0.345 | 5,929.5 | 14.63 | 68.36 |
| 8,192 | 1.182 | 6,930.2 | 14.71 | 67.97 |
| 16,384 | 2.400 | 6,825.3 | 14.91 | 67.09 |
| 32,768 | 5.114 | 6,408.0 | 15.18 | 65.88 |
| 65,536 | 11.702 | 5,600.4 | 16.27 | 61.46 |
| 131,072 | 29.629 | 4,423.8 | 17.91 | 55.83 |
| 262,144 | 81.091 | 3,232.7 | 21.98 | 45.50 |
| 524,288 | 241.821 | 2,168.1 | 29.43 | 33.98 |
| 900,000 | - | - | 39.96 | 25.03 |

Multi-lane joint decode at 8k context (`K6mix-H8`): `C=2` `114.92 tok/s` (`57.46 / lane`, `17.40 ms/round`), `C=4` `186.64 tok/s` (`46.66 / lane`, `21.43 ms/round`), `C=8` `237.65 tok/s` verify+commit (`247.01 tok/s` direct-write, `30.88 / lane`).

### Compact `cascade3-exl3` (4.04 bpw): prefill and single-lane decode (`2k` to `512k`)

| Context length | Cold prefill (s) | Cold prefill (tok/s) | Captured C1 decode (ms/tok) | Captured C1 decode (tok/s) |
|-|-|-|-|-|
| 2,048 | 0.308 | 6,654.1 | 10.099 | 99.02 |
| 8,192 | 1.146 | 7,151.8 | 10.295 | 97.14 |
| 16,384 | 2.341 | 6,999.4 | 10.538 | 94.89 |
| 32,768 | 4.936 | 6,638.3 | 11.054 | 90.46 |
| 65,536 | 11.185 | 5,859.1 | 12.244 | 81.67 |
| 131,072 | 27.413 | 4,781.4 | 14.527 | 68.84 |
| 524,288 | 240.053 | 2,184.1 | 25.058 | 39.91 |

Multi-lane joint decode at 8k context (`K4mix-H6`): `C=2` `156.98 tok/s`, `C=4` `231.69 tok/s`, `C=8` `318.52 tok/s` verify+commit (`343.47 tok/s` direct-write).

![Nemotron-Labs-Cascade-3-30B-A3B long-context 2k to 900k and multi-lane C1 to C8 scaling](media/cascade3-v0250-long-context-scaling.png)

### Canonical StairCut target step timings (`M = 1..16`, `forward_tree + commit_tree`)

Flagship price file: `ops/prices/nemotron-labs-cascade-3-30b-a3b/cascade3-exl3-k6mix-h8.dgx-spark.json` (`step_ms = 4.57 ms`, measured through `900k` context).

| Attention class | Plain step (ms) | Chain M=1 (ms) | Chain M=4 (ms) | Chain M=8 (ms) | Chain M=12 (ms) | Chain M=16 (ms) |
|-|-|-|-|-|-|-|
| Class 0 (`512`) | 14.439 | 14.690 | 22.194 | 28.863 | 32.776 | 38.233 |
| Class 16 (`16k`) | 14.699 | 15.036 | 22.249 | 28.166 | 33.782 | 38.265 |
| Class 64 (`64k`) | 16.329 | 16.446 | 24.537 | 32.274 | 38.338 | 45.152 |
| Class 128 (`128k`) | 18.081 | 18.354 | 26.890 | 35.433 | 42.794 | 51.447 |
| Class 256 (`262k`) | 22.036 | 22.115 | 31.181 | 42.703 | 53.500 | 65.187 |
| Class 512 (`900k`) | 39.955 | 40.457 | 50.641 | 76.040 | 101.946 | 129.855 |

## Running

Switch to the flagship 6.06 bpw profile with `ops/use-profile.sh cascade3-exl3-k6mix-h8` (or `ops/use-profile.sh cascade3-exl3` for the compact 4.04 bpw pack). Both profiles default to `MAX_LEN = 1048576`, `QSE_PARALLEL = 8`, `QSE_KV_POOL = on`, `QWEN38_PREFILL_WINDOW = 16384`, `--drafter lookup`, `TEMPERATURE = 1.0`, and `TOP_P = 0.95`.

Tool calls parse and stream through the native `xml_exact` format (`server/api/toolformats/xml_exact.py`), preserving raw parameter strings without unintended JSON coercion and enforcing schema-typed argument decoding on single and parallel calls. Thinking blocks follow the checkpoint's Jinja template (`enable_thinking = true` by default; pass `"chat_template_kwargs": {"enable_thinking": false}` to suppress reasoning).

## Known limits

- Cascade-3 is text-only (`vision = false`).
- The speculative path uses the lookup drafter cut by StairCut; the model has no companion MTP or DFlash-2 draft head.
- Standard `tools/parallel_card.py` (`card-v1`) 3-run HTTP cards and full 69-scenario `tool-eval-bench` runs are pending.
