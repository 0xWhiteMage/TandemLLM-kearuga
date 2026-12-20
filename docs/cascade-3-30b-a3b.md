# Nemotron-Labs-Cascade-3-30B-A3B in TandemEngine

Native TandemEngine support for [`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (`cascade3` architecture, text-only) on NVIDIA DGX Spark GB10 (`sm_121a`, 128 GB unified LPDDR5x).

## Architecture summary

The backbone is a 52-layer hybrid decoder (`H = 2,688`, `vocab = 131,072`, 31.6B total / 3.5B active parameters per token) with `1,048,576`-token (1M) context:

| Component | Configuration |
|-|-|
| Hybrid layout | 52 layers: 23 Mamba-2 (`M`), 6 global NoPE GQA (`*`), 23 MoE (`E`) |
| Mamba-2 (`MixMamba2`) | 64 heads, `head_dim = 64`, `state_size = 128`, 8 groups, causal conv1d (`K = 4`, bias + SiLU), grouped 512-channel gated RMSNorm (`eps = 1e-5`), `dt_limit = (0, inf)`, FP32 recurrent state (`49.1 MiB` total per lane across 23 layers) |
| Attention (`Cascade3NoPEAttn`) | 6 global NoPE GQA layers (`32Q / 2KV`, `head_dim = 128`, zero RoPE, zero QK norm, zero output gate); `6,144 B/tok` BF16 KV (`1.5 GiB` per 262k lane, `6.0 GiB` per 1M lane) |
| MoE (`Cascade3Experts`) | 128 routed experts, top-6 active (`I = 1,856`, padded to `1,920` in EXL3 with explicit post-`ReLU^2` tail zeroing) plus 1 shared dense expert (`I = 3,712`), non-gated `ReLU^2` activation |
| Router and residual seam | FP32 linear gate + FP32 sigmoid + bias-only selection with deterministic lower-index tie-break + unbiased renormalization (`eps = 1e-20`, `scale = 2.5`); exact two-rounding BF16 MoE residual seam (`BF16(h + BF16(routed + shared))`) |
| Speculation | lookup + StairCut (`ops/prices/nemotron-labs-cascade-3-30b-a3b/cascade3-exl3.dgx-spark.json`) |
| Reasoning and tools | `<think>...</think>` (`enable_thinking`, default on, `truncate_history_thinking = false`); lossless `xml_exact` tool calling (`<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`) |
| Card sampling defaults | `temperature = 1.0`, `top_p = 0.95`, `top_k = 0`, `min_p = 0.0` |

## Standalone EXL3-SC pack and held-out quality

TandemEngine serves Cascade-3 through a standalone self-calibrated EXL3-SC `mul1` pack converted from `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` at revision `69f8b672dd1512d2c3025183798d2276ef400c52` (`OpenMDW-1.1`). The pack requires no separate base download:

- Repository: [`0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.0`](https://huggingface.co/0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.0)
- Size on disk: `17.151 GB` (`15.973 GiB`), `4.0413` effective bpw, `6,005` `mul1` EXL3 blocks + `238` unquantized tensors, 6-bit LM head, BF16 embeddings and norms, FP32 routers
- Padded-tail hygiene: `0.000e+00` max abs on both `experts.up_proj` (`1856..1920`) and `mamba.in_proj` (`10304..10368`) padded tails, reinforced by runtime tail zeroing and `dn_suh` masking

Held-out quantization fidelity against BF16 across four domains (`quality_report.json` / `models/nemotron-labs-cascade-3-30b-a3b/measurements/2026-12-20-gb10-summary.json`):

| Domain | EXL3-SC PPL | BF16 PPL | KL(BF16 -> EXL3) | Top-1 Match | Top-5 Match |
|-|-|-|-|-|-|
| Agentic XML | 21.9628 | 22.4697 | 0.1335 | 89.26 % | 99.51 % |
| Code diffs | 3.6963 | 3.6630 | 0.0378 | 95.75 % | 99.71 % |
| Math reasoning | 3.6114 | 3.6096 | 0.0194 | 96.04 % | 99.90 % |
| WikiText-2 prose | 9.1263 | 9.0280 | 0.0374 | 91.26 % | 99.90 % |
| Overall (4-domain) | 7.1921 | 7.1965 | 0.0570 | 93.08 % | 99.76 % |

Needle-in-a-haystack recall passes `6/6` at 8k and 16k (`start`, `middle`, `end`) against BF16.

## SM121a kernels and locked defaults

All Cascade-3 CUDA extensions live under `engine/models/cascade3/` and `tools/k_{exl3_rows128,mamba2_sm121,nope_gqa,exl3_relu2_fp8}.py` without altering shared frozen engine paths:

- Decode (`M = 1..64`): single-launch `exl3_rows128` with predicated BF16 `v_cut = 10304` and fused `relu2_rot_in`, packed `Ptr8` multi-lane Mamba-2 conv+dyn and persistent SSM tree walk, 1-launch `L = 23` Mamba-2 multi-lane commit (per-lane `n_tok` bounds), packed `Ptr8` NoPE GQA with canonical binary carry-tree split-K reduction (zero-bit invariant across `subsegs_per_cta = 1, 2, 4` up to 1M) over one bounded shared workspace, 1-launch 6-layer overlap-safe KV commit, and family-local deterministic `residual.cu` + `router.cu` compiled with `-O3 -lineinfo` (no `--use_fast_math`).
- Prompt prefill (`prefill_window = 4`, 16,384 tokens per layer-major MoE pass): direct compressed `mul1` to FP8 E4M3 routed MoE (`Cascade3Relu2FP8Bank`, sequential sorted write with `sorted_of_pair` gather-combine, executed once per 16k window = `23` calls across 23 MoE layers) paired with BF16 Tensor-Core chunked SSD (`CASCADE3_MAMBA_BF16_BMM = 1`).
- Locked default knobs: `CASCADE3_FP8_PREFILL = 0` and `CASCADE3_DENSE_FP8_CACHE = 0` (keeping dense EXL3 projections on the exact FP16/FP32 dequant path), while `CASCADE3_FP8_MOE_PREFILL = 1`, `CASCADE3_MAMBA_BF16_BMM = 1`, `CASCADE3_SM121_KERNELS = 1`, and `CASCADE3_EXL3_GR = 4`. Keeping dense FP8 off avoids dense-projection KL drift on long prompts (`10/10` Top-1 match vs control, max KL `0.0241`), saves `1.39 GiB` of unified memory, and sustains `7,152 tok/s` at 8k and `6,999 tok/s` at 16k.
- Load-time `self_check`: `67/67` cases (`chain 2..64`, `tree 5`, `lanes 32+32`, `image 64`) pass with `first_diff = None` (0-bit exact across every row and branch).

## DGX Spark GB10 measurements (2026-12-20)

Measured on one NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB unified LPDDR5x) with locked defaults (`QWEN38_PREFILL_WINDOW = 16384`, `CASCADE3_EXL3_GR = 4`). Raw data: `models/nemotron-labs-cascade-3-30b-a3b/measurements/2026-12-20-gb10-summary.json`.

Memory footprint at load: `16.47 GiB` allocated (`max_len = 65,536`), `18.26 GiB` allocated / `18.88 GiB` reserved (`max_len = 262,144`, `self_check = True`, `26.3 s` total including 67-case check), and `22.72 GiB` allocated / `22.81 GiB` reserved (`max_len = 1,048,576`, `16.4 s` cold load).

### Prompt prefill and single-lane decode (`2k` to `512k`)

| Context length | Cold prefill (s) | Cold prefill (tok/s) | Captured C1 decode (ms/tok) | Captured C1 decode (tok/s) |
|-|-|-|-|-|
| 2,048 | 0.308 | 6,654.1 | 10.099 | 99.02 |
| 8,192 | 1.146 | 7,151.8 | 10.295 | 97.14 |
| 16,384 | 2.341 | 6,999.4 | 10.538 | 94.89 |
| 32,768 | 4.936 | 6,638.3 | 11.054 | 90.46 |
| 65,536 | 11.185 | 5,859.1 | 12.244 | 81.67 |
| 131,072 | 27.413 | 4,781.4 | 14.527 | 68.84 |
| 524,288 | 240.053 | 2,184.1 | 25.058 | 39.91 |

Eager single-row decode breakdown (`11.863 ms` total eager vs `10.099 ms` CUDA-graphed at 2k): 23 MoE layers `5.908 ms`, 23 Mamba-2 layers `3.364 ms`, LM head `1.205 ms`, 6 NoPE GQA layers `0.927 ms`, 52 fused residual+RMSNorm seams `0.398 ms`, embedding/pick/open/end `0.061 ms`.

### Multi-lane joint decode at 8k context

| Lanes | Verify + commit (agg tok/s) | Verify + commit (ms/round) | Direct-write `decode_plain_multi` (agg tok/s) | Direct-write (ms/round) |
|-|-|-|-|-|
| C=2 | 156.98 (78.49 / lane) | 12.741 | 152.67 (76.33 / lane) | 13.100 |
| C=4 | 231.69 (57.92 / lane) | 17.265 | 233.87 (58.47 / lane) | 17.104 |
| C=8 | 318.52 (39.81 / lane) | 25.116 | 343.47 (42.93 / lane) | 23.292 |

### Canonical StairCut target step timings (`M = 1..16`)

Price file: `ops/prices/nemotron-labs-cascade-3-30b-a3b/cascade3-exl3.dgx-spark.json` (`step_ms = 2.079 ms`).

| Attention class | Plain step (ms) | Chain M=1 (ms) | Chain M=4 (ms) | Chain M=8 (ms) | Chain M=12 (ms) | Chain M=16 (ms) |
|-|-|-|-|-|-|-|
| Class 0 (`< 32k`) | 10.326 | 9.811 | 15.401 | 18.603 | 21.238 | 24.234 |
| Class 64 (`32k`) | 10.827 | 10.377 | 15.561 | 19.353 | 22.044 | 25.449 |
| Class 256 (`128k`) | 12.424 | 11.827 | 16.548 | 21.406 | 24.854 | 29.180 |
| Class 512 (long) | 14.749 | 14.144 | 19.841 | 24.705 | 29.316 | 33.919 |

## Running

Switch to the flagship profile with `ops/use-profile.sh cascade3-exl3` (configured in `ops/profiles/cascade3-exl3.env`: `MAX_LEN = 262144`, `QSE_PARALLEL = 8`, `QSE_KV_POOL = on`, `QWEN38_PREFILL_WINDOW = 16384`, `--drafter lookup`, `TEMPERATURE = 1.0`, `TOP_P = 0.95`). Set `MAX_LEN = 1048576` to serve the full 1M context window over the shared KV pool.

Tool calls parse and stream through the native `xml_exact` format (`server/api/toolformats/xml_exact.py`), preserving raw parameter strings without unintended JSON coercion and enforcing schema-typed argument decoding on single and parallel calls. Thinking blocks follow the checkpoint's Jinja template (`enable_thinking = true` by default; pass `"chat_template_kwargs": {"enable_thinking": false}` to suppress reasoning).

## Known limits

- Cascade-3 is text-only (`vision = false`).
- The speculative path uses the lookup drafter cut by StairCut; the model has no companion MTP or DFlash-2 draft head.
- Standard `tools/parallel_card.py` (`card-v1`) 3-run HTTP cards and full 69-scenario `tool-eval-bench` runs are pending.
