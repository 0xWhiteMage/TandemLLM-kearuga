<p align="center">
  <img src="docs/media/banner.png" width="100%" alt="TandemLLM: your private AI environment">
</p>
<h1 align="center">TandemEngine</h1>
<p align="center">
  <a href="https://tandemllm.0xbakeer.com"><img src="https://img.shields.io/badge/website-tandemllm.0xbakeer.com-3987e5" alt="website"></a>
  <a href="https://github.com/TandemLLM/TandemEngine/releases/latest"><img src="https://img.shields.io/github/v/release/TandemLLM/TandemEngine?color=3987e5" alt="release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="license"></a>
  <img src="https://img.shields.io/badge/hardware-DGX%20Spark%20(GB10)-76b900" alt="DGX Spark">
  <a href="https://huggingface.co/0xBakeer"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-0xBakeer-yellow" alt="Hugging Face"></a>
  <a href="https://tandemengine.0xbakeer.com"><img src="https://img.shields.io/badge/docs-tandemengine.0xbakeer.com-3987e5" alt="docs"></a>
  <a href="https://doi.org/10.5281/zenodo.23045275"><img src="https://img.shields.io/badge/paper-StairCut-informational" alt="paper"></a>
  <a href="docs/community-weights.md"><img src="https://img.shields.io/badge/community-weights-3987e5" alt="community weights"></a>
  <img src="https://img.shields.io/github/stars/TandemLLM/TandemEngine?style=social" alt="stars">
</p>

<p align="center">
  <a href="https://ko-fi.com/0xbakeer"><img src="https://ko-fi.com/img/githubbutton_sm.svg" height="28" alt="Buy me a coffee on Ko-fi"></a>
  <a href="https://github.com/sponsors/0xBakeer"><img src="https://img.shields.io/badge/GitHub%20Sponsors-sponsor-ea4aaa?logo=githubsponsors&logoColor=white&style=for-the-badge" height="28" alt="Sponsor on GitHub"></a>
  <a href="https://x.com/TandemLLM"><img src="https://img.shields.io/badge/@TandemLLM-000000?logo=x&logoColor=white&style=for-the-badge" height="28" alt="TandemLLM on X"></a>
  <a href="https://x.com/0xBakeer"><img src="https://img.shields.io/badge/@0xBakeer-000000?logo=x&logoColor=white&style=for-the-badge" height="28" alt="0xBakeer on X"></a>
</p>

<p align="center">
  Website: <a href="https://tandemllm.0xbakeer.com"><b>tandemllm.0xbakeer.com</b></a> · Documentation: <a href="https://tandemengine.0xbakeer.com"><b>tandemengine.0xbakeer.com</b></a>
</p>

TandemEngine is TandemLLM's inference engine for one NVIDIA DGX Spark; the app (chat, models, fleet) is [TandemApp](https://github.com/TandemLLM/TandemApp). The engine runs several models: Qwen3.8-27B, Qwen3.8-Flash-Next, LiquidAI's LFM2.5-24B-A2B (from 0.9.0), NVIDIA's Nemotron 3.5 Bolt 74B-A9B (from 0.10.0), NVIDIA's Nemotron 3.5 Super VL 120B-A12B (from 0.11.0), Tencent's Hy4-flash (from 0.17.0), Thinking Machines Lab's Inkling-2-Mini (from 0.18.0), OpenBMB's MiniCPM5-15B-A2.5B (from 0.19.0), Qwen4-35B-A3B (from 0.20.0), OCR vision-language models (from 0.22.0), Mistral's NemoChonk-Nano-95B-A7B (from 0.23.0), Meta's Muse-Glimmer-1.5-30B (from 0.24.0), and NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B (from 0.25.0). The box serves one at a time, and they share one server and one setup guide. LFM2.5 is the fast one. Its default pack decodes 153.5 tok/s for one request.

We measure the engine's speed on raw `/v1/completions`, one request and 8 at once, with the chat layer out of the way. [CHANGELOG.md](CHANGELOG.md) has each release's rows, and each weight card on Hugging Face has its model's. The chat (TandemApp's Chat tab and its conductor, which runs inside the engine in chat mode) is in beta and not measured. Each release also carries a benchmark report, a page attached to its GitHub release, and you can make the same page for your own GPU and model with one command ([docs/benchmark-report.md](docs/benchmark-report.md)).

On Qwen3.8-27B with the published NVFP4 weights and StairCut on, it writes about 50 tokens a second for one request. Plain greedy decoding on the same box runs at 13.69 tok/s. The text is the model's own greedy text, with one documented exception: where the two best tokens are within one unit in the last place (ulp), the batched verify can round the other way ([docs/exactness.md](docs/exactness.md)).

TandemLLM is a working name, and it says how the engine works. Small drafters guess the next tokens, and the big model checks all the guesses in one pass. A guess the model agrees with is a free token. At the first wrong guess the model puts in its own token, so nothing a drafter does reaches the output.

## Start here

Start with [docs/setup.md](docs/setup.md), section "A new box from the command line". On a new DGX Spark it takes three commands: `install.sh --setup`, then `use-profile.sh <profile> --dry-run` to see the downloads, then `use-profile.sh <profile>`. You need no Hugging Face token.

[docs/install.md](docs/install.md) covers both paths, and [docs/README.md](docs/README.md) lists every page of the documentation.

## Models

Every file below is public on Hugging Face. The Setup Guide, or `ops/use-profile.sh <profile>` from a shell, downloads what a profile needs, checks each weight file against the hub's sha256, and starts the engine on port 8000.

Qwen3.8-27B comes as NVFP4 or as one of six EXL3 sizes. The six EXL3 sizes and their drafters are one collection: [TandemLLM Qwen3.8-27B EXL3](https://huggingface.co/collections/0xBakeer/tandemllm-qwen38-27b-exl3-6acdd787008264fa4f35eab4). Each EXL3 card has its KL against BF16 and a speed table; the KL column below comes from those cards.

| profile | weights | download | KL vs BF16 |
|-|-|-|-|
| `nvfp4` | [0xBakeer/TandemLLM-Qwen3.8-27B-NVFP4](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-NVFP4) | 15.0 GB | see [docs/quantisation.md](docs/quantisation.md) |
| `exl3-2.5` | [0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-2.5](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-2.5) | 12.0 GB | 0.1112 |
| `exl3-3.0` | [0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-3.0](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-3.0) | 13.5 GB | 0.0621 |
| `exl3-3.5` | [0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-3.5](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-3.5) | 15.2 GB | 0.0298 |
| `exl3-4.0` | [0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-4.0](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-4.0) | 16.9 GB | 0.0171 |
| `exl3-4.5` (default for the 27B) | [0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-4.5](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-4.5) | 18.4 GB | 0.0096 |
| `exl3-6.0` | [0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-6.0](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-6.0) | 23.3 GB | 0.0018 |

The 27B profiles share the rest: the base checkpoint `Qwen/Qwen3.8-27B-FP8` (30.4 GB, without `mtp.safetensors`) and the BF16 drafters [0xBakeer/TandemLLM-Qwen3.8-27B-DFlash2-b8](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-DFlash2-b8) and [-b16](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-DFlash2-b16) (7.7 GB together). An EXL3 profile also needs the K3 drafters and the K4 draft head, [0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-drafters](https://huggingface.co/0xBakeer/TandemLLM-Qwen3.8-27B-EXL3-drafters) (1.9 GB). The script fetches all of them; you never copy a drafter by hand.

Qwen3.8-Flash-Next runs from turboderp's EXL3 packs, one branch each of [`turboderp/Qwen3.8-Flash-Next-exl3`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3). They are community quants: turboderp made them, not TandemLLM, and the Setup Guide lists them under Community weights with their author. A Flash-Next profile needs nothing else: the pack carries its own draft layer.

| profile | branch | download | largest window on one DGX Spark |
|-|-|-|-|
| `flashnext-2.05` | `2.05bpw_h4_ng4` | 61.5 GB | 262,144 tokens |
| `flashnext-3.05` (default) | `3.05bpw_h5_ng5` | 85.1 GB | 262,144 tokens |
| `flashnext-4.05` | `4.05bpw_h6_ng6` | 106.1 GB | 208,896 tokens with vision on |
| `flashnext-5.05` | `5.05bpw_h6_ng6` | 121.9 GB | load/generation unverified |
| `flashnext-6.05` | `6.05bpw_h6_ng6` | 137.7 GB | does not fit |

The 5.05 pack's earlier blocker was its 7-bit dense projections. The dense dispatch now covers K 2..8; the MoE kernels already supported 7-bit experts. Full-pack load and generation are still unverified. [docs/quantisation.md](docs/quantisation.md) has each model's formats.

LFM2.5-24B-A2B runs from Liquid's BF16 checkpoint or from one of our six EXL3 packs, one collection: [TandemLLM LFM2.5-24B-A2B EXL3](https://huggingface.co/collections/0xBakeer/tandemllm-lfm25-24b-a2b-exl3-6acf468024dd5288750dd683). The model has 24B parameters, but only 4 of its 64 experts run for each token, so a token reads 1.17 GB of the 3.5 pack. The packs and the BF16 checkpoint [LiquidAI/LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) are public; a download needs no token. Measured on one DGX Spark on 2026-10-14, one request, 512 greedy tokens of chat through the server:

| profile | download | chat plain, tok/s | chat top-1 vs BF16 |
|-|-|-|-|
| `lfm25-exl3-2.5` | 8.20 GB | 185.4 | 78.9 % |
| `lfm25-exl3-3.0` | 9.68 GB | 171.3 | 83.6 % |
| `lfm25-exl3-3.5` (default for LFM2.5) | 11.16 GB | 150.9 | 86.7 % |
| `lfm25-exl3-4.0` | 12.64 GB | 143.7 | 88.5 % |
| `lfm25-exl3-4.5` | 14.12 GB | 128.2 | 91.2 % |
| `lfm25-exl3-6.0` | 18.63 GB | 105.2 | 93.4 % |
| `lfm25-bf16` | 47.9 GB | 44.5 | 100 % |

The default is the fastest profile in chat, with the lookup on, whose top-1 agreement with BF16 is at least 85 %. Edit and copy asks run 1.8 to 3.6 times faster with the lookup. [docs/lfm2.5-24b-a2b.md](docs/lfm2.5-24b-a2b.md) has the KL values, the correctness checks against transformers and the converter's own forward, and the run behind each number.

Nemotron 3.5 Bolt 74B-A9B runs from our EXL3 packs at 2.0 to 6.0 bits a weight, converted from NVIDIA's BF16 checkpoint, or from NVIDIA's own 2-bit GGUF. It is a hybrid of 40 Mamba2, 40 mixture-of-experts and 8 attention layers, with 9 of up to 496 experts a token. The EXL3 profiles draft with NVIDIA's LiLiCorr drafter and the lookup, the GGUF profile with the lookup alone, and every drafted text is the plain decode's. The packs are public, one repository a size (`0xBakeer/TandemLLM-Nemotron-3.5-Bolt-74B-A9B-EXL3-<bpw>`, for example [the 2.0 pack](https://huggingface.co/0xBakeer/TandemLLM-Nemotron-3.5-Bolt-74B-A9B-EXL3-2.0), all seven in [one collection](https://huggingface.co/collections/0xBakeer/nemotron-35-bolt-74b-a9b-exl3-for-tandemllm-6ad16f70eaa4c1d9c56c6831)); the GGUF and the drafter come from NVIDIA's repositories. TandemLLM serves Bolt's text; its image tower is not served yet. Measured on one DGX Spark on 2026-10-15 and 16; quality against the BF16 checkpoint's logits on 8 wikitext-2 rows of 1,024 tokens; one request through the server, 512 greedy tokens, thinking off, the mean of 3 runs on this release, plain and with the profile's drafting (LiLiCorr and the lookup; the GGUF: the lookup):

| profile | download | KL vs BF16 | top-1 vs BF16 | plain decode, tok/s | drafted, prose / chat / code / edit / copy |
|-|-|-|-|-|-|
| `nemotron-bolt-exl3-2.0` (default for Bolt; experts 2 bits, dense 4) | 23.48 GB | 0.170 | 84.1 % | 43.2 | 65.6 / 71.1 / 102.1 / 163.5 / 247.2 |
| `nemotron-bolt-exl3-2.5` | 27.61 GB | 0.094 | 87.3 % | 41.9 | 65.8 / 68.9 / 114.7 / 161.9 / 208.7 |
| `nemotron-bolt-exl3-3.0` | 31.75 GB | 0.061 | 89.7 % | 41.6 | 58.1 / 69.3 / 100.8 / 149.6 / 203.7 |
| `nemotron-bolt-exl3-3.5` | 35.88 GB | 0.044 | 91.1 % | 40.6 | 59.5 / 65.9 / 101.0 / 129.7 / 217.4 |
| `nemotron-bolt-exl3-4.0` | 40.01 GB | 0.034 | 92.7 % | 40.4 | 52.0 / 62.0 / 97.9 / 137.4 / 210.2 |
| `nemotron-bolt-exl3-5.0` | 49.13 GB | 0.016 | 94.8 % | 33.9 | 51.7 / 55.5 / 81.7 / 121.3 / 184.4 |
| `nemotron-bolt-exl3-6.0` | 58.37 GB | 0.0087 | 96.2 % | 29.1 | 40.1 / 50.1 / 76.3 / 110.8 / 157.3 |
| `nemotron-bolt-iq2` (NVIDIA's GGUF) | 22.04 GB | 0.259 | 79.6 % | 27.7 | 27.7 / 27.8 / 31.9 / 97.8 / 131.6 |

Every pack drafts at least as fast as it decodes plain, on every ask: since 0.11.1 each EXL3 pack has its StairCut price file, and before that 3.0 to 4.0 wrote prose and chat slower than plain. The GGUF profile's lookup finds little in prose and chat, which run at its plain rate. [docs/nemotron-h.md](docs/nemotron-h.md) has the checks against transformers, the GGUF reference and BF16, and the run behind each number.

Nemotron 3.5 Super VL 120B-A12B runs from two EXL3 packs of NVIDIA's BF16 checkpoint or from NVIDIA's own NVFP4 release, read as stored. It has the same hybrid layout as Bolt at a larger size: 40 Mamba2, 40 mixture-of-experts and 8 attention layers, with 22 of 512 experts a token. Every profile drafts with NVIDIA's LiLiCorr drafter for Super VL and the lookup, and every drafted text is the plain decode's. The packs are public ([4.0](https://huggingface.co/0xBakeer/TandemLLM-Nemotron-3.5-Super-VL-120B-A12B-EXL3-4.0), [2.0](https://huggingface.co/0xBakeer/TandemLLM-Nemotron-3.5-Super-VL-120B-A12B-EXL3-2.0), both in [one collection](https://huggingface.co/collections/0xBakeer/nemotron-35-super-vl-120b-a12b-exl3-for-tandemllm-6ad1bc063ad2f3f5df638016)). TandemLLM serves Super VL's text; its vision tower is not served yet. Same measurement as for Bolt, on 2026-10-16:

| profile | download | KL vs BF16 | top-1 vs BF16 | plain decode, tok/s | LiLiCorr + lookup, prose / chat / code / edit / copy |
|-|-|-|-|-|-|
| `nemotron-super-vl-exl3-4.0` (default for Super VL; every projection 4 bits) | 65.0 GB | 0.049 | 92.9 % | 31.1 | 33.1 / 43.9 / 53.6 / 101.0 / 108.3 |
| `nemotron-super-vl-exl3-2.0` (experts 2 bits, dense 4) | 36.84 GB | 0.325 | 82.1 % | 36.5 | 35.6 / 46.2 / 46.3 / 125.1 / 139.2 |
| `nemotron-super-vl-nvfp4` (NVIDIA's NVFP4) | 75.06 GB | 0.041 | 93.4 % | 19.6 | 23.9 / 28.7 / 39.9 / 73.5 / 81.7 |

The 2.0 pack is 17 % faster plain than 4.0 but loses far more against BF16; use it only where 4.0 does not fit. [docs/nemotron-h.md](docs/nemotron-h.md) has the comparison.

Ornith-1.5-122B, Ornith AI's agentic and coding model, runs from our EXL3 pack at 4.0 bits a weight, converted from the BF16 checkpoint. It is a Qwen3.5 mixture-of-experts model: 36 Gated DeltaNet and 12 gated attention layers, 8 of 256 experts and a shared one a token, an MTP layer and a vision tower, which the pack carries at 6 bits. The profile drafts with the MTP layer and the lookup; incoai's [DFlash2 drafter for Ornith](https://huggingface.co/incoai/Ornith-1.5-122B-DFlash2) is the other head (`QSE_ORN_HEAD=dflash2`). The pack is public, [0xBakeer/TandemLLM-Ornith-1.5-122B-EXL3-4.0](https://huggingface.co/0xBakeer/TandemLLM-Ornith-1.5-122B-EXL3-4.0), and in [one collection](https://huggingface.co/collections/0xBakeer/ornith-15-122b-exl3-for-tandemllm-6ad7ccf04f93a379ba434c4c) with the base model and the drafter. TandemLLM serves it with one slot. Measured on one DGX Spark on 2026-10-20: quality against the BF16 checkpoint's logits on 8 wikitext rows of 1,024 tokens; one fresh server a row, 512 greedy tokens, thinking off, one run each:

| profile | download | KL vs BF16 | top-1 vs BF16 | plain decode, tok/s | MTP layer + lookup, prose / chat / code / edit / copy |
|-|-|-|-|-|-|
| `ornith-1.5-122b-exl3-4.0` (every projection 4 bits, head 6) | 64.6 GB | 0.139 | 86.2 % | 37.6 to 38.4 | 85.3 / 110.0 / 114.2 / 115.9 / 124.8 |

![Decode speed of Ornith-1.5-122B on one DGX Spark, plain and with each draft head](docs/media/ornith-decode-speed.png)

Speed is greedy with thinking off. A fresh install thinks at effort `medium`; [docs/setup.md](docs/setup.md#reasoning-effort) says how to change it and which effort each published number used. Every drafted text is the plain decode's. On the same pack the engine's top token agrees with the converter's own forward at 498 of 512 positions, so the two are close but not equal. [models/ornith-1.5-122b/measurements/0.13.0-summary.json](models/ornith-1.5-122b/measurements/0.13.0-summary.json) has the runs, DFlash2's row and what is not measured.

Flint, Recursive's mixture-of-experts model for coding agents, runs from our EXL3 packs at 4.0 and 6.0 bits a weight or from Recursive's BF16 checkpoint. It has 49 layers: 35 see a 513-token window, 14 see everything, and 6 of 256 experts and a shared one run a token, about 2.5B of its 39.8B parameters. It has no draft layer, so every profile drafts with the lookup cut by StairCut. The packs are public, [0xBakeer/TandemLLM-Flint-EXL3-4.0](https://huggingface.co/0xBakeer/TandemLLM-Flint-EXL3-4.0) and [-6.0](https://huggingface.co/0xBakeer/TandemLLM-Flint-EXL3-6.0), in [one collection](https://huggingface.co/collections/0xBakeer/tandemllm-flint-6ad9a9a5e0ebee0bb740826d) with the BF16 checkpoint [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint). Measured on one DGX Spark on 2026-10-22: quality against BF16 on 50 rows of 2,048 tokens of held-out docs; one fresh server a row, 512 greedy tokens, thinking off, one run each:

| profile | download | KL vs BF16 | top-1 vs BF16 | plain decode, tok/s | lookup, prose / chat / code / edit / copy |
|-|-|-|-|-|-|
| `flint-exl3-4.0` (default for Flint; every projection 4 bits, head 5) | 20.6 GB | 0.194 | 79.7 % | 128.2 to 136.6 | 135.4 / 134.0 / 139.8 / 142.3 / 480.0 |
| `flint-exl3-6.0` (every projection 6 bits, head 8) | 30.5 GB | 0.070 | 90.8 % | 94.3 to 98.4 | 97.1 / 98.5 / 103.2 / 107.3 / 353.4 |
| `flint-bf16` (Recursive's checkpoint) | 80.4 GB | 0 | 100 % | 41.9 to 42.6 | 42.2 / 42.9 / 50.9 / 48.4 / 144.1 |

![Decode speed of Flint EXL3 4.0 on one DGX Spark, plain and with the lookup](docs/media/flint-decode-speed.png)

Speed is greedy with thinking off, and a fresh install thinks at effort `medium` ([docs/setup.md](docs/setup.md#reasoning-effort)). Every drafted text is the plain decode's. 4.0 decodes at 39.5 tok/s at a 128k context, and the lookup ran a copy ask at 79.5 and an edit ask at 129.7 behind a 124,000-token prompt. Flint's router is sensitive to rounding: two BF16 forwards of the same weights already differ by KL 0.034. [docs/flint.md](docs/flint.md) has the checks, the long-context numbers and what is not measured.

Hy4-flash, Tencent's large mixture-of-experts model, runs from our EXL3 packs at 3.08 and 3.56 bits a weight, converted from the BF16 checkpoint. It has about 220B parameters, and 64B of them are Engram n-gram tables that the engine reads from the SSD a row at a time; about 11B run a token. It serves up to 8 chats at once with CUDA-graphed joint verify, joint burst prefill, and its native 27-layer `model.vit` vision tower, up to 262,144 tokens. Both packs and our standalone 3-layer `DFly2-B6` (block size 6) EXL3 drafters ([3.5](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-DFly2-B6-EXL3-3.5) and [3.0](https://huggingface.co/0xBakeer/TandemLLM-Hy4-flash-DFly2-B6-EXL3-3.0)) are public in [one collection](https://huggingface.co/collections/0xBakeer/hy4-flash-exl3-for-tandemllm-6b033035038e355b04930cb5) (no Hugging Face token needed). `hy4-3.56` fetches the `DFly2-B6` EXL3 3.5 drafter and K3 draft head automatically (`1.60 GB`) and pairs them with the lookup; every drafted run produces the exact greedy text. KL and top-1 compare each pack with the unquantized checkpoint on 16 templated chat rows of 2,048 tokens.

| profile | download | KL vs BF16 | top-1 vs BF16 | single request, tok/s | notes |
|-|-|-|-|-|-|
| `hy4-3.56` (default for Hy4-flash; routed experts 3.5 bits) | 112.38 GB + 1.60 GB drafter | 0.065 | 90.5 % | 48.8 (`DFly2-B6` EXL3 3.5 + K3 head + lookup) | 0.18.2 on DGX Spark: 1,350 tok/s 8k prefill, 1,233 tok/s 256k prefill, 123.8 to 144.0 tok/s across 8 chats (1k to 256k) |
| `hy4-3.08` (routed experts 3 bits) | 103.1 GB | 0.099 | 88.5 % | 32.08 to 33.02 (embedded DFly2 + lookup; 23.78 to 24.12 plain) | 2026-11-20 chat route run, 3,565->600 greedy; `DFly2-B6` EXL3 3.0 available via `QWEN38_HY4_DFLY_MODEL` |

Measured on one DGX Spark at the full 262,144-token window (`hy4-3.56`, 0.18.2, 0-bit diff across all target kernels): single-chat bare prefill runs at 1,351 tok/s cold 8k (+50 % vs 0.18.1), 1,350 tok/s warm 8k (+43 %), 1,354 tok/s at 32k, 1,300 tok/s at 128k (~5.9x), and 1,233 tok/s at 256k (~6.0x); single-chat verify drops from 80.8 to 61.9 ms at 6 tokens (+31 %) and 92.8 to 66.1 ms at 8 tokens (+40 %); and 8 simultaneous speculative chats hold 122.5 to 144.0 tok/s from 1k out to 256k context (123.8 tok/s at 256k, ~1.9x vs 0.18.1, 92.6 % of sustained GB10 memory bandwidth). [docs/hy4-flash.md](docs/hy4-flash.md) has the limits, the full 0.18.2 charts and speed tables, the chat template's reasoning modes and what is not measured.

Inkling-2-Mini, Thinking Machines Lab's multimodal looped mixture-of-experts model, runs natively from the published NVFP4 and MXFP8 checkpoints with zero re-quantization. It has 26.4B physical parameters across 24 layers expanded to 48 logical visits by looping its 12 middle layers three times, with Block Attention Residuals, 40 sliding-window and 8 global full-attention visits, 4 short convolutions per visit, 128 routed experts (top-8), and a bundled 23-layer BF16 vision tower. Both profiles are public on Hugging Face with no token needed, and both fetch the standalone 5-layer DFlash2 drafter [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (`0.99 GB`) automatically: the default `inkling2-mini-derisked-nvfp4` profile loads [`Blackfrost-AI/Inkling-2-Mini-Derisked`](https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked), and `inkling2-mini-nvfp4` loads [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with the same SM121a kernels and DFlash2 settings. It serves up to 8 concurrent chats at 262,144 tokens with SM121a hardware MMA MoE kernels, two-split FlashInfer and `ldmatrix` chunk prefill attention, graphed joint multi-lane verify, batch-keyed CUDA-graphed DFlash2 drafting, vision, and `channel_json` tool calls.

| profile | download | weights at load | drafter | served speed on DGX Spark |
|-|-|-|-|-|
| `inkling2-mini-derisked-nvfp4` (default) | 20.19 GB + 0.99 GB drafter | 17.7 GiB | DFlash2 + lookup | prefill 6,028 to 6,561 tok/s (4k to 32k), 4,585 tok/s at 128k; prose decode (temp 0.7, thinking on) 74.0 tok/s (x1), 103.0 (x2), 137.4 (x4), 200.6 (x8) |
| `inkling2-mini-nvfp4` | 20.19 GB + 0.99 GB drafter | 17.7 GiB | DFlash2 + lookup | same 1,244-tensor NVFP4/MXFP8 layout and DFlash2 settings; matches derisked prefill and decode speed |

[docs/inkling-2-mini.md](docs/inkling-2-mini.md) has the architecture summary, memory footprint, full 4k to 128k prefill table, concurrent decode numbers, and what is not measured yet.

MiniCPM5-15B-A2.5B, OpenBMB's 15B sparse mixture-of-experts model (2.5B active parameters per token), runs from the calibrated community NVFP4 checkpoint [`tuevuong/MiniCPM5-15B-A2.5B-NVFP4`](https://huggingface.co/tuevuong/MiniCPM5-15B-A2.5B-NVFP4) or OpenBMB's official BF16 checkpoint [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (quantized on the fly to MXFP8 or served in full BF16). It has 28 layers (layer 0 dense SwiGLU, layers 1 to 27 sparse MoE with 160 routed experts top-16 and 1 shared expert, 32Q/2KV gated GQA, 524K native YaRN context) and uses XML-attribute plus CDATA tool calls (`xml_attr`). All three public profiles download without a Hugging Face token and fetch OpenBMB's official 5-layer DSpark Markov drafter [`openbmb/MiniCPM5-15B-A2.5B-DSpark`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark) (`0.86 GB`) automatically. In 0.20.0 it serves up to 8 concurrent chats at 262,144 tokens in 14.54 GiB allocated GPU memory (15.59 GiB reserved, leaving about 99.6 GiB free; 3.42 s cold load).

| profile | download | KL vs BF16 | top-1 vs BF16 | speed on DGX Spark |
|-|-|-|-|-|
| `minicpm5-15b-a2.5b-nvfp4` (default; imatrix NVFP4 + FP8 dense) | 10.31 GB + 0.86 GB drafter | 0.0353 | 96.9 % | served prefill 9,768 tok/s (2k, pk 10,069), 9,468 tok/s (8k), 7,432 tok/s (32k), 5,418 (64k), 3,383 (128k); greedy decode 164.5 tok/s code, 110.0 (x1) / 157.6 (x2) / 226.5 (x4) / 336.8 tok/s (x8 prose) |
| `minicpm5-15b-a2.5b-mxfp8` (on-the-fly MXFP8 + FP8 dense) | 30.02 GB + 0.86 GB drafter | 0.011 | 98.4 % | in-process 73.4 tok/s plain, 175.6 to 192.3 tok/s DSpark code/math |
| `minicpm5-15b-a2.5b-bf16` (official BF16 reference) | 30.02 GB + 0.86 GB drafter | 0.0 | 100.0 % | in-process 40.2 tok/s plain, 99.6 to 106.9 tok/s DSpark math/code |

[docs/minicpm5-15b-a2.5b.md](docs/minicpm5-15b-a2.5b.md) has the full architecture table, served greedy and sampled tables, long-context decode numbers, `tool-eval-bench` scores, and what is not measured yet.

Qwen4-35B-A3B, a 35B hybrid sparse mixture-of-experts vision-language model (3B active parameters per token), runs from [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) paired with the 5-layer causal sliding-window DFlash2 drafter [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`0.79 GB`, fetched automatically with no Hugging Face token). It combines 40 hybrid layers (`10 x [3 GDN + 1 QSA]`), 4-stream Hyper-Connections, a layer-1 16-head n-gram PLE table (FP8 GPU-resident on GB10), 256 routed experts (top-8) plus 1 gated shared expert, and a bundled 27-layer FP32 ViT, serving up to 8 concurrent 262,144-token lanes in 59.46 GiB allocated GPU memory (60.68 GiB reserved, leaving about 53.26 GiB free; 17.03 s cold load).

| profile | download | KL vs BF16-dense | top-1 | speed on DGX Spark |
|-|-|-|-|-|
| `qwen4-35b-a3b-nvfp4` (default; ModelOpt NVFP4 + FP8 dense + FP8 PLE) | 46.92 GB + 0.79 GB drafter | 0.0208 | 96.88 % | served prefill 5,179 tok/s (2k), 5,282 (8k), 5,148 (32k), 4,735 to 4,868 (128k), 4,294 to 4,361 (248k); greedy decode 99.4 tok/s code, 60.0 solo / 77.9 (x2) / 121.3 (x4) / 178.5 tok/s (x8 prose) |

[docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md) has the full architecture summary, 2k to 248k prefill and 32k to 128k long-context decode tables, `tool-eval-bench` scores, and what is not measured yet.

NemoChonk-Nano-95B-A7B, Mistral's 100.2B multimodal mixture-of-experts model (95.2B text MoE with 6.7B active parameters per token, 3-stream wide residuals, 32 GDP-3 linear-attention layers, 8 DSA sparse MQA layers with FP8 group-128 KV, 28 dual-input shortcut latent MoE layers with 512 routed experts top-10 plus 1 shared expert, a 1-layer sequential MTP head with 48k NVFP4 draft head, `bracket_args` tool calling, and a 30-layer Pixtral vision tower), runs from three public EXL3 packs in [one Hugging Face collection](https://huggingface.co/collections/0xBakeer/nemochonk-nano-95b-a7b-exl3-for-tandemllm-6b255072b7c63ab4a5b0a106) with no Hugging Face token needed. Both ALL-EXL3 packs (`nemochonk-exl3-hybrid-3.14` default and `nemochonk-exl3-3.0`) are standalone checkpoints that include the non-expert trunk, MTP weights, and vision tower with zero separate 63 GB base download, sharing 35.6 GB via hard links when both are installed. `nemochonk-exl3-h2-mxfp4` attaches a 3.27 GB EXL3 H2 trunk, 5-bit output head, and 48k draft head overlay directly over untouched native MXFP4 routed experts (`mistralai/NemoChonk-Nano-95B-A7B-Preview`). Measured on one NVIDIA DGX Spark (131,072 window, 8 lanes, vision on, thinking on, `T=1.0` unless noted, 627 of 627 HTTP requests OK, 35 of 35 bit-exact `self_check` cases):

| profile | Hugging Face pack | download | GPU load / 64k peak | mean KL (prose / code) | decode x1 / x4 / x8 (tok/s) | prefill 8k / 32k / 64k (tok/s) |
|-|-|-|-|-|-|-|
| `nemochonk-exl3-hybrid-3.14` (default; 8×3.5b + 20×3.0b standalone) | [`0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-Hybrid-3.14`](https://huggingface.co/0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-Hybrid-3.14) | 45.94 GB | 42.7 / 47.9 GB | 0.0437 (0.0437 / 0.0535) | 72.3 (77.0 greedy, 80.2 code) / 151.5 (160.5 greedy) / 208.4 (247.9 steady) | 2,950 / 2,995 / 2,926 |
| `nemochonk-exl3-3.0` (max speed; 28×3.0b standalone) | [`0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-3.0`](https://huggingface.co/0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-3.0) | 44.33 GB | 41.1 / 46.3 GB | 0.0489 (0.0469 / 0.0628) | 74.9 (81.4 greedy, 78.8 code) / 159.3 (163.2 greedy) / 214.1 | 2,982 / 3,028 / 2,971 |
| `nemochonk-exl3-h2-mxfp4` (quality; 3.27 GB overlay + native MXFP4) | [`0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-H2-MXFP4`](https://huggingface.co/0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-H2-MXFP4) | 63.33 GB + 3.27 GB | ~54.0 GB | 0.0182 (0.0165 / 0.0222) | 70.8 (70.5 greedy, 78.9 code) / 142.2 (147.7 greedy) / 180.6 (226.1 steady) | 3,431 / 3,447 / 3,376 |

![NemoChonk-Nano-95B-A7B 3 EXL3 quant tiers overview](docs/media/nemochonk-v0230-benchmarks.png)

![NemoChonk-Nano-95B-A7B decode scaling and verify latency](docs/media/nemochonk-v0230-decode-scaling.png)

![NemoChonk-Nano-95B-A7B flat 64k prefill and unified memory headroom](docs/media/nemochonk-v0230-prefill-memory.png)

![NemoChonk-Nano-95B-A7B quality Pareto and all 28 MoE layers sensitivity](docs/media/nemochonk-v0230-quality-sensitivity.png)

Every tier recalls 4 of 4 needles at 64k context and loads routed EXL3 experts in 13.7 to 17.1 s via sequential `readinto` + `POSIX_FADV_DONTNEED` (12.6x faster than CPU `mmap` on unified memory). [docs/nemochonk-nano-95b-a7b.md](docs/nemochonk-nano-95b-a7b.md) has the complete per-tier speed, latency, memory, and KL tables.

Muse-Glimmer-1.5-30B, Meta's 30B dense multimodal model (52 layers with 3:1 hybrid attention across 39 sliding-window 2,048 NeoX RoPE layers and 13 global NoPE layers at `13,312 B/tok` BF16 KV, gated 32Q/2KV GQA, softcapped FP32 output head, 50-layer ViT-G/14 vision tower, and `atem_xml` tool calling), runs from Meta's official ModelOpt NVFP4 checkpoint or two standalone self-calibrated EXL3-SC packs in [one Hugging Face collection](https://huggingface.co/collections/0xBakeer/muse-glimmer-15-30b-exl3-sc-for-tandemllm-6b267bceebf8f90a44b796b8) with zero Hugging Face token needed. All three profiles share Meta's 1.87 GB 5-layer DFlash-2 assistant ([`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), fetched automatically), default to 8 concurrent 1,048,576-token (1M) paged-KV lanes, and pass 67 of 67 bit-exact load-time `self_check` cases (`rows=64`, `first_diff=None`). Both EXL3-SC packs keep exact BF16 embeddings and exact 50-layer BF16 vision weights inside one standalone repository with no separate 60 GB base download.

![Muse-Glimmer-1.5-30B in TandemEngine v0.24.0 and TandemApp v0.19.0](docs/media/release-v0.24.0-hero.png)

| profile | Hugging Face pack | disk / decode weights | quality vs BF16 | decode C=1 / C=4 / C=8 (tok/s) | prefill 8k / 32k / 128k (tok/s) |
|-|-|-|-|-|-|
| `muse-glimmer-1.5-30b-nvfp4` (recommended) | [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | 17.43 / 14.91 GB | `91/100` `tool-eval-bench` (69/69) | 52.4 to 54.3 (83.9 math) / 158.5 (170.3 live) / 244.0 (285.1 live) | 3,322 / 2,954 / 2,102 |
| `muse-glimmer-1.5-30b-exl3-3.25-h5` (fastest) | [`0xBakeer/TandemLLM-Muse-Glimmer-1.5-30B-EXL3-3.25-H5`](https://huggingface.co/0xBakeer/TandemLLM-Muse-Glimmer-1.5-30B-EXL3-3.25-H5) | 17.61 / 11.08 GB (`-25.7 %`) | PPL `6.7228`, KL `0.0444`, Top-1 `92.23 %` | 73.0 (126.7 math) / 163.7 (202.2 live) / 281.3 (323.3 live) | 2,176 / 2,021 / 1,528 |
| `muse-glimmer-1.5-30b-exl3-4.00-h6` (closest to BF16) | [`0xBakeer/TandemLLM-Muse-Glimmer-1.5-30B-EXL3-4.00-H6`](https://huggingface.co/0xBakeer/TandemLLM-Muse-Glimmer-1.5-30B-EXL3-4.00-H6) | 20.14 / 13.61 GB (`-8.7 %`) | PPL `6.5944`, KL `0.0212`, Top-1 `94.82 %` | 54.6 (83.7 math) / 160.1 / 249.6 | 2,094 / 1,949 / 1,490 |

![Muse-Glimmer-1.5-30B three quant tiers overview](docs/media/muse-glimmer-v0240-benchmarks.png)

![Muse-Glimmer-1.5-30B multi-lane decode scaling and 98k verify latency](docs/media/muse-glimmer-v0240-decode-scaling.png)

![Muse-Glimmer-1.5-30B Phase 2 kernel gains across prefill and decode](docs/media/muse-glimmer-v0240-before-after.png)

![Muse-Glimmer-1.5-30B quantization quality, fidelity, and unified memory](docs/media/muse-glimmer-v0240-quality-memory.png)

Measured on one NVIDIA DGX Spark GB10 (2026-12-19, `2,833` live served stress rounds with 0 errors and 0 plain fallbacks): `muse-glimmer-1.5-30b-exl3-3.25-h5` leaves `83.70 GiB` free post-stress (`21.91 GiB` idle / `25.50 GiB` post-stress at `8 × 262k`), cuts StairCut plain steps to `52.25 ms` (`-28 %` vs NVFP4), and restores 4,096-anchor prefix caches `4.55x` to `6.03x` faster (`625` to `827 ms` warm vs `3,766 ms` cold). At `8 × 1M` (`1,048,576`) slots on `kv_pool`, NVFP4 leaves `86.82 GiB` free at idle and passes `512k`/`1M` verify plus live `269,592`-token needle recall. [docs/muse-glimmer-1.5-30b.md](docs/muse-glimmer-1.5-30b.md) has the complete tables and known limits.

Nemotron-Labs-Cascade-3-30B-A3B, NVIDIA's 31.6B/3.5B-active text-only hybrid model (52 layers combining 23 Mamba-2 layers, 6 global NoPE 32Q/2KV GQA layers at `6,144 B/tok` BF16 KV, and 23 non-gated ReLU^2 MoE layers with 128 routed experts top-6 plus 1 shared dense expert, native `<think>` reasoning, and lossless `xml_exact` tool calling), runs from two standalone self-calibrated EXL3-SC packs in [one Hugging Face collection](https://huggingface.co/collections/0xBakeer/nemotron-labs-cascade-3-30b-a3b-exl3-sc-for-tandemllm-6b2830f1814d3f2c25b68f64) with no Hugging Face token needed. Both packs default to 8 concurrent 1,048,576-token (1M) paged-KV lanes, pass 67 of 67 bit-exact load-time `self_check` cases (`rows=64`, `first_diff=None`) and 6 of 6 needle-in-a-haystack tests, and ship all 238 unquantized tensors inside one standalone repository with no separate 63 GB base download.

![Nemotron-Labs-Cascade-3-30B-A3B in TandemEngine v0.25.0 and TandemApp v0.20.0](docs/media/release-v0.25.0-hero.png)

| profile | Hugging Face pack | disk / 1M memory | quality vs BF16 | decode C=1 (2k) / C=4 / C=8 (tok/s) | prefill 8k / 32k / 128k / 512k (tok/s) |
|-|-|-|-|-|-|
| `cascade3-exl3-k6mix-h8` (recommended, 6.06 bpw H8) | [`0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-6.0`](https://huggingface.co/0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-6.0) | 25.31 GB / 30.30 GiB | Real-domain KL `0.0117`, Top-1 `96.96 %` (`95.18 %` 4-domain) | 68.4 (`25.0` @ 900k) / 186.6 / 247.0 (`237.7` v+c) | 6,930 / 6,408 / 4,424 / 2,168 |
| `cascade3-exl3` (compact, 4.04 bpw H6) | [`0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.0`](https://huggingface.co/0xBakeer/TandemLLM-Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.0) | 17.15 GB / 22.72 GiB | 4-domain PPL `7.1921`, KL `0.0570`, Top-1 `93.08 %` | 99.0 (`39.9` @ 512k) / 231.7 / 343.5 (`318.5` v+c) | 7,152 / 6,638 / 4,781 / 2,184 |

![Nemotron-Labs-Cascade-3-30B-A3B speed benchmarks on DGX Spark GB10](docs/media/cascade3-v0250-speed-benchmarks.png)

![Nemotron-Labs-Cascade-3-30B-A3B quality vs BF16, memory headroom, and prefix cache speedup](docs/media/cascade3-v0250-quality-memory.png)

![Nemotron-Labs-Cascade-3-30B-A3B long-context 2k to 900k and multi-lane C1 to C8 scaling](docs/media/cascade3-v0250-long-context-scaling.png)

Measured on one NVIDIA DGX Spark GB10 (2026-12-20): `cascade3-exl3-k6mix-h8` leaves `~87` to `90 GiB` free at `8 × 1M` context, cuts warm TTFT by `11.0x` at 64k (`11.35 s` to `1.03 s`) and `18.8x` at 131k (`27.7 s` to `1.48 s`) from prefix cache restoration, and verifies zero accumulating prefill drift across `8k` to `131k` real coding tokens (`mean_kl = 0.000753`, `100.0 %` Top-1). [docs/cascade-3-30b-a3b.md](docs/cascade-3-30b-a3b.md) has the complete per-domain quality, `2k` to `900k` speed, StairCut price, and known-limits tables.

### Community weights

Since 0.8.2 the setup guide also lists packs other people published, each as one JSON file under `models/<model>/community/`, and `ops/use-profile.sh community/<id>` runs one with our drafters. The first is ThinkingCap Qwen3.8-27B Kearuga by 0xWhiteMage, an EXL3 pack at 4.0 bits a weight (16.38 GB, text only): 39.6 tok/s on prose and 95.9 on code, measured on 0.8.2. Since 0.12.1 a pack can also be built on Nemotron 3.5 Super VL: the first is styles01's EXL3 pack at 3.5 bits a weight (57.8 GB, text only), 25.9 tok/s plain and 33.2 on prose, 53.9 on code with LiLiCorr and the lookup, measured on 0.12.1. [docs/community-weights.md](docs/community-weights.md) says how to run a pack, how to add yours with one pull request, and how a maintainer verifies it.

## See it

| StairCut sizes the draft tree each round | the speed follows the kind of text |
|-|-|
| ![StairCut cuts the draft tree on the measured verify-cost staircase](docs/media/staircut_cut.gif) | ![Speed by kind of text: fresh text, code, edits, quotations](docs/media/content_speed.gif) |

More clips: thinking and tool calls in [docs/server.md](docs/server.md), a verbatim quotation in [docs/speculative-decoding.md](docs/speculative-decoding.md), the dashboard in TandemApp's [dashboard.md](https://github.com/TandemLLM/TandemApp/blob/main/docs/dashboard.md). The clips were recorded against the served engine on the published NVFP4 weights with StairCut on; sped-up parts are marked in each clip.

## Paper

StairCut, the router that sizes the draft tree each round, is described in:

> Khaled Bakeer. *StairCut: sizing speculative draft trees on a measured verification-cost staircase.* 2026. Zenodo, [10.5281/zenodo.23045275](https://doi.org/10.5281/zenodo.23045275).

The paper measured commit `431ddee` on branch `router-eng169`. StairCut is on `main` from merge commit `c111fa7`, behind flags that are off by default and on in `ops/serve.env`. On the benchmark row below, with the published NVFP4 weights and the persistent lookup store off, the paper reports these means over 50 requests:

| configuration | tok/s |
|-|-|
| StairCut | 49.89 |
| fixed block 8 (the narrow drafter alone) | 47.13 |
| fixed block 16 (the wide drafter alone) | 44.80 |
| plain greedy decoding | 13.69 |

Plain greedy decoding was measured on 28 September on an earlier build; its path with speculation off is unchanged since. On a teacher-forced bench of 25 workloads (fresh text, edits, quotations, copies; 32k context), where every configuration commits the same reference text, StairCut averages 90.45 tok/s against 81.95 for the fixed block 16 and 59.31 for the fixed block 8. On 30 prompts checked against plain greedy decoding, 17 outputs are identical to the end of the answer and 13 diverge at a near tie of at most one ulp ([docs/exactness.md](docs/exactness.md)). A long prompt sent a second time resumes from the cache and reaches its first token in 0.3, 0.6 and 1.1 s at 32k, 64k and 128k tokens, against 44.4, 93.7 and 208.3 s cold ([docs/caches.md](docs/caches.md)). Against Qwen's BF16 release the weights cost +0.0221 nats on prose and +0.0426 on code ([docs/quantisation.md](docs/quantisation.md)).

[CITATION.cff](CITATION.cff) has the citation.

## Results

The Paper section above has the current numbers: StairCut against the same drafter at a fixed block width and against plain greedy decoding, all on the published NVFP4 weights on one DGX Spark.

How we measured:

- The workload is `serve-single-i256-o256-v1`: 256 prompt tokens, 256 generated tokens, thinking off, temperature 0, seed 42. It sends 50 requests after 3 warm-ups, one at a time.
- A request's speed is `(completion_tokens - 1) / (end-to-end time - time to first token)`. The tables show the mean over the 50 requests.
- The lookup drafter's persistent store is off, so none of the benchmark's own text can help. The release gate also runs every row with a clean store, one that never held the benchmark's text.
- These are single-request numbers. Parallel requests are not in them; long prompts are in [docs/caches.md](docs/caches.md).

[docs/measurement.md](docs/measurement.md) explains the method. It also explains why every change runs against the current release in the same hour, 50 requests a side, before it ships.

Tool calling is measured with [tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench). On its 69 scenarios Qwen3.8-27B in the EXL3 6.0 pack scores 92 with thinking off and 95 to 97 with it on. The conductor's `tools` profile scores the same as the raw path, and 91 against 84 in the bench's hard mode. [docs/tool-eval-bench.md](docs/tool-eval-bench.md) has every row, its settings and the command behind it.

## What makes it fast

A decode step of a 27B model reads every weight once, and on this board that read is the cost: 15 GB at NVFP4, against about 240 GB/s the GPU can read. The engine does two things about it. It cuts the bytes a step reads, and it makes each step produce about 4.6 tokens instead of one.

```mermaid
flowchart LR
    P[Prompt] --> C{Cache hit?}
    C -->|yes| R[Restore exact state]
    C -->|no| F[Prefill]
    R --> D
    F --> D[Drafters propose a tree]
    D --> V[Target model verifies the tree in one pass]
    V --> A[Keep the longest path the model agrees with]
    A --> D
    A --> O[Stream tokens to the client]
```

The parts:

- Weights. The served set is NVFP4 for every projection, quantised once from Qwen's BF16 release with GPTQ, plus an FP8 (e4m3) output head, loaded over the vendor's FP8 checkpoint. A quality gate against BF16 decides whether a set ships.
- Kernels. Our own Triton and CUDA kernels run the 4-bit and 8-bit matrix products and the recurrent layers. The projection kernels give a row the same bits whatever other rows share the batch, from 1 to 32 rows.
- Speculation. A DFlash2 block drafter that guesses 15 tokens, and a lookup drafter that copies from the conversation and a text corpus. StairCut (`QWEN38_LEN_SWITCH=1 QWEN38_LEN_MODE=wide`, off in the code, on in `ops/serve.env`) cuts every round's tree to the size that maximises expected tokens per millisecond on the measured verify cost. The guesses form a tree, and the model verifies the whole tree through all 64 layers, recurrent ones included. A second, narrow drafter (block 8) is loaded but released at the first round; with the StairCut flags off, the older length router picks one of the two widths per request. [docs/speculative-decoding.md](docs/speculative-decoding.md) describes both.
- Caches. The next turn of a conversation resumes from the state the last one left, with no re-reading. Each restore gives back the stored state bit for bit.
- Server. An OpenAI-compatible API. Tool calls come back typed by their JSON schema, structured-output masks apply to every verified row, and a long prefill stops when the client leaves.
- Live activity. The engine says what each request is doing right now (prefilling at 76 %, thinking, calling `write_file`) and keeps a year of speed and usage in its ledger, under `/v1/dashboard/*`, `/metrics` and `/health`. It has no web page of its own: TandemApp, a separate project, is the page ([TandemApp](https://github.com/TandemLLM/TandemApp)).

Start with [docs/architecture.md](docs/architecture.md), a one-page tour. [docs/README.md](docs/README.md) lists every page, one part each.

## Install

On a new DGX Spark, two commands install TandemLLM and start it in setup mode, with no model loaded yet ([docs/setup.md](docs/setup.md)):

```bash
curl -fsSLO https://raw.githubusercontent.com/TandemLLM/TandemEngine/v0.24.0/install.sh
bash install.sh --setup --yes
```

Then pick a model with the Setup Guide. The guide shows each model with its weight packs, checks that your choice fits in memory, downloads it and starts the engine. The engine serves the guide's API, `/v1/setup/*`, and no web page of its own.

- In a terminal on the box, run `~/TandemLLM/bin/tandem setup`: the same guide, step by step.
- In a browser, use TandemApp's Setup page ([TandemApp](https://github.com/TandemLLM/TandemApp)) and point it at the engine: `http://127.0.0.1:8000` on the box itself.
- From another computer, open an SSH tunnel to the box with `ssh -L 8000:127.0.0.1:8000 <user>@<box>` and use the same address on that computer. You can also install with `--host 0.0.0.0` and use `http://<box>:8000` from any computer on your network. Until you set an admin password, anyone who reaches the port can run the setup.

The installer prints these addresses when it finishes.

[install.sh](install.sh) first checks the board: GPU, driver, CUDA compiler, the free disk its downloads need, and 64 GiB of free memory to start (8 GiB with `--setup`). It clones the engine at the tag `v0.24.0` into `~/TandemLLM/src`, from the repository `--repo` names, and builds a venv with pinned packages. With `--setup` it downloads only Wren's model (Qwen3.5-2B, 4.3 GB), the setup guide's assistant, and starts setup mode on `127.0.0.1:8000`. The Setup Guide then downloads the weights you pick, checks every weight file, leaves setup mode and starts the engine. The config is `~/TandemLLM/run/ops/serve.env`, the release's `ops/serve.env` with this machine's paths. Run the installer again to update: it skips finished steps, and a download that stopped continues where it stopped.

Where the tag `v0.24.0` is missing, `curl` fails with a 404 and the installer stops at its clone step with "no tag, branch or commit 'v0.24.0'". Pass `--repo` and `--ref` to install from another repository or release.

### Advanced: from the command line

The Setup Guide runs `ops/use-profile.sh` for you. To pick the weights from a shell instead, after the two commands above:

```bash
bash ~/TandemLLM/run/ops/use-profile.sh --list                 # every profile, the active one marked
bash ~/TandemLLM/run/ops/use-profile.sh <profile> --dry-run    # each file's URL and size, nothing downloaded
bash ~/TandemLLM/run/ops/use-profile.sh <profile>              # download, check, leave setup mode, start
```

Without `--setup`, the installer sets up the NVFP4 profile with StairCut in one run: the base checkpoint, the NVFP4 weights and both drafters go to the Hugging Face cache, then it starts the engine, waits for `/health` and runs a smoke test that prints tok/s.

| flag | what |
|-|-|
| `--setup` | install the code, Wren's model and the corpus' two Wikipedia shards, then start setup mode (the Setup API, for TandemApp's Setup page at `#/setup`) |
| `--dir DIR` | install directory, default `~/TandemLLM` |
| `--port PORT`, `--host ADDR` | where the API listens, default `127.0.0.1:8000` |
| `--ref REF` | the engine version to check out (any git ref), default `v0.24.0`; `v0.2.0-staircut` is the paper's |
| `--repo URL` | the git repository to clone, default `https://github.com/TandemLLM/TandemEngine.git` |
| `--hf-token TOKEN` | a Hugging Face token (`HF_TOKEN` works too); only a private or gated repository needs one |
| `--no-corpus` | skip the lookup corpus |
| `--no-start` | install and configure, don't start |
| `--with-chat`, `--engine-only` | the chat (beta) too (with `--app-wheel FILE`, TandemApp's wheel), or the engine alone (a new install's default); a re-run without either keeps the box's mode |
| `--systemd` | also install a systemd user unit, `tandemllm.service` |
| `--retire-backends` | on a re-run whose config still sets `QSE_BACKENDS` (the relay the engine had before engine API 1.8): once its backends are on TandemApp's controller, turn the line into a dated comment and go on ([docs/operations.md](docs/operations.md#other-backends-moved-to-tandemapp)) |
| `--yes`, `--dry-run`, `--uninstall` | non-interactive, print the steps only, remove the install |

Afterwards, `~/TandemLLM/bin/tandem start|stop|status|smoke|logs` controls the engine.

### Engine only (default)

A new install serves the engine alone (OPS-260): the OpenAI-compatible API under the served model's own name, the dashboard reads under `/v1/dashboard/*` and the caches. Nothing else runs beside it: no extension (no `TandemLLM` model, router, user memory, packages, library or session monitor), no decision models, narrator, shadow reader or roles. `/health` and `/v1/models` report `"mode": "engine"` and what is loaded (`loaded`: the conductor, its monitor, the decision models, the narrator, the roles and whether chatd answers). One setting decides it, `QSE_MODE` (`engine` or `chat`) in `ops/serve.env`.

### Turn on the chat (beta)

In chat mode the engine loads TandemApp's conductor as its extension: the `TandemLLM` model with the router, user memory, packages, the session monitor and the small models the profile names (Laya's decision models on Flash-Next). TandemApp's TandemNode runs chatd, the service behind the Chat tab; the engine runs none. Turn it on in one of three ways:

- install with `--with-chat --app-wheel FILE` (TandemApp's wheel), or re-run the installer with it (a box set up in the Setup Guide uses the guide's switch instead: its `run/setup.env` decides, and the installer warns);
- turn on **Chat (beta)** in the Setup Guide, which writes `QSE_MODE=chat` to `run/setup.env` and turns on Laya's decision models with it;
- `echo QSE_MODE=chat >> ~/TandemLLM/run/local.env && ~/TandemLLM/bin/tandem restart`, on an install that has TandemApp.

An upgrade keeps a box's mode: a box whose conductor config directory exists (`~/.qwen38-spark-engine/conductor`, it ran the conductor) stays in chat mode and keeps what the conductor stored; a box with `QSE_CONDUCTOR_CONFIG=off` stays engine only. `X-Tandem: raw` still gives a chat box's raw engine for one request ([docs/server.md](docs/server.md#chat-mode-the-conductor-as-an-extension)). The Chat tab, chatd and the conductor's rules are TandemApp's ([TandemApp's docs](https://github.com/TandemLLM/TandemApp/blob/main/docs/README.md)).

The engine asks for no password until an admin password is set ([docs/server.md](docs/server.md#the-admin-rule)). Until then anyone who can reach the port can use every route, so keep the engine on a trusted network.

The installer builds its lookup corpus from public text: one English and one German Wikipedia shard, plus Python sources from the venv's own packages, about 31 million tokens. The served corpus is not published, and the paper's numbers come from it. With the installer's corpus, or with `--no-corpus`, the lookup drafter proposes different continuations, so speeds can differ from the paper's. We haven't measured by how much. With `--setup` the installer downloads only the two shards, since the corpus needs the model's tokenizer: `ops/use-profile.sh` builds it once the model is on the disk, with no network ([docs/speculative-decoding.md](docs/speculative-decoding.md#the-corpus-of-each-tokenizer)). Other CUDA GPUs are best effort: the installer turns off the sm_121a-only skinny kernel there, and StairCut's cost tables come from the Spark.

## Quick start

You need a DGX Spark (GB10 GPU, 128 GB of memory shared by CPU and GPU) with Linux, Python 3.11 (under 3.12 `tests/test_grammar.py` fails), PyTorch 2.13 with CUDA 13.0 (and its compiler, for the one kernel that builds on first use), torchvision 0.28 (the CUDA 13.0 build that matches torch), Triton 3.7, transformers 5.12, Pillow 11.3, safetensors and numpy. Pillow decodes a request's images, and torchvision is the image processor's backend: the engine pins it (`--image-backend torchvision`) and refuses to start without it, because transformers would otherwise pick its PIL backend, whose patches differ slightly. In a PyTorch container that already has torch 2.13.0+cu130, add the two with `pip install pillow==11.3.0 torchvision==0.28.0+cu130 --extra-index-url https://download.pytorch.org/whl/cu130`; `--image-backend pil` (or `--vision off`) runs without torchvision. [install.sh](install.sh)'s lock lists every pinned version. The engine needs no other package. Run one engine per board: two engines loading side by side run the board out of memory.

The quickest path uses the published weights and drafters:

```bash
hf download Qwen/Qwen3.8-27B-FP8
hf download 0xBakeer/TandemLLM-Qwen3.8-27B-NVFP4 --local-dir ~/tandem/nvfp4
hf download 0xBakeer/TandemLLM-Qwen3.8-27B-DFlash2-b8 --local-dir ~/tandem/ft-b8
hf download 0xBakeer/TandemLLM-Qwen3.8-27B-DFlash2-b16 --local-dir ~/tandem/ft-b16
```

Then edit the path lines at the top of `ops/serve.env` to match your machine: `REPO` (this checkout), `PY` (a Python with the packages above), `NV=~/tandem/nvfp4/mlp.safetensors,~/tandem/nvfp4/gdn.safetensors,~/tandem/nvfp4/attn.safetensors`, `HEAD=~/tandem/nvfp4/head-fp8.safetensors`, `CKPT8=~/tandem/ft-b8`, `CKPT16=~/tandem/ft-b16` and `CORPUS`. Start it with `bash ops/start.sh`. That is the served profile, StairCut included.

To build the published weight set yourself, quantise from the BF16 release with GPTQ on the NVFP4 grid (about 80 GB of GPU memory with the default `--h-budget-gb 22`, and 25 minutes on an RTX PRO 6000; see [docs/quantisation.md](docs/quantisation.md)), then build the FP8 head. `<BF16>` is the snapshot folder of `Qwen/Qwen3.8-27B` in the Hugging Face cache, the path `hf download` prints last:

```bash
hf download Qwen/Qwen3.8-27B          # prints the snapshot folder: use it for <BF16> below
python tools/calib_corpus.py --out ~/calib
python tools/quant_nvfp4.py build --model <BF16> --methods gptq --out-dir ~/nvfp4-bf16 \
    --corpus ~/calib/calib-code.txt:80000,~/calib/calib-en.txt:60000,~/calib/calib-de.txt:16000
python tools/quant_head.py build --out ~/nvfp4-bf16/head-fp8.safetensors --ratios 1.0,0.95,0.90
```

The build writes `~/nvfp4-bf16/gptq/{mlp,gdn,attn}.safetensors`. `tools/quality_gate.py --plan` scores them against the BF16 model ([docs/quantisation.md](docs/quantisation.md)). The engine loads them over the FP8 checkpoint (`Qwen/Qwen3.8-27B-FP8`, above), as it does the published files. An older path quantises from the FP8 release with the clip search alone (`tools/quant_nvfp4.py stats` and `quant --mode clip`); it rounds every weight twice and costs more quality, and the same page describes it.

To try the engine with the released base drafter instead of the fine-tuned ones:

```bash
hf download z-lab/Qwen3.8-27B-DFlash2
python server/app.py --port 8000 --max-len 32768 --drafter dflash2 --dflash2-path greedy \
    --nvfp4 ~/nvfp4-bf16/gptq/mlp.safetensors,~/nvfp4-bf16/gptq/gdn.safetensors,~/nvfp4-bf16/gptq/attn.safetensors \
    --fp8-head ~/nvfp4-bf16/head-fp8.safetensors

curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "any", "messages": [{"role": "user", "content": "Say hello."}]}'
```

`ops/serve.env` holds the full served setup, with StairCut, the fine-tuned drafters (block 16 drafts; block 8 is loaded and released at the first round), the tree and the corpus, and `ops/start.sh` starts it. The fine-tuned drafters are published on Hugging Face (links below). The lookup corpus of about 38 million tokens is not published; `tools/build_corpus.py` builds one, and without it the lookup drafter copies only from the conversation and the persistent store, so speeds differ from the paper's. [docs/operations.md](docs/operations.md) covers the service and the safety rules.

## Profiles

A profile is a `serve.env` file: which weights, which drafters, which settings.

| profile | file | weights | single request |
|-|-|-|-|
| NVFP4 (served) | `ops/serve.env` | the published set: every projection at NVFP4, FP8 head | 49.89 tok/s with StairCut (paper) |
| FP8 | `ops/serve-fp8.env` | the checkpoint's own FP8 projections and BF16 head | not measured on this release |
| balanced | `ops/serve-balanced.env` | the published set's NVFP4 MLPs and FP8 head, checkpoint FP8 GDN and attention | not measured on this release |

All three run the same drafters and settings and are held to the same exactness gate. The FP8 and balanced profiles source `ops/serve.env`, so they inherit StairCut with its verify prices (`ops/stair-tables-nvfp4.json`), which were measured on the full-NVFP4 profile. The router corrects their level online, but the staircase's shape for these two profiles is not measured, and neither is their speed on this release. [docs/quantisation.md](docs/quantisation.md) says what each weight set costs in quality, in nats of held-out loss.

## TandemApp

The dashboard, the gateway in front of other engines and cloud APIs, Chat, the conductor and the fleet of machines are TandemApp, a separate project ([TandemApp](https://github.com/TandemLLM/TandemApp)). It needs no GPU and talks to this engine over HTTP, through the API in [contracts/engine-api-v1](contracts/engine-api-v1/README.md). The engine needs none of it: it serves its API, `/health`, `/metrics`, the Setup Guide's API and `tandem doctor` alone, and in chat mode it loads TandemApp's extension when one is installed (`install.sh --with-chat --app-wheel`).

## Documentation

- [The documentation](docs/README.md): every page, in reading order, with the reference generated from the code
- [Overview](docs/overview.md): what the engine is, and one request end to end
- [Install](docs/install.md): the setups, the installer, the first request, upgrades
- [Setup](docs/setup.md): a new box, setup mode and the Setup API, the model registry
- [Community weights](docs/community-weights.md): running packs other people published, and adding yours
- [Architecture](docs/architecture.md): the model, the byte budget, the decode loop
- [Quantisation and profiles](docs/quantisation.md)
- [Kernels](docs/kernels.md)
- [Drafters and tree verify](docs/speculative-decoding.md)
- [Exactness](docs/exactness.md): what the engine promises about its text, and the near-tie exception
- [Caches](docs/caches.md), the swap of long chats to the SSD among them
- [Server and API](docs/server.md)
- [Parallel requests](docs/parallel-requests.md), waiting for memory and chat priority among them
- [TandemApp's documentation](https://github.com/TandemLLM/TandemApp/blob/main/docs/README.md): the dashboard, the Chat tab, the conductor, packages, memory notes and the gateway in front of other backends
- [Operations](docs/operations.md)
- [Measurement](docs/measurement.md)
- [Tool calling](docs/tool-eval-bench.md): tool-eval-bench results on the raw path and the conductor; [how to run it](docs/benchmarks.md)
- [Adding a model](docs/adding-a-model.md)
- [Roadmap](docs/roadmap.md)

## Status

The current release is `v0.24.0`, adding native support for Meta's `Muse-Glimmer-1.5-30B` (`engine/models/muse_glimmer`, [docs/muse-glimmer-1.5-30b.md](docs/muse-glimmer-1.5-30b.md)) across three public profiles: Meta's official NVFP4 checkpoint (`muse-glimmer-1.5-30b-nvfp4`, `17.43 GB` disk, `91/100` on 69-scenario `tool-eval-bench 2.8.0`) and two standalone self-calibrated EXL3-SC packs (`muse-glimmer-1.5-30b-exl3-3.25-h5` at `11.08 GB` decode weights / `KL 0.0444`, and `muse-glimmer-1.5-30b-exl3-4.00-h6` at `13.61 GB` decode weights / `KL 0.0212` / `94.82 %` Top-1), all pairing with Meta's 1.87 GB 5-layer DFlash-2 assistant, 50-layer ViT-G/14 vision, `atem_xml` tool calling, and 8 concurrent `1,048,576`-token (1M) paged-KV lanes (`86.82 GiB` free at idle on NVFP4, 67/67 bit-exact `self_check`, `2,833` live stress rounds with 0 errors). On one NVIDIA DGX Spark GB10, `muse-glimmer-1.5-30b-exl3-3.25-h5` reaches `73.0` locked (`126.7` math) / `66.7` live HTTP at C=1, `202.2` live at C=4, and `323.3` greedy / `304.3` sampled tok/s steady at C=8 (`52.25 ms` plain step, `2,176 tok/s` 8k prefill, `83.70 GiB` free post-stress), while `muse-glimmer-1.5-30b-nvfp4` reaches `3,322 tok/s` 8k prefill (`2,954` at 32k, `2,102` at 128k) and `285.1` greedy / `263.7` sampled tok/s steady at C=8. `v0.23.1` pinned `mistral-common==1.13.1` (and its transitive dependencies) in `install.sh` so fresh installs and `--update` upgrades run NemoChonk's Tekken v15 tokenizer and Pixtral vision preprocessor out of the box, restricting multi-part EXL3 direct column-slice writes to CUDA `slab_rot` prefill, preserving drafter `held` state across snapshots, guarding `ThinkBudget` on constrained self-opening models, and restoring `tools/fn_prefill_kernels.py` cache-fingerprint stability across prior model families. `v0.23.0` added Mistral's `NemoChonk-Nano-95B-A7B` (`engine/models/nemochonk`, [docs/nemochonk-nano-95b-a7b.md](docs/nemochonk-nano-95b-a7b.md)) with three public EXL3 packs (`nemochonk-exl3-hybrid-3.14` default standalone `45.94 GB` / `42.7 GB` GPU load, `nemochonk-exl3-3.0` compact standalone `44.33 GB` / `41.1 GB` GPU load, and `nemochonk-exl3-h2-mxfp4` `3.27 GB` quality overlay over native MXFP4), shared `engine/methods` ops and SM121a kernels (`ResidualWide`, `MixGDP`, `IndexDSA`, `AttnSparseMQA`, `SequentialMTPHead`, `MXFP4MoEBank`, 1-CTA counting-sort `Relu2Bank` grouping, split-V `dense_keyed_draws`, scalar-arg `Ptr8` multi-lane DSA/MQA kernels, `bracket_args` tool-call parser), and shared-family engine boundaries (`ENG-669` to `ENG-677`, engine API `1.10`). On one NVIDIA DGX Spark (`131,072` window, 8 lanes, vision on, thinking on, `T=1.0`), `nemochonk-exl3-hybrid-3.14` decodes at `72.3` (`x1`, `77.0` greedy, `80.2` code), `107.9` (`x2`), `137.3` (`x3`), `151.5` (`x4`, `160.5` greedy), and `208.4` wall / `247.9` steady (`x8`), holding `2,926` to `2,995 tok/s` cold prefill out to 64k tokens (`4/4` needles); `nemochonk-exl3-3.0` reaches `214.1 tok/s` wall at `x8` (`81.4` solo greedy) in `41.1 GB` GPU memory; and `nemochonk-exl3-h2-mxfp4` reaches `0.0182` mean KL with `3,376` to `3,447 tok/s` prefill out to 64k. `v0.22.0` added native OCR model adapters (`PaddleOCR-VL-1.8`, `LightOnOCR-3-1B`, `LightOnOCR-3-4B`, `OCRia-1`), the `/v1/ocr` and `/v1/ocr/compose` gateway (`server/ocr_gateway.py`, `server/ocr_compose/`, [docs/ocr-gateway.md](docs/ocr-gateway.md)), live server memory reclaim and idle KV trimming fixes (`server/`-only, zero cache fingerprint changes), and Wave 3B SM121a plus fused NVFP4 DSpark acceleration for `MiniCPM5-15B-A2.5B` ([docs/minicpm5-15b-a2.5b.md](docs/minicpm5-15b-a2.5b.md)). On one NVIDIA DGX Spark (`minicpm5-15b-a2.5b-nvfp4`, 8 lanes, 262k window, `13.88 GiB` allocated, `67/67` bit-exact `self_check`), cold HTTP prefill reaches `10,175 tok/s` at 8k, `7,502` to `7,695` at 32k, `5,618` at 64k, and `3,576` at 128k; served `card-v1` code decode reaches `176.0 tok/s` greedy (`192.8 tok/s` sampled), 8 concurrent prose streams reach `353.5 tok/s` greedy (`333.1 tok/s` sampled), and fixing `--use_fast_math` DSpark RoPE phase drift lifts long-context served decode to `106.6` (32k, `+40.1 %`), `76.4` (64k, `+55.6 %`), and `53.1 tok/s` (128k, `+49.2 %`). `v0.21.0` added standalone HC-Cascade v4.0 adapter support over unmodified `RadixArk/Qwen4-35B-A3B-NVFP4` (`engine/models/hc_cascade_qwen4_moe`, `hc-cascade-v40-qwen4-35b-a3b-nvfp4`, [docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md)): the `72.83 MB` unquantized FP32 adapter (`0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B`, 18.20M parameters across 200 tensors) fetches automatically alongside the shared base weights without a duplicate 47 GB download, preserves strict 1.00x KV cache and 1.00x GDN state across all 40 physical layers, activates `FourStreamHCRouterRefine` (L12..39) and `StatelessTwoHopMoECascade` (L12..27, HC lanes 2 and 3) only inside `<think>...</think>` via dual-plan phase gating, and runs with the shared DFlash2 drafter and 27-layer FP32 ViT (`54.02 GiB` allocated across 8 lanes at 262k, `35/35` bit-exact `self_check`, cold prefill `5,440` to `4,673 tok/s` out to 221k, `205.2 tok/s` at `C=8`, `456/456` stress requests with 0 errors, and `91/100` on the full 69-scenario `tool-eval-bench` suite). `v0.20.0` added Qwen4-35B-A3B (`engine/models/qwen4_moe`, 40 hybrid GDN/QSA layers, 4-stream Hyper-Connections, L1 n-gram PLE, 256+1 sparse MoE, bundled 27-layer FP32 ViT, and causal DFlash2 drafting) alongside major SM121a prefill and decode optimizations across both Qwen4-35B-A3B and MiniCPM5-15B-A2.5B, `Constraint(ban_in_think=...)` for `tool_choice="required"` inside open `<think>` blocks, canonical `tool-eval-bench` and long-context measurement logs, and optional `tool_eval` schema validation for Setup Guide cards. On one DGX Spark (`qwen4-35b-a3b-nvfp4`, 8 lanes, 262k window, vision on, `X-Tandem: raw`, `cache_prompt: false`, 59.46 GiB allocated / 60.68 GiB reserved, 35/35 bit-exact `self_check`), cold HTTP prefill reaches 5,179 tok/s at 2k (5,406 warm), 5,282 at 8k, 5,148 at 32k, 4,925 to 5,041 at 64k, 4,735 to 4,868 at 128k (+77.5 % vs initial bring-up), and 4,294 to 4,361 at 248k; served greedy decode reaches 99.4 tok/s code, 60.0 solo prose, 178.5 tok/s across 8 prose streams (+44.8 %), and 48.1 / 47.0 / 44.7 tok/s across 32k / 64k / 128k context (96/100 on the 37-scenario 15-category `tool-eval-bench` subset, 499 HTTP stress requests with 0 errors). On `minicpm5-15b-a2.5b-nvfp4`, SM121a FP8 causal 16:1 GQA FlashAttention, fused `E=161` NVFP4 MoE, progressive split-K decode, and calibrated DSpark confidence-head StairCut lift cold prefill to 9,468 tok/s at 8k (+11.5 %), 7,432 at 32k (+28.5 %), 5,418 at 64k (+43.6 %), 3,383 at 128k (+49.8 %, -19.3 s), and 1,973 at 248k; served greedy decode rises to 164.5 tok/s code (+12.7 %, 163.6 sampled +21.8 %), 105.8 to 110.0 solo prose (+21.7 %), and 336.8 tok/s across 8 streams (+27.7 %), with 2.2x faster cold load (3.42 s) and strictly lower KL vs BF16 (270 stress requests with 0 errors, 97/100 on 33-scenario TEB subset). `v0.19.0` added OpenBMB's MiniCPM5-15B-A2.5B sparse MoE (15B total / 2.5B active, 160 routed experts top-16 + 1 shared, 32Q/2KV gated GQA, 524K native YaRN context) with OpenBMB's official 5-layer DSpark Markov drafter (`openbmb/MiniCPM5-15B-A2.5B-DSpark`, fetched automatically), the `xml_attr` tool-call format, and three public profiles (`minicpm5-15b-a2.5b-nvfp4` default, `minicpm5-15b-a2.5b-mxfp8`, and `minicpm5-15b-a2.5b-bf16`). On one DGX Spark (`minicpm5-15b-a2.5b-nvfp4`, 8 lanes, 262k window, `X-Tandem: raw`, `cache_prompt: false`, 13.96 GiB allocated / 15.14 GiB reserved, 67 of 67 load-time CUDA `self_check` cases bit-exact), cold HTTP prefill reaches 10,123 tok/s at 2k (0.20 s), 8,491 tok/s at 8k (0.97 s), 5,784 tok/s at 32k (5.67 s), 3,772 tok/s at 64k (17.38 s), and 2,258 tok/s at 128k (58.04 s); served greedy decode reaches 146.0 tok/s on code and 90.4 / 132.6 / 190.7 / 263.7 tok/s across 1 / 2 / 4 / 8 concurrent prose streams (sampled `T=0.7`: 134.3 tok/s code, 86.7 to 255.7 tok/s across 1 to 8 streams). `v0.18.2` brought a lossless (0-bit-diff) SM121a kernel and serving speed upgrade for Hy4-flash on DGX Spark GB10: 8k layer-major prefill windows, fused sparse indexer logits, wide cluster-folded EXL3 dense and MoE decode kernels, zero-materialization decode attention, faster DFly2 Flash-MLA drafting, and side-slot vision with multimodal caching. Against `v0.18.1`, `hy4-3.56` reaches 1,351 tok/s cold 8k prefill (+50 %), 1,350 tok/s warm 8k (+43 %), 1,300 tok/s at 128k (~5.9x), 1,233 tok/s at 256k (~6.0x), 61.9 ms single-chat 6-token verify (+31 %), 66.1 ms 8-token verify (+40 %), and 122.5 to 144.0 tok/s across 8 simultaneous speculative chats out to 256k context (123.8 tok/s at 256k, ~1.9x vs `v0.18.1`, 92.6 % of sustained memory bandwidth). `v0.18.1` fixed Hy4-flash card sampling (`top_k: -1` normalized to `0`), bare-engine `ArgLoopGuard` enforcement without an active supervisor, a streaming HTTP 500 when `tool_choice` is `"none"` or no tools are offered, and added `tools/calib_audit.py` alongside the balanced 4-domain Hy4-flash EXL3 3.56 requantization (`-mae 0.25`, lifting `tool-eval-bench 2.8.0` from 90 to 92/100). `v0.18.0` added Thinking Machines Lab's Inkling-2-Mini (looped 26.4B MoE with 48 logical visits, Block AttnRes, 23-layer ViT, and `channel_json` tool calls) on custom CUDA `sm_121a` kernels, alongside the generic `engine/methods` ops and passes framework. The default `inkling2-mini-derisked-nvfp4` profile pairs `Blackfrost-AI/Inkling-2-Mini-Derisked` with the standalone DFlash2 block-diffusion drafter (`incoai/Inkling-2-Mini-DFlash2`, fetched automatically by `ops/use-profile.sh` and the Setup Guide), serving 8 concurrent chats at 262,144 tokens with hardware MMA MoE kernels (`tandem_sm121_mma_v24`), two-split FlashInfer and `ldmatrix` chunk prefill attention, graphed joint multi-lane verify, and batch-keyed CUDA-graphed DFlash2 drafting. On one DGX Spark (`X-Tandem: raw`, `cache_prompt: false`), `inkling2-mini-derisked-nvfp4` prefills cold prompts at 6,028 tok/s (4k, 0.71 s), 6,561 tok/s (8k, 1.28 s), 6,354 tok/s (16k, 2.63 s), 6,052 tok/s (32k, 5.47 s), 5,480 tok/s (64k, 12.02 s), and 4,585 tok/s (128k, 28.18 s), and decodes prose with DFlash2 (temperature 0.7, `top_k` 20, thinking on) at 74.0 tok/s (1 stream), 103.0 tok/s (2 streams), 137.4 tok/s (4 streams), and 200.6 tok/s (8 streams), passing all 99 load-time `self_check` cases across rows 1 to 96 with `first_diff: None`. `v0.17.3` added Hy4-flash's native 27-layer `model.vit` vision tower (`vision: true`, fp32/TF32-off encode with 3D mRoPE) and fixing `<think>` chat decode speed under the conductor (`SPD-351`, `engine-ext-v1 3.4` optional `sp1_needed`): quiet thinking blocks no longer stall the round runner behind per-block SP1 verdicts, restoring `QSE_RUNNER_PIPE=1` ahead-drafting so `chat-app` (`conductor=on`) matches `X-Tandem: raw` at 33.97 vs 33.94 tok/s (31.11 tok/s `<think>`, 42.10 tok/s prose) with identical outputs, alongside parallel GPU narrator guards and `O(1)` tool-call closer scanning. `v0.17.2` accelerated Hy4-flash decode, prefill, and multi-lane serving. `hy4-3.56` now ships with the standalone 3-layer `DFly2-B6` (block size 6) EXL3 3.5 drafter and K3 draft head (public on Hugging Face, fetched automatically by the Setup Guide and `ops/use-profile.sh hy4-3.56`), staged grouped MoE and fused DFly2 row kernels, host-sync-free fixed-order prefill with joint burst prefill, CUDA-graphed joint verify and packed draft rounds with `262k` sparse-indexer group bucketing, and `QSE_RUNNER_PIPE=1`. On one DGX Spark (`/v1/completions`, `--max-len 262,144`, greedy, thinking off), `hy4-3.56` reaches 43.33 tok/s on a single 3,538->600 request (3.37 tok/round, 3.76 s first token / 940.5 tok/s) and 47.8 / 60.9 / 76.7 tok/s end-to-end (51.6 / 65.9 / 85.1 tok/s steady) across 2 / 4 / 8 concurrent 256-token requests, with exact greedy text across all runs. `v0.17.1` shipped fixes on `v0.17.0`: the Setup Guide no longer refuses a model switch after a long session. Its memory check adds up the three parts a stop frees: the allocator's reserve, the KV pool's pages and the process's memory. An apply sent while requests run waits for them. A reasoning close that the model writes as its very first token now ends the block, so a short Hy4-flash answer in TandemApp's Chat no longer shows `</think>`. `v0.17.0` adds Tencent's Hy4-flash from our EXL3 packs at 3.08 and 3.56 bits a weight, with up to 8 chats at once on lanes that take turns and windows of up to 262,144 tokens; its own DFly2 layers draft with the lookup, and every drafted text is the plain decode's. Between turns a Hy4-flash chat keeps its state: the engine reads each answer again on the prompt pass, so a follow-up equals a cold read. With thinking on, every model keeps room for its answer, whoever set the cap. Drafted equals plain under a cap now. A client that leaves while the round runner waits for the GPU turn no longer faults the engine, and the 27B keeps answering when a short chat follows a long one. In `v0.16.0` TandemApp moved to its own repository, [TandemLLM/TandemApp](https://github.com/TandemLLM/TandemApp), with its own releases, and the engine loads its conductor as an extension for the chat mode. In `v0.15.4` a short turn on a long chat is charged the rows its prefill forwards instead of a cold read of the whole chat, on slot 0 too and for a regenerate or an edit, and a request's own reserve is raised at its first forward when the rows need more. The Dev view's log has an Export button that saves the whole log as one text file with a build header. The docs explain the wait for memory, a chat's priority and the swap of long chats to the SSD. In `v0.15.3` a server no longer refuses requests with `memory_full` after a day of use: Flash-Next's CUDA graphs are captured on each slot's own stream and dropped together when memory runs short, and a request short of memory waits at the KV pool's floor and goes on. Long chats share the box. A chat waits up to 3 hours for memory and the Chat tab says that it continues by itself, a chat has a priority for memory, and a conversation the pool needs the room of is written to the NVMe first and read back on its return. On one DGX Spark five chats of about 221k tokens, with room in the KV pool for four, took a turn at once in 32 to 68 s each. Flash-Next prefills a cold 185k prompt in 198 s instead of 312 s and drafts past 32k again, and a compaction's summary is one more turn of the chat's own request. In `v0.15.2`, on a server that has run for an hour, a long chat no longer waits 15 minutes for memory: a prefill admitted over the engine's peak is charged only the new memory it takes, and idle graph captures pause at the peak. The Chat tab's Stop ends a request that waits for memory, and a memory note the model writes as a tool call is stored instead of reaching the client. The engine reads the allocator's counters without leaving work for the collector after every round, 7-bit EXL3 tensors run on the dense kernels, and the Setup Guide opens in a simple mode. `v0.15.1` cuts the launches of Flash-Next's joint pass: every lane's attention, PLE and GDN prep in one launch a layer, the grouped experts' rows streamed beside their tiles and a dense joint pass from CUDA graphs, with the same tokens. Flash-Next prefills the prompts that arrive together in one forward: more tokens per second in total, and a later first token for the long prompts of a burst. Seeded sampled requests draft under the target's own keyed noise. On the 3.05 pack a learned corrector re-ranks those drafts, so more of them land on the target's token; `ops/use-profile.sh flashnext-3.05` and the Setup Guide download its 34.9 MB file and check its sha256. The round runner does its host work while the GPU runs the joint pass, and a seeded text stays the same. A fresh server's first raw request no longer waits behind a whole generation, and an idle graph capture no longer ends in an illegal memory access. A Flash-Next block just under a context-class edge verifies eagerly instead of failing its graph, and a chat's follow-up keeps its end anchor at the memory ceiling. Every speed number of this release is measured on `/v1/completions`, the engine: on one DGX Spark Flash-Next 3.05 decodes 8 requests at once at 146.8 tok/s in total, and at 147.2 tok/s with the chat template's thinking on and a new prompt in every round (156.7 when the same 8 prompts repeat). `/v1/chat/completions` works and is in beta; it is not measured. `v0.15.0` serves 8 requests at once by default, every lane with the full window, and a lane short of memory gives way and goes on in the same answer. One thread runs every lane's round with one packed draft and one joint verify pass, from CUDA graphs on the 27B; Flash-Next and Ornith join their lanes in one pass too. Requests that arrive together prefill before any decodes, the 27B's short prompts in one forward, and the 27B reads long prompts faster. A sampled request that names no filter takes the model card's top_k and top_p. `v0.14.2` fixes what an outside test of Ornith found. With thinking off, reasoning a model writes into its answer anyway goes to `reasoning_content`. Ornith answers up to its card's 131,072 tokens, decodes plain at 131,072 tokens and above instead of drafting slower than plain, and gets one parallel chat in the Setup Guide, as its engine runs one. `cache_prompt: false` reads the whole prompt cold, the lookup corpus is built for each model's tokenizer, and the standalone proxy starts without the engine. `v0.14.1` matches a tool call's argument names to the offered tool's schema, so Flint's `read` with `path` reaches opencode as `filePath`, and maps a call to a tool the request did not offer to the offered one of its kind. With thinking off, Flint answers without writing its reasoning into the answer. Flint can keep its full layers' KV cache in e4m3, off by default since it changes the output: turn it on in the Setup Guide (the Tools step, "Long-context cache (FP8)" under Features), or add `QWEN38_FLINT_KV_FP8=1` at the end of `~/TandemLLM/run/ops/serve.env` and run `~/TandemLLM/bin/tandem restart` ([docs/flint.md](docs/flint.md)). Each model family now registers itself and declares how it is served, and shared code names no model. `v0.14.0` adds Recursive's Flint from our EXL3 packs at 4.0 and 6.0 bits a weight and the BF16 checkpoint: the 4.0 pack decodes at 128.2 to 136.6 tok/s plain and up to 480.0 with the lookup, 39.5 at a 128k context. It also keeps a resumed session's end anchor, serves a re-rendered tool call as the model wrote it, reads the KV heads as they are in every prompt attention, and restarts an engine whose CUDA context was lost. `v0.13.0` adds Ornith AI's Ornith-1.5-122B from our EXL3 pack at 4.0 bits a weight, a Qwen3.5 mixture-of-experts model that reads images: 37.2 to 38.4 tok/s plain and 85.3 to 124.8 with its MTP layer and the lookup. In `v0.12.2` a Chat-tab run that reads a large file stays inside the window, the port preview streams Server-Sent Events and long-polls, and LFM2.5 adopts its 0.9.x to 0.11.1 conversations again. `v0.12.1` serves styles01's EXL3 pack of Nemotron 3.5 Super VL at 3.5 bits a weight as the first community pack on that model, text only: 25.9 tok/s plain and 33.2 to 53.9 with LiLiCorr and the lookup. A request with images takes a side slot, and eleven pull requests from outside fix chatd, the Setup Guide, the GGUF reader and the image path. `v0.12.0` serves API clients that offer tools through the `tools` profile: the prompt as the client sent it, with the loop guards and the tool-call checks acting. A request with tools can ask for a JSON answer, an answer that changes several things outside the conversation makes one call at a time, and a key from a tool result is masked where the answer repeats it ([docs/tool-eval-bench.md](docs/tool-eval-bench.md) has the tool-eval-bench scores). `v0.11.4` adds Agents mode to the Chat tab: the main agent plans and gives each file write and each build or fix to a worker, whose run and report show in a Task card, and the engine keeps the worker's and the parent's rows while they take turns. File texts stay out of a chat's requests, a compaction cuts to under half its trigger, and a memory refusal compacts the chat instead of failing the run. `v0.11.3` hardens the Setup Guide: `tandem doctor` checks an install and repairs what is safe, a check before the restart stops nothing when the new setup cannot start, and a failed step says what broke, with Retry and Copy diagnostics; a restart shows one card with its phases, and the Setup Guide removes a model's weights. Super VL reads images, a cloud model's turns in the Chat tab have their speed, cache and cost, and Performance and Usage keep the engine's requests apart from relayed ones. `v0.11.2` starts chatd, the Chat tab's server, with the engine, and the Chat tab says when chatd is down; it fixes the installer's scripts and secrets file, keeps a second chatd from taking another one's sandbox containers, opens the app the model built in the preview pane, and fixes the Chat tab's Context panel, More menu, model picker and phone layout. The Setup Guide sets the number of chats and both windows with steppers, and Super VL takes a window up to 1,048,576 tokens. `v0.11.1` fixes how the Chat tab's server reaches the folders a chat's sandbox can write: no read or write there follows a symlink any more, so update a box that runs the Chat tab. It also gives Bolt's EXL3 packs from 2.5 to 6.0 their StairCut price files, so drafting no longer runs slower than plain decoding on them; it names each weight pack's maker in the setup guide; and it describes the install through the setup guide. `v0.11.0` adds NVIDIA's Nemotron 3.5 Super VL 120B-A12B, from two EXL3 packs or NVIDIA's NVFP4 release, with NVIDIA's LiLiCorr drafter for it; the engine reads NVIDIA's ModelOpt NVFP4 and FP8 checkpoints as stored. `v0.10.0` adds NVIDIA's Nemotron 3.5 Bolt 74B-A9B, with seven EXL3 sizes, NVIDIA's IQ2 GGUF and NVIDIA's LiLiCorr drafter ([docs/nemotron-h.md](docs/nemotron-h.md)); each chat's sandbox in the Chat tab gets a 1 GiB limit, and an attachment is never inlined past the window. `v0.9.2` fixes two install bugs on a new box: a download whose file list is globs (the shadow reader's and the narrator's models) failed its checksum step, and after `install.sh --setup` the 27B's EXL3 profiles refused to start without the full FP8 base. `v0.9.1` adds web search and media playback to the Chat tab, turns on the loop guard and memory notes in the shipped conductor profiles, and fixes the Setup Guide's install page; an EXL3 profile of the 27B downloads 3.54 GB of base tensors instead of 30.41. `v0.9.0` adds LiquidAI's LFM2.5-24B-A2B, with six EXL3 sizes and the BF16 checkpoint ([docs/lfm2.5-24b-a2b.md](docs/lfm2.5-24b-a2b.md)). `v0.8.3` is the code of `v0.8.2` with the repository cleaned for the public release. `v0.8.2` adds community weight packs, permission modes in the Chat tab (Ask, Auto as the default, and YOLO; [docs/chat.md](https://github.com/TandemLLM/TandemApp/blob/main/docs/chat.md)) and standalone EXL3 packs of the 27B (pull request #1 by 0xWhiteMage). It also stops a chat from waiting minutes for slot 0 while a side slot is free, and makes the model say it is TandemLLM when asked. `v0.8.1` lets a new DGX Spark download every file a profile needs, with no Hugging Face token (OPS-95). `v0.8.0` added Qwen3.8-Flash-Next with vision and three parallel slots, the Chat tab (in beta; [docs/chat.md](https://github.com/TandemLLM/TandemApp/blob/main/docs/chat.md) lists its known limitations), and the cache peek and prewarm. Saved chats of 0.7.2 carry over, because the disk tier now knows its files by their content. `v0.2.0-staircut` (merge commit `c111fa7`) is the paper's release: it brought StairCut and turned it on in the served profile. The engine runs on one board (DGX Spark) with one model at a time. [CHANGELOG.md](CHANGELOG.md) lists every release.

## Support

TandemLLM is free and open source. If it saves you time or money, you can help keep it going:

- [Buy me a coffee on Ko-fi](https://ko-fi.com/0xbakeer)
- [Sponsor on GitHub](https://github.com/sponsors/0xBakeer)
- Follow [@TandemLLM](https://x.com/TandemLLM) for releases and [@0xBakeer](https://x.com/0xBakeer) for the work behind them
- Enterprise solutions and the commercial license: [mail@0xbakeer.com](mailto:mail@0xbakeer.com)


## Credits

Qwen made the model weights and their reference implementation. turboderp made exllamav3, which quantised our EXL3 sizes of the 27B, and the Flash-Next packs the engine serves. Inco AI made the base block drafter, DFlash2 for Qwen3.8-27B (`incoai/Qwen3.8-27B-DFlash2`, mirrored as `z-lab/Qwen3.8-27B-DFlash2`). NVIDIA made Nemotron 3.5 Bolt and Super VL, Bolt's IQ2 GGUF, Super VL's NVFP4 release and the LiLiCorr drafters; our LiLiCorr implementation follows the drafter's paper and checkpoint, and exllamav3 quantised our EXL3 packs of Bolt and Super VL. Recursive made Flint and its BF16 checkpoint, and exllamav3 quantised our EXL3 packs of it. Tencent made Hy4-flash (`tencent/Hy4-flash`), and AngelSlim made the standalone `DFly2-B6` draft model (`AngelSlim/Hy4-flash-DFly2-B6`); exllamav3 and our quantizer produced the EXL3 packs and draft heads. Thinking Machines Lab made Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`), Blackfrost-AI published `Blackfrost-AI/Inkling-2-Mini-Derisked`, and Inco AI made the DFlash2 drafter (`incoai/Inkling-2-Mini-DFlash2`). OpenBMB made MiniCPM5-15B-A2.5B (`openbmb/MiniCPM5-15B-A2.5B`) and its official DSpark drafter (`openbmb/MiniCPM5-15B-A2.5B-DSpark`), and tuevuong published the calibrated NVFP4 checkpoint (`tuevuong/MiniCPM5-15B-A2.5B-NVFP4`). Qwen made Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`), and RadixArk published the ModelOpt NVFP4 checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`) and causal DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`). Mistral made NemoChonk-Nano-95B-A7B (`mistralai/NemoChonk-Nano-95B-A7B-Preview`). Meta Superintelligence Labs made Muse-Glimmer-1.5-30B (`meta-models/Muse-Glimmer-1.5-30B`), its ModelOpt NVFP4 checkpoint (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`), and its 5-layer DFlash-2 assistant (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`); exllamav3 and our self-calibrated EXL3-SC pipeline produced the standalone `3.25-H5` and `4.00-H6` packs. The engine runs on PyTorch and Triton over CUDA. We build the lookup corpus from public, permissively licensed text. Everything else in this repository is our own work.

## License

- The engine code is dual-licensed: [AGPL-3.0-only](LICENSE) (version 3 only; see [NOTICE](NOTICE)) for everyone, or a [commercial license](COMMERCIAL-LICENSE.md) from the copyright holder for use without the AGPL's obligations.
- Contributions are accepted under the Contributor License Agreement in [CONTRIBUTING.md](CONTRIBUTING.md), so that both licenses stay possible.
- The documentation in `docs/` is licensed under [CC BY 4.0](docs/LICENSE).
- This repository contains no model weights. The base model (`Qwen/Qwen3.8-27B` and its FP8 release) and the base drafter (`incoai/Qwen3.8-27B-DFlash2`) are Apache-2.0. The published NVFP4 and EXL3 weights and the fine-tuned drafters are derived from them and are Apache-2.0 too: keep the attribution and the license when you pass them on. Nemotron 3.5 Bolt, Nemotron 3.5 Super VL and their LiLiCorr drafters are under NVIDIA's license on their Hugging Face pages (OpenMDW-1.1); our EXL3 packs of both are derived from them and carry the same license. Tencent's Hy4-flash (`tencent/Hy4-flash`) is under the Tencent Hy License, Version 1.0, and AngelSlim's `DFly2-B6` (`AngelSlim/Hy4-flash-DFly2-B6`) is under Apache-2.0; our Hy4-flash EXL3 packs, `DFly2-B6` EXL3 drafters, and quantized `lm_head` draft heads carry the attribution and license terms of their respective base models. Thinking Machines Lab's Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`), `Blackfrost-AI/Inkling-2-Mini-Derisked`, and `incoai/Inkling-2-Mini-DFlash2` are under Apache-2.0. OpenBMB's MiniCPM5-15B-A2.5B (`openbmb/MiniCPM5-15B-A2.5B`), `openbmb/MiniCPM5-15B-A2.5B-DSpark`, and `tuevuong/MiniCPM5-15B-A2.5B-NVFP4` are under Apache-2.0. Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`), `RadixArk/Qwen4-35B-A3B-NVFP4`, and `RadixArk/Qwen4-35B-A3B-Dflash2` are under Apache-2.0. Mistral's NemoChonk-Nano-95B-A7B (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) and our NemoChonk EXL3 packs are under Apache-2.0. Meta's Muse-Glimmer-1.5-30B (`meta-models/Muse-Glimmer-1.5-30B`), `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, and our Muse-Glimmer-1.5-30B EXL3-SC packs are under Apache-2.0.

© 2026 Khaled Bakeer.
