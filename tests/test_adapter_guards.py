"""ENG-404 (ENG-E17): the guards of the model adapters. Work on one model never moves another model's rows,
and shared code never names a model.

  1  goldens       every registered adapter's fingerprint v3 (fp4) and the 27B's v2 equal v0.14.0's, raw
                   bytes, extra {}; only the adapters in MAY_MOVE may differ (Flint, once, ENG-E17)
  2  SAME_ROWS     the table is v0.14.0's: the refactor adds no entry (a release that needs one updates
                   SAME_ROWS_SHA256 here on purpose, with the entry's reason in engine/methods/manifest.py)
  3  isolation     in a copy of the tree, a changed file of one package moves exactly the adapters whose
                   manifest holds it: its own, and for a shared library its declared dependents
  4  lint          the shared modules name no model, family or tool format in code (strings and names;
                   comments and docstrings are free): a ratchet, each file's count may only go down
  5  contract      every registered adapter has the fields and files the server relies on

The goldens and isolation import every adapter's manifest (torch): they run where torch is (the box);
elsewhere they are reported as skipped. Run: python tests/test_adapter_guards.py
"""

from __future__ import annotations

import collections
import glob
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from engine.methods import manifest as mf  # noqa: E402
from engine.models import REGISTRY  # noqa: E402

#: v0.14.0 (7c682ab0), extra {}: the 27B's v2 (skip NOT_ARITHMETIC, then the tier's) read through SAME_ROWS
#: (the bytes every release since 0.7.2 adopts under; engine/grammar.py's 0.14.0 and pre-0.14.0 bytes both
#: count as 0.9's), and each adapter's fp4 on its raw bytes
#: SPD-E5 (2026-10-23): the 27B's v2 and fp4 move once for the branch (engine/model.py's joint row-wise
#: steps and window-MLP knob, engine/drafters/draft_graph.py's packed-graph cap, two knobs in engine/settings.py;
#: the 27B's prefill knobs SPD-169/189/191/193 and their modules tools/exl3_slab_gemm.py, tools/gdn_prep_kernels.py)
#: SPD-201 (2026-10-24): and again once: the round host cut (engine/rowcopy.py, engine/native_tree.py, the drafters'
#: row copies, two-pass top-k and span step), the sequential GDN verify (tools/gdn_seq_kernels.py) and the
#: invariant verify attention, every one behind a knob that is off
#: SPD-201 (2026-10-24, later): the measured speed setup defaults on (engine/settings.py, the 27B's knobs.py) and
#: SPD-211's draft window fix (engine/drafters/dflash2.py, engine/kvpool.py): v2 and every adapter's fp4 move;
#: SPD-215 the resident prefix's prompt end (engine/cache.py): v2 again
#: ENG-411: the kernel source strings leave engine/native_tree.py and the tools/ kernels (csrc/ files): v2 again
#: SPD-249: the prefill's marked grid (engine/cache.py `Grid`, off unless a prompt has a head mark) and the
#: store keeping a head's snapshot last, and engine/capture_lock.py's guard for CUDA work off the engine's
#: thread, and the gate's store shed in chunks: v2's second value again (the first skips engine/cache.py)
#: #105: engine/drafters/ngram.py skips a lookup corpus of another tokenizer instead of refusing it: v2 again
#: SPD-249: the gate's store shed asks the heads before the next level when only heads are left or the chunks before
#: them were too small to tell (engine/cache.py): v2's second value again
#: SPD-257: each resident prefix's reserved end anchor, the policy's read of the allocator's pools and the graph
#: captures on plain segments (engine/cache.py, engine/capture_lock.py, engine/disk_cache.py): v2's second value again
#: SRV-773/SRV-775: the memory gate's charge by forwarded rows, the prefills in flight by thread and the resident
#: prefix's resume estimate (engine/cache.py): v2's second value again
#: SRV-775: the admission's count of a prefill in flight by its rows (`Budget.workspace_rows(line=False)`,
#: engine/cache.py): v2's second value again
#: SRV-775: a side slot's gate runs the peak stage only and `ws_now` is the largest prefill in flight
#: (engine/cache.py): v2's second value again
#: SRV-775: a side slot's gate far under the peak admits without the policy's lock (engine/cache.py): v2's second
#: value again
#: SRV-775: the policy's free default-pool bytes a prefill admitted over the peak takes first
#: (`Budget.workspace_spare`, engine/cache.py): v2's second value again
#: SRV-775: that credit only on a live pools reading (engine/cache.py): v2's second value again
#: the allocator's counters read off torch's nested dict, which leaves no cyclic garbage (`cache.cuda_stats`,
#: engine/cache.py): v2's second value again
#: the spill codec's import answer remembered (engine/spill.py): v2's second value again
#: the GPU adapters (tools/gpu) count with the kernels that ask them, a tools/ package read whole
#: (engine/disk_cache.py), and two MoE knobs owned by tools/gpu/gb10.py; no row changes on the GB10: v2 again
#: #144: the Ada (sm_89) Triton kernels behind the tools/gpu adapter; no row changes on the GB10: v2 again
#: #159: the QWEN38_MTP_BACKLOG_CAP default in engine/settings.py (v2 counts its knobs; the drafts only, no text)
#: SRV-E6: the spill's idle backfill, its device steps under the capture guard and the resident prefix's row
#: generation (engine/spill.py, engine/cache.py, engine/disk_cache.py's write guard): v2's second value again
#: SRV-797 (2026-11-08): the policy holds the caches' room a turn was let in on (`Budget.hold_growth`,
#: engine/cache.py): v2's second value again
#: SPD-249: tools/gdn_prefill_kernels.py's `view` (off unless Flash-Next's QWEN38_FN_PF_NOCOPY asks) and the
#: fn_pf_hc extension in tools/gpu/base.py's inline list; no row changes on the GB10: v2 again
#: SPD-249: a layer-major window asks the memory policy for its bytes before it runs (`WINDOW_GRANT`,
#: `Budget.window`, engine/cache.py): v2's second value again
#: SRV-747: engine/disk_cache.py's knob owners gain app/ (the conductor's knobs left server/): the tier's v2
#: moves with that file's bytes; the spill form, the one the engine computes (server/diskcache.py
#: legacy_fingerprints), keeps its value
# 0.16.0: the arithmetic half holds; the whole-tree half moved with ENG-413 and ENG-458 (no compute
# change: the bit-equal gate on 4a133ba3 found 0 differing tokens)
# SRV-885: the 27B's draft window (engine/drafters/dflash2.py) moves both halves on purpose: entries written
# before could hold a new chat's draft rows from the window's shared page, stamped real; the 27B's disk caches
# are rebuilt once
# #174: a draft sync is not written onto pages given back (engine/drafters/dflash2.py, engine/kvpool.py). The
# stored rows are the same; the move rides SRV-885's, which no release carries yet (one rebuild for both)
# SRV-905, SRV-907: the conversation cache on one lane (engine/cache.py: a chat's next turn is no guest of its own
# rows, the head mark, the guest's store entry) moves the whole-tree half; the arithmetic half holds, and the 27B's
# and Flash-Next's resident prefix and store reproduce byte for byte (tests/test_resident_pinned.py)
# SRV-907: the interim one-lane rule (`Capabilities.solo`, `StateStore.holds`, `ResidentPrefix.sets_aside`) leaves
# engine/cache.py now that Hy4-flash has side slots: the whole-tree half moves again, the arithmetic half holds
# R83 (T5b): the prompt read passes `prompt=True` to a family with `Capabilities.prompt_rows` (engine/cache.py); every
# family without it gets the call it got before, so the whole-tree half moves and the arithmetic half holds
# hy4-m1's merge of hy4-m1-serve (f2618de1) and hy4-rowinv (4b2e7597), 2026-11-21: recomputed on the merged tree, both
# halves are R83's (server/app.py, which hy4-m1-serve changed, is in neither)
# ENG-476 (hy4-cap's merge, 2026-11-21): engine/spec.py's drafted-block cut at the reasoning cap moved both halves
# (3b46a4e5 / 54b7fdc5); it counts tokens and computes no row, so its bytes are a SAME_ROWS entry
# (engine/methods/manifest.py) and both halves stay R83's
# ENG-569 (hy4-capd2's merge, 2026-11-21): engine/spec.py's `rewatch` moved both halves again (6abd35cf / b650d2d2);
# integer bookkeeping on the close counts, so its bytes are a SAME_ROWS entry too and both halves stay R83's
# SRV-911 (the end read again, hy4-endreread): QWEN38_END_REREAD moved both halves and engine/cache.py and engine/spill.py
# the whole-tree half (e36cb387 / b38acd71); which rows a family with `Capabilities.reread_end` keeps, none of the 27B's,
# so the three are SAME_ROWS entries and both halves stay R83's. No family's fp4 moves (none of the files is in a manifest)
# NemoChonk shared-engine additions (0-bit verified: 11/11 baseline families, 421/421 digests P1 equal):
# tools/exl3_slab_gemm.py optional `out` + `NARROW`, tools/exl3_relu2.py 1-CTA parallel grouping + cut-invariant
# prefill, tools/fn_prefill_kernels.py moe_relu2_grouped, engine/keyed_noise.py + engine/sample.py Split-V
# dense_keyed_draws, and engine/vision.py Span.offset=0 default; no stored rows of any existing family change.
# PRs #189/#190 hardening (model reader bounds, capture state restore, drafter/native_tree/method guards):
# no stored row arithmetic changes on valid inputs.
GOLDEN_V2 = ("f84ac234ddf91247d53cc5a8f15d43735a904e1ca3b1de4323c4b1286ccf2c4a",
             "a9ba75a2263ad1707d507e8b5dcaaeb9e99bbdeb3acb63b59902a75bc9410e14")
# ENG-670 tracks execution.py with each shared runtime. Legacy runtimes keep their pins.
# The optional prompt scheduling callback changes the shared serving.py source pins.
GOLDEN_FP4 = {
    # SPD-201 (2026-10-24): the speed setup's knobs default on, so every family's fingerprint moved once;
    # SPD-215: Flash-Next's joint pass row-wise and grouped experts by default (its two adapters again);
    # SPD-217: Ornith's joint verify pass (qwen3_5_moe once more)
    # SPD-229: each state parks its own GDN rows; Ornith's joint pass on the grouped experts (Flash-Next and Ornith)
    # SPD-227: the prefill's int8 mixer GEMM on the tensor cores as an option (Flash-Next's kernels)
    # SPD-231: the register-blocked mixer kernels behind QWEN38_FN_GEMV_NB (off)
    # SPD-227: mm_i8_tc compiles once a weight shape
    # SPD-233/235: Flash-Next's 8-lane row count; the packed MTP draft (Flash-Next, Ornith)
    # SPD-231: QWEN38_FN_GEMV_NB in the shared table beside FN_GEMV_SPLIT
    # SRV-717: the allocator snapshot reused 5 s
    # SPD-223: draft graphs check their window pages and every pointer they bake
    # SPD-239: FN_JOINT_TIMING knob, the joint pass's part timing in _timed
    # SPD-239: the joint timing's host parts
    # SPD-239: staging parts, FN_GEMV_MC
    # SPD-239: PLE rows in one batch
    # SPD-239: FN_PLE_THREADS
    # SPD-239: commit_multi
    # SPD-239: FN_GDN_MULTI
    # SPD-239: FN_GDN_MULTI default
    # SPD-241: mixer MMA kernels
    # SPD-239: Ornith grouped GDN, lane-aware skip
    # SPD-241: FN_MIXER_MMA default
    # SPD-239: FN_POOL_MULTI
    # SPD-245: QWEN38_EXL3_PDL (off): the skinny GEMM's launch under programmatic serialization, no arithmetic moved
    # SPD-245: GDN_PREP scan 16 / 4 by default (the 27B's prefill)
    # SPD-245: the GDN gate read in place (gate2d, gate_rows) and no normed-row store before the slab MLP
    # SPD-245: lane-grouped joint attention, the commit's path rows pinned
    # SPD-245: one attention table a launch, kept by the capturing graph
    # SPD-223: a capture stream for each graph owner
    # SPD-223: a new pool after a joint flush
    # SPD-245: GDN_CHUNKED knob (off), the gate tool's --flag
    # SPD-245: GDN_CHUNKED on (the GDN prefill walk value-block fastest, the UT transform in fewer registers)
    # SPD-245: prefill_joint and the skinny-order slab product
    # SRV-713: a Flash-Next MTP step leaves the verify block's records for its commit (engine/models/flashnext/engine.py,
    # no row changes); Flash-Next and Ornith
    # ENG-411: the kernel sources move into csrc/ files beside their modules and count in the fingerprint (the
    # compiled text unchanged); every adapter
    # SPD-249: Flash-Next's launch class checked on the host, no class below the state's in an idle capture (no row
    # changes); Flash-Next and Ornith
    # SPD-249: the expert-union count (off by default), the mixer GEMV writing the mix_up's A,
    # the joint pass's GDN pre in one launch and the deferred GDN write-back, the grouped MoE grid rows, staged rows
    # and group cap (all off, the bits the same); Flash-Next, Ornith and the adapters that read its kernel sources
    # SPD-249: FN_DRAFT_FREEZE (off), the drafters' adaptive state kept at its start for A/B arms; Flash-Next, Ornith
    # SPD-249: FN_ATTN_MULTI and FN_PLE_MULTI (off), a joint pass's attention and PLE for every lane at once;
    # the grouped MoE's pre-lever kernels at the lever defaults; Flash-Next's kernels and the adapters that read them
    # SPD-249: FN_JOINT_GRAPH (off), a dense joint pass from CUDA graphs; the pad rows' expert id -1 skipped by the
    # grouped kernels and ranked by slot in the combine (no real row changes); Flash-Next and the adapters that read
    # its kernel sources
    # SPD-249: the round runner's CPU ms in /health and QSE_RUNNER_HOST_BLOCKS (off); the adapters that read the runner
    # SPD-249: FN_PLE_PREFETCH (the round runner hands a lane's tree to the family before its verify) and the grouped
    # expert kernels with their rows streamed and their groups from one block's scans (all off, the bits the same);
    # every adapter but qwen3_5
    # SPD-255: NemotronH's 33-row verify block on the row kernels (engine/models/nemotron_h/engine.py): nemotron_h
    # SPD-249: comments only (engine/settings.py, the round runner, Flash-Next's engine and serving, the fn_kernels
    # sources); every adapter but qwen3_5
    # SPD-249: an eager joint pass after one that raised starts on clean entry tables, a joint graph is kept by its
    # lanes' KV strides too, /health copies the kept keys (engine/models/flashnext/engine.py): Flash-Next and Ornith
    # SPD-249: Flash-Next's coupled MTP drafts for seeded sampled requests, their one-lane head, the cut calibration
    # file and the corrector (all off by default; Flash-Next and Ornith, which reads Flash-Next's engine and knobs);
    # the joint prefill and the MTP lanes' lookup backoff (off), the round runner's host counters, busy work and
    # collector control (off; engine/methods/busy.py, mtp_drafter.py, staircut.py, the runner): every adapter but
    # qwen3_5 and nemotron_h
    # the MTP catch-up's own prefill chunk cap (engine/models/flashnext/engine.py): qwen3_5_moe, qwen4_exp
    # #142: IQ2, Q8 and FP8 weights keep a 33-row verify block on their row kernels (tools/iq2_linear.py,
    # tools/nvfp4_relu2.py): nemotron_h (flint reads nvfp4_relu2.py and may move)
    # #136: the dense kernels take 7-bit EXL3 tensors (tools/csrc/fn_kernels/kernels.cu, the LFM2.5, NemotronH and
    # Flint engines' dense rates): qwen4_exp, nemotron_h, lfm2_moe, qwen3_5_moe (flint may move)
    # 64-row items in the MoE group GEMM (tools/fn_prefill_kernels.py): qwen4_exp, flint; lfm2_moe and
    # qwen3_5_moe stay on 32 rows and move only because their engine files pin the 32
    # the GPU adapters (tools/gpu): every kernel module asks them for its arch flags and launch shapes, so
    # their files count; the GB10's answers are the ones before (no row changes): every adapter
    # #144: the Ada (sm_89) Triton kernels behind the tools/gpu adapter (tools/gpu, nvfp4_linear*.py,
    # nvfp4_relu2.py, exl3_linear.py, fn_kernels.py); the GB10's answers unchanged: every adapter
    # #143: the ggml/GGUF quant types on NemotronH's GGUF loader (engine/models/nemotron_h/gguf*.py,
    # tools/gguf_quants.py, tools/gguf_grids.py): nemotron_h
    # #158: the indexer's radix select past 8,192 blocks, its fused score epilogue and live pool slice (the bits
    # the same; tools/fn_seq_kernels, tools/fn_prefill_kernels.py, knobs): qwen4_exp, nemotron_h, lfm2_moe, qwen3_5_moe, flint
    # SPD-249: the layer-major prefill windows, the fused hyper-connection inputs, the attention stages and fewer
    # copies (QWEN38_FN_PF_*, all off, the bits the same), the tensor-core mixer modes (QWEN38_FN_PREFILL_MM, fp32 by
    # default); tools/gdn_prefill_kernels.py's `view` and tools/gpu/base.py's fn_pf_hc: every adapter
    # SRV-885: the draft window's floor and reset (engine/drafters/dflash2.py): qwen3_5, once
    # #174: a draft sync's check of its pages (dflash2.py, engine/kvpool.py): the same rows, with SRV-885's move
    # NemoChonk shared-engine additions (0-bit verified: 11/11 baseline families, 421/421 digests P1 equal)
    # PRs #189/#190 hardening (capture state restore, reader/method/drafter guards)
    "qwen3_5": "f61be60c72f7d7bfceb47ed00e8eed5ffc6a5d5875b9223e73cf5b2aa9260c70",
    # the prefill's indexer scores and PLE decode in row tiles (engine/models/flashnext/engine.py): qwen4_exp, qwen3_5_moe
    # SRV-795: each graph captured on its slot's own stream (engine/models/flashnext/engine.py; the same rows, its
    # SAME_ROWS entry): qwen4_exp, qwen3_5_moe
    # SPD-249: the bit-equal prefill stack on by default (QWEN38_FN_PF_WINDOW 8192, _HC_FUSED, _INJ_FUSED, _NOCOPY 1,
    # _ATTN_STAGES 1: every output the chunk-major prefill's bits, 0 of 627 digests differ): qwen4_exp, qwen3_5_moe
    # SPD-249 (T1, T8): the packed draft graph (QWEN38_FN_PACK_GRAPH) and the routing launch (QWEN38_FN_ROUTE_FUSED),
    # both off, the bits the same; fn_kernels' new route kernel (tools/fn_kernels.py, tools/csrc/fn_kernels): qwen4_exp,
    # nemotron_h, lfm2_moe, qwen3_5_moe, flint
    # SPD-249: T1 and T8 on by default (the decode tokens of base and both knobs equal in every served C8 and one-user
    # round): qwen4_exp, qwen3_5_moe
    # SPD-150: the e4m3 KV cache, off unless a family's knob asks (FN_KV_FP8, Q35M_KV_FP8, LFM2_KV_FP8, NH_KV_FP8; the
    # kernels' FP8 branch a constexpr off by default, the same rows): qwen4_exp, qwen3_5_moe, lfm2_moe, nemotron_h and
    # flint (it shares lfm2_moe's kernels and reference)
    # SPD-321: tools/fn_prefill_kernels.py's optional clamp (no kernel source, the rows of every caller without it the
    # same; a SAME_ROWS entry adopts their files): qwen4_exp, nemotron_h, lfm2_moe, qwen3_5_moe, flint; and Hy4-flash's
    # prompt experts on that kernel: hy_v4_flash
    # SPD-319: Hy4-flash's prompt pass reads its table rows on a reader thread, a long read in one-submit slices (the same
    # rows; engine/models/hy4_flash/engine.py, table.py): hy_v4_flash
    # SPD-323, SPD-325: the prompt pass on fixed-order kernels behind HY4_PREFILL_V2 (off; engine.py, kernels.py, knobs.py, and
    # tools/fn_seq_kernels.py with its sources joining through the block select): hy_v4_flash
    # SPD-311, SPD-327: Hy4-flash's row kernels grouped and its prompt pass on fixed-order kernels by default (knobs.py),
    # ENG-485 its lanes (engine.py), and ENG-512 flashnext/ple.py in its manifest: hy_v4_flash. ENG-512's gap on Ornith
    # too (its pack index reads ple.py's safetensors_index): qwen3_5_moe. One rebuild with SPD-321's move
    # SPD-321, the prefill review: the shared prefill kernel only where its inline kernels build (engine.py; the rows
    # where they do are the same): hy_v4_flash
    # SPD-321: EXPERTS_MIN 128 from the measured crossover (engine.py; the same bits on both paths): hy_v4_flash
    # R83 (T5, T5b): Hy4-flash's prompt pass on one order a weight at every row count (S1 w8, tools/exl3_rows.py, now
    # in its manifest), and a one-row prompt chunk on the prompt pass (`Capabilities.prompt_rows`; engine.py,
    # serving.py). A named bit-moving step: the prompt pass's rows move once, Hy4-flash is unreleased, no cache sweep,
    # no SAME_ROWS entry: hy_v4_flash
    "qwen4_exp": "2319f116da904ceff17e17d08c055f0536cc6ce7fd73a961079d3e744654a485",
    # shared EXL3 Relu2Bank parallel grouping + prefill; PRs #189/#190 hardening;
    # ENG-685: named GGUF string/array type tag constants (8/9) in nemotron_h/gguf.py (zero arithmetic change)
    "nemotron_h": "9a948252e1499ce61451e992c8a4237de5677bd63b42582d1e6d77c16bf7351e",
    "lfm2_moe": "e6a0a9f098967fd0b5172c1b3848a41710d714cdc6dbdda3f6fb594e04310b95",
    "qwen3_5_moe": "84edba15c842f1340450fcceeda51bdf7f820dda3eeb9d1897213576695341c9",
    "flint": "af2727fb8c2379ca4477af2ec73778fe3e7c27c468ad05b8a8ac54c62418bcf9",
    # Hy4-flash: a new family (its first golden), then the moves above; recomputed on hy4-m1's merge of hy4-m1-serve
    # and hy4-rowinv (2026-11-21): R83's, and every other family's holds
    # ENG-617 / SPD-343: standalone HY4DFlyDraftModel (DFly2-B6), verify_multi/forward_tree_multi,
    # DFlyHead.run_packed, QSE_RUNNER_PIPE=1 pre_commit, and D12 inter-layer prefill WINDOW_YIELD
    # SPD-345 / SPD-347 / SPD-349: dense_rows heads/blocks, one-launch hc and gate, staged grouped experts, fused
    # DFly2 head, host-read-free prompt pass + device Engram decode, joint_prefill.py, joint row pass + graphs,
    # gcap bucketing, wk-transposed attend_r, SPD-223 leased capture streams & whole-pool flush, and pre_commit guard
    # Hy4-flash native vision: engine/models/hy4_flash/vision.py, 3D mRoPE + device delta staging in engine.py & dfly.py
    # SPD-363 / SPD-365 / SPD-367 / SPD-370 / SPD-372 / SPD-374 / SPD-376: side-slot vision + refcounted _Fp32Ops,
    # bit-equal SM121a kernels (hy4_vdense_rows, hy4_moe_gud_clamp, hy4_zmat with hy4_launch_plain, hy4_group_plan,
    # hy4_pair_rot, hy4_prefill_gud_35, fused prefill EXL3 input rotations, _mla_sparse_hb16x2, 3-launch engram_fused,
    # router_tiled, group_keys_fused, HY4_HC_FUSED_MIN=1, heads_mm_bf16, mm_big, _mla_win_q3_exact, gather_1slot),
    # layer-major prefill windowing (layer_major.py), DFly2 EXL3Block.group + heads_mm_bf16/mm_big + dfly_blk_mix +
    # lse_top2, 4 KiB coalesced Engram AIO + 4-slot ping-pong ring, finer JOINT_ROWS, mtp_look_backoff, host_blocks,
    # fused SM121a sparse indexer logits (hy4_idx_logits_prefill / hy4_idx_logits_decode with 0-bit parity),
    # Phase 3 SM121a lossless decode/verify & DFly2 kernels (hy4_dense_rows_wide physical cluster folding & WN=4,
    # hy4_moe_sort_groups_wide & 4-CTA/SM kb35 MoE, hy4_argmax_fp32, hy4_idx_logits_decode_full, hy4_commit_multi,
    # hy4_gemv_exact TN=2, hy4_idx_tk_hw_gemv, hy4_router_topk, hy4_grp_key_fused, hy4_idx_topk_select,
    # hy4_ckv_norm_rot_store, hy4_add_rms_norm, hy4_zmat_pv_xh, hy4_vdense_xh, hy4_heads_qa_bf16, division-free
    # hc_fast, DFly2 split-K Flash-MLA & packed 3.5-bit kv_b_proj; 0-bit parity on target)
    # 47d7446a changed draft pointer lifetimes and pending prefill reads. Invalidate older entries.
    # shared EXL3 + engine/vision.py Span.offset=0 (0-bit verified: 11/11 P1 equal)
    "hy_v4_flash": "8343c55e8d2d497b5b61c7ce7e82f1bf0986973a4f25700f3e6a8392ef9e3722",
    # LingSante (ENG-599): a new family, its first golden (its description, the ops and passes that run it, the shared
    # loader, LFM2.5's reader and Hy4-flash's kernels; engine/models/lingsante/describe.py MODULES); ENG-605 round 4 P1:
    # a prompt chunk's experts in one grouped call (describe.py, ops/mlp_moe.py's handed chunk for a clamp pair,
    # tools/k_moe_clamp.chunk), and the measured warm 32k prompt rate (re-priced after P1's device proof, window B);
    # ENG-605 D3: attn.mla's path members and
    # tools/k_mla_full beside the serial kernel (MLA "rows" still the default); round 4 P2: tools/k_gemv_tile beside
    # Hy4-flash's gemv (STORED "gemv" still the default); round 4 D6: the shared expert as the bank's expert E beside
    # its own mlp.dense (SHARED "dense" still the default; tools/k_moe_clamp's shared slot); ENG-595 round 4 V6:
    # attn.mla's rope_from option (the table still the default); round 4 V5: embed.image_rows before site 0 with the
    # plain stream's pre-site seam (ops/image_rows.py, ops/residual_add.py, passes/plan.py's pre_seam, engine/vision.py's
    # mrope_cos_sin), its latent attention reading staged rotary rows (a text sequence's bits unchanged); round 4 P4:
    # k_mla_full's query-tiled prompt program beside its row program and attn.mla's optional `chunk_launch` (MLA_TILE 0
    # still the default), unreleased, every other family's holds; round 4 V7: the Family record's vision hooks bring
    # lingsante/vision.py and engine/methods/mm_layout.py into its modules (the tower and the image context's layout);
    # ENG-607 round 4 D4b: `Runtime.verify_multi` stages each lane into a row-buffer key handed in (its lone call's;
    # without keys the pass's own, as before), and LingSante's JOINT knob (False: lanes take turns, still the default);
    # round 4 P2: dev_rows_tile sends a call of more than TILE_MAX_K columns to gemv (STORED "gemv" still the default);
    # ENG-607 round 4 D1: mix.gdn's optional capture_commit (a parked commit's records in the row buffers' scratch) and
    # LingSante's COMMIT_GRAPH knob (False: the commit eager, still the default);
    # ENG-595 round 4 V9: the tower's `side_images` and its TF32 guard counted across threads (rows unchanged);
    # ENG-605 round 4 R4-Cpp-2 (prep G): LingSante's `serve` refuses KDA's records by reference with a context class or
    # the joint pass (describe.py `served`, `check_served`; the description and its rows unchanged);
    # ENG-605 round 4 B1 (window C''', R4-Cpp-2): MLA "split" and COMMIT_GRAPH True, and D2's dense split table as the
    # family's data (ops/lingsante-dense-splits.json, describe.TABLES, names.apply_splits);
    # ENG-605 round 4 R4-D-1: the query-tiled MLA program's tiles (1, 2, 3), MLA_TILES (0, 2, 3) (no bit, no plan);
    # ENG-605 round 4 window D': MLA_TILE 2 (no bit; LingSante's device prompt plan names split_q2);
    # ENG-607 round 4 D4a-G: CAPS grid_only (the caches keep the grid; no bit, no plan);
    # shared graph pools + bounded GraphCache + per-lane row-buffer slab + layer-shared GDN tiles (no bit change)
    # shared methods/ops/passes/serving additions (0-bit verified: 11/11 baseline families, 421/421 digests P1 equal)
    "bailing_hybrid": "9f78c0e3f9247abe28efaecda0e046319ebab6b9644b7f17cd00149bf830fabf",
    # Inkling 2 (inkling2_loop & inkling2): description + residual.attn_blocks + MXFP8 + DSpark/DFlash2 + vision + sm_121a
    # Updated for SM121a hardware MMA kernels (v24 chunk prefill: two-split FlashInfer HND global prefix + ldmatrix/async
    # tail/SWA with fused gate, zero-copy sconv+norm+add, 1-pass MsgGate+RMSNorm, direct slot-major pass_reset, async
    # MXFP8 MoE prefill scales, and FP8/NVFP4 dense prefill knob), batch-keyed packed DFlash2 graphs, and channel_json;
    # SM121a chunk attention OOB smBias bounds fix, capture-pinned multi-lane descriptor slabs, SPD-223 joint graph-set
    # drop, Inkling 2 tokenizer template/conductor marks, shared graph pools, per-lane row-buffer slab, and packed draft
    # graph stream lease/reset cleanup (no bit change).
    # shared methods/passes/serving + SM121a MXFP8 linear W8A16 helper (0-bit verified: 11/11 P1 equal)
    "inkling2": "2e4d6b4e3fcd0ff826f7312cdc3100b013a5e82b00d3d8c7ad8274699bf323a0",
    # MiniCPM5-MoE (openbmb/MiniCPM5-15B-A2.5B): declarative description over shared ops/passes/serving with
    # gated 32Q/2KV GQA, SM121a FP8 causal 16:1 GQA prefill and progressive split-K decode, fused qkv+gate,
    # zero-SMEM ldg NVFP4 MoE with E=161 decode shared-expert fusion and cached FP8 chunk shared expert,
    # FP32 sigmoid+bias top-16/160 router, xml_attr tool format, MiniCPM5Tokenizer, and SM121a DSpark head
    # (batched FP8 CS Markov pruning, calibrated per-position confidence head, short-context skip reset);
    # shared graph pools + bounded GraphCache + per-lane row-buffer slab (no bit change);
    # Wave 3B SM121a kernels: M=1 route_fp32_gemv, hybrid M=1/2..8/9..64 zero-SMEM NVFP4 MoE, fused shared_out
    # gather-reduce + tile_k=256 prefill FC2, prefix_end fast attention loop, exact FP64-modulo DSpark RoPE fix,
    # double-buffered wave-aligned DSpark split-K, and zero-SMEM fused NVFP4 DSpark linear/SwiGLU projections.
    # shared methods/ops/passes/serving additions (0-bit verified: 11/11 P1 equal)
    "minicpm5_moe": "280807a9edcb38dd7cd99c258163360c0ce32939fd1993016716eee95aed2412",
    # Qwen4-MoE (Qwen/Qwen4-35B-A3B): declarative description over shared ops/passes/serving with 4-stream HC,
    # 30 GDN (SM121a fused conv+L2 + blocked-16x16 bf16x3-state Triton WY prefill) + 10 block-4 QSA sparse
    # full-attention layers (SM121a fused indexer score + 2-pass radix top-512 + adaptive L2-split block-4 Triton FA,
    # View pool + batched fast_commit), 16-head n-gram PLE, 256+1 MoE (zero-SMEM __ldg SM121a NVFP4 decode + FlashInfer
    # grouped prefill + fused router/shared-gate), native BF16 TC HC open/close, FP8 pre-quant reuse, bundled 27-layer
    # FP32 ViT, fused SM121a causal DFlash2 head, and MTP head;
    # shared graph pools + bounded GraphCache + per-lane row-buffer slab + layer-shared GDN tiles + 129-slot multi-lane
    # pools reset on joint drop + capture-guarded M<=64 decode workspaces (no bit change);
    # shares=(...) added in qwen4_moe/arch.py for loop4hc_qwen4_moe reuse (metadata only, zero arithmetic change).
    # shared methods/ops/passes/serving additions (0-bit verified: 11/11 P1 equal);
    # ENG-685: move Triton hc_mix_up_chunk out of describe.py into kernels.py (zero arithmetic change)
    "qwen4_moe": "ef8d75616d10d0204ece9e62724d4cc0ca4a9ec7f48896e8256d555f473f3e31",
    # Loop4-HC v3.0/v3.1: Zero-LoRA unquantized Depth-AttnRes recurrent-depth sidecar over frozen Qwen4-35B-A3B-NVFP4
    # (72 virtual layers at T=3 / 56 at T=2: L0..11 Prelude, Tx L12..27 Core with isolated QSA KV & GDN states, L28..39
    # Coda; row-invariant pure-FP32 Triton bridge kernels for M<=32 decode/verify + BF16-TC chunked prefill + CUDAGraph
    # safety; v3.1 optional un-RMS-matched delta & per-token FP32 bailout gate, v3.0 76-tensor sidecar bit-identical).
    # shared methods/ops/passes/serving additions (0-bit verified: 11/11 P1 equal); ENG-685 qwen4_moe kernels move
    "loop4hc_qwen4_moe": "54fb8a01a81fb029913e10888d2121b2c910f37e274a67380a3002d080a7b93b",
    # HC-Cascade v4.0: 40 physical layers (1.00x KV/GDN) over frozen Qwen4-35B-A3B-NVFP4 with unquantized FP32
    # FourStreamHCRouterRefine (L12..39) + StatelessTwoHopMoECascade (L12..27, orthogonal HC lanes 2,3), dual-plan
    # phase-gated execution, per-row staged phase_mask, native DFlash2 block-8 speculation, row-invariant kernels,
    # capture-unique _MonotonicMultiEntPool slots sized past max_graphs (zero cross-cls pointer aliasing), and
    # standalone QWEN38_HCCASCADE_ADAPTER_PATH detection over unmodified Qwen4-MoE base checkpoints.
    # shared methods/ops/passes/serving additions (0-bit verified: 11/11 P1 equal); ENG-685 qwen4_moe kernels move
    "hc_cascade_qwen4_moe": "7094f00e8e25a91435b6cf024d6601889056fe3ee0bae5e558245eba3a75e633",
    # PaddleOCR-VL-1.8 (PaddlePaddle/PaddleOCR-VL-1.8): 0.9B VLM declarative description over shared ops/passes/serving
    # (18L ERNIE-4.5-0.3B 16Q/2KV GQA D=128 no QK-norm, dense SwiGLU H=1024/I=3072, 3D contiguous NeoX M-RoPE [16,24,24],
    # 27L SigLIP/NaViT FP32 ViT + mlp_AR 2x2 projector, SM121a BF16 MMA rows + k_rope_prep GQA, JointServing 8 lanes).
    # ENG-671 includes the shared BF16 row implementation in both manifests.
    # shared methods/ops/passes/serving + engine/vision.py Span.offset=0 (0-bit verified: 11/11 P1 equal)
    "paddleocr_vl": "de925a2c90024412c1292064c447c45e440b16d0115e97343c68422dcceb49fe",
    "lightonocr": "5c1541a1d8044463bc750c9c013bd0c9b295aad7292b3ca0d1caec63c60a6abd",
    # NemoChonk (mistralai/NemoChonk-Nano-95B-A7B-Preview): declarative description over shared ops/passes/serving
    # with 3-stream ResidualWide, 32 MixGDP (GDP-3 rank-3 Householder, CUDA-graphed indexed commit, hoisted decay/norm)
    # + 8 AttnSparseMQA(IndexDSA) with Ptr8 multi-lane FP8 group-128 KV & fused Triton quant/select, 28 dual-input
    # shortcut latent MoE (EXL3 Relu2Bank with 1-CTA parallel counting-sort grouping & cut-invariant TC prefill +
    # SM121a MXFP4 fallback) + 4 clamped-ReLU2 DenseMLP, EXL3 slab_rot & verify-tuned dense splits, WindowJointServing,
    # SequentialMTPHead (KV-only prime, isolated packed graph set, coupled pick, NVFP4 draft head), Split-V
    # dense_keyed_draws, 30L Pixtral vision (native interleaved complex 2D RoPE + PatchMerger), and bracket_args tools.
    # SPD-381 / RND-64: NemoChonk opt-in NEMOCHONK_ANCHOR_GRID, NEMOCHONK_OFF_THINK_PAIR, _WINDOW_MIN_CHUNK=193,
    # and template_marks/assistant_end_id side-slot branch affinity
    "nemochonk": "04ecbeb61bdd4268bd13d2804e3be7797df1009e390ac182f72e208e31ff4e0f",
    # Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B-NVFP4 + BF16 + EXL3-SC mul1): declarative description over
    # shared ops/passes/serving with sandwich-norm MuseResidual (weightless pow embed/qk norms, centered rsqrt 1e-5/1e-8
    # per-layer norms, uncentered pow final norm), 52L 3:1 SWA-2048/Global-NoPE gated GQA (32Q/2KV D=128, qk_scale 3.87),
    # ModelOpt NVFP4 static_w4a4 MLP + strict W4A16 attention/embed/true-FP32 softcapped lm_head, EXL3 mul1 support,
    # declarative MuseTapOp + 5L DFlash-2 assistant with grouped dynamic causal conv & rank-256 CandidateSelector,
    # 50L ViT-G/14 vision (use_ij_pos_encoding=True), ATEM XML tool format, and recipient-channel automaton.
    # ENG-685 + Issue #192: DFlash-2 capture_lock.LOCK, cuda_ops.py boundary split, registered MUSE_* knobs,
    # canonical CUDA RoPE device + retired CUDA-graph table retention, and side-slot _shared_dflash2_head lookup
    "muse_glimmer": "4f46ff6bb7b984bd97e65ba15882304563de7c408f52459962d3b0273b86b976",
    # Nemotron-Labs-Cascade-3-30B-A3B (nvidia/Nemotron-Labs-Cascade-3-30B-A3B, EXL3-SC K4mix-H6 mul1 + BF16):
    # declarative 52L hybrid (23 MixMamba2 + 6 NoPE GQA 32Q/2KV D=128 + 23 non-gated ReLU2 MoE 128E top-6 + 1 shared),
    # SM121a EXL3Rows128 predicated v_cut, Mamba2SM121Kernels (per-lane mixed-width commit + fused BF16-TC chunk SSD),
    # canonical binary-tree NoPEGQAKernels (1M context, single bounded workspace), direct compressed FP8 MoE prefill
    # (sequential down write + ascending-ID fmaf gather-combine), deterministic fused Cascade3Residual (2-rounding MoE)
    # & 2-stage FP32 Router+Top-6, family-local runtime/commit guards, WindowJointServing, and lossless xml_exact tools.
    # ENG-685: move CUDA kernel/precapture dispatch out of describe.py into kernels.py (zero arithmetic change)
    "cascade3": "908365ee77cc0e71ff58144548cac1aa4f48be994853c2755be8ef835d1f21ae",
}
#: adapters the refactor may move once (the coordinator's OK, 2026-10-22): Flint's knobs leave the shared
#: table and its kernels take the generic launch option
MAY_MOVE = {"flint"}
#: sha256 of SAME_ROWS' entries at v0.14.0 (sorted [path, now, replaced] triples, JSON); SRV-795 adds Flash-Next's
#: engine.py on purpose (its reason in engine/methods/manifest.py); SPD-321 adds tools/fn_prefill_kernels.py's optional
#: clamp on purpose (its reason there); ENG-472 adds engine/grammar.py's silent markers on purpose (its reason there);
#: ENG-476 adds engine/spec.py's drafted-block cut at the reasoning cap on purpose (its reason there); ENG-569 adds
#: engine/spec.py's `rewatch` (the supervisor's own close counts) on purpose (its reason there); SRV-911 adds the end
#: read again (engine/cache.py, engine/spill.py, QWEN38_END_REREAD in engine/settings.py) on purpose: which rows a family
#: with `Capabilities.reread_end` keeps, no row of any family (its reasons there); ENG-607 round 4 D4a-G adds the caches
#: that keep the grid (engine/cache.py, engine/spill.py) on purpose: which states a family with `Capabilities.grid_only`
#: keeps to resume from, no row of any family (its reasons there); Inkling-2 sparse top-k & multi-sibling q-aware
#: rejection sampling adds engine/sample.py on purpose (sampling runs after logits and computes no stored rows)
#: SPD-363 adds multimodal end re-read/pend_offer + PersistentSuffixStore recent_max=32 (engine/cache.py) and
#: optional grid filter in Entry.offer (engine/spill.py): cache policy bookkeeping only, no stored rows change;
#: Constraint `ban_in_think` adds engine/grammar.py on purpose (a mask on the sampled token, never a stored row);
#: `InThinkBan` adds engine/grammar.py on purpose (standalone in-think EOS mask, never a stored row);
#: SRV-1000 adds engine/grammar.py on purpose (optional tokenizer grammar_byte_pieces/grammar_markers, never a stored row)
# SRV-801 admission, prefill scheduling and order-preserving DSA. See manifest.py.
# PR #194 + follow-up adds engine/grammar.py on purpose (bounded JSON whitespace and edge tightening, never a stored row)
SAME_ROWS_SHA256 = "6577d36d60f503ba533e0de835ab7f1a7d8874b08d8238ea2c335a7529349238"   # 53 entries


def _manifest(name: str):
    """The registered adapter's manifest (imports its serving module, torch)."""
    return REGISTRY[name].manifest_of()


def _torch() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _skip(why: str) -> Exception:
    sys.path.insert(0, HERE)
    from scriptmode import Skip
    return Skip(why)


def _same_rows_sha() -> str:
    rows = sorted([k[0], k[1], v] for k, v in mf.SAME_ROWS.items())
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


# ------------------------------------------------------------------ 1: goldens

def test_goldens_hold():
    if not _torch():
        raise _skip("the manifests import torch")
    from engine import disk_cache as dc
    from engine import spill as sp
    v2 = (dc.fingerprint(ROOT, {}, skip=sp.NOT_ARITHMETIC, same=mf.SAME_ROWS),
          dc.fingerprint(ROOT, {}, same=mf.SAME_ROWS))
    assert v2 == GOLDEN_V2, f"the 27B's v2 moved: {v2}"
    moved = {}
    for name in REGISTRY:
        got = mf.fingerprint(ROOT, _manifest(name), {})
        if got != GOLDEN_FP4.get(name):
            moved[name] = got
    assert set(moved) <= MAY_MOVE, f"fingerprints moved: {moved}"
    assert set(GOLDEN_FP4) <= set(REGISTRY), "an adapter of v0.14.0 is gone"
    return f"v2 and {len(REGISTRY)} adapters; moved: {sorted(moved) or 'none'}"


def test_same_rows_is_frozen():
    assert _same_rows_sha() == SAME_ROWS_SHA256, (
        f"SAME_ROWS changed ({len(mf.SAME_ROWS)} entries, sha {_same_rows_sha()}): the refactor adds none")


# ------------------------------------------------------------------ 3: isolation

def _shared() -> dict:
    """ENG-408: each shared library file (a provider's `shares`) and the families whose fingerprint it is
    part of: the provider and every family that `uses` it."""
    out = {}
    for name, a in REGISTRY.items():
        for f in a.shares:
            out.setdefault(f, set()).add(name)
    for name, a in REGISTRY.items():
        for f in a.uses:
            assert f in out, f"{name} uses {f}, which no family shares"
            out[f].add(name)
    return out


def _imported_files(path: str) -> set:
    """The files of engine/models/<pkg>/ a module imports (`from engine.models.X import y` names X/y.py
    when y is a module, else X/__init__.py)."""
    import ast
    out = set()
    for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        mods = []
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("engine.models."):
            mods = [(node.module, [a.name for a in node.names])]
        elif isinstance(node, ast.Import):
            mods = [(a.name, []) for a in node.names if a.name.startswith("engine.models.")]
        for mod, names in mods:
            parts = mod.split(".")[2:]
            if len(parts) >= 2:
                out.add(f"engine/models/{parts[0]}/{parts[1]}.py")
            elif len(parts) == 1:
                for n in names or ["__init__"]:
                    f = f"engine/models/{parts[0]}/{n}.py"
                    out.add(f if os.path.isfile(os.path.join(ROOT, f)) else f"engine/models/{parts[0]}/__init__.py")
    return out


def test_a_family_imports_only_what_it_declares():
    pkg_of = {a.package.split("/")[-1]: n for n, a in REGISTRY.items() if a.package}
    pkg_of.update({"qwen3_5": "qwen3_5"})
    bad = []
    for pkg, name in pkg_of.items():
        for path in glob.glob(os.path.join(ROOT, "engine", "models", pkg, "*.py")):
            for f in sorted(_imported_files(path)):
                other = f.split("/")[2]
                if other == pkg or other not in pkg_of:
                    continue                      # its own package, or the shared types (adapter, state)
                if f not in REGISTRY[name].uses:
                    bad.append(f"{os.path.relpath(path, ROOT)} imports {f}, not in {name}'s uses")
    assert not bad, bad
    shared = _shared()
    for f, holders in shared.items():
        if not f.endswith(".py"):
            continue
        with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
            words = {w for _, w in lint_hits(fh.read())}
        others = {REGISTRY[h].package.split("/")[-1] for h in holders if REGISTRY[h].package} - {f.split("/")[2]}
        assert not words & {"flint"} and not any(o in words for o in others), (f, words)
    return f"{sum(len(a.uses) for a in REGISTRY.values())} declared uses, {len(shared)} shared files"


def test_one_package_moves_only_its_dependents():
    if not _torch():
        raise _skip("the manifests import torch")
    mans = {n: _manifest(n) for n in REGISTRY}
    holders = collections.defaultdict(set)
    for n, m in mans.items():
        for p in mf.files(ROOT, m):
            holders[os.path.relpath(p, ROOT)].add(n)
    pkg_files = {p: h for p, h in holders.items() if p.startswith("engine/models/")}
    cross = {p: h for p, h in pkg_files.items() if len(h) > 1}
    shared = _shared()
    undeclared = {p: h for p, h in cross.items() if shared.get(p) != h}
    assert not undeclared, f"a manifest holds another package's file its entry does not declare: {undeclared}"
    with tempfile.TemporaryDirectory() as d:
        for sub in ("engine", "tools", "ops"):
            shutil.copytree(os.path.join(ROOT, sub), os.path.join(d, sub),
                            ignore=shutil.ignore_patterns("__pycache__", "*.pt", "*.safetensors"))
        before = {n: mf.fingerprint(d, m, {}) for n, m in mans.items()}
        checked = 0
        own = {min(p for p, h in pkg_files.items() if h == {n}) for n in mans
               if any(h == {n} for h in pkg_files.values())}
        for path in sorted(own | set(cross)):
            full = os.path.join(d, path)
            with open(full, "ab") as f:
                f.write(b"\n# isolation probe\n")
            after = {n: mf.fingerprint(d, m, {}) for n, m in mans.items()}
            moved = {n for n in mans if after[n] != before[n]}
            assert moved == pkg_files[path], f"{path}: moved {moved}, expected {pkg_files[path]}"
            before = after
            checked += 1
    return f"{checked} files probed; each moved exactly its holders"


# ------------------------------------------------------------------ 4: lint

#: what a shared module may not name in code: models, families, tool formats, model-only switches
WORDS = re.compile(r"flint|lfm|liquid|nemotron|flashnext|flash_next|ornith|qwen3_5|qwen4_exp|qwen"
                   r"|argkey|pythonic|self_think|muse_glimmer|museglimmer|atem_xml", re.I)
#: the product's own namespace, which is not a model: QWEN38_* settings, ~/.qwen38-spark-engine
NAMESPACE = re.compile(r"qwen38", re.I)
#: the engine's shared modules (ENG-413 WP14: TandemApp's code is TandemApp's to lint)
SHARED_GLOBS = ("server/**/*.py", "engine/*.py", "engine/methods/*.py", "engine/drafters/*.py")
#: the format modules and the model packages are where those names belong
OWN_PLACES = ("server/api/toolformats/",)

#: the ratchet: v0.14.0's counts a file may keep (ENG-E17 lowers them; a count may only go down, and a file
#: at 0 leaves the table). Each line says why the rest stays.
BASELINE = {
    # the shadow reader's and Wren's prompts and the served model's stage key: document values
    "server/conductor/shadow.py": 5, "engine/shadow.py": 1, "server/setup/wren.py": 17,
    # ENG-413 WP2b: the engine's copy of tandemapp/metrics.py, the same two (a conductor family's help
    # text and the router's "qwen" stage source)
    "server/api/metrics.py": 2,
    # ENG-413 WP2c: the engine's copy of the conductor's residency and roles seeds, the same three
    # (the narrator role's default model and two claims' notes: document values, not a model check)
    "server/api/seeds.py": 3,
    # the 27B's own config and drafters (engine/*.py is its package by history, ENG-221)
    "engine/config.py": 2, "engine/drafters/dflash2.py": 1, "engine/drafters/dspark.py": 1,
    # SAME_ROWS names files by path; the legacy FN_*/Q35M_* knob owners (frozen, nothing new). The FN_* knobs of the
    # shared kernel libraries (tools/fn_kernels.py, tools/fn_prefill_kernels.py: FN_MOE_*, FN_GEMV_*, FN_PDL, ...)
    # live in this table by their library, which Flash-Next and Ornith both read; their owner is that library, never a
    # model package (test_family_knobs_live_in_their_package holds both). SRV-795's SAME_ROWS entry names one more
    "engine/methods/manifest.py": 14, "engine/settings.py": 16,
    # the fake engine emulates each format's output for the tests
    "server/fake_engine.py": 4,
}


def _shared_files() -> list[str]:
    out = set()
    for p in SHARED_GLOBS:
        found = glob.glob(os.path.join(ROOT, p), recursive=True)
        assert found, f"{p} matches no file: the lint would read nothing there"
        out |= set(found)
    return sorted(os.path.relpath(p, ROOT) for p in out
                  if not os.path.relpath(p, ROOT).startswith(OWN_PLACES))


def lint_hits(src: str) -> list[tuple[int, str]]:
    """(line, word) of every model word in `src`'s code: string literals that are not a statement of
    their own (a docstring), and names. Comments never count."""
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    out, prev = [], None
    skip = (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.NL)
    fmid = getattr(tokenize, "FSTRING_MIDDLE", None)       # 3.12+: an f-string's text is its own token
    for i, t in enumerate(toks):
        if fmid is not None and t.type == fmid:
            prev = t
        elif t.type == tokenize.STRING:
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if (prev is None or prev.type in skip) and (nxt is None or nxt.type in skip + (tokenize.ENDMARKER,)):
                prev = t
                continue                                   # a docstring or a bare string statement
        elif t.type != tokenize.NAME:
            if t.type not in (tokenize.COMMENT, tokenize.NL):
                prev = t
            continue
        prev = t
        for m in WORDS.finditer(t.string):
            if NAMESPACE.search(t.string[m.start():m.end() + 2]):
                continue
            out.append((t.start[0], m.group(0).lower()))
    return out


def test_lint_shared_modules_name_no_model():
    gone = sorted(f for f in BASELINE if not os.path.isfile(os.path.join(ROOT, f)))
    assert not gone, f"BASELINE names files that do not exist: {gone}"
    counts, bad = {}, []
    for rel in _shared_files():
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            hits = lint_hits(f.read())
        if hits:
            counts[rel] = len(hits)
        if len(hits) > BASELINE.get(rel, 0):
            bad.append(f"{rel}: {len(hits)} > {BASELINE.get(rel, 0)} ({sorted({w for _, w in hits})}, "
                       f"lines {[ln for ln, _ in hits][:8]})")
    stale = sorted(f for f, n in BASELINE.items() if counts.get(f, 0) < n)
    assert not bad, "shared modules name a model: " + "; ".join(bad)
    assert not stale, f"the ratchet went down: lower BASELINE for {stale} to {[counts.get(f, 0) for f in stale]}"
    return f"{len(counts)} files with legacy names, {sum(counts.values())} names"


def test_the_lint_reads_code_not_comments():
    src = ('"""A docstring about Flint."""\n# argkey in a comment\nx = 1\n'
           'def f():\n    """lfm in a docstring"""\n    return "argkey"\n'
           'y = QWEN38_FOO = "~/.qwen38-spark-engine"\nflint_thing = 2\n')
    assert lint_hits(src) == [(6, "argkey"), (8, "flint")], lint_hits(src)


# ------------------------------------------------------------------ 5: contract

#: family knobs engine/settings.py kept from before ENG-405 (frozen: a new family knob goes in its package's
#: knobs.py)
LEGACY_FAMILY_KNOBS = {
    "FN_DENSE", "FN_DRAFT_HOT", "FN_DROP_SHARD_CACHE", "FN_FOLD_COMMIT", "FN_LOOKUP", "FN_MIX", "FN_PREFILL",
    "FN_PREFILL_CHUNK", "FN_TABLE", "FN_TABLE_CACHE_GB", "FN_WARM_TABLE", "Q35M_ANCHOR_BACKOFF",
    "Q35M_DFLASH2_HOT", "Q35M_DFLASH2_NVFP4", "Q35M_LOOKUP", "Q35M_SIBLINGS"}


def test_every_adapter_has_the_contract():
    pkgs = sorted(d for d in os.listdir(os.path.join(ROOT, "engine", "models"))
                  if os.path.isfile(os.path.join(ROOT, "engine", "models", d, "arch.py")))
    assert len(pkgs) == len(REGISTRY), "a package's arch.py registers no adapter, or two"
    for name, a in REGISTRY.items():
        assert a.name == name and a.architectures and a.model_types, name
        for ref in (a.config, a.engine, a.manifest) + ((a.serve,) if a.serve else ()):
            assert ref and ref.count(":") == 1, (name, ref)
        if a.package:
            assert os.path.isdir(os.path.join(ROOT, "engine", a.package)), name
    names = [m for a in REGISTRY.values() for m in a.model_types]
    assert len(names) == len(set(names)), "a model_type selects two adapters"
    return f"{len(REGISTRY)} adapters from {len(pkgs)} packages"


def test_a_knob_registered_twice_is_refused():
    import importlib
    from engine import settings
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "fam"))
        with open(os.path.join(d, "fam", "knobs.py"), "w") as f:
            f.write("KNOBS = {'PREFILL_CHUNK': ('1', 'engine/models/fam/x.py')}\n")
        name = next(iter(settings.KNOBS))
        with open(os.path.join(d, "fam", "knobs.py"), "w") as f:
            f.write(f"KNOBS = {{{name!r}: ('1', 'engine/models/fam/x.py')}}\n")
        try:
            settings._family_knobs(d)
        except ValueError as exc:
            assert "registered twice" in str(exc)
        else:
            raise AssertionError("a knob in two tables must be refused")
    for path in glob.glob(os.path.join(ROOT, "engine", "models", "*", "knobs.py")):
        pkg = os.path.basename(os.path.dirname(path))
        mod = importlib.import_module(f"engine.models.{pkg}.knobs")
        assert all(settings.KNOBS[k] == v for k, v in mod.KNOBS.items()), pkg


def test_community_bases_are_their_familys():
    """ENG-409: a model's community-pack rules are in its model.yaml, its profile and pack check in its family's
    package (`hook`); the setup registry names no model."""
    import importlib
    from server.setup import registry
    bases = registry.community_bases()
    assert bases, "no community base"
    pkgs = {a.package.split("/")[-1] if a.package else n for n, a in REGISTRY.items()}
    for mid, rules in bases.items():
        mod = importlib.import_module(rules["hook"])
        assert callable(mod.env) and callable(mod.check_pack), mid
        assert rules["hook"].split(".")[2] in pkgs, (mid, rules["hook"])
        assert rules["serves"] in ("loader", "profile") and rules["drafters"], mid
    return f"{len(bases)} bases: {sorted(bases)}"


def test_family_knobs_live_in_their_package():
    from engine import settings
    from engine.methods.manifest import _knob_table
    shared = _knob_table(os.path.join(ROOT, "engine", "settings.py"))
    fam = {k for k, v in shared.items() if len(v) > 1 and str(v[1]).startswith("engine/models/")}
    assert fam == LEGACY_FAMILY_KNOBS, f"a family knob in engine/settings.py: {sorted(fam - LEGACY_FAMILY_KNOBS)}"
    # a model-prefixed knob in the shared table that is not legacy belongs to a shared kernel library under tools/
    lib = {k: str(v[1]) for k, v in shared.items() if k.startswith(("FN_", "Q35M_")) and k not in LEGACY_FAMILY_KNOBS}
    bad = {k: o for k, o in lib.items() if not (o.startswith("tools/") and o.endswith(".py"))}
    assert not bad, f"a model's knob in engine/settings.py whose owner is no tools/ library: {bad}"
    for path in glob.glob(os.path.join(ROOT, "engine", "models", "*", "knobs.py")):
        pkg = os.path.relpath(os.path.dirname(path), ROOT) + "/"
        for k, v in _knob_table(path).items():
            assert str(v[1]).startswith(pkg), (path, k, v)
            assert settings.KNOBS[k] == v and settings.SETTINGS.get(k) is not None, k
    if _torch():
        for name, a in REGISTRY.items():
            own = os.path.join(ROOT, "engine", a.package or "", "knobs.py")
            if a.package and os.path.isfile(own):
                assert os.path.relpath(own, ROOT) in a.manifest_of().modules, f"{name}: knobs.py not in its manifest"
    return f"{len(LEGACY_FAMILY_KNOBS)} legacy family knobs in the shared table, none new; {len(lib)} library knobs"


#: SRV-905, SRV-907: the conversation cache's capabilities (engine/models/adapter.py `Capabilities`) and the
#: family packages that set them. The shared caching code (engine/cache.py, server/app.py) takes their branches
#: only for these; every other family's caching is pinned byte for byte (tests/test_resident_pinned.py)
CACHE_CAPS = {"chat_first": {"hy4_flash"}, "head_mark": {"hy4_flash"}, "grid_only": {"cascade3", "lingsante", "muse_glimmer", "nemochonk"}}


def test_the_cache_capabilities_are_their_families():
    import ast
    from engine.models.adapter import Capabilities
    seen = {k: set() for k in CACHE_CAPS}
    for path in sorted(glob.glob(os.path.join(ROOT, "engine", "models", "*", "*.py"))):
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg in CACHE_CAPS and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                    seen[kw.arg].add(os.path.basename(os.path.dirname(path)))
    assert seen == CACHE_CAPS, f"the cache capabilities are set by {seen}, the table says {CACHE_CAPS}"
    off = Capabilities(caches=True, side_slots=True)
    assert not any(getattr(off, k) for k in CACHE_CAPS), "a cache capability is on by default"
    return f"{sorted(CACHE_CAPS)}: set by {sorted(set().union(*CACHE_CAPS.values()))} alone, off by default"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
