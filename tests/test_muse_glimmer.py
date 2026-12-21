"""Comprehensive CPU test suite for Muse Glimmer 1.5 (`muse_glimmer`) Phase B.

Covers:
  1. Checkpoint & assistant config contract against real `/tmp/muse_glimmer_15_tok/` metadata
  2. ModelOpt NVFP4 E2M1 RTNE ties, zero blocks, E4M3 clamp, MXFP8 vision dequant, EXL3 3-group + padded head cut
  3. Exact Muse norms: weightless FP32 `pow`, centered FP32 `rsqrt` (`1e-5` / `1e-8`), uncentered FP32 `pow` final norm
  4. Declarative `describe()` + `Runtime` parity: chunk (`T > W`), decode, verify+commit, moved branches, joint `B=2`,
     speculative SWA isolation, 1-based `wpos` empty sentinel, declarative `MuseTapOp` commit & restore invalidation
  5. DFlash-2 assistant: grouped causal conv lane isolation, 5-layer bidirectional+SWA backbone, CandidateSelector
     greedy & coupled sampling, `MuseDFlash2MTPTreeAdapter` (`run_packed`, `for_slot`)
  6. Tokenizer, multi-`self` `Reasoning`, `MuseThinkBudget`, channel isolation (`commentary`/`user` vs `tool`),
     OpenAI history normalization, `response_format` forwarding, and `atem_xml` end-to-end
  7. Vision tower: 1.5 `use_ij_pos_encoding=True` non-square bilinear grid, `<28px` / extreme aspect `smart_resize`,
     `reference_fp32` TF32 guard, `pixel_shuffle`, `ImageRows` `Span` integration in `Runtime`

Run: python tests/test_muse_glimmer.py
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.models.muse_glimmer.config import (  # noqa: E402
    MuseAssistantConfig,
    MuseGlimmerConfig,
    MuseVisionConfig,
    load_muse_assistant_config,
    load_muse_glimmer_config,
)
from engine.models.muse_glimmer.describe import (  # noqa: E402
    MuseHeadOp,
    describe,
    rms_norm_centered_rsqrt,
    rms_norm_pow_weightless,
    rms_norm_uncentered_pow,
)
from engine.models.muse_glimmer.dflash2_head import (  # noqa: E402
    MuseDFlash2Head,
    MuseDFlash2MTPTreeAdapter,
    TapSink,
    grouped_causal_conv,
    validate_tree_topology,
)
from engine.models.muse_glimmer.names import (  # noqa: E402
    LoadedMuseAssistant,
    LoadedMuseGlimmer,
    MuseNVFP4Weight,
    _quantize_e2m1_rtne,
    dequant_mxfp8_block32,
    quant_dequant_nvfp4_activations,
)
from engine.models.muse_glimmer.tokenizer import (  # noqa: E402
    EOM_TAG,
    EOT_TAG,
    MESSAGE_TAG,
    START_TAG,
    forced_close_for,
    load_tokenizer,
)
from engine.models.muse_glimmer.vision import (  # noqa: E402
    MuseGlimmerVisionTower,
    bilinear_pos_embed_lookup,
    pixel_shuffle,
    smart_resize,
)
from server.api.toolcall import parse_tool_calls, rewrite_native  # noqa: E402
from server.api.toolformats import get as get_tool_format  # noqa: E402
from server.stream import CLOSE_THINK, OPEN_THINK, Reasoning, split_full  # noqa: E402

REAL_TOK_DIR = os.environ.get("MUSE_GLIMMER_TOK_DIR", "/tmp/muse_glimmer_15_tok")


_E2M1_TO_CODE = {0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}


def _pack_nvfp4_rtne(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, K = w_f32.shape
    wf = w_f32.float()
    amax = float(wf.abs().max().item())
    s2 = torch.tensor(amax / 2688.0 if amax > 0 else 0.0, dtype=torch.float32)
    if amax == 0.0:
        return (torch.zeros(N, K // 2, dtype=torch.uint8),
                torch.zeros(N, K // 16, dtype=torch.uint8),
                s2)
    gs = 2688.0 / amax
    wb = wf.view(N, K // 16, 16)
    sf_fp8 = (wb.abs().amax(dim=-1) * (gs / 6.0)).clamp(0.0, 448.0).to(torch.float8_e4m3fn)
    sf_f32 = sf_fp8.float()
    nz = sf_f32 > 0
    safe = torch.where(nz, sf_f32, torch.ones_like(sf_f32))
    scaled = torch.where(nz.unsqueeze(-1), wb * (gs / safe.unsqueeze(-1)), torch.zeros_like(wb))
    q_val = _quantize_e2m1_rtne(scaled).view(N, K)
    sign = (torch.signbit(q_val).to(torch.uint8) << 3)
    mag = torch.zeros(N, K, dtype=torch.uint8)
    av = q_val.abs()
    for v, c in _E2M1_TO_CODE.items():
        mag = torch.where(av == v, torch.full_like(mag, c), mag)
    codes = sign | mag
    w_q = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return w_q, sf_fp8.view(torch.uint8).contiguous(), s2


def _make_nvfp4(w_f32: torch.Tensor, *, product: str = "w4a16", input_scale: float | None = None,
                out_fp32: bool = False) -> MuseNVFP4Weight:
    w_q, w_sf, w_s2 = _pack_nvfp4_rtne(w_f32)
    in_sc = None if input_scale is None else torch.tensor(float(input_scale), dtype=torch.float32)
    return MuseNVFP4Weight(w_q=w_q, w_sf=w_sf, w_s2=w_s2, input_scale=in_sc, product=product, out_fp32=out_fp32)


def _mini_cfg(num_layers: int = 4, hidden: int = 64, heads: int = 4, kv_heads: int = 2,
              head_dim: int = 16, inter: int = 128, vocab: int = 128, window: int = 4,
              with_vision: bool = False) -> MuseGlimmerConfig:
    ltypes = tuple("sliding_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(num_layers))
    thetas = tuple(500000.0 if t == "sliding_attention" else 0.0 for t in ltypes)
    vcfg = (
        MuseVisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            head_dim=8, patch_size=14, patch_temporal=2, merge_size=2,
            pos_emb_height=4, pos_emb_width=4, layer_types=("window_attention", "full_attention"),
            projector_hidden_size=48, out_hidden_size=hidden,
            image_token_id=vocab - 1, use_ij_pos_encoding=True, max_image_tokens=16,
        )
        if with_vision else None
    )
    return MuseGlimmerConfig(
        path="<mini>",
        model_type="muse_glimmer",
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=num_layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        sliding_window=window,
        qk_scale_factor=3.87,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
        tie_word_embeddings=False,
        layer_types=ltypes,
        layer_rope_theta=thetas,
        max_position_embeddings=1024,
        bos_token_id=1,
        eos_token_id=2,
        eos_token_ids=[2, 3],
        vision=vcfg,
    )


def _mini_loaded(cfg: MuseGlimmerConfig, *, seed: int = 7, use_nvfp4: bool = False) -> LoadedMuseGlimmer:
    g = torch.Generator().manual_seed(seed)
    H, I, V = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size
    qd, kvd = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim

    def lin_w(n: int, k: int, *, product: str = "w4a16", in_sc: float | None = None, out_fp32: bool = False):
        w = torch.randn(n, k, generator=g, dtype=torch.float32) * (0.5 / math.sqrt(k))
        if use_nvfp4:
            return _make_nvfp4(w, product=product, input_scale=in_sc, out_fp32=out_fp32)
        return w.to(torch.bfloat16)

    W: dict = {}
    W["embed_tokens"] = lin_w(V, H, product="w4a16")
    W["lm_head"] = lin_w(V, H, product="w4a16", out_fp32=True)
    W["norm.weight"] = (1.0 + 0.05 * torch.randn(H, generator=g)).to(torch.float32)
    for li in range(cfg.num_hidden_layers):
        lp = f"layers.{li}."
        sa = lp + "self_attn."
        ml = lp + "mlp."
        for nn in ("input_layernorm", "post_attention_layernorm",
                   "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            W[lp + nn + ".weight"] = (1.0 + 0.05 * torch.randn(H, generator=g)).to(torch.float32)
        W[sa + "qkv_gate"] = [
            lin_w(qd, H, product="w4a16"),
            lin_w(kvd, H, product="w4a16"),
            lin_w(kvd, H, product="w4a16"),
            lin_w(qd, H, product="w4a16"),
        ]
        W[sa + "o_proj"] = lin_w(H, qd, product="w4a16")
        W[ml + "gate_up"] = [
            lin_w(I, H, product="static_w4a4" if use_nvfp4 else "w4a16", in_sc=0.25 if use_nvfp4 else None),
            lin_w(I, H, product="static_w4a4" if use_nvfp4 else "w4a16", in_sc=0.25 if use_nvfp4 else None),
        ]
        W[ml + "down_proj"] = lin_w(H, I, product="static_w4a4" if use_nvfp4 else "w4a16",
                                   in_sc=0.25 if use_nvfp4 else None)
    return LoadedMuseGlimmer(W=W, cuts={}, notes="mini", has_vision=cfg.vision is not None, vision_path=None)


# ------------------------------------------------------------------ 1. Real checkpoint config
def test_muse_checkpoint_config():
    if not os.path.isfile(os.path.join(REAL_TOK_DIR, "config.json")):
        return "skipped (no local /tmp/muse_glimmer_15_tok)"
    cfg = load_muse_glimmer_config(REAL_TOK_DIR)
    assert cfg.vocab_size == 202048
    assert cfg.hidden_size == 6656
    assert cfg.intermediate_size == 19968
    assert cfg.num_hidden_layers == 52
    assert cfg.num_attention_heads == 32 and cfg.num_key_value_heads == 2 and cfg.head_dim == 128
    assert cfg.rms_norm_eps == 1e-5 and cfg.post_norm_eps == 1e-8
    assert cfg.sliding_window == 2048
    assert abs(cfg.qk_scale_factor - 3.87) < 1e-6
    assert abs(cfg.output_multiplier - 0.19611613513818404) < 1e-9
    assert abs(cfg.final_logit_softcapping - 20.0) < 1e-6
    assert tuple(cfg.eos_token_ids) == (200001, 200008), cfg.eos_token_ids
    assert 200007 not in cfg.eos_token_ids
    swa = sum(1 for i in range(52) if cfg.is_sliding(i))
    glo = sum(1 for i in range(52) if not cfg.is_sliding(i))
    assert swa == 39 and glo == 13
    assert cfg.rope_theta_of(0) == 500000.0 and cfg.rope_theta_of(3) == 0.0
    assert cfg.vision is not None and cfg.vision.use_ij_pos_encoding is True
    assert cfg.vision.num_hidden_layers == 50 and cfg.vision.hidden_size == 1536

    asst_dir = os.path.join(REAL_TOK_DIR, "assistant")
    if not os.path.isfile(os.path.join(asst_dir, "config.json")):
        asst_dir = REAL_TOK_DIR.rstrip("/") + "-assistant"
    acfg = load_muse_assistant_config(asst_dir)
    assert acfg.num_hidden_layers == 5
    assert acfg.rms_norm_eps == 1e-5
    assert acfg.conv_kernel_size == 2 and acfg.conv_group_size == 16
    assert acfg.block_size == 16 and acfg.mask_token_id == 201818
    assert acfg.target_layer_ids == (1, 13, 25, 37, 49)
    assert acfg.selector_rank == 256 and acfg.selector_top_k == 16
    return "52L target (39 SWA + 13 NoPE) + 5L DFlash-2 assistant configs verified"


# ------------------------------------------------------------------ 2. Quantization & EXL3 padded head
def test_muse_quantization_nvfp4_mxfp8_and_padded_head():
    # Exact RTNE E2M1 ties-to-even values:
    #   0.25->0.0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0, 5.0->4.0
    vals = torch.tensor([[6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
                          -6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0]], dtype=torch.float32)
    expected = [6.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0,
                -6.0, 0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0]
    assert _quantize_e2m1_rtne(vals)[0].tolist() == expected
    # Also verify exact activation static_w4a4 round-trip with input_scale = 1/448 -> gs = 448, sf = 448!
    act_q = quant_dequant_nvfp4_activations(vals, input_scale=1.0 / 448.0)[0].tolist()
    assert act_q == expected, f"Activation RTNE mismatch: {act_q} != {expected}"

    # Zero block safety (zero NaNs)
    zeros = torch.zeros(2, 32, dtype=torch.float32)
    zq, zsf, zs2 = _pack_nvfp4_rtne(zeros)
    zw = MuseNVFP4Weight(zq, zsf, zs2, product="w4a16")
    assert torch.equal(zw.dequant(dtype=torch.float32), zeros)
    assert torch.equal(quant_dequant_nvfp4_activations(zeros, input_scale=0.1), zeros)
    assert torch.equal(quant_dequant_nvfp4_activations(zeros, input_scale=None), zeros)

    # static_w4a4 vs w4a16 and lookup_rows exactness
    g = torch.Generator().manual_seed(11)
    w = torch.randn(32, 64, generator=g) * 0.5
    nw_st = _make_nvfp4(w, product="static_w4a4", input_scale=0.1)
    nw_16 = _make_nvfp4(w, product="w4a16")
    x = torch.randn(4, 64, generator=g).to(torch.bfloat16)
    y_st = nw_st.matmul_ref(x, mode="static_w4a4")
    y_16 = nw_16.matmul_ref(x, mode="w4a16")
    assert torch.isfinite(y_st).all() and torch.isfinite(y_16).all()
    rel_err = (y_st.float() - y_16.float()).norm() / y_16.float().norm().clamp(min=1e-6)
    assert rel_err < 0.20, rel_err
    # Row lookup exact match against dequant
    rows_idx = torch.tensor([3, 0, 17, 3])
    assert torch.equal(nw_16.lookup_rows(rows_idx, out_dtype=torch.bfloat16), nw_16.dequant(torch.bfloat16)[rows_idx])

    # MXFP8 E8M0 dequant exactness: scale=2^(128-127)=2.0 on block 0, 2^(126-127)=0.5 on block 1
    raw_f = torch.ones(1, 64, dtype=torch.float8_e4m3fn)
    sc_e8m0 = torch.tensor([[128, 126]], dtype=torch.uint8)
    mx = dequant_mxfp8_block32(raw_f, sc_e8m0, out_dtype=torch.float32)
    assert torch.allclose(mx[0, :32], torch.full((32,), 2.0))
    assert torch.allclose(mx[0, 32:], torch.full((32,), 0.5))

    # Padded head poison test: physical N = 128 + 64 = 192 with +1e9 in columns [128:]
    w_pad = torch.randn(192, 64, generator=g, dtype=torch.bfloat16) * 0.05
    w_pad[128:, :] = 1e4  # malicious padded columns
    from engine.methods.formats.bf16_rows import row_invariant_bf16
    head = MuseHeadOp(w_pad, (row_invariant_bf16(torch.device("cpu"), 32),),
                      vocab_size=128, output_multiplier=0.0625, softcap=30.0)
    step = head.bind("block", torch.device("cpu"), 32)[0]
    n_in = torch.randn(3, 64, generator=g, dtype=torch.bfloat16)
    lg = step(None, n_in)
    assert lg.shape == (3, 128) and lg.dtype == torch.float32
    ref_lg = 30.0 * torch.tanh((F.linear(n_in.float(), w_pad[:128].float()) * 0.0625) / 30.0)
    assert torch.allclose(lg, ref_lg, atol=2e-2), (lg - ref_lg).abs().max()
    assert lg.abs().max() <= 30.0
    return "NVFP4 RTNE, zero blocks, MXFP8 E8M0, and padded head poison guard verified"


# ------------------------------------------------------------------ 3. Exact norms
def test_muse_norms():
    g = torch.Generator().manual_seed(23)
    x = torch.randn(5, 64, generator=g, dtype=torch.bfloat16) * 3.0
    # Weightless pow
    y_w = rms_norm_pow_weightless(x, 1e-5)
    xf = x.float()
    ref_w = (xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + 1e-5, -0.5)).to(torch.bfloat16)
    assert torch.equal(y_w, ref_w)

    # Centered rsqrt (w stored as 1+raw) vs uncentered pow (w stored raw)
    w_raw = torch.zeros(64, dtype=torch.float32)  # raw=0 -> centered=1, uncentered=0!
    y_c = rms_norm_centered_rsqrt(x, 1.0 + w_raw, 1e-5)
    y_u = rms_norm_uncentered_pow(x, w_raw, 1e-5)
    assert torch.allclose(y_c.float(), y_w.float(), atol=1e-2)
    assert torch.equal(y_u, torch.zeros_like(x))

    # Post-norm eps=1e-8 vs pre-norm eps=1e-5 on near-zero inputs
    tiny = torch.full((1, 64), 1e-3, dtype=torch.bfloat16)
    w1 = torch.ones(64, dtype=torch.float32)
    a = rms_norm_centered_rsqrt(tiny, w1, 1e-5)
    b = rms_norm_centered_rsqrt(tiny, w1, 1e-8)
    assert not torch.equal(a, b)
    return "pow weightless, centered rsqrt (1e-5 vs 1e-8), and uncentered pow verified"


# ------------------------------------------------------------------ 4. Runtime parity, SWA isolation, TapSink commit
def test_muse_runtime_swa_global_and_taps():
    for use_nvfp4 in (False, True):
        cfg = _mini_cfg(num_layers=4, hidden=64, heads=4, kv_heads=2, head_dim=16, inter=128, vocab=128, window=4)
        loaded = _mini_loaded(cfg, seed=101 if not use_nvfp4 else 202, use_nvfp4=use_nvfp4)
        model = describe(cfg, loaded, device="cpu", max_len=64, tap_layers=(0, 2, 3))
        rt = Runtime(model, "cpu", max_len=64)

        prompt = [5, 11, 23, 37, 41, 53, 67, 79, 83]  # len=9 > window=4!
        # A. Cold single-chunk prefill (T=9 > W=4) vs 1-by-1 decode from pos 0
        st_chunk = rt.new_state(64)
        st_chunk.tap_sink = TapSink(3, 64, cap=16, device="cpu", dtype=torch.bfloat16)
        lg_chunk = rt.prompt(st_chunk, prompt, head="all")

        st_dec = rt.new_state(64)
        st_dec.tap_sink = TapSink(3, 64, cap=16, device="cpu", dtype=torch.bfloat16)
        dec_lgs = []
        for t in prompt:
            rb = rt.decode(t, st_dec)
            st_dec.length += 1
            dec_lgs.append(rb["logits"][:1].clone())
        lg_dec = torch.cat(dec_lgs, dim=0)
        assert torch.allclose(lg_chunk, lg_dec, atol=2e-2, rtol=1e-2), (use_nvfp4, (lg_chunk - lg_dec).abs().max())
        assert st_chunk.tap_sink.valid_to == len(prompt) and st_dec.tap_sink.valid_to == len(prompt)
        taps_chunk = st_chunk.tap_sink.gather_range(0, len(prompt)).float()
        taps_dec = st_dec.tap_sink.gather_range(0, len(prompt)).float()
        assert taps_chunk.abs().max() > 1e-2 and taps_dec.abs().max() > 1e-2, "TapSink recorded zeros!"
        assert torch.allclose(taps_chunk, taps_dec, atol=2e-2)

        # B. Speculative verify isolation: verify WITHOUT commit MUST NOT alter SWA ring!
        k0_before = st_dec["k.0"].clone()
        v0_before = st_dec["v.0"].clone()
        wp0_before = st_dec["wpos.0"].clone()
        taps_before = st_dec.tap_sink.ring.clone()

        tree_toks = [12, 13, 14, 15, 16, 17]
        tree_parents = [-1, 0, 0, 1, 2, 4]  # two branches: [0,1,3] and [0,2,4,5]
        rb_tree = rt.verify(tree_toks, tree_parents, st_dec)
        assert torch.equal(st_dec["k.0"], k0_before)
        assert torch.equal(st_dec["v.0"], v0_before)
        assert torch.equal(st_dec["wpos.0"], wp0_before)
        assert torch.equal(st_dec.tap_sink.ring, taps_before)

        # C. Commit moved branch [0, 2, 4, 5] -> tokens [12, 14, 16, 17] and compare vs serial decode!
        path = [0, 2, 4, 5]
        chosen_toks = [tree_toks[i] for i in path]
        rt.commit(st_dec, path)
        assert st_dec.length == len(prompt) + len(path)
        assert st_dec.tap_sink.valid_to == st_dec.length

        # Replay serial decode on st_chunk for exact bit-equality check
        serial_lgs = []
        for t in chosen_toks:
            rb = rt.decode(t, st_chunk)
            st_chunk.length += 1
            serial_lgs.append(rb["logits"][:1].clone())
        serial_lgs = torch.cat(serial_lgs, dim=0)
        tree_branch_lgs = rb_tree["logits"][path]
        assert torch.allclose(tree_branch_lgs, serial_lgs, atol=2e-2), (tree_branch_lgs - serial_lgs).abs().max()

        # Next decode step after moved-branch commit must match serial decode too (tests committed SWA + global KV!)
        rb_after_tree = rt.decode(99, st_dec)
        rb_after_ser = rt.decode(99, st_chunk)
        assert torch.allclose(rb_after_tree["logits"], rb_after_ser["logits"], atol=2e-2), \
            (rb_after_tree["logits"] - rb_after_ser["logits"]).abs().max()
        assert torch.allclose(
            st_dec.tap_sink.gather_range(len(prompt), len(prompt) + len(path)).float(),
            st_chunk.tap_sink.gather_range(len(prompt), len(prompt) + len(path)).float(),
            atol=2e-2,
        )

        # D. Joint multi-lane verify_multi (B=2) matches lone verify bit-for-bit!
        st_b0, st_b1 = rt.new_state(64), rt.new_state(64)
        rt.prompt(st_b0, [1, 2, 3, 4, 5], head="last")
        rt.prompt(st_b1, [7, 8, 9], head="last")
        rb_lone0 = rt.verify([10, 11, 12], [-1, 0, 1], st_b0)
        lg_lone0 = rb_lone0["logits"].clone()
        rb_lone1 = rt.verify([20, 21], [-1, 0], st_b1)
        lg_lone1 = rb_lone1["logits"].clone()
        rbs_joint = rt.verify_multi([([10, 11, 12], [-1, 0, 1], st_b0), ([20, 21], [-1, 0], st_b1)])
        assert torch.allclose(rbs_joint[0]["logits"], lg_lone0, atol=1e-4)
        assert torch.allclose(rbs_joint[1]["logits"], lg_lone1, atol=1e-4)

        # E. Reset clears 1-based wpos cleanly
        st_dec.reset_inplace()
        assert st_dec.length == 0 and int(st_dec["wpos.0"].abs().sum()) == 0
    return "BF16 & NVFP4 Runtime parity (chunk>W, decode, moved tree commit, SWA isolation, joint B=2, TapSink) verified"


# ------------------------------------------------------------------ 5. DFlash-2 assistant
def test_muse_dflash2_conv_head_and_selector():
    # Exact grouped causal conv lane isolation: changing lane 0 must NEVER affect lane 1 slot 0!
    g = torch.Generator().manual_seed(31)
    B, BLK, H, G = 2, 16, 64, 16
    x = torch.randn(B * BLK, H, generator=g, dtype=torch.bfloat16)
    dyn = torch.randn(B * BLK, 2, H // G, generator=g, dtype=torch.bfloat16)
    base = torch.randn(2, H, generator=g, dtype=torch.float32)
    y1 = grouped_causal_conv(x, dyn, base, block_size=BLK, group_size=G, taps=2)
    x2 = x.clone()
    x2[:BLK] *= 7.0
    y2 = grouped_causal_conv(x2, dyn, base, block_size=BLK, group_size=G, taps=2)
    assert torch.equal(y1[BLK:], y2[BLK:]), "Cross-lane conv bleed detected!"

    # Topology guard
    validate_tree_topology(block_size=16, slots=15, parents=list(range(15)), top_k=16)

    # Mini 5-layer MuseDFlash2Head (NVFP4 W4A16) + CandidateSelector greedy & sampled + MTPTreeAdapter
    acfg = MuseAssistantConfig(
        path="<mini_asst>", vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        rms_norm_eps=1e-5, rope_theta=500000.0, sliding_window=32, block_size=16,
        mask_token_id=127, conv_kernel_size=2, conv_group_size=16,
        target_layer_ids=(0, 1, 2, 3, 4), selector_rank=16, selector_top_k=16,
    )
    H, I, V, K_num = acfg.hidden_size, acfg.intermediate_size, acfg.vocab_size, acfg.hidden_size // acfg.conv_group_size
    qd, kvd = acfg.num_attention_heads * acfg.head_dim, acfg.num_key_value_heads * acfg.head_dim
    AW: dict = {
        "fc": _make_nvfp4(torch.randn(H, 5 * H, generator=g) * 0.05, product="w4a16"),
        "hidden_norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "candidate_selector.hidden_projection.weight": torch.randn(acfg.selector_rank, H, generator=g, dtype=torch.bfloat16) * 0.05,
        "candidate_selector.predecessor_codebook": torch.randn(V, acfg.selector_rank, generator=g, dtype=torch.bfloat16) * 0.05,
        "candidate_selector.successor_codebook": torch.randn(V, acfg.selector_rank, generator=g, dtype=torch.bfloat16) * 0.05,
    }
    for li in range(5):
        lp = f"layers.{li}."
        sa, ml = lp + "self_attn.", lp + "mlp."
        AW[lp + "input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        AW[lp + "post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        AW[sa + "q_norm.weight"] = torch.ones(acfg.head_dim, dtype=torch.bfloat16)
        AW[sa + "k_norm.weight"] = torch.ones(acfg.head_dim, dtype=torch.bfloat16)
        for cn in ("attention_conv", "mlp_conv"):
            AW[lp + f"{cn}.base_kernel"] = torch.randn(2, 2, H, generator=g, dtype=torch.bfloat16) * 0.1
            AW[lp + f"{cn}.kernel_projection.weight"] = torch.randn(4 * K_num, H, generator=g, dtype=torch.bfloat16) * 0.05
        AW[sa + "q_proj"] = _make_nvfp4(torch.randn(qd, H, generator=g) * 0.05, product="w4a16")
        AW[sa + "kv_proj"] = _make_nvfp4(torch.randn(2 * kvd, H, generator=g) * 0.05, product="w4a16")
        AW[sa + "o_proj"] = _make_nvfp4(torch.randn(H, qd, generator=g) * 0.05, product="w4a16")
        AW[ml + "gate_up"] = _make_nvfp4(torch.randn(2 * I, H, generator=g) * 0.05, product="w4a16")
        AW[ml + "down_proj"] = _make_nvfp4(torch.randn(H, I, generator=g) * 0.05, product="w4a16")

    emb = _make_nvfp4(torch.randn(V, H, generator=g) * 0.1, product="w4a16")
    lmh = _make_nvfp4(torch.randn(V, H, generator=g) * 0.1, product="w4a16", out_fp32=True)
    dhead = MuseDFlash2Head(LoadedMuseAssistant(cfg=acfg, W=AW, notes="mini"), emb, lmh, device="cpu", dtype=torch.bfloat16)

    sink0 = TapSink(5, H, cap=64, device="cpu", dtype=torch.bfloat16)
    sink1 = TapSink(5, H, cap=64, device="cpu", dtype=torch.bfloat16)
    for ti in range(5):
        sink0.record_chunk(ti, 0, torch.randn(10, H, generator=g, dtype=torch.bfloat16))
        sink1.record_chunk(ti, 0, torch.randn(7, H, generator=g, dtype=torch.bfloat16))
    st0, st1 = dhead.make_lane_state(), dhead.make_lane_state()
    assert dhead.feed_context(st0, sink0, target_len=10)
    assert dhead.feed_context(st1, sink1, target_len=7)

    # Restore invalidation test + prefix-cache fresh-suffix recovery test
    sink0.on_target_restore(5)
    assert not dhead.feed_context(st0, sink0, target_len=10)
    assert dhead.feed_context(st0, sink0, target_len=5)
    # Simulate prefix cache restore at pos=16 (outside ring) followed by fresh prefill of [16, 20)
    sink0.on_target_restore(16)
    for ti in range(5):
        sink0.record_chunk(ti, 16, torch.randn(4, H, generator=g, dtype=torch.bfloat16))
    assert dhead.feed_context(st0, sink0, target_len=20)
    assert st0.ctx_floor == 16 and st0.ctx_len == 20
    # Restore back to pos=5 for subsequent packed proposal test
    sink0.reset()
    for ti in range(5):
        sink0.record_chunk(ti, 0, torch.randn(5, H, generator=g, dtype=torch.bfloat16))
    assert dhead.feed_context(st0, sink0, target_len=5) and st0.ctx_floor == 0

    # Packed greedy vs sampled proposals
    anchors = torch.tensor([5, 9], dtype=torch.long)
    toks_g, cands_g, q_g = dhead.propose_chains([st0, st1], anchors, [5, 7], slots=15)
    assert toks_g.shape == (2, 15) and cands_g.shape == (2, 15, 16) and q_g.shape == (2, 15, 16)
    assert torch.allclose(q_g.sum(dim=-1), torch.ones(2, 15))
    # Sampled walk with deterministic uniforms
    toks_s, _, q_s = dhead.propose_chains(
        [st0, st1], anchors, [5, 7], slots=15,
        greedy_mask=torch.tensor([False, False]),
        temperatures=torch.tensor([0.8, 1.2]),
        uniforms=torch.full((2, 15), 0.5),
    )
    assert toks_s.shape == (2, 15) and torch.allclose(q_s.sum(dim=-1), torch.ones(2, 15), atol=1e-5)

    # Adapter `launch` / `read` / `for_slot` / `run_packed`
    fake_srv0 = type("FakeSrv", (), {"st": type("S", (), {"tap_sink": sink0})(), "restart": lambda self: None, "heads": {}})()
    fake_srv1 = type("FakeSrv", (), {"st": type("S", (), {"tap_sink": sink1})(), "restart": lambda self: None, "heads": {}})()
    ad0 = MuseDFlash2MTPTreeAdapter(dhead, fake_srv0)
    ad1 = ad0.for_slot(fake_srv1)
    ad0._pend = (5, 5)
    ad1._pend = (9, 7)
    MuseDFlash2MTPTreeAdapter.run_packed([ad0, ad1])
    t0_out, p0_out = ad0.read()
    t1_out, p1_out = ad1.read()
    assert len(t0_out) == 15 and len(t1_out) == 15 and len(p0_out) == 15 and len(p1_out) == 15

    # EXL3Block dispatch in _linear_w4a16 (shared EXL3 lm_head with padded vocab)
    from engine.models.muse_glimmer.dflash2_head import _linear_w4a16
    from tools.exl3_linear import EXL3Block, reference_matmul
    trellis = torch.randint(-32768, 32767, (128 // 16, 256 // 16, 16 * 4), generator=g, dtype=torch.int16)
    suh = torch.ones((1, 128), dtype=torch.float16)
    svh = torch.ones((256,), dtype=torch.float16)
    blk = EXL3Block(trellis, suh, svh, out_fp32=True)
    x_e = torch.randn(3, 128, generator=g, dtype=torch.bfloat16)
    y_e = _linear_w4a16(x_e, blk, out_fp32=True)
    assert y_e.dtype == torch.float32 and y_e.shape == (3, 256)
    assert torch.equal(y_e, reference_matmul(x_e, blk))
    return "DFlash-2 conv isolation, 5L NVFP4 backbone, EXL3 head dispatch, selector greedy/sampled, and MTPTreeAdapter verified"


# ------------------------------------------------------------------ 6. Real tokenizer, multi-self, ThinkBudget, channel isolation
def test_muse_tokenizer_channels_and_think_budget():
    if not os.path.isfile(os.path.join(REAL_TOK_DIR, "tokenizer.json")):
        return "skipped (no local /tmp/muse_glimmer_15_tok)"
    tok = load_tokenizer(REAL_TOK_DIR)

    # Multi-channel assistant sequence with TWO `to=self` blocks + literal ATEM in commentary & user + real ATEM in tool!
    fake_atem = '<atem:function_calls>\n<atem:invoke name="fake_tool">\n<atem:parameter name="x">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
    real_atem = '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">  Berlin \n</atem:parameter>\n<atem:parameter name="unit">celsius</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
    raw_gen = (
        f" to=self{MESSAGE_TAG}First thought.{EOM_TAG}"
        f"{START_TAG}assistant to=commentary{MESSAGE_TAG}Literal commentary {fake_atem} done.{EOM_TAG}"
        f"{START_TAG}assistant to=get_weather{MESSAGE_TAG}{real_atem}{EOM_TAG}"
        f"{START_TAG}assistant to=self{MESSAGE_TAG}Second thought!{EOM_TAG}"
        f"{START_TAG}assistant to=user{MESSAGE_TAG}Answer with literal {fake_atem} end.{EOT_TAG}"
    )
    gen_ids = tok._tok.encode(raw_gen, add_special_tokens=False)

    # 1-token-at-a-time streaming vs batch parity
    det_s = tok.make_detokenizer(skip_special_tokens=True, in_think=False)
    streamed = "".join(det_s.push(gen_ids[:i + 1]) for i in range(len(gen_ids))) + det_s.flush(gen_ids)
    batched = tok.make_detokenizer(skip_special_tokens=True, in_think=False).flush(gen_ids)
    assert streamed == batched, (streamed, batched)
    assert f"{OPEN_THINK}First thought.{CLOSE_THINK}" in streamed
    assert f"{OPEN_THINK}Second thought!{CLOSE_THINK}" in streamed

    # Channel isolation via push_channels / flush_channels
    det_c = tok.make_detokenizer(skip_special_tokens=True, in_think=False)
    ch_all: list[tuple[str, str]] = []
    for i in range(len(gen_ids)):
        ch_all.extend(det_c.push_channels(gen_ids[:i + 1]))
    ch_all.extend(det_c.flush_channels(gen_ids))
    # Merge adjacent same-kind chunks
    merged: list[tuple[str, str]] = []
    for k, s in ch_all:
        if merged and merged[-1][0] == k:
            merged[-1] = (k, merged[-1][1] + s)
        else:
            merged.append((k, s))
    assert [k for k, _ in merged] == ["think", "plain", "tool", "think", "plain"], merged
    # Only the "tool" channel goes to ATEM parser -> exact 1 call (`get_weather`), preserving raw whitespace!
    fmt = get_tool_format("atem_xml")
    parsed_calls = []
    for k, s in merged:
        if k == "tool":
            _, cs = parse_tool_calls(rewrite_native(s, fmt, eos=True), eos=True)
            parsed_calls.extend(cs)
    assert len(parsed_calls) == 1 and parsed_calls[0]["function"]["name"] == "get_weather", parsed_calls
    args = json.loads(parsed_calls[0]["function"]["arguments"])
    assert args["city"] == "  Berlin \n" and args["unit"] == "celsius", args

    # Unframed `<atem:function_calls>` from token 0 (as enforced by `tool_choice="required"` / named grammar)
    # MUST route to `"tool"` channel so ATEM parser emits structured tool_calls!
    unframed_ids = tok._tok.encode("\n" + real_atem + EOM_TAG, add_special_tokens=False)
    det_u = tok.make_detokenizer(skip_special_tokens=True, in_think=False)
    u_ch: list[tuple[str, str]] = []
    for i in range(len(unframed_ids)):
        u_ch.extend(det_u.push_channels(unframed_ids[:i + 1]))
    u_ch.extend(det_u.flush_channels(unframed_ids))
    u_tool = "".join(s for k, s in u_ch if k == "tool")
    assert all(k == "tool" for k, _ in u_ch) and u_tool, u_ch
    _, u_calls = parse_tool_calls(rewrite_native(u_tool, fmt, eos=True), eos=True)
    assert len(u_calls) == 1 and u_calls[0]["function"]["name"] == "get_weather", u_calls

    # Multi-block Reasoning split (`multi=True`) across all 3 formats
    for rfmt in ("tags", "reasoning_content", "both"):
        r = Reasoning(rfmt, in_think=False, self_open=True, multi=True)
        out_r = []
        for ch_char in streamed:
            out_r.extend(r.push(ch_char))
        out_r.extend(r.finish())
        c_full, r_full = split_full(streamed, rfmt, in_think=False, self_open=True, multi=True)
        c_str = "".join(s for f, s in out_r if f != "reasoning")
        r_str = "".join(s for f, s in out_r if f == "reasoning") or None
        assert c_str == c_full and r_str == r_full, (rfmt, (c_str, c_full), (r_str, r_full))
        if rfmt == "reasoning_content":
            assert r_full == "First thought.Second thought!", r_full
            assert "First thought." not in c_full and "Second thought!" not in c_full

    # Multi-`self` MuseThinkBudget cumulative counting across both `to=self` blocks
    prompt_txt = tok.apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False, add_generation_prompt=True, current_date="2026-12-18",
    )
    p_ids = tok._tok.encode(prompt_txt, add_special_tokens=False)
    t1_len = len(tok._tok.encode("First thought.", add_special_tokens=False))
    tb = tok.make_think_budget(budget=t1_len + 2)
    tb.start(p_ids)
    # Cut point must fall inside the SECOND `to=self` block!
    cut_i = tb.cut(gen_ids)
    assert cut_i is not None and cut_i > t1_len + 4, (cut_i, t1_len)
    tb.observe(gen_ids[:cut_i])
    assert tb.hit and tb.n == t1_len + 2, (tb.hit, tb.n, t1_len + 2)

    # Exact `count_reasoning_tokens` across multi-`self` spans AND zero on user-only output!
    t2_len = len(tok._tok.encode("Second thought!", add_special_tokens=False))
    assert tok.count_reasoning_tokens(gen_ids, prompt_ids=p_ids) == t1_len + t2_len
    assert tok.count_reasoning_tokens(gen_ids) == t1_len + t2_len
    user_only_ids = tok._tok.encode(f" to=user{MESSAGE_TAG}Plain answer.{EOT_TAG}", add_special_tokens=False)
    assert tok.count_reasoning_tokens(user_only_ids, prompt_ids=p_ids) == 0
    assert forced_close_for("get_weather") == f"{EOM_TAG}{START_TAG}assistant to=get_weather{MESSAGE_TAG}"
    assert forced_close_for(None) == f"{EOM_TAG}{START_TAG}assistant to=user{MESSAGE_TAG}"

    # OpenAI history normalization + response_format forwarding + deterministic date
    hist = [
        {"role": "user", "content": "Weather in Berlin?"},
        {"role": "assistant", "content": "Checking.", "reasoning_content": "Need tool.",
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "get_weather", "arguments": '{"city": "Berlin"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "20C"},
    ]
    rf = {"type": "json_schema", "json_schema": {"name": "ans", "schema": {"type": "object", "properties": {"c": {"type": "integer"}}}}}
    rendered = tok.apply_chat_template(
        hist, tokenize=False, add_generation_prompt=True,
        reasoning_effort="low", current_date="2026-12-18", response_format=rf,
    )
    assert "Current date: 2026-12-18." in rendered
    assert "Reasoning strength: 8." in rendered
    assert "must adhere to the following json schema" in rendered
    assert '<tool_output name="get_weather">' in rendered
    assert rendered.endswith("<|start|>assistant")
    return "Real 202,048-vocab tokenizer, multi-self Reasoning/ThinkBudget, channel isolation, and history round-trip verified"


# ------------------------------------------------------------------ 7. Vision 1.5
def test_muse_vision_15_and_image_rows():
    # Non-square bilinear pos embed: Muse 1.5 (use_ij_pos_encoding=True) MUST match exact zero-padded F.grid_sample
    # and MUST differ from 1.0 (use_ij_pos_encoding=False)!
    grid = torch.tensor([[1, 4, 8]], dtype=torch.long)  # non-square H=4 != W=8
    idx_15, w_15 = bilinear_pos_embed_lookup(grid, 4, use_ij_pos_encoding=True)
    idx_10, w_10 = bilinear_pos_embed_lookup(grid, 4, use_ij_pos_encoding=False)
    assert idx_15.shape == (4, 32) and w_15.shape == (4, 32)
    # Zero-padded bilinear interpolation: border pixels sum in (0, 1], interior pixels sum to exact 1.0!
    wsum = w_15.sum(dim=0).view(4, 8)
    assert (wsum > 0).all() and (wsum <= 1.0 + 1e-6).all()
    assert torch.allclose(wsum[1:3, 1:7], torch.ones(2, 6), atol=1e-6)
    # Exact match vs PyTorch F.grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False)
    pos_tbl = torch.randn(16, 12, generator=torch.Generator().manual_seed(5))
    got_pos = (pos_tbl[idx_15] * w_15[:, :, None]).sum(dim=0)
    # grid_sample expects [1, C, H_in, W_in] and normalized grid in [-1, 1] with (x=w, y=h)
    ref_tbl = pos_tbl.view(4, 4, 12).permute(2, 0, 1).unsqueeze(0)
    ref_pos = F.interpolate(ref_tbl, size=(4, 8), mode="bilinear", align_corners=False)
    # Compare interior against align_corners=False (border differs only in zero vs clamp; check exact zero-pad grid_sample!)
    hy = (torch.arange(4, dtype=torch.float32) + 0.5) * (2.0 / 4.0) - 1.0
    wx = (torch.arange(8, dtype=torch.float32) + 0.5) * (2.0 / 8.0) - 1.0
    gy, gx = torch.meshgrid(hy, wx, indexing="ij")
    gs_grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
    ref_zp = F.grid_sample(ref_tbl, gs_grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0).reshape(32, 12)
    assert torch.allclose(got_pos, ref_zp, atol=1e-5), (got_pos - ref_zp).abs().max()
    assert not torch.equal(idx_15, idx_10), "1.5 (ij) and 1.0 (xy) grids should differ on non-square image!"

    # smart_resize edge cases (< 28px and extreme aspect ratio)
    rh1, rw1 = smart_resize(10, 12, factor=28, max_tokens=16)
    assert rh1 >= 28 and rw1 >= 28 and rh1 % 28 == 0 and rw1 % 28 == 0
    rh2, rw2 = smart_resize(10, 2000, factor=28, max_tokens=16)
    assert rh2 % 28 == 0 and rw2 % 28 == 0 and (rh2 // 28) * (rw2 // 28) <= 16

    # Mini vision tower + ImageRows integration in Runtime
    cfg = _mini_cfg(num_layers=2, hidden=64, heads=4, kv_heads=2, head_dim=16, inter=128, vocab=128, window=8,
                    with_vision=True)
    vc = cfg.vision
    assert vc is not None
    g = torch.Generator().manual_seed(77)
    patch_dim = vc.patch_dim
    raw_v: dict[str, torch.Tensor] = {
        "model.vision_tower.patch_embedder.patch_embedding.weight": torch.randn(vc.hidden_size, patch_dim, generator=g) * 0.05,
        "model.vision_tower.patch_embedder.position_embedding_table.weight": torch.randn(vc.pos_emb_height * vc.pos_emb_width, vc.hidden_size, generator=g) * 0.05,
        "model.vision_tower.ln_pre.weight": torch.ones(vc.hidden_size),
        "model.vision_tower.ln_pre.bias": torch.zeros(vc.hidden_size),
        "model.vision_tower.ln_post.weight": torch.ones(vc.hidden_size),
        "model.vision_tower.ln_post.bias": torch.zeros(vc.hidden_size),
        "model.vision_adapter.fc1.weight": torch.randn(vc.projector_hidden_size, vc.hidden_size * 4, generator=g) * 0.05,
        "model.vision_adapter.fc1.bias": torch.zeros(vc.projector_hidden_size),
        "model.vision_adapter.fc2.weight": torch.randn(vc.projector_hidden_size, vc.projector_hidden_size, generator=g) * 0.05,
        "model.vision_adapter.fc2.bias": torch.zeros(vc.projector_hidden_size),
        "model.vision_projection.weight": torch.randn(vc.out_hidden_size, vc.projector_hidden_size, generator=g) * 0.05,
        "model.vision_projection.bias": torch.zeros(vc.out_hidden_size),
    }
    for li in range(vc.num_hidden_layers):
        p = f"model.vision_tower.layers.{li}"
        raw_v[f"{p}.norm1.weight"] = torch.ones(vc.hidden_size)
        raw_v[f"{p}.norm1.bias"] = torch.zeros(vc.hidden_size)
        raw_v[f"{p}.norm2.weight"] = torch.ones(vc.hidden_size)
        raw_v[f"{p}.norm2.bias"] = torch.zeros(vc.hidden_size)
        for proj in ("q_proj", "k_proj", "v_proj", "proj"):
            raw_v[f"{p}.attn.{proj}.weight"] = torch.randn(vc.hidden_size, vc.hidden_size, generator=g) * 0.05
            raw_v[f"{p}.attn.{proj}.bias"] = torch.zeros(vc.hidden_size)
        raw_v[f"{p}.mlp.fc1.weight"] = torch.randn(vc.intermediate_size, vc.hidden_size, generator=g) * 0.05
        raw_v[f"{p}.mlp.fc1.bias"] = torch.zeros(vc.intermediate_size)
        raw_v[f"{p}.mlp.fc2.weight"] = torch.randn(vc.hidden_size, vc.intermediate_size, generator=g) * 0.05
        raw_v[f"{p}.mlp.fc2.bias"] = torch.zeros(vc.hidden_size)

    tower = MuseGlimmerVisionTower(vc, raw_v, rms_norm_eps=cfg.rms_norm_eps, device="cpu", mode="reference_fp32")
    from PIL import Image
    im = Image.fromarray(np.random.default_rng(5).integers(0, 255, size=(56, 84, 3), dtype=np.uint8))
    ids_in = [5, vc.image_token_id, 9]
    full_ids, mm_ctx = tower.context(ids_in, [im])
    assert len(mm_ctx.spans) == 1 and mm_ctx.spans[0].start == 1
    n_img = mm_ctx.spans[0].n
    assert n_img == (56 // 28) * (84 // 28)  # 2 * 3 = 6 merged tokens!
    assert len(full_ids) == 2 + n_img and mm_ctx.n == len(full_ids)
    assert mm_ctx.embeds(0).shape == (n_img, cfg.hidden_size)

    # Verify pixel_shuffle shape preservation
    ps = pixel_shuffle(torch.randn(24, vc.hidden_size), torch.tensor([[1, 4, 6]]), merge_size=2)
    assert ps.shape == (6, vc.hidden_size * 4)

    # Verify declarative ImageRows splices vision embeddings into Runtime prompt pass using real full_ids!
    loaded = _mini_loaded(cfg, seed=88)
    model = describe(cfg, loaded, device="cpu", max_len=64)
    rt = Runtime(model, "cpu", max_len=64)
    st_img = rt.new_state(64)
    st_img.mm = mm_ctx
    lg_img = rt.prompt(st_img, full_ids, head="last")
    st_txt = rt.new_state(64)
    lg_txt = rt.prompt(st_txt, full_ids, head="last")
    assert not torch.allclose(lg_img, lg_txt, atol=1e-4), "ImageRows did not affect logits!"
    assert len(mm_ctx.key_ids) == len(full_ids) and mm_ctx.key_ids[1] >= (1 << 40)
    return "1.5 non-square ij pos-encoding, smart_resize, ViT forward, and Runtime ImageRows splicing verified"


# ------------------------------------------------------------------ 8. DFlash-2 tree walker + MUSE_DRAFT_HEAD_EXL3
def test_muse_dflash2_tree_and_draft_head_exl3():
    import tempfile
    from safetensors.torch import save_file
    from engine.models.muse_glimmer import dflash2_tree as DT
    from engine.models.muse_glimmer.names import load_muse_draft_head_exl3
    from engine.sample import Sampler
    from engine.tree import DraftTree

    # 1. Every registered spec must pass strict DFS pre-order DraftTree.check()
    assert len(DT.MUSE_TREE_SPECS) >= 25
    for name, edges in DT.MUSE_TREE_SPECS.items():
        parents = [-1] + [p for p, _ in edges]
        DraftTree(tokens=list(range(len(edges) + 1)), parents=parents).check()

    # 2. Multi-sibling greedy & sampled q walk (no duplicate siblings per parent, valid q sum == 1)
    g = torch.Generator().manual_seed(19)
    B, S, K = 2, 15, 16
    cand = torch.arange(B * S * K, dtype=torch.long).view(B, S, K)
    sc = torch.randn((B, S, K, K), generator=g, dtype=torch.float32)
    for name in ("tree16_12_3", "tree16_8_3_2_d12", "tree8_6_1"):
        E = len(DT.MUSE_TREE_SPECS[name])
        u = torch.rand((B, E), generator=g, dtype=torch.float32)
        toks, q, vq, pars, slots = DT.walk_tree_batch(cand, sc, name, inv_ts=[0.0, 1.0], uniforms=u)
        assert toks.shape == (B, E) and q.shape == (B, E, K) and vq.shape == (B, E)
        assert int(vq[0].sum()) == 0 and int(vq[1].sum()) == E
        assert torch.allclose(q[1].sum(dim=-1), torch.ones(E), atol=1e-5)
        for b in range(B):
            seen: dict[int, set[int]] = {}
            for e, p in enumerate(pars):
                t = int(toks[b, e].item())
                assert t not in seen.setdefault(p, set()), (name, b, p, t)
                seen[p].add(t)

    # 3. Adapter read_tree + read_q() is None + keyed_for coupled Philox
    acfg = MuseAssistantConfig(
        path="<mini_tree>", vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        rms_norm_eps=1e-5, rope_theta=500000.0, sliding_window=16, block_size=16,
        mask_token_id=0, conv_kernel_size=2, conv_group_size=16,
        target_layer_ids=(0, 1, 2, 3, 4), selector_rank=16, selector_top_k=16,
    )
    H, I, V, K_num = acfg.hidden_size, acfg.intermediate_size, acfg.vocab_size, acfg.hidden_size // acfg.conv_group_size
    qd, kvd = acfg.num_attention_heads * acfg.head_dim, acfg.num_key_value_heads * acfg.head_dim
    W_a: dict = {
        "fc": torch.randn(H, 5 * H, generator=g, dtype=torch.bfloat16) * 0.05,
        "hidden_norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "candidate_selector.hidden_projection.weight": torch.randn(acfg.selector_rank, H, generator=g, dtype=torch.bfloat16) * 0.05,
        "candidate_selector.predecessor_codebook": torch.randn(V, acfg.selector_rank, generator=g, dtype=torch.bfloat16) * 0.05,
        "candidate_selector.successor_codebook": torch.randn(V, acfg.selector_rank, generator=g, dtype=torch.bfloat16) * 0.05,
        "layers.0.input_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
        "layers.0.post_attention_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
        "layers.0.self_attn.q_norm.weight": torch.ones(acfg.head_dim, dtype=torch.bfloat16),
        "layers.0.self_attn.k_norm.weight": torch.ones(acfg.head_dim, dtype=torch.bfloat16),
        "layers.0.attention_conv.base_kernel": torch.randn(2, 2, H, generator=g, dtype=torch.bfloat16) * 0.1,
        "layers.0.attention_conv.kernel_projection.weight": torch.randn(4 * K_num, H, generator=g, dtype=torch.bfloat16) * 0.05,
        "layers.0.mlp_conv.base_kernel": torch.randn(2, 2, H, generator=g, dtype=torch.bfloat16) * 0.1,
        "layers.0.mlp_conv.kernel_projection.weight": torch.randn(4 * K_num, H, generator=g, dtype=torch.bfloat16) * 0.05,
        "layers.0.self_attn.q_proj": torch.randn(qd, H, generator=g, dtype=torch.bfloat16) * 0.05,
        "layers.0.self_attn.kv_proj": torch.randn(2 * kvd, H, generator=g, dtype=torch.bfloat16) * 0.05,
        "layers.0.self_attn.o_proj": torch.randn(H, qd, generator=g, dtype=torch.bfloat16) * 0.05,
        "layers.0.mlp.gate_up": torch.randn(2 * I, H, generator=g, dtype=torch.bfloat16) * 0.05,
        "layers.0.mlp.down_proj": torch.randn(H, I, generator=g, dtype=torch.bfloat16) * 0.05,
    }
    emb = torch.randn(V, H, generator=g, dtype=torch.bfloat16) * 0.05
    head_w = torch.randn(V, H, generator=g, dtype=torch.bfloat16) * 0.05
    dhead = MuseDFlash2Head(LoadedMuseAssistant(acfg, W_a, "bf16"), emb, head_w, device="cpu", dtype=torch.bfloat16)
    sink = TapSink(num_taps=5, hidden_size=64, cap=32, device="cpu", dtype=torch.bfloat16)
    for ti in range(5):
        sink.record_chunk(ti, 0, torch.randn(6, 64, generator=g, dtype=torch.bfloat16) * 0.1)
    fake_srv = type("FakeSrv", (), {"st": type("S", (), {"tap_sink": sink, "length": 6})(), "restart": lambda self: None, "heads": {}})()
    ad = MuseDFlash2MTPTreeAdapter(dhead, fake_srv)
    sm_u = Sampler(temperature=1.0, top_p=0.95, top_k=64, seed=None)
    ad.set_sampling(sm_u)
    ad._pend = (7, 6)
    MuseDFlash2MTPTreeAdapter.run_packed([ad])
    tr = ad.read_tree(7, 16)
    tr.check()
    assert len(tr.tokens) == 16 and tr.q is not None and ad.read_q() is None
    sm_c = Sampler(temperature=1.0, top_p=0.95, top_k=64, seed=42)
    kd = ad.keyed_for(sm_c, 6)
    assert kd is not None and len(kd[0]) == 15 and kd[1] > 0.0

    # 4. load_muse_draft_head_exl3 single-file loader
    from tools.exl3_linear import MUL1
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "draft_lm_head.safetensors")
        save_file({
            "lm_head.trellis": torch.zeros((128 // 16, 256 // 16, 16 * 3), dtype=torch.int16),
            "lm_head.suh": torch.ones((128,), dtype=torch.float16),
            "lm_head.svh": torch.ones((256,), dtype=torch.float16),
            "lm_head.mul1": torch.tensor([MUL1], dtype=torch.uint32),
        }, fp)
        blk = load_muse_draft_head_exl3(fp, device="cpu", out_fp32=True)
        assert blk.N == 256 and blk.K == 128 and blk.kb == 3
    return "DFlash-2 DFS tree specs, multi-sibling GPU/CPU walk, read_tree/keyed_for, and MUSE_DRAFT_HEAD_EXL3 verified"


def test_muse_vision_mm_contract_and_suffix_add():
    """Regression: `_MuseMMContext` exposes `.tower.cfg.image_token_id` and `_suffix_add` strips pad + 1D key_ids."""
    from types import SimpleNamespace
    from engine.models.muse_glimmer.config import MuseVisionConfig
    from engine.models.muse_glimmer.vision import MuseGlimmerVisionTower
    from engine.vision import Image as _EngineImage, key_id
    from server import app as srv_app

    vcfg = MuseVisionConfig(image_token_id=200092, patch_size=14, merge_size=2)
    tower = MuseGlimmerVisionTower.__new__(MuseGlimmerVisionTower)
    tower.cfg = vcfg
    im = _EngineImage(
        pixel_values=torch.zeros((4, vcfg.patch_dim), dtype=torch.float32),
        grid=(1, 2, 2),
        digest=b"\x01" * 16,
        source="data",
    )
    full, mm = tower.context([10, 200092, 11], [im])
    assert mm.tower is tower
    assert mm.tower.cfg.image_token_id == 200092
    assert mm.merge == 2
    assert full == [10, 200092, 11]

    class _FakeSuffix:
        def __init__(self):
            self.turns = []

        def append_turn(self, p, o):
            self.turns.append((list(p), list(o)))

        def append(self, o):
            self.turns.append((None, list(o)))

    fake_suf = _FakeSuffix()
    prev_eng = srv_app.STATE.get("engine")
    prev_suf = srv_app.STATE.get("suffix_store")
    prev_scope = srv_app.STATE.get("suffix_scope")
    try:
        srv_app.STATE["engine"] = SimpleNamespace(cfg=SimpleNamespace(vocab_size=202048))
        srv_app.STATE["suffix_store"] = fake_suf
        srv_app.STATE["suffix_scope"] = "all"
        # 1. Vision turn with Muse `_MuseMMContext` (previously raised AttributeError on `mm.tower`).
        srv_app._suffix_add([10, 200092, 200092, 11], [42], mm=mm, delta=0)
        assert fake_suf.turns[-1] == ([10, 11], [42])
        # 2. Compaction continuation on a 1D-position VLM (`mm=None, delta=0`) carrying >vocab `key_id`s.
        kid = key_id(im.digest)
        assert kid >= 202048
        srv_app._suffix_add([10, kid, 11], [43], mm=None, delta=0)
        assert fake_suf.turns[-1] == ([10, 11], [43])
    finally:
        if prev_eng is None:
            srv_app.STATE.pop("engine", None)
        else:
            srv_app.STATE["engine"] = prev_eng
        if prev_suf is None:
            srv_app.STATE.pop("suffix_store", None)
        else:
            srv_app.STATE["suffix_store"] = prev_suf
        if prev_scope is None:
            srv_app.STATE.pop("suffix_scope", None)
        else:
            srv_app.STATE["suffix_scope"] = prev_scope
    return "Muse vision MMContext.tower contract and 1D-VLM _suffix_add verified"


def test_muse_1m_context_split_plan_and_dflash_rope():
    """Regression: 1M context widens global split-K cleanly (`eff_ns <= 512`) and grows DFlash-2 RoPE + drops graphs."""
    from engine.models.muse_glimmer.config import MuseAssistantConfig
    from engine.models.muse_glimmer.dflash2_head import MuseDFlash2Head
    from tools import k_muse_glimmer as KMG

    # 1. Split-K plan: <=262k unchanged; 512k & 1M capped at eff_ns=512 with power-of-2 SPLIT multiples of BN=64.
    for ns in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        assert KMG._global_split_plan(ns) == (ns, 512)
    assert KMG.class_of(524288, 1048576) == 1024
    assert KMG.class_of(1048576, 1048576) == 2048
    assert KMG._global_split_plan(1024) == (512, 1024)
    assert KMG._global_split_plan(2048) == (512, 2048)
    eff_ns, eff_split = KMG._global_split_plan(KMG.class_of(1048576, 1048576))
    assert eff_ns <= 512 and eff_ns * eff_split >= 1048576 and eff_split % 64 == 0

    # 2. DFlash-2 `_ensure_rope` grows table past 262k and invalidates captured graph cache.
    head = MuseDFlash2Head.__new__(MuseDFlash2Head)
    head.cfg = MuseAssistantConfig(head_dim=16, rope_theta=500000.0)
    head.device = torch.device("cpu")
    head._rope_cos = torch.empty((262144, 8), dtype=torch.float32)
    head._rope_sin = torch.empty((262144, 8), dtype=torch.float32)
    dropped = []
    head._graphs = type("FakeGraphs", (), {"drop": lambda self: dropped.append(True)})()
    # Within 262k: no grow, no drop.
    head._ensure_rope(100000)
    assert len(dropped) == 0 and head._rope_cos.shape[0] == 262144
    # Past 262k (up to 1M): grows table and invalidates captured graphs.
    head._ensure_rope(1048576)
    assert len(dropped) == 1 and head._rope_cos.shape[0] >= 1048576 + 64
    return "1M context split-K plan and DFlash-2 RoPE growth + graph invalidation verified"


def test_muse_rope_device_canonical_and_graph_safety():
    """Issue #192: unindexed `cuda` must canonicalize to `cuda:<idx>`, replaced CUDA RoPE tables
    must stay retained for captured graphs, and side-slot prewarm must find `_shared_dflash2_head`
    on `eng.loaded` even when `out['w']` is None."""
    from engine.models.muse_glimmer import cuda_ops as _cu
    from engine.models.muse_glimmer.describe import MuseAttnOp
    from tools import k_muse_glimmer as KMG

    # 1. Canonicalization maps unindexed 'cuda' -> 'cuda:<idx>' and preserves explicit devices.
    c_unindexed = KMG._canon_device(torch.device("cuda"))
    assert c_unindexed.type == "cuda" and c_unindexed.index is not None, c_unindexed
    assert KMG._canon_device(torch.device("cuda", 0)) == torch.device("cuda", 0)
    assert KMG._canon_device("cpu") == torch.device("cpu")

    # 2. MuseAttnOp._get_rope keeps its existing RoPE table when queried with unindexed `cuda`
    #    after `_ROPE_CACHE` has been overwritten by a larger table (exact Issue #192 step 4).
    class _FakeCudaTensor:
        def __init__(self, rows: int, dev: torch.device):
            self.shape = (rows, 64)
            self.device = dev

    op = MuseAttnOp.__new__(MuseAttnOp)
    op.rope_theta = 500000.0
    op.D = 128
    op._max_len = 131200
    old_cos = _FakeCudaTensor(131200, c_unindexed)
    old_sin = _FakeCudaTensor(131200, c_unindexed)
    op._rope_cos = old_cos
    op._rope_sin = old_sin
    got_cos, got_sin = op._get_rope(torch.device("cuda"), 131200)
    assert got_cos is old_cos and got_sin is old_sin, "unindexed cuda must not replace an existing sufficient RoPE table"

    # 3. Replacing a CUDA entry in KMG._ROPE_CACHE retains the superseded pair in KMG._ROPE_RETIRED.
    saved_cache = dict(KMG._ROPE_CACHE)
    saved_retired = list(KMG._ROPE_RETIRED)
    try:
        if not torch.cuda.is_available():
            # Exercise the CUDA retirement branch on CPU-only CI hosts via a fake CUDA entry.
            key = (str(c_unindexed), 16, 12345.0)
            old_pair = (_FakeCudaTensor(4096, c_unindexed), _FakeCudaTensor(4096, c_unindexed))
            KMG._ROPE_CACHE[key] = old_pair
            orig_arange = torch.arange

            def _fake_arange(*args, **kwargs):
                kwargs["device"] = torch.device("cpu")
                return orig_arange(*args, **kwargs)

            torch.arange = _fake_arange
            try:
                new_pair = KMG.rope_tables_f32(8192, 16, 12345.0, torch.device("cuda"))
            finally:
                torch.arange = orig_arange
            assert new_pair[0].shape[0] >= 8192
            assert old_pair in KMG._ROPE_RETIRED
        else:
            real_old = KMG.rope_tables_f32(4096, 16, 12346.0, torch.device("cuda"))
            # Cache key must match across unindexed 'cuda' and explicit 'cuda:<idx>'.
            same_pair = KMG.rope_tables_f32(4096, 16, 12346.0, c_unindexed)
            assert same_pair[0] is real_old[0] and same_pair[1] is real_old[1]
            new_pair = KMG.rope_tables_f32(8192, 16, 12346.0, torch.device("cuda"))
            assert new_pair[0].shape[0] >= 8192
            assert real_old in KMG._ROPE_RETIRED
    finally:
        KMG._ROPE_CACHE.clear()
        KMG._ROPE_CACHE.update(saved_cache)
        KMG._ROPE_RETIRED.clear()
        KMG._ROPE_RETIRED.extend(saved_retired)

    # 4. prewarm_side_slot_rope reads _shared_dflash2_head from out["engine"].loaded when out["w"] is None.
    ensured = []

    class _FakeHead:
        def _ensure_rope(self, n: int):
            ensured.append(n)

    fake_loaded = type("Loaded", (), {"_shared_dflash2_head": _FakeHead()})()
    fake_eng0 = type("Eng0", (), {"loaded": fake_loaded})()
    fake_model = type("Model", (), {"ops": lambda self: [op]})()
    fake_fn = type("RT", (), {"device": torch.device("cuda"), "model": fake_model})()
    fake_e2 = type("Eng2", (), {"fn": fake_fn, "loaded": None})()
    _cu.prewarm_side_slot_rope(fake_e2, {"engine": fake_eng0, "w": None}, 131072, MuseAttnOp)
    assert op._rope_cos is old_cos and op._rope_sin is old_sin
    assert ensured == [131072 + 64], ensured
    return "Muse RoPE canonicalization, CUDA-graph table retention, and side-slot DFlash-2 prewarm verified"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
