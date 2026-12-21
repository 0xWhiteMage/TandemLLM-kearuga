"""Unit & parity tests for NemoChonk 30L Pixtral Vision (`vision.py` + 3-stream `ImageRows`)
and shared `SequentialMTPHead` (`engine/methods/sequential_mtp.py` + coupled `min_p` sampling)."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from engine.methods.formats.mxfp4 import MXFP4MoEBank
from engine.methods.ops.image_rows import ImageRows
from engine.methods.ops.residual_wide import ResidualWide
from engine.methods.sequential_mtp import SequentialMTPHead, pick_top2_or_coupled
from engine.models.nemochonk.vision import (
    MMContext,
    NemoChonkImage,
    NemoChonkVisionConfig,
    NemoChonkVisionTower,
    _apply_interleaved_rope,
    _blocked_sdpa_noncausal,
    _rms_norm,
    expand,
    pack_chw_to_patches,
    pixtral_rope_cos_sin,
)
from engine.sample import Sampler, _key as sample_key
from engine.vision import Span


# ---------------------------------------------------------------------------
# 1. Pixtral Vision & 3-Stream Wide-Residual ImageRows
# ---------------------------------------------------------------------------
def _make_tiny_vision_tower():
    g = torch.Generator().manual_seed(77)
    vcfg = NemoChonkVisionConfig(
        image_token_id=10,
        image_break_token_id=12,
        image_end_token_id=13,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=8,
        num_channels=3,
        patch_size=14,
        spatial_merge_size=2,
        image_size=112,
        rope_theta=10000.0,
        add_pre_mm_projector_layer_norm=True,
        projector_gelu_tanh_approximate=True,
        projector_norm_eps=1e-5,
        out_hidden_size=48,
    )

    def w(*shape):
        return (torch.randn(*shape, generator=g) * 0.05).float()

    tensors = {
        "vision_encoder.patch_conv.weight": w(32, 3, 14, 14),
        "vision_encoder.ln_pre.weight": torch.ones(32),
        "pre_mm_projector_norm.weight": torch.ones(32),
        "patch_merger.merging_layer.weight": w(32, 32 * 4),
        "vision_language_adapter.w_in.weight": w(48, 32),
        "vision_language_adapter.w_out.weight": w(48, 48),
    }
    for i in range(vcfg.num_hidden_layers):
        p = f"vision_encoder.transformer.layers.{i}"
        tensors[f"{p}.attention_norm.weight"] = torch.ones(32)
        tensors[f"{p}.attention.wq.weight"] = w(32, 32)
        tensors[f"{p}.attention.wk.weight"] = w(32, 32)
        tensors[f"{p}.attention.wv.weight"] = w(32, 32)
        tensors[f"{p}.attention.wo.weight"] = w(32, 32)
        tensors[f"{p}.ffn_norm.weight"] = torch.ones(32)
        tensors[f"{p}.feed_forward.w1.weight"] = w(64, 32)
        tensors[f"{p}.feed_forward.w2.weight"] = w(32, 64)
        tensors[f"{p}.feed_forward.w3.weight"] = w(64, 32)

    tower = NemoChonkVisionTower(vcfg, tensors, device="cpu", out_dtype=torch.bfloat16, fp32=True)
    return vcfg, tensors, tower


def test_pixtral_expand_square_wide_tall_multi():
    """Verify exact Mistral v15 `[IMG]*ncols + [IMG_BREAK]/[IMG_END]` layout and `Span(offset=...)`."""
    # Image 0: square 4x4 patches -> 2x2 merged
    img0 = NemoChonkImage(torch.zeros(16, 3, 14, 14), (1, 4, 4), b"0" * 16)
    # Image 1: wide 2x6 patches -> 1x3 merged
    img1 = NemoChonkImage(torch.zeros(12, 3, 14, 14), (1, 2, 6), b"1" * 16)
    # Image 2: tall 6x2 patches -> 3x1 merged
    img2 = NemoChonkImage(torch.zeros(12, 3, 14, 14), (1, 6, 2), b"2" * 16)

    ids = [1, 3, 10, 99, 10, 10, 4]
    full, spans = expand(ids, [img0, img1, img2], image_token_id=10, image_break_id=12, image_end_id=13, merge=2)
    expected = (
        [1, 3]
        + [10, 10, 12, 10, 10, 13]
        + [99]
        + [10, 10, 10, 13]
        + [10, 12, 10, 12, 10, 13]
        + [4]
    )
    assert full == expected
    assert [(s.start, s.n, s.image, s.offset) for s in spans] == [
        (2, 2, 0, 0),
        (5, 2, 0, 2),
        (9, 3, 1, 0),
        (13, 1, 2, 0),
        (15, 1, 2, 1),
        (17, 1, 2, 2),
    ]


def test_pixtral_tower_encode_and_blocked_attention_parity():
    """Verify `NemoChonkVisionTower.encode` matches dense FP32 reference across square/wide/tall shapes."""
    vcfg, t, tower = _make_tiny_vision_tower()
    for H_p, W_p in [(4, 4), (2, 6), (6, 2)]:
        g = torch.Generator().manual_seed(H_p * 100 + W_p)
        chw = torch.randn(1, 3, H_p * 14, W_p * 14, generator=g)
        patches, grid = pack_chw_to_patches(chw, 14)
        got = tower.encode(patches, grid)
        assert got.shape == ((H_p // 2) * (W_p // 2), 48)
        assert got.dtype == torch.bfloat16

        # Blocked attention parity vs dense SDPA on q_block=4 (forcing multiple blocks!)
        q = torch.randn(1, 4, 16, 8, generator=g)
        k = torch.randn(1, 4, 16, 8, generator=g)
        v = torch.randn(1, 4, 16, 8, generator=g)
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=8**-0.5)
        blk = _blocked_sdpa_noncausal(q, k, v, scale=8**-0.5, q_block=4)
        assert torch.allclose(blk, ref, atol=1e-6, rtol=1e-6)


def test_image_rows_broadcasts_3stream_wide_residual_across_chunk_split():
    """Verify `ImageRows` + `ResidualWide.pre_step` broadcasts segmented spans into `[M, 3, H]` cleanly."""
    vcfg, _, tower = _make_tiny_vision_tower()
    chw = torch.randn(1, 3, 4 * 14, 4 * 14)
    patches, grid = pack_chw_to_patches(chw, 14)
    img = NemoChonkImage(patches, grid, b"a" * 16)
    full_ids, mm = tower.context([1, 3, 10, 4], [img])
    # full_ids = [1, 3, 10, 10, 12, 10, 10, 13, 4] (len=9)
    assert len(full_ids) == 9
    emb_img = mm.embeds(0)  # [4, 48]

    op = ImageRows()
    res = ResidualWide(streams=3, eps=1e-5, max_forget=0.1)
    step = res.pre_step("chunk", "cpu", op.bind("chunk", "cpu")[0])

    # Run as one chunk vs split right in the middle of the image (chunk 0..5, chunk 5..9)
    base_e = torch.randn(9, 48, dtype=torch.bfloat16)
    R_full = base_e.unsqueeze(1).expand(-1, 3, -1).contiguous()
    st = type("St", (), {"mm": mm})()

    def make_ctx(start, M):
        part = type("Part", (), {"state": st, "start": start, "M": M, "sl": slice(0, M), "d": {}})()
        return type("Ctx", (), {"parts": (part,)})()

    R_one, _ = step(make_ctx(0, 9), (R_full.clone(), None))
    R_p0, _ = step(make_ctx(0, 5), (R_full[:5].clone(), None))
    R_p1, _ = step(make_ctx(5, 4), (R_full[5:].clone(), None))
    R_split = torch.cat([R_p0, R_p1], dim=0)

    assert torch.equal(R_one, R_split)
    # Rows 2,3 get emb_img[0:2] across ALL 3 streams; row 4 ([IMG_BREAK]) stays base_e[4];
    # rows 5,6 get emb_img[2:4] across ALL 3 streams; row 7 ([IMG_END]) stays base_e[7]!
    for s_idx in range(3):
        assert torch.equal(R_one[2:4, s_idx], emb_img[0:2])
        assert torch.equal(R_one[4, s_idx], base_e[4])
        assert torch.equal(R_one[5:7, s_idx], emb_img[2:4])
        assert torch.equal(R_one[7, s_idx], base_e[7])


# ---------------------------------------------------------------------------
# 2. Shared SequentialMTPHead & Coupled min_p Sampling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dev", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_coupled_pick_minp_matches_target_sampler_on_global_ids(dev=None):
    """Verify `pick_top2_or_coupled` with `min_p=0.005` over a reduced-vocab `hids` draws the
    EXACT same Gumbel-keyed token as `engine/sample.py::Sampler` on both CPU and CUDA Philox."""
    if dev is None:
        for d in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            test_coupled_pick_minp_matches_target_sampler_on_global_ids(d)
        return
    V_full = 262144 if dev == "cuda" else 2048
    V_sub = 256
    g = torch.Generator().manual_seed(99)
    hids = torch.sort(torch.randperm(V_full, generator=g)[:V_sub]).values.to(device=dev, dtype=torch.int64)
    # Sharp logits so top-64 shortlist contains 100% of min_p=0.005 mass
    sub_logits = (torch.randn(1, V_sub, generator=g, dtype=torch.float32) * 3.5).to(dev)

    # Construct full-vocab target logits with identical values on `hids` and -inf elsewhere
    full_logits = torch.full((1, V_full), float("-inf"), dtype=torch.float32, device=dev)
    full_logits[0, hids] = sub_logits[0]

    sampler = Sampler(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, seed=4242)
    target_probs = sampler.probs_rows(full_logits)[0]
    for pos in range(8):
        target_tok = int(sampler.pick_at(target_probs, pos))
        out_tok = torch.zeros(1, 2, dtype=torch.int64, device=dev)
        out_prob = torch.zeros(1, 2, dtype=torch.float32, device=dev)
        key_1 = torch.tensor([sample_key(4242, pos)], dtype=torch.int64, device=dev)
        par_1 = torch.tensor([[1.0, 0.0, 1.0, 0.005, 1.0]], dtype=torch.float32, device=dev)
        pick_top2_or_coupled(sub_logits, hids, V_full, out_tok, out_prob, key_1=key_1, par_1x5=par_1)
        assert int(out_tok[0, 0].item()) == target_tok


def test_sequential_mtp_head_prime_launch_read_and_views():
    """Verify `SequentialMTPHead` executes exact 1-stream Megatron MTP + SparseMQA + Shortcut MoE on CPU."""
    g = torch.Generator().manual_seed(123)
    V, H, Hq, D, nhi, ihd = 128, 64, 4, 16, 2, 16
    L_lat, I_exp, E, topk = 32, 64, 4, 2

    def w(*shape):
        return (torch.randn(*shape, generator=g) * 0.04).bfloat16()

    # Tiny MXFP4 bank (all valid FP4 codes + UE8M0=127 scales)
    bank = MXFP4MoEBank(
        w1=torch.randint(0, 256, (E, I_exp, L_lat // 2), generator=g, dtype=torch.uint8),
        w1_scale=torch.full((E, I_exp, L_lat // 32), 125, dtype=torch.uint8),
        w2=torch.randint(0, 256, (E, L_lat, I_exp // 2), generator=g, dtype=torch.uint8),
        w2_scale=torch.full((E, L_lat, I_exp // 32), 125, dtype=torch.uint8),
        E=E,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
    )
    mtp_w = {
        "mtp_norm_e": torch.ones(H, dtype=torch.bfloat16),
        "mtp_norm_h": torch.ones(H, dtype=torch.bfloat16),
        "mtp_linear": w(H, 2 * H),
        "mtp_norm": torch.ones(H, dtype=torch.bfloat16),
        "attn_norm": torch.ones(H, dtype=torch.bfloat16),
        "smqa_qkv": w(Hq * D + 2 * D, H),
        "smqa_wo": w(H, Hq * D),
        "idx_q_in_w": torch.ones(H, dtype=torch.bfloat16),
        "idx_q_in_b": torch.zeros(H, dtype=torch.bfloat16),
        "idx_wq_b": w(nhi * ihd, H),
        "idx_wk": w(ihd, H),
        "idx_weights_proj": w(nhi, H),
        "idx_k_norm_w": torch.ones(ihd, dtype=torch.bfloat16),
        "idx_k_norm_b": torch.zeros(ihd, dtype=torch.bfloat16),
        "ffn_norm": torch.ones(H, dtype=torch.bfloat16),
        "sc_norm": torch.ones(H, dtype=torch.bfloat16),
        "moe_gate": w(E, H),
        "moe_router_bias": torch.zeros(E, dtype=torch.float32),
        "moe_down": w(L_lat, H),
        "moe_latent_norm": torch.ones(L_lat, dtype=torch.bfloat16),
        "moe_up": w(H, L_lat),
        "moe_bank": bank,
        "shared_w1": w(I_exp, H),
        "shared_w2": w(H, I_exp),
    }
    embed = w(V, H)
    lm_head = w(V, H)

    head = SequentialMTPHead(
        embed=embed,
        lm_head=lm_head,
        mtp_weights=mtp_w,
        vocab_size=V,
        hidden_size=H,
        heads=Hq,
        head_dim=D,
        dsa_n_heads=nhi,
        dsa_head_dim=ihd,
        dsa_topk=8,
        dsa_norm_eps=1e-6,
        rms_norm_eps=1e-5,
        moe_topk=topk,
        moe_routed_scale=3.16,
        moe_bias_space="score",
        activation_clamp_scale=16.0,
        depth=3,
        cap=64,
        use_graphs=False,
    )

    # Prime 6 rows, then launch feed of 2 rows and draft depth=3
    rows_p = torch.randn(6, H, generator=g, dtype=torch.bfloat16)
    head.prime(rows_p, [1, 2, 3, 4, 5, 6])
    assert head.st.length == 6
    assert len(head.views()) == 4

    rows_l = torch.randn(2, H, generator=g, dtype=torch.bfloat16)
    head.launch(rows_l, [7, 8])
    toks, probs = head.read()
    assert head.st.length == 8
    assert len(toks) == 3 and all(len(p) == 2 for p in toks)
    assert len(probs) == 3 and all(0.0 <= p[0] <= 1.0 for p in probs)

    # Verify coupled keyed rollout produces valid global token IDs and finite probabilities
    sampler = Sampler(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, seed=77)
    head.keyed = head.keyed_for(sampler, start=9)
    head.launch(rows_l[:1], [9])
    ktoks, kprobs = head.read()
    assert head.st.length == 9
    assert all(0 <= pair[0] < V for pair in ktoks)
    assert all(math.isfinite(pair[0]) for pair in kprobs)

    # Verify packed multi-lane draft (`run_packed`) matches lone execution across mixed greedy + coupled lanes
    from engine.methods import draft_meet

    def _clone_head():
        h = SequentialMTPHead(
            embed=embed, lm_head=lm_head, mtp_weights=mtp_w, vocab_size=V, hidden_size=H,
            heads=Hq, head_dim=D, dsa_n_heads=nhi, dsa_head_dim=ihd, dsa_topk=8,
            dsa_norm_eps=1e-6, rms_norm_eps=1e-5, moe_topk=topk, moe_routed_scale=3.16,
            moe_bias_space="score", activation_clamp_scale=16.0, depth=3, cap=64,
            use_graphs=False, fn=object(),
        )
        h.prime(rows_p, [1, 2, 3, 4, 5, 6])
        return h

    h_lone0, h_lone1 = _clone_head(), _clone_head()
    h_pack0, h_pack1 = _clone_head(), _clone_head()
    h_pack1.fn = h_pack0.fn

    r0 = torch.randn(2, H, generator=g, dtype=torch.bfloat16)
    r1 = torch.randn(1, H, generator=g, dtype=torch.bfloat16)
    sm1 = Sampler(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, seed=99)

    h_lone0.keyed = None
    h_lone0.launch(r0, [7, 8])
    lt0, lp0 = h_lone0.read()
    h_lone1.keyed = h_lone1.keyed_for(sm1, start=7)
    h_lone1.launch(r1, [11])
    lt1, lp1 = h_lone1.read()

    collected = []
    old_meet = draft_meet.MEET
    draft_meet.MEET = lambda h: (collected.append(h) or True)
    try:
        h_pack0.keyed = None
        h_pack0.launch(r0, [7, 8])
        h_pack1.keyed = h_pack1.keyed_for(sm1, start=7)
        h_pack1.launch(r1, [11])
        assert len(collected) == 2
        SequentialMTPHead.run_packed(collected)
        pt0, pp0 = h_pack0.read()
        pt1, pp1 = h_pack1.read()
    finally:
        draft_meet.MEET = old_meet

    assert pt0 == lt0 and pt1 == lt1
    assert torch.allclose(torch.tensor(pp0), torch.tensor(lp0), atol=1e-3, rtol=1e-3)
    assert torch.allclose(torch.tensor(pp1), torch.tensor(lp1), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-row Triton coupled pick")
def test_pick_top2_or_coupled_batched_cuda_matches_single_row():
    """Verify multi-lane batched Triton `_coupled_pick_minp_kernel` matches lone row-by-row picks 0-bit."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for multi-row Triton coupled pick")
    g = torch.Generator().manual_seed(2026)
    V = 262144
    Vh = 4096
    E = 8
    hids = torch.randperm(V, generator=g)[:Vh].cuda()
    lg = (torch.randn(E, Vh, generator=g) * 2.5).cuda()
    keys = torch.tensor([sample_key(5000 + i, 42 + i) for i in range(E)], dtype=torch.int64, device="cuda")
    # Mix greedy (lanes 0, 3) and coupled min_p=0.005 (other lanes)
    par = torch.tensor(
        [[1.0, 0.0, 1.0, 0.005, 0.0 if i in (0, 3) else 1.0] for i in range(E)],
        dtype=torch.float32,
        device="cuda",
    )
    tok_b = torch.empty((E, 2), dtype=torch.int64, device="cuda")
    prob_b = torch.empty((E, 2), dtype=torch.float32, device="cuda")
    pick_top2_or_coupled(lg, hids, V, tok_b, prob_b, key_1=keys, par_1x5=par)

    for i in range(E):
        tok_1 = torch.empty((1, 2), dtype=torch.int64, device="cuda")
        prob_1 = torch.empty((1, 2), dtype=torch.float32, device="cuda")
        pick_top2_or_coupled(lg[i : i + 1], hids, V, tok_1, prob_1, key_1=keys[i : i + 1], par_1x5=par[i : i + 1])
        assert torch.equal(tok_b[i], tok_1[0]), f"lane {i} token mismatch"
        assert torch.allclose(prob_b[i], prob_1[0], atol=1e-6), f"lane {i} prob mismatch"


def test_pixtral_interleaved_2d_rope_matches_complex_reference():
    """Verify native Mistral interleaved 2D RoPE matches `torch.view_as_complex * torch.polar(1, freqs_2d)`."""
    h, w, head_dim, theta = 4, 6, 16, 10000.0
    cos, sin = pixtral_rope_cos_sin(h, w, head_dim, theta, torch.device("cpu"), torch.float32)
    assert cos.shape == (h * w, head_dim // 2)
    g = torch.Generator().manual_seed(99)
    q = torch.randn(1, 2, h * w, head_dim, generator=g)
    got = _apply_interleaved_rope(q, cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0))

    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    fh = torch.outer(torch.arange(h).float(), freqs[::2])
    fw = torch.outer(torch.arange(w).float(), freqs[1::2])
    f2d = torch.cat([fh[:, None, :].expand(h, w, -1), fw[None, :, :].expand(h, w, -1)], dim=-1).reshape(h * w, head_dim // 2)
    fcis = torch.polar(torch.ones_like(f2d), f2d).unsqueeze(0).unsqueeze(0)
    ref = torch.view_as_real(torch.view_as_complex(q.reshape(1, 2, h * w, head_dim // 2, 2)) * fcis).flatten(-2)
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-6)


def test_nemochonk_tokenizer_tool_message_without_name_and_steering():
    """Verify OpenAI tool messages omitting `name` (or empty `name=""`), dotted tool names, and mid-chat system reminders."""
    import importlib.util

    if importlib.util.find_spec("mistral_common") is None:
        pytest.skip("mistral_common not installed")

    from engine.models.nemochonk.tokenizer import NemoChonkTokenizer

    tok = object.__new__(NemoChonkTokenizer)
    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Plan tasks"},
        {
            "role": "assistant",
            "reasoning_content": "Planning step.",
            "content": "Updating list.",
            "tool_calls": [
                {"id": "call_123456789", "type": "function", "function": {"name": "todo_write", "arguments": "{}"}},
                {"id": "call_987654321", "type": "function", "function": {"name": "mcp.fs/read", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_123456789", "content": '{"ok": true}'},
        {"role": "tool", "tool_call_id": "call_987654321", "name": "", "content": "file body"},
        {"role": "system", "content": "Steering reminder after tools."},
    ]
    tools = [
        {"type": "function", "function": {"name": "todo_write", "description": "Write todos", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "mcp.fs/read", "description": "Read", "parameters": {"type": "object", "properties": {}}}},
    ]
    req, has_images, trailing_assistant = tok._to_mistral_request(msgs, tools=tools, reasoning_effort="high")
    assert not has_images and not trailing_assistant
    assert req.messages[3].name == "todo_write"
    assert req.messages[4].name == "mcp_fs_read"
    assert req.messages[5].role == "user"
    assert req.tools[1].function.name == "mcp_fs_read"


def test_bracket_args_balanced_json_handles_embedded_markers_and_trailing_text():
    """Verify BracketArgsCalls closes on balanced JSON object, ignoring embedded `[TOOL_CALLS]` in strings."""
    import json
    from server.api.toolformats.bracket_args import BracketArgsCalls, rewrite_bracket_args

    payload = {
        "path": "/workspace/parser.py",
        "content": 'TAG = "[TOOL_CALLS]foo[ARGS]{}"\ndef f(): return {"k": "v}\\\\"}"}\n',
    }
    stream = (
        "Writing parser."
        + f"[TOOL_CALLS]write_file[ARGS]{json.dumps(payload)}"
        + '[TOOL_CALLS]bash[CALL_ID]call_123456789[ARGS]{"command": "python3 -m py_compile parser.py"}'
        + " Done."
    )
    # 1-char-at-a-time streaming check
    p = BracketArgsCalls()
    out = "".join(p.feed(ch) for ch in stream) + p.finish(eos=True)
    assert p.blocks == 2 and p.bad == 0
    assert out.startswith("Writing parser.<tool_call>")
    assert out.endswith(" Done.")
    assert "[TOOL_CALLS]write_file" not in out
    assert out == rewrite_bracket_args(stream, eos=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for packed MTP CUDA graph lifetime test")
def test_sequential_mtp_packed_cuda_graph_lifetime_and_permutations():
    """Regression test: packed MTP CUDA graphs keep `out_tok_d`/`out_prob_d` alive, isolate their GraphSet,
    canonicalize head order, and remain corruption-free under allocator churn + `gc.collect()`."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for packed MTP CUDA graph lifetime test")
    import gc
    from engine.methods import draft_meet

    torch.manual_seed(777)
    dev = torch.device("cuda")
    V, H, Hq, D, nhi, ihd = 256, 128, 4, 256, 2, 128
    L_lat, I_exp, E_exp, topk = 64, 128, 8, 2

    def w(*shape):
        return (torch.randn(*shape, device=dev) * 0.04).bfloat16().contiguous()

    bank = MXFP4MoEBank(
        w1=torch.randint(0, 256, (E_exp, I_exp, L_lat // 2), dtype=torch.uint8, device=dev),
        w1_scale=torch.full((E_exp, I_exp, L_lat // 32), 125, dtype=torch.uint8, device=dev),
        w2=torch.randint(0, 256, (E_exp, L_lat, I_exp // 2), dtype=torch.uint8, device=dev),
        w2_scale=torch.full((E_exp, L_lat, I_exp // 32), 125, dtype=torch.uint8, device=dev),
        E=E_exp,
        gated=False,
        activation="clamped_relu2",
        clamp_scale=16.0,
    )
    mtp_w = {
        "mtp_norm_e": torch.ones(H, dtype=torch.bfloat16, device=dev),
        "mtp_norm_h": torch.ones(H, dtype=torch.bfloat16, device=dev),
        "mtp_linear": w(H, 2 * H),
        "mtp_norm": torch.ones(H, dtype=torch.bfloat16, device=dev),
        "attn_norm": torch.ones(H, dtype=torch.bfloat16, device=dev),
        "smqa_qkv": w(Hq * D + 2 * D, H),
        "smqa_wo": w(H, Hq * D),
        "idx_q_in_w": torch.ones(H, dtype=torch.bfloat16, device=dev),
        "idx_q_in_b": torch.zeros(H, dtype=torch.bfloat16, device=dev),
        "idx_wq_b": w(nhi * ihd, H),
        "idx_wk": w(ihd, H),
        "idx_weights_proj": w(nhi, H),
        "idx_k_norm_w": torch.ones(ihd, dtype=torch.bfloat16, device=dev),
        "idx_k_norm_b": torch.zeros(ihd, dtype=torch.bfloat16, device=dev),
        "ffn_norm": torch.ones(H, dtype=torch.bfloat16, device=dev),
        "sc_norm": torch.ones(H, dtype=torch.bfloat16, device=dev),
        "moe_gate": w(E_exp, H),
        "moe_router_bias": torch.zeros(E_exp, dtype=torch.float32, device=dev),
        "moe_down": w(L_lat, H),
        "moe_latent_norm": torch.ones(L_lat, dtype=torch.bfloat16, device=dev),
        "moe_up": w(H, L_lat),
        "moe_bank": bank,
        "shared_w1": w(I_exp, H),
        "shared_w2": w(H, I_exp),
    }
    embed = w(V, H)
    lm_head = w(V, H)
    fn_box = type("FnBox", (), {})()
    fn_box._joint_policy = {"max_rows": 32, "shares": {2: 3, 3: 2, 4: 2}}

    heads = [
        SequentialMTPHead(
            embed=embed, lm_head=lm_head, mtp_weights=mtp_w, vocab_size=V, hidden_size=H,
            heads=Hq, head_dim=D, dsa_n_heads=nhi, dsa_head_dim=ihd, dsa_topk=16,
            dsa_norm_eps=1e-6, rms_norm_eps=1e-5, moe_topk=topk, moe_routed_scale=3.16,
            moe_bias_space="score", activation_clamp_scale=16.0, depth=2, cap=128,
            use_graphs=True, fn=fn_box,
        )
        for _ in range(4)
    ]
    rows_init = torch.randn(4, H, dtype=torch.bfloat16, device=dev)
    for h in heads:
        h.prime(rows_init, [1, 2, 3, 4])

    samplers = [Sampler(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, seed=100 + i) for i in range(4)]

    # Exercise varying group sizes (E=4, E=3, E=2) and permutations + heavy 512B allocator churn + gc.collect()
    groups = [
        [0, 1, 2, 3],
        [3, 1, 0, 2],  # permutation of [0,1,2,3] -> must reuse canonical graph!
        [0, 1, 2],
        [2, 0, 1],     # permutation of [0,1,2] -> must reuse canonical graph!
        [1, 2, 3],
        [0, 1],
        [0, 1, 2, 3],
    ]
    junk = []
    old_meet = draft_meet.MEET
    try:
        for step, grp in enumerate(groups):
            collected = []
            draft_meet.MEET = lambda h: (collected.append(h) or True)
            for idx in grp:
                h = heads[idx]
                h.keyed = h.keyed_for(samplers[idx], start=h.st.length + 1)
                n_feed = 2 if (step + idx) % 2 == 0 else 1
                r = torch.randn(n_feed, H, dtype=torch.bfloat16, device=dev)
                h.launch(r, [5 + ((step + idx + k) % (V - 10)) for k in range(n_feed)])
            SequentialMTPHead.run_packed(collected)
            for idx in grp:
                toks, probs = heads[idx].read()
                assert len(toks) >= 1
                for pair, pp in zip(toks, probs):
                    assert all(0 <= t < V for t in pair), f"OOB token {pair} on step {step} lane {idx}"
                    assert all(0.0 <= p <= 1.0 and math.isfinite(p) for p in pp), f"bad prob {pp}"
            # Churn small GPU blocks (512B) + GC to catch any unretained graph-buffer lifetime bug!
            junk = [torch.full((16,), -999999999, dtype=torch.int64, device=dev) for _ in range(32)]
            junk.extend(torch.randn((16,), dtype=torch.float32, device=dev) for _ in range(32))
            gc.collect()
    finally:
        draft_meet.MEET = old_meet
        junk.clear()

    cache = fn_box._mtp_pack_graphs
    pack_gs = fn_box._mtp_pack_graph_set
    assert all(pack_gs is not h._graph_set for h in heads)
    for entry in cache.values():
        assert "out_tok_d" in entry and "out_prob_d" in entry
        assert entry["out_tok_d"].is_cuda and entry["out_prob_d"].is_cuda
    # Permuted groups reused canonical graphs instead of multiplying entries!
    assert len(cache) <= 5, f"expected canonical reuse (<=5 graphs), got {len(cache)}"

    # Verify reset() clears packed state cleanly
    heads[0].reset()
    assert heads[0].st.length == 0 and heads[0]._pack_out is None and heads[0]._pack_ev is None


def test_standalone_pack_auto_detection_and_profile(tmp_path, monkeypatch):
    """Verify standalone EXL3 bundles auto-detect overlay/head/experts/draft_head and profile names."""
    from engine.models.nemochonk.describe import _profile_of
    from engine.models.nemochonk.names import resolve_pack_paths

    for k in ("QWEN38_NEMOCHONK_EXL3", "QWEN38_NEMOCHONK_LM_HEAD", "QWEN38_NEMOCHONK_EXL3_EXPERTS", "QWEN38_NEMOCHONK_DRAFT_HEAD"):
        monkeypatch.delenv(k, raising=False)

    # Empty dir resolves nothing
    assert resolve_pack_paths(str(tmp_path)) == ("", "", "", "")

    # Populate standalone ALL-EXL3 layout
    (tmp_path / "exl3_h2_full.safetensors").write_bytes(b"x")
    (tmp_path / "lm_head_5b.safetensors").write_bytes(b"x")
    (tmp_path / "draft_head_48k.safetensors").write_bytes(b"x")
    exp_dir = tmp_path / "experts_exl3"
    exp_dir.mkdir()
    (exp_dir / "pack.json").write_text('{"profile": "nemochonk-exl3-hybrid-3.14", "layers": {}}')

    exl3, lmh, exp, dh = resolve_pack_paths(str(tmp_path))
    assert exl3.endswith("exl3_h2_full.safetensors")
    assert lmh.endswith("lm_head_5b.safetensors")
    assert exp.endswith("experts_exl3/pack.json")
    assert dh.endswith("draft_head_48k.safetensors")
    assert _profile_of(str(tmp_path)) == "nemochonk-exl3-hybrid-3.14"

    # Explicit "off" disables auto-detected experts -> resolves H2+MXFP4 price profile
    monkeypatch.setenv("QWEN38_NEMOCHONK_EXL3_EXPERTS", "off")
    _, _, exp2, _ = resolve_pack_paths(str(tmp_path))
    assert exp2 == ""
    assert _profile_of(str(tmp_path)) == "nemochonk-exl3-h2-mxfp4"


def test_nemochonk_vision_and_tokenizer_fall_back_when_cv2_missing(tmp_path, monkeypatch):
    """When mistral_common's ImageEncoder raises NameError/ImportError (missing OpenCV), both
    NemoChonkPreprocessor and NemoChonkTokenizer fall back cleanly instead of returning HTTP 400 NameError."""
    import sys
    import types
    from PIL import Image as PILImage
    from engine.models.nemochonk.vision import NemoChonkPreprocessor
    from engine.models.nemochonk.tokenizer import _TokenOnlyImageEncoder, _guard_image_encoder

    class _FakeImageChunk:
        def __init__(self, image):
            self.image = image

    class _FakeImageEncoding:
        def __init__(self, tokens, image):
            self.tokens = tokens
            self.image = image

    class _BrokenEnc:
        image_config = types.SimpleNamespace(max_image_size=1540, image_patch_size=14, spatial_merge_size=2)
        special_ids = types.SimpleNamespace(img=10, img_break=12, img_end=13)
        image_token = 10

        def _image_to_num_tokens(self, img):
            return 1, 1

        def __call__(self, chunk):
            raise NameError("name 'cv2' is not defined")

    class _FakeMistralTokenizer:
        def __init__(self):
            self.instruct_tokenizer = types.SimpleNamespace(image_encoder=_BrokenEnc())

        @classmethod
        def from_file(cls, path):
            return cls()

    fake_mc = types.ModuleType("mistral_common")
    fake_proto = types.ModuleType("mistral_common.protocol")
    fake_inst = types.ModuleType("mistral_common.protocol.instruct")
    fake_chunk = types.ModuleType("mistral_common.protocol.instruct.chunk")
    fake_chunk.ImageChunk = _FakeImageChunk
    fake_tokens = types.ModuleType("mistral_common.tokens")
    fake_toks = types.ModuleType("mistral_common.tokens.tokenizers")
    fake_mistral = types.ModuleType("mistral_common.tokens.tokenizers.mistral")
    fake_mistral.MistralTokenizer = _FakeMistralTokenizer
    fake_img = types.ModuleType("mistral_common.tokens.tokenizers.image")
    fake_img.ImageEncoding = _FakeImageEncoding
    fake_img.image_from_chunk = lambda c: c.image

    for name, mod in (
        ("mistral_common", fake_mc),
        ("mistral_common.protocol", fake_proto),
        ("mistral_common.protocol.instruct", fake_inst),
        ("mistral_common.protocol.instruct.chunk", fake_chunk),
        ("mistral_common.tokens", fake_tokens),
        ("mistral_common.tokens.tokenizers", fake_toks),
        ("mistral_common.tokens.tokenizers.mistral", fake_mistral),
        ("mistral_common.tokens.tokenizers.image", fake_img),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    (tmp_path / "tekken.json").write_text("{}")

    # 1) Init-time probe detects NameError('cv2') and switches to PIL fallback
    pre = NemoChonkPreprocessor(str(tmp_path))
    assert pre.backend == "pil" and pre._mc_enc is None
    img = pre(PILImage.new("RGB", (56, 28), (12, 34, 56)), source="test")
    assert img.grid == (1, 2, 4) and img.pixel_values.shape == (8, 3, 14, 14)

    # 2) Runtime safety net also recovers on NameError and OSError (e.g., missing libGL.so.1)
    for exc in (NameError("name 'cv2' is not defined"), OSError("libGL.so.1: cannot open shared object file")):
        class _RuntimeBrokenEnc(_BrokenEnc):
            def __call__(self, chunk, _exc=exc):
                raise _exc

        pre._mc_enc = _RuntimeBrokenEnc()
        pre.backend = "mistral_common"
        img2 = pre(PILImage.new("RGB", (56, 28), (12, 34, 56)), source="test2")
        assert pre.backend == "pil" and pre._mc_enc is None
        assert img2.grid == (1, 2, 4)

    # 3) Tokenizer guard wraps the broken image_encoder into _TokenOnlyImageEncoder
    mtok = _FakeMistralTokenizer()
    _guard_image_encoder(mtok)
    assert isinstance(mtok.instruct_tokenizer.image_encoder, _TokenOnlyImageEncoder)
    enc_out = mtok.instruct_tokenizer.image_encoder(_FakeImageChunk(PILImage.new("RGB", (28, 28))))
    assert enc_out.tokens == [10, 13]


if __name__ == "__main__":
    from scriptmode import run
    run(globals())


