"""LingSante-3.1-air-VL's text model as a description (ENG-595; design D2, 3.6): its layers as library ops, the
whole forward as sites. Run on the host, the description is the model's torch reference; there is no other reference
file, no engine and no serving module.

    describe(cfg, loaded, device="cpu", max_len=32768, dtype=bf16, list_keys=LIST_KEYS, mla=MLA, stored=STORED,
             shared=SHARED, mla_tile=None, commit_graph=COMMIT_GRAPH) -> Model
    Parts(cfg, loaded, ...)            the ops of one loaded model: a layer's `mixer`, `mlp`, the norms (`norm`,
                                       `post_norm`), `embed`, `head`, `residual`
    host_loaded(cfg, tensors, dtype=None) -> Loaded
                                       the release's tensors (the BF16 VL checkpoint's names) in the pack's form, as
                                       plain tensors: KDA's q, k and v projections and convolutions joined in that
                                       order, each MoE layer's experts as one plain bank (`w13` [E, 2I, H] gate rows
                                       first, `w2` [E, H, I]); `dtype`: every floating tensor cast to it (fp32: exact)
    CAPS, PREFILL_TOK_S                what the generic serving object reads (path.md Part 2); JOINT: the joint pass
                                       declared (round 4 D4b), off until its device proof
    COMMIT_GRAPH                       KDA's parked commit captured with the block's graphs (round 4 D1), off until
                                       its device proof
    KERNELS                            the device's kernel groups, by op
    FAMILY, serve(a, ctx), manifest()  the record the generic serving object takes (engine/methods/serving/build.py),
                                       the registry's builder over it, the fingerprint's modules (MODULES); the
                                       record's `vision` is lingsante/vision.py `serve_hooks` (round 4 V7): the
                                       tower from the pack's vision/ folder, text only without one
    served(family=FAMILY), check_served(model, caps)
                                       what `serve` builds from: the record with its description checked at load
                                       (round 4 R4-Cpp-2): KDA's block records bound by reference (`commit_graph`
                                       off) are refused with a context class (MLA "split") or the joint pass;
                                       `describe` and `Parts` take every form

The forward, two sites a layer (the plain pre-norm shape): the embedding (`model.word_embeddings`, as stored), layer
0's `input_layernorm` as the residual's begin; the attention site closed with the layer's `post_attention_layernorm`;
the MLP site closed with the next layer's `input_layernorm` (after the last layer, `model.norm`); the head
(`lm_head`), the pick. Before site 0, `embed.image_rows` (ENG-595 round 4 V5, design D57): a prompt chunk of a
sequence with images (its state's `mm`, engine/methods/mm_layout.py `LayoutMM` with lingsante/vision.py's layout)
takes the tower's rows over the placeholders' and layer 0's norm again over them (the residual's pre-site seam with
`input_layernorm`), and stages the rotary of its rows whose position is not the staged one, which the latent
attention reads (`rope_from="staged"`, V6); a text chunk, a decode step and a block pass as they were.

  - KDA (every layer but the MLA ones): `mix.gdn` with a decay a key channel (`dt_bias` one a channel, `A_log` one
    a head), the gate bounded below by `kda_lower_bound`, the f and b gate rows read in fp32 (`Linear(f32=True)` over
    `f_proj | b_proj`), beta rounded to the rows' dtype after its sigmoid, the parked commit, the output norm gated by
    the sigmoid of `g_proj`; `qkv_proj | g_proj` is its q | k | v | z, `conv1d` the three short convolutions in q, k,
    v order.
  - MLA (every `layer_group_size`-th layer and any tail): `attn.mla`'s full kind, the query read directly
    (`q_proj`), the latent normed (`kv_a_layernorm`) and its rotary part turned (interleaved pairs, `rope_theta`), kv_b
    absorbed, one gate value a head (`g_proj`), no norm after `dense`, the softmax scale (nope + rope) ** -0.5.
  - MLP: the first `first_k_dense_replace` layers a dense SwiGLU; then `mlp.moe`: the router's fp32 scores (sigmoid,
    unrounded logits), its bias for the choice in `n_group` groups of which `topk_group` stay (a group scoring its two
    best), the top `num_experts_per_tok`, the chosen scores renormalised (1e-20) times `routed_scaling_factor`; the
    experts, the combine, one shared expert, joined by an add. A layer with a SwiGLU limit clamps after the activation,
    min(silu(g), L) * clamp(u, -L, L), for its routed experts (`Experts(clamp=(g*, L))`) and its shared one (`act=`).
    With `shared="bank"` (ENG-605 round 4 D6) the shared expert is the bank's expert E instead: the router's ids take
    one more slot, id E with weight 1, its pair runs with the routed ones (its own clamp pair: k_moe_clamp.Shared, or
    `SharedPairs` for plain experts) and the combine adds it in fp32 before its one rounding; no `mlp.dense`, no add.

Every product, norm and sum computes in fp32 and rounds to the rows' dtype where the device's kernels round: in bf16
(the served dtype) a row's bits are the kernels' arithmetic, a row at a time; in fp32 nothing rounds, which is the
reference E1 holds to the vendor's fp32 model. The clamp's gate limit g* (E0, tools/clamp_threshold.py) stands for
L only under bf16 rounding (bf16(silu(min(g, g*))) == min(bf16(silu(g)), L)); in fp32 the clamp is its definition.

The host's kernel group is this file's (`host_rows`, `host_norm`, `host_rot`, `add_rms`, `gated_rows`, `pairs`) and
Hy4-flash's references for the latent attention (engine/models/hy4_flash/kernels.py `mm_reference`,
`mla_rows_reference`). The device's group (`KERNELS`, ENG-605), in bf16, each kernel called as its family calls it:

  - EXL3 projections on tools/fn_kernels.dense to BLOCK_ROWS rows (the rates LFM2.5's rule names, DENSE_K), past them
    tools/exl3_linear.exl3_matmul; a projection read as stored (fp16 or bf16) on Hy4-flash's `gemv` at any row count
    (`dev_rows`: one program an output element, so a row's bits are its one-row call's); with `stored="tile"` (ENG-605
    round 4 P2) a call of at least TILE_MIN_ROWS rows (a prompt chunk's) and at most TILE_MAX_K columns on
    tools/k_gemv_tile.gemv instead: a tile of outputs a program, each element `gemv`'s own sum (`dev_rows_tile`); the f
    gate rows come out of their EXL3 block
    in fp32 (names.LAYOUT's fp32_out), as `Linear(f32=True)` keeps them on the host
  - KDA on tools/k_gdn_kc (the parked rows handed to the row kernel, their count read and zeroed on the device); its
    output norm on tools/fn_kernels.gated_norm
  - the latent attention on Hy4-flash's `norm`, `rot`, `mm` and `mla_rows`; with `mla="split"` (ENG-605 D3, design B1)
    its rows on tools/k_mla_full.split instead: keys in fixed 512-key chunks, a tree's paths through "anc", the class in
    the graph key (the host's form: k_mla_full.split_reference); with `mla_tile` (round 4 P4, "split" only) a prompt
    chunk's rows on its query-tiled program, `mla_tile` rows a program, each row the row program's bits (the host's
    form: k_mla_full.split_tiled_reference); decode steps and blocks unchanged
  - the router's fp32 scores on `gemv` (a prompt chunk's with `stored="tile"` on tools/k_gemv_tile), the grouped
    choice on tools/k_route_groups
  - an EXL3 bank's experts on tools/k_moe_clamp.pairs (its two launches, the clamp between where the layer has one);
    a prompt chunk in one grouped call on the shared tools/fn_prefill_kernels.moe_grouped, a layer with a limit on
    tools/k_moe_clamp.chunk (the same launches, the clamp between); plain experts (a random test model's) on `pairs`;
    the combine on tools/fn_kernels.moe_combine; with `shared="bank"` the shared expert in the same bank launches as
    its last expert (`bank_with_shared`: one tools/fn_kernels.MoEBank of E + 1, the bank's kernels unchanged), the
    layers with a limit on tools/k_moe_clamp.Shared (the routed pair and the shared slot's own between the launches)
  - the norms and the residual seam on LFM2.5's `add_rms`
"""

from __future__ import annotations

import dataclasses
import types

import torch
import torch.nn.functional as F

from engine.methods.formats.bf16 import Plain
from engine.methods.ops.attn_mla import AttnMLA
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.image_rows import ImageRows
from engine.methods.ops.linear import Linear
from engine.methods.ops.mix_gdn import MixGDN
from engine.methods.ops.mlp_combine import Combine
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.mlp_moe import Experts, MoE
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_add import ResidualAdd
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.manifest import Manifest
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.methods.serving.loader import Loaded
from engine.models.adapter import Capabilities
from engine.models.lingsante import names as N
from engine.models.lingsante import vision as LV

#: the most rows a block takes (the row kernels' own limit, ANC = 33; the cut's default)
BLOCK_ROWS = 32
#: a prompt chunk's rows, the caches' anchor grid; provisional until the box's prompt rate (WP13) says otherwise
CHUNK_ROWS = 2048
#: the latent attention's list width: a non-chain block's longest read (the load-time self-check's tree on its prompt)
LIST_KEYS = 128
#: the latent attention's row kernel: "rows" (Hy4-flash's serial `mla_rows`, a tree's rows by a list of LIST_KEYS) or
#: "split" (tools/k_mla_full, ENG-605 D3: up to 512 keys `mla_rows`' bits, past them within WP12's P3 rule; no list).
#: B1 moved it to "split" once, in round 4's window C''', with COMMIT_GRAPH (R4-Cpp-2, round4/window-Cppp.md)
MLA = "split"
MLA_KINDS = ("rows", "split")
#: the latent attention's prompt program with MLA "split" (ENG-605 round 4 P4): 0 (the row program, one row a program,
#: D3's) or the rows a program of tools/k_mla_full's query-tiled program (a chunk's keys loaded once for the program's
#: rows, each row's own sums in the row program's order: its bits, EQ). It moves off 0 only after its device proof
#: (ling3-serve/round4/P4/device-todo.txt); decode steps and blocks never take it. `mla_tile` None (the default) is
#: MLA_TILE with "split" and 0 with "rows", so an explicit "rows" description never meets a tile. Tile 2 since round
#: 4 window D' (T1 to T3 equal to the bit on the device; flip rule: 0.941x at 32k, 0.986x at 8k)
MLA_TILE = 2
MLA_TILES = (0, 2, 3)
#: the product of a weight read as stored (the routers, KDA's b gate, MLA's head gate): "gemv" (Hy4-flash's, one
#: program an element, at every row count) or "tile" (ENG-605 round 4 P2: a call of at least TILE_MIN_ROWS rows and at
#: most TILE_MAX_K columns on tools/k_gemv_tile.gemv, a tile of outputs a program, each element `gemv`'s own sum;
#: decode and blocks stay on `gemv`). It moves to "tile" only after its device proof equals `gemv` to the bit
#: (ling3-serve/round4/P2/device-todo.txt, device-todo-2.txt)
STORED = "gemv"
STORED_KINDS = ("gemv", "tile")
#: the shared expert: "dense" (its own `mlp.dense` beside the routed ones: the gate and up products, the activation,
#: the down product, each rounded to bf16, joined to the combine's bf16 output by a bf16 add) or "bank" (ENG-605 round 4
#: D6: it rides the routed bank as expert E, as tools/fn_kernels' MoEBank holds Flash-Next's: one more slot a row, id E
#: with weight 1, its pair in the bank's launches with its own clamp pair, its fp32 output in the combine's sum, rounded
#: once). Not the "dense" bits (the bank's K order and one rounding fewer): B1 moves it to "bank" once, in round 4's
#: window C, after its device proof (ling3-serve/round4/D6/device-todo.txt)
SHARED = "dense"
SHARED_KINDS = ("dense", "bank")
#: the rows the shared slot's constant columns (id E, weight 1) are made for at bind time; a call of more rows makes
#: its own
SLOT_ROWS = CHUNK_ROWS
#: the fewest rows a call takes on the tile: past a verify block's 33 (a prompt chunk's), so decode and blocks keep
#: their kernel and graphs
TILE_MIN_ROWS = 64
#: rows and outputs a tile program takes (tools/k_gemv_tile TM, TN; no part of the bits)
STORED_TILE = (8, 8)
#: the most columns a call takes on the tile: one step of the row kernel's K loop (tools/k_gemv_tile KB_MAX); a wider
#: call goes to `gemv` (round 4 P2's device twin differed at K 4,097 only, where the loop takes a second step; the
#: release's stored products all have K 2,560)
TILE_MAX_K = 4096
#: host products, norms and the router take any row count
ANY_ROWS = 1 << 30
#: the EXL3 rates tools/fn_kernels.dense takes (LFM2.5's rule, engine/models/lfm2_moe/engine.py DENSE_K: the same
#: kernel, the same rates; not imported, that module is LFM2.5's engine)
DENSE_K = (2, 3, 4, 5, 6, 7, 8, 15, 25, 35)
#: E0's gate limits (tools/clamp_threshold.py): for each SwiGLU limit L, the bf16 gate value g* with
#: bf16(silu(min(g, g*))) == min(bf16(silu(g)), L) for every bf16 g
GATE_LIMITS = {4.0: 4.0625, 5.0: 5.03125, 7.0: 7.0}

#: the joint pass (ENG-607 round 4 D4b): the decoding lanes' blocks in one pass over the generic object
#: (engine/methods/serving/serving.py `JointServing`, `Runtime.verify_multi`), a plain step joined as a one-row block
#: (`joint_plain`); each lane's rows its lone call's (EQ). False: lanes take turns. It moves to True only after window
#: E's device proof (ling3-serve/round4/D4b/device-todo.txt); it moves no bit
JOINT = False
#: the commit captured (ENG-607 round 4 D1): KDA's parked commit and the latent attention's row moves replayed from one
#: graph a (block rows, path length, moved) on the slot's graph cache (passes/runtime.py `commit`), its block's records
#: copied into the row buffers' scratch (`mix.gdn` capture_commit); the eager commit's bits (EQ). False: the commit runs
#: eagerly. It moved to True with MLA "split" in one commit (round 4 R4-Cpp-2: split's verify graphs of two classes on
#: one row-buffer key need the commit's records fixed); it moves no bit and no plan digest
COMMIT_GRAPH = True
#: the caches keep the grid (`grid_only`, ENG-607 round 4 D4a-G): the prompt pass's projections and its latent attention
#: give other bits for other cuts of a call's rows, so a follow-up resumes only at a 2,048 line a grid read wrote (EQ)
CAPS = Capabilities(caches=True, side_slots=True, anchor_grid=CHUNK_ROWS, shadow=False, joint_verify=JOINT,
                    side_lane=False, joint_plain=JOINT, conductor={"notes": False}, chat_first=False, head_mark=False,
                    prompt_rows=False, reread_end=False, grid_only=True)
#: the measured prompt rate: a warm, cold 32,768-token prompt through the server (ENG-601 WP15 rules R1, 2026-11-24, the
#: 4.05 pack on the DGX Spark, 2,048-row chunks, round 4 P1's grouped experts: 30.81 and 30.88 s; the script path
#: agrees, 30.42 and 30.69 s); what the server prices a cold read at. Before P1: 694 (47.15 and 47.26 s); WP13's 170
#: held an extension's first build.
PREFILL_TOK_S = 1062.0

#: the device's kernel groups (path.md Part 2): op -> (rows and blocks, a prompt chunk)
KERNELS = {
    "linear": ("tools/fn_kernels.dense to 32 rows", "tools/exl3_linear.exl3_matmul"),
    "mix.gdn": ("tools/k_gdn_kc.py (the per-channel decay's row kernels)", "the same rows as a chain"),
    "norm.gated": ("tools/fn_kernels.gated_norm", "the same"),
    "attn.mla": ("engine/models/hy4_flash/kernels.py norm, rot, mm, mla_rows (MLA \"split\": tools/k_mla_full.split)",
                 "the same at T rows"),
    "route.topk": ("engine/models/hy4_flash/kernels.py gemv, tools/k_route_groups.py",
                   "the same (STORED \"tile\": tools/k_gemv_tile.gemv for the scores)"),
    "mlp.experts": ("tools/k_moe_clamp.py (the bank's two launches, the clamp between)",
                    "tools/fn_prefill_kernels.moe_grouped, one call a chunk; a layer with a limit tools/k_moe_clamp.chunk "
                    "(the same launches, the clamp between)"),
    "linear (as stored)": ("engine/models/hy4_flash/kernels.py gemv",
                           "the same (STORED \"tile\": tools/k_gemv_tile.gemv)"),
    "mlp.combine": ("tools/fn_kernels.moe_combine", "the same"),
    "mlp.dense (shared expert)": ("tools/fn_kernels.dense, its activation in torch (SHARED \"bank\": none, the bank's "
                                  "launches as expert E, k_moe_clamp.Shared where a limit is)",
                                  "tools/exl3_linear.exl3_matmul (SHARED \"bank\": the experts' chunk call)"),
    "residual.add": ("engine/models/lfm2_moe/kernels.py add_rms", "the same"),
}

#: the model's name in ops/prices/ and models/
MODEL_ID = "lingsante-3.1-air-vl"
#: the files that compute its rows (fp4: written by hand, `files()` follows only `tools` imports): this package, the
#: ops it is built from with their base, the formats, the passes that run it, the shared loader and the readers and
#: kernels it takes from other packages; tests/test_family_lingsante.py holds the list to the import closure
MODULES = ("engine/models/lingsante/__init__.py", "engine/models/lingsante/config.py",
           "engine/models/lingsante/describe.py", "engine/models/lingsante/names.py",
           "engine/models/lingsante/vision.py", "engine/methods/mm_layout.py",
           "engine/methods/ops/attn_mla.py", "engine/methods/ops/base.py", "engine/methods/ops/embed.py",
           "engine/methods/formats/exl3.py", "engine/models/lfm2_moe/kernels.py",
           "engine/methods/ops/head.py", "engine/methods/ops/image_rows.py", "engine/methods/ops/linear.py",
           "engine/methods/ops/mix_gdn.py",
           "engine/methods/ops/mlp_combine.py", "engine/methods/ops/mlp_dense.py", "engine/methods/ops/mlp_moe.py",
           "engine/methods/ops/norm_gated.py", "engine/methods/ops/pick.py", "engine/methods/ops/registry.py",
           "engine/methods/ops/residual_add.py", "engine/methods/ops/route_topk.py",
           "engine/methods/execution.py",
           "engine/methods/formats/base.py", "engine/methods/formats/bf16.py",
           "engine/methods/formats/expert_bank.py", "engine/methods/formats/mxfp4.py",
           "engine/methods/passes/graphs.py", "engine/methods/passes/plan.py", "engine/methods/passes/runtime.py",
           "engine/methods/passes/stage.py", "engine/methods/passes/state.py", "engine/methods/serving/loader.py",
           "engine/models/state.py",
           "engine/models/hy4_flash/kernels.py", "engine/models/lfm2_moe/load.py", "engine/models/lfm2_moe/pack.py",
           "engine/settings.py", "engine/vision.py")


# ------------------------------------------------------------------ the host's kernel group
def host_rows(x, w, out=None, f32=False):
    """x [M, K] @ w [N, K]^T a row at a time (a CPU's library product may round a row by the rows beside it): both
    widened to fp32 (a stored bf16 or fp16 weight exactly), summed in fp32, rounded to x's dtype (`f32`: kept)."""
    wf = w.float()
    if x.shape[0] == 0:
        y = torch.empty(0, w.shape[0], dtype=torch.float32, device=x.device)
    else:
        y = torch.cat([F.linear(x[i:i + 1].float(), wf) for i in range(x.shape[0])])
    y = y if f32 else y.to(x.dtype)
    return y if out is None else out.copy_(y)


def dev_rows(x, w, out=None, f32=False):
    """The device's product of a weight read as stored (bf16, fp16 or fp32 [N, K]) and bf16 rows x [M, K]: Hy4-flash's
    `gemv`, one program an output element summing in fp32, so a row's bits do not depend on M; rounded to x's dtype
    (`f32`: kept)."""
    from engine.models.hy4_flash import kernels as K
    y = K.gemv(x.contiguous(), w)
    y = y if f32 else y.to(x.dtype)
    return y if out is None else out.copy_(y)


def dev_rows_tile(x, w, out=None, f32=False):
    """`dev_rows` with a prompt chunk's calls tiled (ENG-605 round 4 P2): at least TILE_MIN_ROWS rows of at most
    TILE_MAX_K columns on tools/k_gemv_tile.gemv (a tile of STORED_TILE rows and outputs a program, each element
    `gemv`'s own sum, the same roundings after); fewer rows or more columns on `gemv` as `dev_rows` (decode and blocks:
    the same kernel and graphs)."""
    if x.shape[0] < TILE_MIN_ROWS or x.shape[1] > TILE_MAX_K:
        return dev_rows(x, w, out=out, f32=f32)
    from tools import k_gemv_tile as KT
    y = KT.gemv(x.contiguous(), w, *STORED_TILE)
    y = y if f32 else y.to(x.dtype)
    return y if out is None else out.copy_(y)


def _norm_row(x, w, eps):
    dt = x.dtype
    xf = x.float()
    n = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(dt)
    return n if w is None else (w.float() * n.float()).to(dt)


def host_norm(x, w, eps, out=None):
    """The RMS norm of rows x [B, K], a row at a time: normalised in fp32 and rounded to x's dtype, times w, rounded
    (upstream's RMSNorm: weight * normed.to(dtype)); `out` may be x itself."""
    y = torch.cat([_norm_row(x[i:i + 1], w, eps) for i in range(x.shape[0])])
    if out is None:
        return y
    out.copy_(y)
    return out


def host_rot(x, cos, sin, d0):
    """The rotary on x [B, G, D] in place on interleaved pairs from channel d0 (cos, sin [B, pairs]), a row at a time
    in fp32, rounded to x's dtype. Both halves are computed before either is written (in fp32 `.float()` is a view)."""
    n = cos.shape[1]
    for m in range(x.shape[0]):
        a, b = x[m, :, d0:d0 + 2 * n:2].float(), x[m, :, d0 + 1:d0 + 2 * n:2].float()
        c, s = cos[m].float(), sin[m].float()
        even, odd = (a * c - b * s).to(x.dtype), (b * c + a * s).to(x.dtype)
        x[m, :, d0:d0 + 2 * n:2] = even
        x[m, :, d0 + 1:d0 + 2 * n:2] = odd


def add_rms(h, d, w, eps, **kw):
    """(h + d, its norm times w), a row at a time, in h's dtype (d None: no add)."""
    if d is not None:
        h = (h.float() + d.float()).to(h.dtype)
    return h, host_norm(h, w, eps)


def _gated_row(o, z, w, eps, sigmoid):
    dt = o.dtype
    v = o.float()
    n = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)).to(dt)
    y = (w.float() * n.float()).to(dt)
    g = torch.sigmoid(z.float()) if sigmoid else F.silu(z.float())
    return (y.float() * g).to(dt)


def gated_rows(o, z, w, eps, sigmoid):
    """`norm.gated`'s rows in o's dtype, a row at a time (its bf16 reference rounds to bf16 whatever the rows)."""
    return torch.cat([_gated_row(o[i:i + 1], z[i:i + 1], w, eps, sigmoid) for i in range(o.shape[0])])


def act(g, u, dtype, gate_max=None, up_lim=None):
    """A SwiGLU's activation of fp32 gate and up values that hold `dtype`'s values: in bf16 the bank kernels'
    roundings, bf16(bf16(silu(g)) u) with silu(g) = g / (1 + exp(-g)), the up clamped to [-up_lim, up_lim] and the
    gate to at most gate_max before the SiLU; in fp32 nothing rounds and the clamp is its definition,
    min(silu(g), up_lim) * clamp(u, -up_lim, up_lim). -> fp32."""
    if up_lim is not None:
        u = u.clamp(min=-up_lim, max=up_lim)
    if dtype == torch.float32:
        a = F.silu(g)
        return (a if up_lim is None else a.clamp(max=up_lim)) * u
    if up_lim is not None:
        g = g.clamp(max=gate_max)
    s = (g / (1.0 + torch.exp(-g))).to(dtype).float()
    return (s * u).to(dtype).float()


def pairs(n, ids, bank, gate_max=None, up_lim=None):
    """Every (row, slot) pair through its plain expert, a pair at a time: the gate and up products rounded to the
    rows' dtype, the activation (`act`, clamped when a limit is given), the down product -> yd [M S, H] fp32."""
    M, S = ids.shape
    I = bank.w13.shape[1] // 2
    dt = n.dtype
    out = []
    for p, e in enumerate(ids.reshape(-1).tolist()):
        xr = n[p // S].float()
        w13 = bank.w13[e].float()
        g = (w13[:I] @ xr).to(dt).float()
        u = (w13[I:] @ xr).to(dt).float()
        out.append(bank.w2[e].float() @ act(g, u, dt, gate_max, up_lim))
    if not out:
        return torch.empty(0, n.shape[1], dtype=torch.float32, device=n.device)
    return torch.stack(out)


class SharedPairs:
    """`pairs` for a plain bank with the shared expert as id bank.E (SHARED "bank" on plain experts: the host's
    description, a random test model's device one): a routed pair as `pairs` computes it with the pair the op hands
    in, the shared pair through its own weights (gate [I, H], up [I, H], down [H, I]) with its own clamp pair
    `limits` = (gate_max, up_lim), either None: unclamped."""

    def __init__(self, gate, up, down, limits=(None, None)):
        self.gate, self.up, self.down, self.limits = gate, up, down, tuple(limits)

    def __repr__(self) -> str:
        return f"lingsante.SharedPairs{self.limits}"

    def __call__(self, n, ids, bank, gate_max=None, up_lim=None):
        M, S = ids.shape
        I = bank.w13.shape[1] // 2
        dt = n.dtype
        out = []
        for p, e in enumerate(ids.reshape(-1).tolist()):
            xr = n[p // S].float()
            if e == bank.E:
                g = (self.gate.float() @ xr).to(dt).float()
                u = (self.up.float() @ xr).to(dt).float()
                out.append(self.down.float() @ act(g, u, dt, *self.limits))
                continue
            w13 = bank.w13[e].float()
            g = (w13[:I] @ xr).to(dt).float()
            u = (w13[I:] @ xr).to(dt).float()
            out.append(bank.w2[e].float() @ act(g, u, dt, gate_max, up_lim))
        if not out:
            return torch.empty(0, n.shape[1], dtype=torch.float32, device=n.device)
        return torch.stack(out)


def shared_slot(select, E: int, cols):
    """`route.topk`'s select with the shared expert in one more slot a row (SHARED "bank"): (ids, wts) -> ids
    [M, k + 1] with id E last, wts [M, k + 1] with weight 1 there. `cols`: the constant columns (int32 E, fp32 1)
    made at bind time on the rows' device, of SLOT_ROWS rows (a view of their first M; a call of more makes its own)."""
    ci, cw = cols

    def run(x):
        ids, wts = select(x)
        M = ids.shape[0]
        if M <= ci.shape[0]:
            a, b = ci[:M], cw[:M]
        else:
            a, b = ids.new_full((M, 1), E), wts.new_ones((M, 1))
        return torch.cat((ids, a), 1), torch.cat((wts, b), 1)
    run.__qualname__ = f"{getattr(select, '__qualname__', 'select')}+shared"
    return run


def bank_with_shared(experts, blocks, device):
    """The layer's routed experts and its shared expert (`blocks`: gate, up, down EXL3Blocks) as one
    tools/fn_kernels.MoEBank, the shared expert last (id E, the bank's own convention); `experts` the pack's holder
    (lfm2_moe/load.py ExpertsEXL3) or a bank of the routed experts (its tensors are taken, nothing is copied)."""
    from tools import exl3_linear as X
    from tools import fn_kernels as FK
    if not all(isinstance(b, X.EXL3Block) for b in blocks):
        raise ValueError("SHARED 'bank' on an EXL3 bank takes the shared expert's EXL3 blocks: "
                         f"got {[type(b).__name__ for b in blocks]}")
    if isinstance(experts, FK.MoEBank):
        trip = [tuple(tuple(experts.keep[9 * e + 3 * j: 9 * e + 3 * j + 3]) for j in range(3)) for e in range(experts.n)]
        H, I = experts.H, experts.I
    else:
        trip = [tuple((b.t, b.suh[0], b.svh) for b in e) for e in experts.blocks]
        H, I = experts.blocks[0][0].K, experts.blocks[0][0].N
    g, u, d = blocks
    if (g.K, g.N, u.K, u.N, d.K, d.N) != (H, I, H, I, I, H):
        raise ValueError(f"the shared expert {[(b.N, b.K) for b in blocks]} is not the routed experts' shape "
                         f"(gate and up {I} x {H}, down {H} x {I}): one bank holds one shape")
    trip.append(tuple((b.t, b.suh[0], b.svh) for b in blocks))
    return FK.MoEBank(trip, device)


def shared_act(up_lim=None, gate_max=None):
    """`mlp.dense`'s act(gu, I) for a shared expert: `act` over its gate | up rows, in their dtype."""
    def run(gu, I):
        return act(gu[:, :I].float(), gu[:, I:].float(), gu.dtype, gate_max, up_lim).to(gu.dtype)
    run.__qualname__ = f"lingsante.shared_act.{up_lim}"
    return run


def rope_inv(cfg):
    """The latent rotary's frequencies, fp32 [rope / 2]: pair j turns by 1 / theta ** (2 j / rope) a position."""
    dim = cfg.qk_rope_head_dim
    return 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))


def rope_table(cfg, max_len: int, dtype=torch.bfloat16):
    """cos, sin [positions, rope / 2] of the latent's rotary, each in fp32 then rounded to `dtype`."""
    inv = rope_inv(cfg)
    f = torch.arange(max_len, dtype=torch.float32)[:, None] * inv[None, :]
    return f.cos().to(dtype), f.sin().to(dtype)


# ------------------------------------------------------------------ the release's tensors in the pack's form
def host_loaded(cfg, tensors, dtype=None) -> Loaded:
    """`tensors`: release key -> tensor (any subset of whole layers; `model.word_embeddings`, `model.norm` and
    `lm_head` where present). -> Loaded with W by the pack's canonical names (a projection's as base + ".weight"),
    no cuts, and each present MoE layer's experts as a plain bank."""
    def cast(t):
        return t.to(dtype) if dtype is not None and t.is_floating_point() else t
    bases = {b for b, _, _ in N.projections(cfg, experts=False)}
    W, fused, banks = {}, {}, {}
    for key, holder, rows in N.release(cfg):
        if key not in tensors:
            continue
        t = tensors[key]
        m = N.EXPERT_RE.match(N.canonical(key))
        if m:
            li, e, w = int(m.group(1)), int(m.group(2)), m.group(3)
            banks.setdefault(li, {}).setdefault(e, {})[w] = cast(t)
            continue
        name = holder + ".weight" if holder in bases else holder
        if rows is None:
            W[name] = cast(t)
        else:
            fused.setdefault(name, {})[rows[0]] = cast(t)
    for name, parts in fused.items():
        if len(parts) != len(N.STREAMS):
            raise ValueError(f"{name}: {len(parts)} of q, k and v present")
        W[name] = torch.cat([parts[a] for a in sorted(parts)])
    experts = {}
    for li, by in banks.items():
        if sorted(by) != list(range(cfg.num_experts)) or any(len(v) != 3 for v in by.values()):
            raise ValueError(f"layer {li}: {len(by)} of {cfg.num_experts} experts, each gate, up and down")
        w13 = torch.stack([torch.cat([by[e]["gate_proj"], by[e]["up_proj"]]) for e in range(cfg.num_experts)])
        w2 = torch.stack([by[e]["down_proj"] for e in range(cfg.num_experts)])
        experts[li] = types.SimpleNamespace(w13=w13, w2=w2, E=cfg.num_experts)
    return Loaded(idx=None, W=W, cuts={}, experts=experts)


# ------------------------------------------------------------------ the ops
class Parts:
    """The ops of one loaded model (`loaded`: W by canonical names, the cuts of padded projections, each MoE layer's
    experts), on `device`, in `dtype`, for sequences of up to `max_len` rows."""

    def __init__(self, cfg, loaded, device="cpu", max_len: int = 32768, dtype=torch.bfloat16,
                 list_keys: int = LIST_KEYS, mla: str = MLA, stored: str = STORED, shared: str = SHARED,
                 mla_tile: int | None = None, commit_graph: bool = COMMIT_GRAPH):
        if mla not in MLA_KINDS:
            raise ValueError(f"mla {mla!r}: one of {MLA_KINDS}")
        if mla_tile is None:
            mla_tile = MLA_TILE if mla == "split" else 0
        if mla_tile not in MLA_TILES:
            raise ValueError(f"mla_tile {mla_tile!r}: one of {MLA_TILES}")
        if mla_tile and mla != "split":
            raise ValueError(f"mla_tile {mla_tile} is the split kernel's prompt program (its rows' bits): mla \"split\", "
                             f"not {mla!r}")
        if stored not in STORED_KINDS:
            raise ValueError(f"stored {stored!r}: one of {STORED_KINDS}")
        if shared not in SHARED_KINDS:
            raise ValueError(f"shared {shared!r}: one of {SHARED_KINDS}")
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        if self.cuda and dtype != torch.bfloat16:
            raise ValueError(f"on a device LingSante computes in bf16 (its kernels' dtype), not {dtype}")
        self.cfg, self.W, self.experts, self.dtype = cfg, loaded.W, loaded.experts, dtype
        self.cuts, self.list_keys = loaded.cuts, int(list_keys)
        cos, sin = rope_table(cfg, max_len, dtype)
        self.cos, self.sin = cos.to(self.device).contiguous(), sin.to(self.device).contiguous()
        from engine.models.hy4_flash import kernels as K
        if self.cuda:
            from engine.methods.formats.exl3 import Exl3
            from engine.models.lfm2_moe import kernels as LK
            self.fmts = [Exl3(rows_max=BLOCK_ROWS, kernel="dense", rates=DENSE_K, cuts=self.cuts or None),
                         Plain(rows=dev_rows_tile if stored == "tile" else dev_rows, rows_max=ANY_ROWS,
                               cuts=self.cuts or None)]
            self.mla_g = types.SimpleNamespace(norm=K.norm, rot=K.rot, mm=K.mm, rows=K.mla_rows)
            self.add_rms = LK.add_rms
        else:
            self.fmts = [Plain(rows=host_rows, rows_max=ANY_ROWS, cuts=self.cuts or None)]
            self.mla_g = types.SimpleNamespace(norm=host_norm, rot=host_rot, mm=K.mm_reference,
                                               rows=K.mla_rows_reference)
            self.add_rms = add_rms
        self.mla_kind, self.stored, self.shared, self.mla_tile = mla, stored, shared, int(mla_tile)
        self.commit_graph = bool(commit_graph)
        if shared == "bank":
            # the shared slot's constant columns, made here (never inside a capture): id E, weight 1
            self.slot = (torch.full((SLOT_ROWS, 1), cfg.num_experts, dtype=torch.int32, device=self.device),
                         torch.ones(SLOT_ROWS, 1, dtype=torch.float32, device=self.device))
        if mla == "split":
            # the path members on the same group (attn.mla reads every row through them; a tree's paths by "anc", so
            # no list)
            from tools import k_mla_full as KF
            for k, v in vars(KF.group(device=self.cuda, tile=self.mla_tile)).items():
                setattr(self.mla_g, k, v)
            self.list_keys = 0

    @staticmethod
    def pre(li: int) -> str:
        return f"layers.{li}."

    def linear(self, name: str, parts: tuple = (), f32: bool = False) -> Linear:
        """`name`'s weight, or its parts' products side by side (the pack stores them apart)."""
        if not parts:
            return Linear(self.W[name + ".weight"], self.fmts, label=name, f32=f32)
        p = name.rsplit(".", 1)[0] + "."
        return Linear(None, self.fmts, parts=[self.W[p + q + ".weight"] for q in parts], label=name, f32=f32)

    def embed(self) -> Embed:
        return Embed(self.W["word_embeddings.weight"])

    def image_rows(self) -> ImageRows:
        """Site 0's pre-site op: a prompt chunk's image rows, and the rotary rows the latent attention reads staged."""
        return ImageRows(rope=(self.cos, self.sin, rope_inv(self.cfg)))

    def head(self) -> Head:
        return Head(self.W["lm_head.weight"], self.fmts)

    def residual(self) -> ResidualAdd:
        return ResidualAdd(self.add_rms, self.cfg.rms_norm_eps)

    def kda(self, li: int) -> MixGDN:
        c, a = self.cfg, self.pre(li) + "attention."
        W, H, D = self.W, c.num_attention_heads, c.head_dim
        fp32 = self.dtype == torch.float32
        kernels = None
        if self.cuda:
            from tools import k_gdn_kc as KC
            kernels = KC.KERNELS
        return MixGDN(li, self.linear(a + "qkvz", ("qkv_proj", "g_proj")), self.linear(a + "fb", ("f_proj", "b_proj"),
                                                                                       f32=True),
                      self.linear(a + "o_proj"), W[a + "conv1d.weight"], W[a + "A_log"], W[a + "dt_bias"],
                      W[a + "o_norm.weight"], H, H, D, D, c.rms_norm_eps, sigmoid_gate=True, dtype=self.dtype,
                      decay="channel", gate="bounded", lower=c.kda_lower_bound, beta_dtype=self.dtype,
                      commit="parked", norm_rows=gated_rows if fp32 else None, kernels=kernels,
                      capture_commit=self.commit_graph)

    def mla(self, li: int) -> AttnMLA:
        c, a = self.cfg, self.pre(li) + "attention."
        return AttnMLA(li, "full", self.linear(a + "g_proj"), None, None, self.linear(a + "q_proj"),
                       self.linear(a + "kv_a_proj_with_mqa"), self.W[a + "kv_a_layernorm.weight"],
                       self.linear(a + "dense"), None, c.num_attention_heads, c.qk_head_dim, c.qk_nope_head_dim,
                       c.qk_rope_head_dim, c.v_head_dim, c.kv_lora_rank, c.rms_norm_eps, self.mla_g, dtype=self.dtype,
                       kv_b=self.W[a + "kv_b_proj.weight"], rope_table=(self.cos, self.sin), gate_form="head",
                       list_keys=self.list_keys, rope_from="staged")

    def mixer(self, li: int):
        return self.mla(li) if self.cfg.is_mla(li) else self.kda(li)

    def router(self, li: int) -> RouteTopK:
        c, m = self.cfg, self.pre(li) + "mlp."
        bias = self.W[m + "gate.expert_bias"].float().contiguous()
        rt = RouteTopK(None, logits=self.linear(m + "gate", f32=True), k=c.num_experts_per_tok, rule="sigmoid",
                       bias=bias, renorm=True, scale=c.routed_scaling_factor, eps=1e-20, score_dtype=torch.float32,
                       groups=(c.n_group, c.topk_group, 2), logits_dtype=torch.float32, label=m + "router")
        if self.cuda:
            from tools import k_route_groups as KR
            rt.select = KR.bound(bias, c.num_experts_per_tok, (c.n_group, c.topk_group, 2), c.routed_scaling_factor,
                                 True, 1e-20)
            return rt
        sel = (lambda logits: rt.reference(None, logits))
        sel.__qualname__ = "route_topk.reference"
        rt.select = sel
        return rt

    def moe(self, li: int) -> MoE:
        c, m = self.cfg, self.pre(li) + "mlp."
        Lr, Ls = c.expert_limits[li], c.shared_limits[li]
        clamp = (GATE_LIMITS[Lr], Lr) if Lr else None
        s = m + "shared_experts."
        if self.shared == "bank":
            return self.moe_bank(li, clamp, (GATE_LIMITS[Ls], Ls) if Ls else (None, None))
        shared = DenseMLP(self.linear(s + "down_proj"), c.shared_intermediate_size,
                          gate_up=self.linear(s + "gate_up", ("gate_proj", "up_proj")),
                          act=shared_act(Ls, GATE_LIMITS[Ls]) if Ls else None, label=s + "mlp")
        bank, rows, chunk = self.experts[li], pairs, pairs
        if self.cuda:
            from tools import fn_kernels as FK
            if hasattr(bank, "bank"):
                bank = bank.bank(self.device)
            if isinstance(bank, FK.MoEBank):
                # an EXL3 bank's prompt chunk in one grouped call: without a limit the shared
                # fn_prefill_kernels.moe_grouped (chunk=None, the op's bank branch), with one the pair on its launches
                from tools import k_moe_clamp as KM
                rows, chunk = KM.pairs, (KM.chunk if clamp else None)
        return MoE(self.router(li), Experts(bank, rows=rows, chunk=chunk, clamp=clamp),
                   Combine(dtype=self.dtype), shared=shared, label=m + "moe")

    def moe_bank(self, li: int, clamp, limits) -> MoE:
        """SHARED "bank" (ENG-605 round 4 D6): the router's ids with the shared expert as id E in one more slot,
        weight 1; the experts' bank holds it as its last expert (an EXL3 bank: one MoEBank of E + 1, the bank's
        kernels unchanged; plain experts: `SharedPairs`); the combine's sum takes its output, rounded once; no shared
        op. `limits`: the shared expert's clamp pair (None, None: none), apart from the routed `clamp`."""
        c, m = self.cfg, self.pre(li) + "mlp."
        s = m + "shared_experts."
        blocks = [self.W[s + w + ".weight"] for w in N.MLP]
        rt = self.router(li)
        rt.select = shared_slot(rt.select, c.num_experts, self.slot)
        bank = self.experts[li]
        exl3 = False
        if self.cuda:
            from tools import fn_kernels as FK
            exl3 = hasattr(bank, "bank") or isinstance(bank, FK.MoEBank)
        if exl3:
            from tools import k_moe_clamp as KM
            bank = bank_with_shared(bank, blocks, self.device)
            if clamp is None and limits == (None, None):
                # no limit on either: the bank's pair launches, a chunk on the shared fn_prefill_kernels.moe_grouped
                rows, chunk = KM.pairs, None
            else:
                sh = KM.Shared(*limits)
                rows, chunk = sh.pairs, sh.chunk
        else:
            rows = chunk = SharedPairs(*blocks, limits=limits)
        return MoE(rt, Experts(bank, rows=rows, chunk=chunk, clamp=clamp), Combine(dtype=self.dtype), shared=None,
                   label=m + "moe")

    def dense(self, li: int) -> DenseMLP:
        c, m = self.cfg, self.pre(li) + "mlp."
        return DenseMLP(self.linear(m + "down_proj"), c.intermediate_size,
                        gate_up=self.linear(m + "gate_up", ("gate_proj", "up_proj")), label=m + "mlp")

    def mlp(self, li: int):
        return self.dense(li) if self.cfg.is_dense(li) else self.moe(li)

    def norm(self, li: int):
        """The norm that opens layer li's attention (`input_layernorm`; past the last layer `model.norm`)."""
        if li < self.cfg.num_hidden_layers:
            return self.W[self.pre(li) + "input_layernorm.weight"]
        return self.W["norm.weight"]

    def post_norm(self, li: int):
        """The norm that opens layer li's MLP."""
        return self.W[self.pre(li) + "post_attention_layernorm.weight"]


def describe(cfg, loaded, device="cpu", max_len: int = 32768, dtype=torch.bfloat16,
             list_keys: int = LIST_KEYS, mla: str = MLA, stored: str = STORED, shared: str = SHARED,
             mla_tile: int | None = None, commit_graph: bool = COMMIT_GRAPH) -> Model:
    """The whole forward of a loaded model as sites (`mla`: the latent attention's row kernel, MLA_KINDS; `stored`:
    the product of a weight read as stored, STORED_KINDS; `shared`: the shared expert's form, SHARED_KINDS;
    `mla_tile`: with "split", a prompt chunk's rows a program of its query-tiled program, MLA_TILES; None: MLA_TILE
    with "split", 0 with "rows"; `commit_graph`: the commit captured, COMMIT_GRAPH)."""
    P = Parts(cfg, loaded, device=device, max_len=max_len, dtype=dtype, list_keys=list_keys, mla=mla,
              stored=stored, shared=shared, mla_tile=mla_tile, commit_graph=commit_graph)
    sites = []
    for li in range(cfg.num_hidden_layers):
        pre = {"pre": (P.image_rows(),), "pre_seam": {"norm": P.norm(0)}} if li == 0 else {}
        sites.append(Site(P.mixer(li), close={"next_norm": P.post_norm(li)}, **pre))
        sites.append(Site(P.mlp(li), close={"next_norm": P.norm(li + 1)}))
    return Model(embed=P.embed(), residual=P.residual(), sites=sites, head=P.head(), pick=Pick(),
                 vocab=cfg.vocab_size, hidden=cfg.hidden_size, dtype=dtype, begin={"norm": P.norm(0)},
                 block_rows=BLOCK_ROWS, chunk_rows=CHUNK_ROWS)


# ------------------------------------------------------------------ what the server reads
#: the tables that set its arithmetic (by content in the fingerprint): its dense splits (names.apply_splits)
TABLES = ("ops/lingsante-dense-splits.json",)


def manifest() -> Manifest:
    return Manifest(arch="bailing_hybrid", modules=MODULES, data=TABLES)


FAMILY = build.Family(label="LingSante-3.1-air-VL", model_id=MODEL_ID, caps=CAPS, manifest=manifest, load=N.load,
                      describe=describe, prefill_tok_s=PREFILL_TOK_S, vision=LV.serve_hooks,
                      weights_info={"format": "exl3", "kv_cache": "bf16 latents"})


def check_served(model: Model, caps: Capabilities, label: str = "LingSante-3.1-air-VL") -> None:
    """A description the server may serve (ENG-605 round 4, ruling R4-Cpp-2). KDA's parked commit reads its block's
    records from the row buffers (`p.rb[("gdn", layer)]`), which a verify binds to its own tensors only when Python
    runs it (a capture or an eager pass); a replay leaves them. With records by reference (`mix.gdn` capture_commit
    off) one row-buffer key must hold one verify pass, and two things break that: a context class (the graph key holds
    it, so MLA "split" keeps a verify graph a class on one key) and the joint pass (an eager pass on slot 0's lone
    key). Either with records by reference raises; with fixed records (COMMIT_GRAPH, the scratch) both are served."""
    byref = [op.layer for op in model.ops() if isinstance(op, MixGDN) and op.parks and not op.commit_graph]
    if not byref:
        return
    why = []
    classed = sorted({op.cls_key for op in model.ops() if hasattr(op, "ctx_class")})
    if classed:
        why.append(f"a context class ({', '.join(classed)}: one verify graph a class on one row-buffer key)")
    if caps.joint_verify:
        why.append("the joint pass (an eager pass on slot 0's lone key)")
    if why:
        raise ValueError(f"{label}: KDA's block records are bound by reference (commit_graph off, {len(byref)} "
                         f"layers) with {' and '.join(why)}: a replayed verify's commit would park another pass's "
                         "rows. Serve it with the commit's fixed records (COMMIT_GRAPH True) or without either")


def served(family: build.Family | None = None) -> build.Family:
    """`family` (FAMILY) as `serve` builds it: its description checked by `check_served` at load, before the runtime."""
    fam = FAMILY if family is None else family

    def describe_served(cfg, loaded, device, max_len):
        model = fam.describe(cfg, loaded, device, max_len)
        check_served(model, fam.caps, fam.label)
        return model
    return dataclasses.replace(fam, describe=describe_served)


def serve(a, ctx):                          # Arch.serve = "engine.models.lingsante.describe:serve"
    return build.serve(a, ctx, served())
