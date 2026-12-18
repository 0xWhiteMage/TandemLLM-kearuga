"""The model adapter's data types (ENG-221 contract, ENG-E8 layering): what a model tells the shared
methods about itself, as data the methods read instead of branching on the model.

An adapter is the engine object of one architecture with the verbs the server's loop and the caches
call (forward, forward_tree, forward_block, commit_tree, rollback_to, picks, hidden_post_norm, kv, state,
settle, discard_pending, trim_pending, reset, precapture), `caps` (`Capabilities`), `cost()` returning a
`CostModel` and `manifest()` (what its stored rows depend on, engine/methods/manifest.py). Hot verbs are the
engine's own bound methods, never wrapped; cold ones may be installed on the engine class by the model's
adapter module (`engine/models/qwen3_5/adapter.py` for the 27B, whose `engine/model.py` keeps its bytes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Capabilities:
    """What the shared server may ask of a model's engine beyond the loop's verbs (SRV-341): the
    server turns off, and says so, what a model cannot hold yet."""

    caches: bool                # the prefix, session, resident and disk caches and the KV pool
    side_slots: bool            # `--parallel` side slots over the same weights
    anchor_grid: int | None = None   # the caches' grid (restore points, chunk files); None: --prefix-chunk
    # SRV-339: the shadow reader's outputs (the narrator's thought lines, the router's verdicts) were
    # validated on this model's reasoning; False: the reader is not started and the status says why
    shadow: bool = True
    # joint verify rounds: the decoding slots' blocks in one pass (`forward_tree_multi`); False: the
    # slots take turns, a whole round each (ENG-241 step 2, until the multi-sequence kernels)
    joint_verify: bool = True
    # the side lane (server/preempt.py): a short request served inside another one's generation on
    # the lent engine (`engine/cache.py` Borrow, which copies the 27B's pending commit); False: the
    # lane is off and such a request waits or takes an idle side slot
    side_lane: bool = True
    # a decoding slot's plain step (no draft this round) joins the round's joint pass as a one-row block,
    # so N slots taking plain steps read the weights once a round (ENG-241; a model with no draft head,
    # LFM2.5); False: a plain step runs alone, as before
    joint_plain: bool = False
    # ENG-E10: how the conductor's router fits this model (server/conductor/modelfit.py DEFAULTS
    # names the keys); None: the router as its documents say, written for Qwen3.8
    conductor: dict | None = None
    # SRV-907: the guest test knows the conversation's own next turn and the server's own questions
    # (engine/cache.py `ResidentPrefix(chat_first=True)`): a turn that holds the whole last prompt in place is
    # never its guest, and the conductor's question is a guest at any size. False: the guest test by size alone
    chat_first: bool = False
    # SRV-905: a prompt without a plan gets its grid mark where its first user turn starts (server/app.py
    # `_grid_mark`, SPD-249's marked grid), and a guest keeps the conversation's end and stores its own head
    # when it resumes from the state store (`ResidentPrefix(guest_store=True)`). False: the mark from a plan only
    head_mark: bool = False
    # R83 (T5b): a prompt chunk of one row is read on the prompt pass, not as a decode step. The prompt read
    # (engine/cache.py `_prefill`) calls `forward(..., prompt=True)`, so a prompt-end resume whose tail is one row
    # gives the cold read's bits. False: `forward` gets no `prompt` argument, the call it got before
    prompt_rows: bool = False
    # the prompt pass is row-invariant and decode rows are not prompt rows, so an end is kept only after its rows
    # were read again on the prompt pass (engine/cache.py `ResidentPrefix.reread_end`, QWEN38_END_REREAD): the
    # end anchor and the session snapshot are then a cold read's state. Needs `prompt_rows`. False: the end
    # anchor keeps the state decode steps and verify blocks wrote, held to the greedy-token gate, as before
    reread_end: bool = False
    # the prompt pass's bits depend on how a call's rows are cut, so a resume is exact only at a line of the
    # prompt's grid from a state a grid read wrote: the caches keep the grid (engine/cache.py
    # `ResidentPrefix(grid_only=True)`). No end, no prompt end, no session snapshot and no carry is kept; a spilled
    # end is refused and a spilled anchor counts only at or below its `taint`. Not with `reread_end` or
    # `prompt_rows`. False: every cache keeps what it kept before
    grid_only: bool = False


@dataclass(frozen=True)
class CostModel:
    """Bytes the caches, the memory governor and the dashboard price a model by, from its state layout."""

    section_bytes: int              # the fixed state a snapshot copies whole
    view_bytes_per_token: int       # the position-indexed buffers a snapshot slices, a token
    parts: dict = field(default_factory=dict)   # section bytes by kind ("recurrent", "conv", ...)
    # a prefill's transient above what the engine held (the memory policy's `workspace`: the larger
    # of the floor and a line through zero); None: engine/cache.py's figures, measured on the 27B
    workspace_floor: int | None = None
    workspace_per_token: int | None = None
    workspace_cap: int | None = None   # where the workspace stops growing; None: it does not
    # SRV-773: the workspace of forwarding `rows` rows onto `n_ctx` served rows; None: the line through
    # `workspace_per_token`. SRV-775: it may take `line` (False: by the rows alone, a cold prompt without the line's
    # floor: the admission's count of a prefill in flight)
    workspace_rows: Callable[..., int] | None = None
    # SRV-905: the rate the family reads a prompt at (rows a second) until this process has measured one: the
    # router's guard, the disk tier and the spill price a read at it (server/app.py `_read_rate_prior`); None: their
    # prior, measured on the 27B (engine/disk_cache.py PREFILL_TOK_S)
    prefill_tok_s: float | None = None

    def snapshot_cost(self) -> dict:
        """The dashboard's `cache.snapshot_cost` row (contract 1.3 keys)."""
        return {"recurrent_bytes": int(self.parts.get("recurrent", 0)), "conv_bytes": int(self.parts.get("conv", 0)),
                "kv_bytes_per_token": int(self.view_bytes_per_token)}


@dataclass(frozen=True)
class EngineHooks:
    """Launch options a family turns on in the shared kernels it builds on (ENG-408): a shared kernel takes
    an option as a plain argument and names no family; the family's engine passes it when its entry says
    so (and its own knob does not turn it off)."""

    # programmatic dependent launches of the Triton row kernels (`launch_pdl`, `griddepcontrol`)
    pdl: bool = False
    # a second CUDA stream beside the routed experts for the shared expert
    side_stream: bool = False


@dataclass(frozen=True)
class EffortSpec:
    """How a family's chat template takes a thinking effort level (SRV-899). The default is the shared template
    words of server/api/thinking.py `TEMPLATE_WORDS`, each its own word, and no default of the family's own."""

    # (level, the word the template's `reasoning_effort` argument gets). A level left out passes no word of its
    # own: the server's default word stands, else the template's own default
    words: tuple = (("low", "low"), ("medium", "medium"), ("xhigh", "xhigh"))
    # the family's own server default: a level. Its word is the default word, in place of --reasoning-effort's,
    # and its cap with the answer reserve applies where no client, no plan and no --think-budget decided.
    # None: --reasoning-effort's word and no cap
    default: str | None = None

    def word(self, level: str | None) -> str | None:
        return dict(self.words).get(level or "")


@dataclass(frozen=True)
class ReasoningSpec:
    """How a family's model reasons (ENG-406), for the server's reasoning split, budget and thinking-off
    render. The default is a template that opens the reasoning block in the prompt and closes it for
    thinking off (`enable_thinking`)."""

    # the model writes the opening `<think>` itself as its first token; its template opens none, so thinking
    # off renders an empty block after the generation prompt and a budget counts from the model's opener
    opens_itself: bool = False
    # SRV-697: with thinking off, a message the server adds before the conversation (`off_role`, after the
    # client's own system messages) for a model that otherwise writes its reasoning into the answer; None:
    # nothing added
    off_note: str | None = None
    off_role: str = "developer"
    # the text the server writes to close a reasoning block a budget ends (ThinkBudget's forced close, the ids the model
    # reads next), in the template's plain tags, which the family's tokenizer turns into its own. None: the shared
    # close, the vendor's sentence, `</think>` and blank lines (engine/spec.py ThinkBudget.PHRASE)
    close: str | None = None
    # SRV-899: how its template takes an effort level, and its own server default
    effort: EffortSpec = field(default_factory=EffortSpec)
    # Optional multi-block reasoning: subsequent `<think>...</think>` blocks in the same turn are split too.
    multi_think: bool = False


@dataclass(frozen=True)
class PromptSpec:
    """How a family's chat template takes the conversation's messages (SRV-697 follow-up)."""

    # the template renders one system prompt, first: a `developer` message is read as `system`, a leading run
    # of them is joined into one, and one after the conversation began is refused (400). False: the template
    # renders system and developer messages where they stand, with their own role
    system_first: bool = True
    # Forward validated top-level `response_format` dicts to `apply_chat_template(..., response_format=...)`.
    forward_response_format: bool = False


@dataclass(frozen=True)
class ServeSpec:
    """What a family tells the server about serving it (ENG-406, ENG-407): the form its model writes tool
    calls in (a name the server's tool formats know, server/toolformats/) and how it reasons. The family's
    `serve()` returns it as `serving["spec"]`; shared code reads it, never a model's name."""

    tool_format: str = "xml"
    # ENG-472: the tags the model writes around a turn's calls, outside its form, one token each, which its
    # tokenizer leaves out of the text (an opener and a closer, by the plain names its tokenizer looks them up
    # by): a forced tool_choice lets the model write them as its own ids around the calls. Empty: none
    call_wrapper: tuple = ()
    reasoning: ReasoningSpec = field(default_factory=ReasoningSpec)
    prompt: PromptSpec = field(default_factory=PromptSpec)
    # #104: the family's engine builds side slots (`--parallel` beyond one); False: it serves one chat at a
    # time, and the Setup Guide caps its parallel chats at one. The engine's own Capabilities.side_slots says
    # the same (tests/test_modelspec.py holds them together)
    side_slots: bool = True
