"""What the server may find on a serving object (D54), as a written list the tests check.

The server finds optional verbs by `getattr`/`hasattr` (server/app.py, server/round_runner.py, engine/cache.py,
engine/methods/mtp_drafter.py), so a verb an object does not offer is absent, never a default body: a protocol
class with default bodies would switch those probes on.

    REQUIRED   the loop's verbs and the cold verbs the caches, the memory split and the drafter read
    OFFERED    optional verbs the generic object offers (the server probes for each)
    JOINT      the joint pass's verbs: offered by an object whose capabilities declare it (`caps.joint_verify`,
               `JointServing`), absent from every other
    ABSENT     probed names the generic object does not offer; a dotted name is an attribute of an attribute
    check(obj) -> list[str]   what is missing, and what is there but must not be (on the instance or its type)
"""

from __future__ import annotations

REQUIRED = (
    # the loop (server/app.py `_generate_stream`, server/round_runner.py)
    "forward", "forward_tree", "tree_batchable", "commit_tree", "forward_block", "rollback_to", "picks",
    "hidden_post_norm", "kv", "caps", "fn", "cfg", "max_len", "mm", "tap", "pos_delta", "captured",
    "plain_captured", "commit_ms", "stats",
    # pending work and positions (engine/cache.py)
    "settle", "discard_pending", "trim_pending", "resume_at", "reset", "restart", "window_ok", "precapture",
    # the caches, the memory split, the drafter
    "state", "cache_state", "cost", "manifest", "memory_parts", "resident_files", "draft_heads", "heads",
    "last_streams",
)

OFFERED = (
    "price_class",                                            # engine/methods/mtp_drafter.py
    "graph_set", "graph_count", "graph_pools", "drop_graphs",  # server/app.py's graph cap and /health
    "side_slot", "side_slot_bytes",                           # server/app.py `_build_side_slots`
)

JOINT = (
    # server/round_runner.py `_verify` and `_tails`, server/app.py `_run_round` and the meeting's row cap
    "forward_tree_multi", "commit_tree_multi", "joint_policy",
)

WINDOW = (
    # engine/cache.py layer-major multi-chunk prefill window (opt-in via `Family.prefill_window > 1`)
    "prefill_window", "window_bytes", "replay_taps",
)

ABSENT = (
    # the joint prefill (server/app.py's burst asks engine/model.py, which says no)
    "prefill_joint_ok", "prefill_joint", "prefill_joint_prepare",
    # the joint verify's other verbs (its graphs, their capture gate and report, host blocks, the lane-plain opt-in)
    "joint_capture_ok", "joint_stats", "joint_graphs_report", "host_blocks", "lane_plain",
    # the round runner's prefetch, the idle captures, the drafter's capture debt
    "prefetch_rows", "idle_captures", "capture_cost", "last_owed",
    # their defaults (server/slots.py, server/stage.py, server/api/metrics.py)
    "graphs_off", "disk_keep", "w",
    # another engine's own (engine/spec.py, engine/cache.py `Borrow`, engine/vision.py)
    "accept_tree", "trace", "tree", "_pending_walk", "_scratch_S", "state.primed", "rope_inv_freq",
)


def _has(obj, dotted: str) -> bool:
    head, _, rest = dotted.partition(".")
    if rest:
        return hasattr(obj, head) and _has(getattr(obj, head), rest)
    return hasattr(obj, head) or hasattr(type(obj), head)


def check(obj) -> list[str]:
    """Each required or offered name `obj` lacks ("missing: name"), each absent name it has ("present: name"); the
    joint verbs are offered when its capabilities declare the joint pass, absent otherwise."""
    joint = bool(getattr(getattr(obj, "caps", None), "joint_verify", False))
    win = int(getattr(getattr(obj, "family", None), "prefill_window", 1) or 1) > 1
    want = REQUIRED + OFFERED + (JOINT if joint else ()) + (WINDOW if win else ())
    never = ABSENT + (() if joint else JOINT) + (() if win else WINDOW)
    out = [f"missing: {n}" for n in want if not _has(obj, n)]
    return out + [f"present: {n}" for n in never if _has(obj, n)]
