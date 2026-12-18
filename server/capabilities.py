"""Public deployment facts. Capacity is sampled afresh and never grants admission."""

from __future__ import annotations

import hashlib
import json
import time
import uuid

from server.resource_claims import shortfall

BOOT = uuid.uuid4().hex


def topology(state):
    if not state:
        return None
    device = state.get("device")
    backend = getattr(getattr(state.get("engine"), "fn", None), "backend", None)
    if backend is None and device is None:
        return None
    try:
        if backend is None:
            from engine.methods.execution import bind
            backend = bind(device)
        return backend.topology()
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        return None


def snapshot(state, weights, host_available, now=None):
    """Expose the effective loaded instance. Paths, tokens and prompts stay out of this object."""
    hw = topology(state)
    pool = state.get("pool")
    slots = getattr(pool, "slots", ())
    loaded = state.get("engine") is not None and not state.get("setup_mode")
    ready = loaded and not state.get("draining")
    profile = weights.get("name")
    if not isinstance(profile, str) or "/" in profile or "\\" in profile:
        profile = None
    features = {"vision": state.get("vision") is not None, "speculation": state.get("drafter") is not None,
                "graphs": bool(getattr(state.get("engine"), "gc", None))}
    features = {k: v if loaded else None for k, v in features.items()}
    limits = {"slots": (len(slots) or 1) if loaded else 0,
              "context": state.get("max_len") if loaded else None}
    hardware = None if not hw else {k: hw[k] for k in ("backend", "ordinal", "pool", "total_bytes")}
    static = dict(version="1.0", revision=state.get("version") or None, profile=profile,
                  precision=weights.get("format") or None, features=features, limits=limits, hardware=hardware)
    stamp = [BOOT, state.get("started"), id(state.get("engine")), static]
    generation = hashlib.sha256(json.dumps(stamp, sort_keys=True, default=str).encode()).hexdigest()[:24]
    capacity = {"host_available_bytes": host_available, "device_free_bytes": hw and hw["free_bytes"],
                "idle_slots": sum(not s.busy for s in slots) if slots else None}
    reasons = [] if ready else ["draining" if loaded else "unloaded"]
    return dict(static, generation=generation, ready=ready, capacity=capacity, reasons=reasons,
                sampled_at=time.time() if now is None else now)


def check_device(estimate, hardware):
    """Apply a discrete VRAM ceiling in addition to the model's existing host budget."""
    if not hardware or hardware["pool"] != "device" or hardware["total_bytes"] is None:
        return
    parts = {p["id"]: ("device", round(p.get("worst_gb", p["gb"]) * (1 << 30)))
             for p in estimate["parts"] if p["id"] not in ("os", "table")}
    missing = shortfall({"device": hardware["total_bytes"]}, parts)
    if missing:
        estimate.update(fits=False, fits_worst=False)
        estimate["notes"].append(f"Device memory short by {missing['device'] / (1 << 30):.2f} GiB at peak.")
