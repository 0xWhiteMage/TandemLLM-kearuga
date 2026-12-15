"""Cross-process reservations for uncommitted allocations on one host.

Set TANDEM_CLAIM_DB to the same local path in the gateway and the engine. Shadow mode
reports conflicts. TANDEM_CLAIM_MODE=enforce also defers competing admissions. A local
admission check already includes its own pool's outstanding work and resident memory.
Only other pools' uncommitted bytes reduce the remaining headroom here.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import threading
import uuid


def shortfall(capacity, claims, unified=False):
    """Compare peak bytes by physical pool. A shared allocation is one entry in claims."""
    costs = {}
    for domain, size in claims.values():
        if type(size) is not int or size < 0:
            raise ValueError("invalid memory claim")
        pool = "unified" if unified and domain in ("host", "device") else domain
        costs[pool] = costs.get(pool, 0) + size
    return {k: v - capacity.get(k, 0) for k, v in costs.items() if v > capacity.get(k, 0)}


def _birth(pid):
    # The Linux start field distinguishes a new process that reused an old pid.
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def _alive(pid, birth):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    now = _birth(pid)
    return not birth or not now or birth == now


class Ledger:
    def __init__(self, path, owner, mode="shadow", pool="unified"):
        if mode not in ("shadow", "enforce"):
            raise ValueError("TANDEM_CLAIM_MODE must be shadow or enforce")
        self.mode, self.owner, self.pool = mode, owner, pool
        self.path = str(path)
        self.session = uuid.uuid4().hex
        self.pid = os.getpid()
        self.birth = _birth(self.pid)
        self.lock = threading.Lock()
        self.keys = {}
        self.retired = set()
        self.conflicts = self.errors = self.finished = 0
        self.last = None
        with sqlite3.connect(self.path, timeout=1) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS claims(
                session TEXT, token TEXT, pid INTEGER, birth TEXT, owner TEXT, pool TEXT,
                phase TEXT, pending INTEGER, PRIMARY KEY(session,token))""")

    def _set(self, token, phase, size, margin):
        with sqlite3.connect(self.path, timeout=0.1) as db:
            db.execute("BEGIN IMMEDIATE")
            if self.retired:
                db.executemany("DELETE FROM claims WHERE session=? AND token=?",
                               [(self.session, t) for t in self.retired])
            for pid, birth in db.execute("SELECT DISTINCT pid,birth FROM claims WHERE pid != ?", (self.pid,)):
                if not _alive(pid, birth):
                    db.execute("DELETE FROM claims WHERE pid=? AND birth=?", (pid, birth))
            other = db.execute("SELECT COALESCE(SUM(pending),0) FROM claims WHERE pool=? AND session<>?",
                               (self.pool, self.session)).fetchone()[0]
            if phase == "released":
                db.execute("DELETE FROM claims WHERE session=? AND token=?", (self.session, token))
                return True
            if margin is not None and other > margin:
                self.conflicts += 1
                self.last = {"phase": phase, "peer_bytes": other, "missing_bytes": other - margin}
                if self.mode == "enforce":
                    return False
            db.execute("INSERT OR REPLACE INTO claims VALUES(?,?,?,?,?,?,?,?)",
                       (self.session, token, self.pid, self.birth, self.owner, self.pool, phase, size))
            return True

    def change(self, key, phase, pending=0, margin=None):
        """One opaque identity per owner. Report only counts and sizes outside the process."""
        with self.lock:
            token = self.keys.get(key)
            if token is None and phase in ("released", "decode"):
                return True
            token = token or uuid.uuid4().hex
            try:
                allowed = self._set(token, phase, max(0, int(pending)), margin)
            except sqlite3.Error:
                self.errors += 1
                self.last = None
                if phase != "released":
                    return self.mode == "shadow"
                # A lane key can be reused before the database lock clears. Retire
                # only this generation and retry its deletion on the next change.
                self.retired.add(token)
                allowed = True
            else:
                self.retired.clear()
            if allowed and phase == "released":
                self.keys.pop(key, None)
                self.finished += 1
            elif allowed:
                self.keys[key] = token
            return allowed

    def report(self):
        with self.lock:
            return dict(mode=self.mode, pool=self.pool, active=len(self.keys), finished=self.finished,
                        conflicts=self.conflicts, errors=self.errors, last=self.last,
                        pending_releases=len(self.retired))


def configured(owner):
    path = os.getenv("TANDEM_CLAIM_DB")
    if not path:
        return None
    return Ledger(path, owner, os.getenv("TANDEM_CLAIM_MODE", "shadow"),
                  os.getenv("TANDEM_CLAIM_POOL", "unified"))
