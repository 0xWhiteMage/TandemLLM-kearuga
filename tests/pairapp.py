"""Where a pair test finds TandemApp (ENG-413 WP14).

A pair test runs the engine and TandemApp's extension, packages or test helpers together; the test
ledger lists them (tests/test-ledger.json `pair_suite`), and they are not part of the engine's own
suite (tools/engine_tests.py). Each imports this module first. TandemApp comes from the checkout
TANDEMAPP_SRC names (its tandemapp/ package at the top), at the commit whose PIN names this engine's
contract (tools/pair_suite.sh checks that before it runs the list):

    APP   the selected checkout. Put the engine first because both trees have tools/.
          Resolve TandemApp from this checkout before any installed wheel, including
          in child processes started by the test.

Without it a pair test run as the main file prints `skipped: <why>` and exits 0, which
tests/script_suite.py lists as skipped, never as passed. A pair file that an engine test imports
for its helpers (tests/test_fake_engine.py's fake engine, for one) loads all the same: FOUND is
False and APP a path that does not exist, so only its pair cases fail. Standard library only.
"""

from __future__ import annotations

import os
import sys


def _tree(d: str) -> str | None:
    if d and os.path.isfile(os.path.join(d, "tandemapp", "__init__.py")):
        return os.path.abspath(d)
    return None


APP = _tree(os.environ.get("TANDEMAPP_SRC", ""))


def _main_imports_me() -> bool:
    """Whether the module importing this one is the file being run (not a helper it imports)."""
    f = sys._getframe(1)
    skip = ("importlib", "_frozen_importlib", "pairapp")
    while f is not None and f.f_globals.get("__name__", "").startswith(skip):
        f = f.f_back
    return f is not None and f.f_globals.get("__name__") == "__main__"


FOUND = APP is not None
if not FOUND and _main_imports_me():
    print("skipped: a pair test needs TandemApp beside the engine: set TANDEMAPP_SRC to a TandemApp "
          "checkout (tools/pair_suite.sh)", flush=True)
    raise SystemExit(0)
if not FOUND:
    APP = os.path.join(os.sep, "no-tandemapp-checkout")      # a helper import: nothing is there

if FOUND:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = [root, APP]
    sys.path[:] = paths + [p for p in sys.path if p not in paths]
    inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [p for p in inherited if p and p not in paths])
