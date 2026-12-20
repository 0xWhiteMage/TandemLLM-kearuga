"""Path-safety checks for the profile selector, without fetching or starting an engine."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_use_profile_rejects_parent_profile_before_sourcing():
    with tempfile.TemporaryDirectory() as d:
        repo = Path(d) / "repo"
        ops = repo / "ops"
        (ops / "profiles").mkdir(parents=True)
        shutil.copy(ROOT / "ops/use-profile.sh", ops / "use-profile.sh")
        text = (ROOT / "ops/serve.env").read_text()
        text = re.sub(r"(?m)^REPO=.*$", f"REPO={repo}", text)
        (ops / "serve.env").write_text(text)
        marker = Path(d) / "sourced"
        # This is ops/profiles/../escape.env: the old direct-profile branch would source it.
        (ops / "escape.env").write_text(f"touch {marker}\n")
        env = {"HOME": d, "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        got = subprocess.run(["bash", str(ops / "use-profile.sh"), "../escape", "--dry-run"],
                             env=env, capture_output=True, text=True)
        assert got.returncode == 2, got.stdout + got.stderr
        assert "invalid profile name" in got.stderr
        assert not marker.exists(), "the escaped profile was sourced"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
