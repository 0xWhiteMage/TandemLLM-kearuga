"""EXL3 job launchers reject a bpw before it reaches a remote shell."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_bpw_cannot_inject_a_remote_command():
    with tempfile.TemporaryDirectory() as d:
        bindir = Path(d) / "bin"
        bindir.mkdir()
        called = Path(d) / "hf-called"
        hf = bindir / "hf"
        hf.write_text("#!/bin/bash\necho called >> \"$HF_CALLED\"\n")
        hf.chmod(0o755)
        marker = Path(d) / "pwned"
        env = dict(os.environ, PATH=f"{bindir}:{os.environ.get('PATH', '')}", HF_CALLED=str(called))
        for command in ("convert", "resume", "eval"):
            got = subprocess.run(["bash", str(ROOT / "tools/exl3/jobs.sh"), command,
                                  f"4.0; touch {marker}"], env=env, capture_output=True, text=True)
            assert got.returncode == 2, (command, got.stdout + got.stderr)
            assert "unknown target" in got.stderr
            assert not marker.exists(), command
            assert not called.exists(), command


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
