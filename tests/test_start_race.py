"""Concurrent ops/start.sh invocations share one launch critical section."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import test_ops_scripts as T  # noqa: E402


def test_concurrent_starts_launch_only_one_engine():
    if shutil.which("flock") is None or not os.path.isdir("/proc/self/fd"):
        print("skipped: needs flock and /proc")
        return
    repo = T._box(["start.sh"])
    engine = os.path.join(repo, "fake-engine.sh")
    with open(engine, "w") as fh:
        fh.write(f"""#!/bin/bash
echo "engine $$" >> "$MARKERS"
d="$ENGINE_PROC/$$"; mkdir -p "$d"
printf 'python3\\0-u\\0server/app.py\\0--port\\0%s\\0' 18999 > "$d/cmdline"
ln -s /usr/bin/python3 "$d/exe"
touch {repo}/up
sleep 30
""")
    os.chmod(engine, 0o755)
    env_file = os.path.join(repo, "ops", "serve.env")
    body = open(env_file).read().replace("PY=/bin/false", f"PY={engine}").replace("PORT=8000", "PORT=18999")
    body += ("SERVED_MODEL=t\nMAX_LEN=64\nDEFAULT_MAX_TOKENS=8\nREASONING_FORMAT=tags\n"
             "REASONING_EFFORT=medium\nLEN_FIXED=0\nLEN_LATCH=1\nBUDGET=16\nCORPUS=x\n"
             "CKPT8=x\nCKPT16=x\nNV=x\nHEAD=x\nCACHE_GB=0\nREQUEST_TIMEOUT=1\n"
             "MAX_QUEUE=1\nQUEUE_TIMEOUT=1\nFUSE_PROJ=0\nQWEN38_DF2_TREE_MODE=paths\n"
             "QWEN38_TREE_ALIAS_STATE=0\n")
    open(env_file, "w").write(body)
    # A small delay makes the old check-then-launch race reproducible; the lock still serializes it.
    curl = os.path.join(repo, "bin", "curl")
    with open(curl, "w") as fh:
        fh.write(f"#!/bin/bash\nsleep 0.2\n[ -f {repo}/up ] || exit 22\nexit 0\n")
    os.chmod(curl, 0o755)
    with open(os.path.join(repo, "ops", "roles.sh"), "w") as fh:
        fh.write("#!/bin/bash\nexit 0\n")
    env = T._env(repo)
    procs = [subprocess.Popen(["bash", os.path.join(repo, "ops", "start.sh")], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for _ in range(2)]
    try:
        results = [p.communicate(timeout=120) for p in procs]
        assert all(p.returncode in (0, 1) for p in procs), results
        marks = open(os.path.join(repo, "markers")).read().splitlines()
        assert sum(line.startswith("engine ") for line in marks) == 1, (results, marks)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        subprocess.run(["pkill", "-KILL", "-f", engine], capture_output=True)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
