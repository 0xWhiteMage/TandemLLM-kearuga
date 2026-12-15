"""Check source boundaries on every CPU suite run, including checkouts without model weights."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.family_inventory import differences, inventory  # noqa: E402


def _family(root, name, entry="describe"):
    folder = root / "engine/models" / name
    folder.mkdir(parents=True)
    (folder / "arch.py").write_text(
        "from engine.models import Arch, register\n"
        f"register(Arch(name='{name}', serve='engine.models.{name}.{entry}:serve'))\n")
    (folder / "describe.py").write_text(
        "raise RuntimeError('the inventory imported a family')\n"
        "from engine.methods.serving import build as builder\n"
        "def serve(a, ctx):\n"
        "    return builder.serve(a, ctx, FAMILY)\n")
    return folder


def test_registered_path_and_dormant_description(tmp_path):
    _family(tmp_path, "shared")
    other = _family(tmp_path, "other", "serving")
    (other / "serving.py").write_text("def serve(a, ctx): return a\n")
    loose = _family(tmp_path, "loose")
    (loose / "describe.py").write_text(
        "from engine.methods.serving import build\n"
        "def serve(a, ctx):\n"
        "    def unused(): return build.serve(a, ctx, FAMILY)\n"
        "    return a\n")
    rows = {r["name"]: r for r in inventory(tmp_path)["families"]}
    assert rows["shared"]["route"] == "shared"
    assert rows["other"]["description"] and rows["other"]["route"] == "separate"
    assert rows["loose"]["route"] == "unknown"


def test_imports_probes_and_retired_allowances(tmp_path):
    folder = _family(tmp_path, "first")
    _family(tmp_path, "second")
    (folder / "helper.py").write_text(
        "from ..second import main\n"
        "from engine.models import second as lib\n"
        "import engine.models.second.ops\n"
        "from . import sibling\n")
    with (folder / "describe.py").open("a") as f:
        f.write("import torch as t\nt.cuda.synchronize()\n"
                "from tools.k_sm121_mma import is_sm12x_cuda as supported\n"
                "supported(dev)\nif x.is_cuda and dev.type == 'cuda': pass\n"
                "# from engine.models.second import unused\n")
    report = inventory(tmp_path)
    sites = report["sites"]
    assert len(sites) == 8, sites
    assert {k.split(" | ")[1] for k in sites if "/helper.py" in k} == {
        "import engine.models.second.main", "import engine.models.second", "import engine.models.second.ops"}
    baseline = {k: len(v) for k, v in sites.items()}
    assert not differences(report, baseline)
    key = "engine/models/first/describe.py | device torch.cuda"
    assert sites[key] == [6]
    sites[key].append(20)
    assert differences(report, baseline) == ["engine/models/first/describe.py:6,20 device torch.cuda (2 uses, allowed 1)"]
    del sites[key]
    assert differences(report, baseline) == [f"reduce allowance for {key} from 1 to 0"]


def test_cli_without_site_packages(tmp_path):
    folder = _family(tmp_path, "demo")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tests").mkdir()
    script = shutil.copy(ROOT / "tools/family_inventory.py", tmp_path / "tools")
    (tmp_path / "tests/family_boundaries.json").write_text("{}")
    cmd = [sys.executable, "-I", "-S", script, "--check", "--json"]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["families"][0]["route"] == "shared"
    with (folder / "describe.py").open("a") as f:
        f.write("import torch.cuda\n")
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 1
    assert "demo/describe.py:5 import torch.cuda" in result.stderr


def test_reviewed_boundaries():
    report = inventory(ROOT)
    baseline = json.loads((ROOT / "tests/family_boundaries.json").read_text(encoding="utf-8"))
    errors = differences(report, baseline)
    assert not errors, "\n".join(errors)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
