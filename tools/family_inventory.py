#!/usr/bin/env python3
"""Inspect registered serving paths and model dependencies without importing model code.

    python tools/family_inventory.py
    python tools/family_inventory.py --json
    python tools/family_inventory.py --check

A direct builder call is source evidence only. Runtime parity belongs to family_check.py.
The CPU suite checks reviewed counts by file and target. Remove an allowance when its
last use goes away. Moving a dependency to another family needs a separate review.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from importlib.util import resolve_name
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILDER = "engine.methods.serving.build.serve"
SM_MODULE = re.compile(r"tools\.k_sm\d")
SM_PROBE = re.compile(r"_?is_sm\d")


def _imports(node, package):
    """Yield the local name and absolute import target, including relative imports."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.asname or alias.name.split(".")[0], alias.name
    elif isinstance(node, ast.ImportFrom):
        base = resolve_name("." * node.level + (node.module or ""), package)
        for alias in node.names:
            yield alias.asname or alias.name, f"{base}.{alias.name}"


def _aliases(tree, package):
    result = {}
    for node in tree.body:
        for local, target in _imports(node, package):
            if isinstance(node, ast.Import) and local == target.split(".")[0]:
                target = local
            result[local] = target
    return result


def _name(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return _name(node.value, aliases) + "." + node.attr
    return ""


def _entry(tree, package):
    names = _aliases(tree, package)
    entries = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
               and _name(node.func, names) == "engine.models.Arch"]
    if len(entries) != 1:
        return None, None, 1
    fields = {a.arg: a.value.value for a in entries[0].keywords
              if isinstance(a.value, ast.Constant) and isinstance(a.value.value, str)}
    return fields.get("name"), fields.get("serve"), entries[0].lineno


def _route(entry, package, modules):
    mod, _, fn = (entry or "").partition(":")
    if mod not in modules or not fn:
        return "unknown"
    tree = modules[mod]
    funcs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn]
    if len(funcs) != 1:
        return "unknown"
    if mod != package + ".describe":
        return "separate"
    # A helper elsewhere in the module can call build.serve while the registered path bypasses it.
    aliases = _aliases(tree, package)
    aliases.update(_aliases(funcs[0], package))
    pending = list(funcs[0].body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call) and _name(node.func, aliases) == BUILDER:
            return "shared"
        pending.extend(ast.iter_child_nodes(node))
    return "unknown"


def _dependencies(tree, module, families):
    package = module.rpartition(".")[0]
    family = package.split(".")[2]
    description = module.endswith(".describe")
    names = _aliases(tree, package)
    for node in ast.walk(tree):
        for _, target in _imports(node, package):
            parts = target.split(".")
            if (parts[:2] == ["engine", "models"] and len(parts) >= 3
                    and parts[2] in families and parts[2] != family):
                yield "import " + target, node.lineno
            if description and (SM_MODULE.match(target) or target == "torch.cuda"
                                or target.startswith("torch.cuda.")):
                yield "import " + target, node.lineno
        if not description:
            continue
        if isinstance(node, ast.Attribute) and node.attr == "is_cuda":
            yield "device .is_cuda", node.lineno
        elif isinstance(node, ast.Attribute) and _name(node, names) == "torch.cuda":
            yield "device torch.cuda", node.lineno
        elif isinstance(node, ast.Call):
            fn = _name(node.func, names)
            if SM_PROBE.match(fn.split(".")[-1]) or fn.endswith(".cuda"):
                yield "probe " + fn, node.lineno
        elif isinstance(node, ast.Compare) and any(
                isinstance(n, ast.Constant) and n.value == "cuda" for n in [node.left, *node.comparators]):
            yield "device comparison with cuda", node.lineno


def inventory(root: Path) -> dict:
    models = root / "engine/models"
    families = {p.parent.name for p in models.glob("*/arch.py")}
    if not families:
        raise ValueError(f"no registered packages under {models}")
    rows = []
    sites = defaultdict(list)
    for family in sorted(families):
        folder = models / family
        package = f"engine.models.{family}"
        modules = {}
        for path in sorted(folder.rglob("*.py")):
            module = ".".join(path.relative_to(root).with_suffix("").parts)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            modules[module] = tree
            for target, line in _dependencies(tree, module, families):
                sites[f"{path.relative_to(root).as_posix()} | {target}"].append(line)
        name, entry, line = _entry(modules[package + ".arch"], package)
        route = _route(entry, package, modules)
        rows.append(dict(package=family, name=name, entry=entry, route=route,
                         description=package + ".describe" in modules))
        if route != "shared":
            sites[f"engine/models/{family}/arch.py | {route} {entry}"].append(line)
    return {"families": rows, "sites": {k: sorted(v) for k, v in sorted(sites.items())}}


def differences(report: dict, baseline: dict) -> list[str]:
    sites = report["sites"]
    errors = []
    for key in sorted(sites.keys() | baseline.keys()):
        lines = sites.get(key, [])
        allowed = baseline.get(key, 0)
        if len(lines) > allowed:
            path, target = key.split(" | ", 1)
            errors.append(f"{path}:{','.join(map(str, lines))} {target} ({len(lines)} uses, allowed {allowed})")
        elif len(lines) < allowed:
            errors.append(f"reduce allowance for {key} from {allowed} to {len(lines)}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="include each dependency and its source lines")
    parser.add_argument("--check", action="store_true", help="compare with tests/family_boundaries.json")
    args = parser.parse_args()
    report = inventory(ROOT)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        rows = report["families"]
        for row in rows:
            print(f"{row['package']:24} {row['route']:9} {row['entry'] or '?'}")
        print(f"{sum(r['route'] == 'shared' for r in rows)}/{len(rows)} registered descriptions call build.serve")
    if args.check:
        baseline = json.loads((ROOT / "tests/family_boundaries.json").read_text(encoding="utf-8"))
        errors = differences(report, baseline)
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
