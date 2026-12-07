"""Fail when the package, a file or a function exceeds size_budget.toml, or a ceiling rises without a reason.

Set BUDGET_BASE (a git ref) to compare ceilings with that ref's size_budget.toml.
"""
import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from praxis.run import source_lines

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "praxis"
RULES = {"C901": ("complexity", "lint.mccabe.max-complexity"),
         "PLR0912": ("branches", "lint.pylint.max-branches"),
         "PLR0915": ("statements", "lint.pylint.max-statements")}


def functions(path: Path) -> dict[int, tuple[str, int]]:
    """Definition line -> (file:qualified name, length) for module functions and methods."""
    found = {}
    for node in ast.parse(path.read_text()).body:
        scope = node.body if isinstance(node, ast.ClassDef) else [node]
        prefix = f"{node.name}." if isinstance(node, ast.ClassDef) else ""
        for fn in scope:
            if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                found[fn.lineno] = (f"{path.name}:{prefix}{fn.name}", fn.end_lineno - fn.lineno + 1)
    return found


def raised_without_reason(budget: dict, base: dict) -> list[str]:
    def flat(d: dict, key: str = "") -> dict[str, int]:
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{key}{k}.") if isinstance(v, dict) else {f"{key}{k}": v})
        return out
    new, old = flat(budget), flat(base)
    raised = [k for k, v in new.items() if k != "reason" and v > old.get(k, -1)]
    if raised and (not str(budget.get("reason", "")).strip() or budget.get("reason") == base.get("reason")):
        return [f"ceiling raised without a new reason: {', '.join(raised)}"]
    return []


def main() -> int:
    budget = tomllib.loads((ROOT / "size_budget.toml").read_text())
    exceptions = budget.get("exceptions", {})
    errors, seen = [], set()
    files = sorted(PACKAGE.glob("*.py"))
    if (total := source_lines(files)) > budget["package_lines"]:
        errors.append(f"package has {total} lines > {budget['package_lines']}")
    defs = {}
    for path in files:
        if (count := source_lines([path])) > budget["file_lines"]:
            errors.append(f"{path.name} has {count} lines > {budget['file_lines']}")
        for line, (name, length) in functions(path).items():
            defs[(path.name, line)] = name
            limit = exceptions.get(name, budget)["function_lines"]
            seen.add(name)
            if length > limit:
                errors.append(f"{name} is {length} lines > {limit}")
    args = ["ruff", "check", str(PACKAGE), "--isolated", "--output-format=json", "--select", ",".join(RULES)]
    for key, setting in RULES.values():
        args += ["--config", f"{setting}={budget[key]}"]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode not in (0, 1):
        errors.append(f"ruff failed: {result.stderr.strip()}")
    for v in json.loads(result.stdout or "[]"):
        key = RULES[v["code"]][0]
        name = defs.get((Path(v["filename"]).name, v["location"]["row"]), "?")
        value = int(re.search(r"\((\d+) >", v["message"]).group(1))
        limit = exceptions.get(name, budget)[key]
        if value > limit:
            errors.append(f"{name} {key} {value} > {limit}")
    errors += [f"stale exception {name}: no such function" for name in exceptions if name not in seen]
    if ref := os.environ.get("BUDGET_BASE"):
        base = subprocess.run(["git", "show", f"{ref}:size_budget.toml"], capture_output=True, text=True,
                              cwd=ROOT, check=False)
        if base.returncode == 0:
            errors += raised_without_reason(budget, tomllib.loads(base.stdout))
        elif "does not exist" not in base.stderr and "exists on disk" not in base.stderr:
            errors.append(f"cannot read {ref}:size_budget.toml: {base.stderr.strip()}")
    print("\n".join(errors) or f"size budget ok: package {total} / {budget['package_lines']} lines")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
