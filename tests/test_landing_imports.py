"""The migrated path has no dependency on a deployment checkout."""
import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]


def test_landing_and_run_imports_use_only_declared_packages() -> None:
    document = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = cast("list[str]", document["project"]["dependencies"])
    declared = {re.sub(r"[-_.]+", "-", re.split(r"[^\w.-]", item, maxsplit=1)[0].lower()) for item in project}
    allowed = sys.stdlib_module_names | {"praxis"} | {
        name for name, distributions in packages_distributions().items()
        if any(re.sub(r"[-_.]+", "-", dist.lower()) in declared for dist in distributions)
    }
    for filename in ("adapters.py", "adapter_process.py", "brief.py", "checkout.py", "run.py"):
        tree = ast.parse((ROOT / "src" / "praxis" / filename).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] in allowed for alias in node.names), node.lineno
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module and node.module.split(".")[0] in allowed, node.lineno
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", None))
                assert name not in {"import_module", "__import__"}, node.lineno
