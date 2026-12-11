"""Load structural work rules over operator-owned execution settings, without model calls."""
from __future__ import annotations

import json
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from praxis.models import aware, table


def load(config: dict[str, Any]) -> dict[str, Any]:
    """An inline `work_policy` owns lane scopes and draft/review orders when present.

    Config still owns family, transport and meters. Only named lanes survive; no invalid
    policy falls back to config. Without a policy the original config is returned unchanged.
    """
    if "work_policy" not in config:
        return config
    policy = config["work_policy"]
    schema = json.loads(files("praxis").joinpath("work_policy.schema.json").read_text())
    if not Draft202012Validator(schema).is_valid(policy):
        raise ValueError("malformed work policy")
    configured = config.get("models")
    if not isinstance(configured, dict):
        raise ValueError("no model table configured")
    rows = {}
    for rule in policy["lanes"]:
        name = rule["lane"]
        if name in rows:
            raise ValueError("duplicate work policy lane")
        if name not in configured or not isinstance(configured[name], dict):
            raise ValueError("work policy lane has no config row")
        rows[name] = {**configured[name], "decline": [],
                      **{key: value for key, value in rule.items() if key != "lane"}}
    if any(name not in rows for key in ("draft", "review") for name in policy[key]):
        raise ValueError("work policy order names an unknown lane")
    cells = set()
    for cell in policy.get("metadata", []):
        key = cell["model"], cell["complexity"], cell["visibility"]
        if cell["model"] not in rows:
            raise ValueError("policy metadata names an unknown lane")
        if key in cells:
            raise ValueError("duplicate policy metadata cell")
        if cell.get("ruled_at") is not None and not aware(cell["ruled_at"]):
            raise ValueError("policy metadata needs an aware ruling time")
        cells.add(key)
    # A policy supersedes the old orders, including a dated drafting override.
    return {**config, "models": table(rows), "draft": policy["draft"], "review": policy["review"],
            "draft_until": None,
            "agent_lanes": [name for name in (config.get("agent_lanes") or []) if name in rows]}


def adapter_main() -> None:
    """Native subprocess entry: apply the same policy before any adapter sees a model row."""
    from praxis.adapters import GitAdapters

    config = load(json.loads(Path(sys.argv[1]).read_text()))
    adapters = GitAdapters({**config["native"], "models": config["models"],
                            "step_seconds": config["command_timeout_seconds"]})
    print(json.dumps(adapters.invoke(sys.argv[2], json.load(sys.stdin))))
