"""Load structural work rules over operator-owned execution settings, without model calls."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TypeGuard

from praxis.models import table
from praxis.records import WORK_POLICY, LaneScope, validated


def _is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_str_list(value: object) -> TypeGuard[list[str]]:
    return _is_list(value) and all(isinstance(item, str) for item in value)


def load(config: dict[str, Any]) -> dict[str, Any]:
    """An inline `work_policy` owns lane scopes and draft/review orders when present.

    Config still owns family, transport and meters. Only named lanes survive; no invalid
    policy falls back to config. Without a policy the original config is returned unchanged.
    """
    if "work_policy" not in config:
        return config
    try:
        policy = validated(WORK_POLICY, config["work_policy"])
    except ValueError as error:
        raise ValueError(f"malformed work policy: {error}") from None
    configured: object = config.get("models")
    if not _is_dict(configured):
        raise ValueError("no model table configured")
    rows: dict[str, dict[str, Any]] = {}
    scopes: dict[str, LaneScope] = {}
    for rule in policy["lanes"]:
        name = rule["lane"]
        raw_row = configured.get(name)
        if not _is_dict(raw_row):
            raise ValueError("work policy lane has no config row")
        rows[name] = raw_row
        scopes[name] = {"draft": rule["draft"], "visibility": rule["visibility"],
                        "decline": rule.get("decline", [])}
    raw_agents: object = config.get("agent_lanes")
    agent_lanes = [name for name in raw_agents if name in rows] if _is_str_list(raw_agents) else []
    # A policy supersedes the old orders, including a dated drafting override.
    return {**config, "models": table(rows, scopes), "draft": policy["draft"], "review": policy["review"],
            "draft_until": None, "agent_lanes": agent_lanes}


def adapter_main() -> None:
    """Native subprocess entry: apply the same policy before any adapter sees a model row."""
    from praxis.adapters import GitAdapters

    config = load(json.loads(Path(sys.argv[1]).read_text()))
    adapters = GitAdapters({**config["native"], "models": config["models"],
                            "step_seconds": config["command_timeout_seconds"]})
    print(json.dumps(adapters.invoke(sys.argv[2], json.load(sys.stdin))))
