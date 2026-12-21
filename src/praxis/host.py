"""The operator's `praxis` command: host configuration loading, rendering and step dispatch.

One file configures a host (`records.HostConfig`, published as `host_config.schema.json`). Every
path under its `state_root` and every hook the runner calls is derived here, so the file names each
deployment fact once. The runner and its native adapters read the rendered runtime document
(`runtime`); a hook is this command again, so no host script beside the package is needed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from praxis.github import API
from praxis.models import table
from praxis.records import HOST_CONFIG, SCHEMAS, GateHost, HostConfigSpec, schema, validated

#: The environment variable that carries the ledger DSN to the runner; the host resolves its value
#: from the configured SSM parameter, so no file holds it.
DSN_ENV = "PRAXIS_DSN"
#: The environment variable that carries the GitHub token to the runner's GitHub steps.
TOKEN_ENV = "PRAXIS_GITHUB_TOKEN"
#: The environment variable naming the host configuration when `--config` is not given.
CONFIG_ENV = "PRAXIS_CONFIG"
#: Directories under `state_root` the landing gate shares with the runner: its run spool (the
#: runner stores it), its base cache and its host permits.
GATE_RUNS, CI_CACHE, GATE_PERMITS = "gate-runs", "ci-cache", "gate-permits"


def load(path: Path) -> HostConfigSpec:
    """The validated host configuration at `path` (YAML or JSON), or a ValueError naming each
    failed field. A key the record does not declare refuses the file."""
    try:
        value: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"host configuration is not YAML: {type(error).__name__}") from None
    return validated(HOST_CONFIG, value)


def hook(path: Path) -> list[str]:
    """The argv prefix that runs this command against the configuration at `path`."""
    return [sys.executable, "-m", "praxis.host", "--config", str(path.resolve())]


def checkout(config: HostConfigSpec, repo: str) -> Path:
    """The one place a routed repository's checkout lives."""
    return Path(config["state_root"]) / "repos" / repo.split("/")[1]


def runtime(config: HostConfigSpec, prefix: Sequence[str]) -> dict[str, Any]:
    """Pure. The runtime document the runner and its native adapters read, with every host path
    and hook derived; `prefix` runs this command (`hook`). A runner or adapter setting that names a
    derived key is refused, so a derived fact has no second home."""
    root, steps = Path(config["state_root"]), list(prefix)
    routes: dict[str, Any] = {}
    for repo, route in config["routes"].items():
        rendered: dict[str, Any] = {"base": "main", "target": "main", "gate_runner": "box",
                                    **{k: v for k, v in route.items() if k not in ("public", "queue")}}
        rendered["check"] = [*steps, "gate", "--repo", repo, "--base", "{base}"]
        if route.get("queue"):
            rendered["landing_command"] = [*steps, "landing"]
        routes[repo] = rendered
    interfaces = config["interfaces"]
    native = {
        "repositories": {repo: str(checkout(config, repo)) for repo in config["routes"]},
        "routes": routes,
        "public_repos": [repo for repo, route in config["routes"].items() if route.get("public")],
        "publication_patterns": config.get("publication_patterns", {}),
        "worktrees": str(root / "worktrees"),
        "trace_spool": str(root / "trace-spool"),
        "gate_runs_spool": str(root / GATE_RUNS),
        "ci_cache": str(root / CI_CACHE),
        "router_registry": str(root / "model-registry.yaml"),
        "gate_toolchain": interfaces["gate_toolchain"],
        "measure_tools": dict(interfaces["measure_tools"]),
        "router_command": interfaces["router_command"],
        "github": {"tracker_repo": config["tracker"], "token_env": TOKEN_ENV,
                   "api": config.get("github_api", API)},
        "budget_command": [*steps, "budget"],
        "close_command": [*steps, "close"],
        "policy_command": [*steps, "policy"],
        "measure_command": [*steps, "measure", "--base", "{base}", "--repo", "{repo}"],
    }
    top: dict[str, Any] = {"dsn_env": DSN_ENV, "heartbeat": {"destination": config["heartbeat_destination"]},
           "old_engine_files": [], "native": native}
    adapters, runner = config.get("adapters", {}), config["runner"]
    if clash := sorted(adapters.keys() & native.keys()) + sorted(runner.keys() & top.keys()):
        raise ValueError("derived settings may not be configured: " + ", ".join(clash))
    return {**runner, **top, "native": {**adapters, **native}}


def gate_host(config: HostConfigSpec, repo: str) -> GateHost:
    """What the routed repository `repo`'s landing gate reads on this host (`gate.host`). The
    permit count and wait are the native adapters' `gate_concurrency` and `gate_permit_wait_seconds`
    when configured; the record refuses any other type, and an unrouted repository refuses."""
    if repo not in config["routes"]:
        raise ValueError(f"{repo} has no route")
    root, adapters = Path(config["state_root"]), config.get("adapters", {})
    settings = {key: adapters[name] for key, name in (("concurrency", "gate_concurrency"),
                                                      ("permit_wait_seconds", "gate_permit_wait_seconds"))
                if name in adapters}
    return GateHost.model_validate({
        "repo": repo, "route": config["routes"][repo], "toolchain": config["interfaces"]["gate_toolchain"],
        "cache": str(root / CI_CACHE), "permits": str(root / GATE_PERMITS), "spool": str(root / GATE_RUNS),
        "patterns": config.get("publication_patterns", {}), **settings})


def check(path: Path) -> dict[str, Any]:
    """Validate the host configuration and what the runner's own owners validate from it."""
    config = load(path)
    document = runtime(config, hook(path))
    table(document.get("models"))
    return {"valid": True, "routes": len(config["routes"])}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="praxis", description=__doc__)
    parser.add_argument("--config", type=Path, default=os.environ.get(CONFIG_ENV),
                        help=f"host configuration (default: ${CONFIG_ENV})")
    steps = parser.add_subparsers(dest="step", required=True)
    config_step = steps.add_parser("config", help="validate, render or describe the host configuration")
    config_step.add_argument("action", choices=("check", "render", "schema"))
    args = parser.parse_args(argv)
    if args.action == "schema":
        sys.stdout.write(schema(SCHEMAS["host_config.schema.json"]))
        return 0
    if args.config is None:
        parser.error(f"--config or ${CONFIG_ENV} is required")
    try:
        path = Path(args.config)
        result = check(path) if args.action == "check" else runtime(load(path), hook(path))
    except (OSError, ValueError) as error:
        print(json.dumps({"valid": False, "error": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
