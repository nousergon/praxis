"""The operator's host configuration: one file, every host path and hook derived from it."""
import argparse
import base64
import io
import itertools
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
import yaml
from nousergon_lib.github_app import CredentialConfig
from test_metrics import Alerts
from test_runner_ledger import issue, waiting
from test_runner_ledger import ledger as ledger

from praxis import adapters, gate, github, host, metrics, run
from praxis.checkout import checkout, helper_refusal, verify_checkout
from praxis.ledger import Ledger
from praxis.models import table
from praxis.process import CREDENTIAL_PROGRAM, PAUSES, Refusal, memory_room, work
from praxis.records import (
    PUSH_PERMISSIONS,
    ROUTE_SETTINGS,
    AppIdentity,
    CommitIdentity,
    Mark,
    Route,
    app_grants,
    declared_conditions,
    default_conditions,
)
from praxis.work_policy import load as load_work_policy

#: Deployment-shaped values are generated per run, so no fixture reads as a real parameter or bucket.
FIXTURE = secrets.token_hex(4)
DSN_PARAMETER = f"/{FIXTURE}/ledger/dsn"
ROW = {"transport": "cli", "meter": "pace", "visibility": ["public"],
       "draft_argv": ["m"], "review_argv": ["m"]}
RUNNER: dict[str, object] = {
    "command_timeout_seconds": 900, "lease_seconds": 3900,
    "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
    "models": {"m": {**ROW, "family": "f", "draft": ["low"]}, "r": {**ROW, "family": "g"}},
    "draft": ["m"], "review": ["r"], "slots": {"m": 1}, "slot_memory_mib": 128}
COMMIT_IDENTITY = {"name": "Fixture App",
                   "email": f"{int(FIXTURE, 16)}+fixture[bot]@users.noreply.github.com"}
CONFIG: dict[str, object] = {
    "state_root": "/srv/praxis",
    "region": "test-region-1",
    "tracker": "example/tracker",
    "dsn_parameter": DSN_PARAMETER,
    "github_app": {"owner": "example", "ssm_prefix": f"/{FIXTURE}/app/"},
    "commit_identity": COMMIT_IDENTITY,
    "heartbeat_destination": f"s3://{FIXTURE}/heartbeat/",
    "heartbeat_metric": {"namespace": f"{FIXTURE}/Infra", "name": "praxis_heartbeat"},
    "intake": {"ready_label": "ready", "priority_labels": ["P0", "P1"], "stale_after_hours": 48},
    "interfaces": {"router_registry": "/srv/router/registry.yaml"},
    "routes": {"example/app": {"public": True, "gate": {"steps": ["publication"]}},
               "example/ops": {"base": "develop", "queue": True}},
    "excluded": {"example/trading": "propose-only"},
    "runner": RUNNER,
    "adapters": {"timeout_seconds": 840},
}


INTERFACES = cast(dict[str, str], CONFIG["interfaces"])


def write(tmp_path: Path, config: dict[str, object]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_red_line_policy_paths_are_route_local(tmp_path: Path) -> None:
    config = {**CONFIG, "routes": {"example/app": {"policy_file": "gate/policy.yaml",
                                                  "authority_inventory": "gate/authority.json"}}}
    route = host.load(write(tmp_path, config))["routes"]["example/app"]
    assert route.get("policy_file") == "gate/policy.yaml"
    assert route.get("authority_inventory") == "gate/authority.json"


def test_a_worker_reads_its_models_draft_slots_from_the_host_config(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A draft holds its share of its model's line among the configured slots; read from anywhere
    else, every draft would again hold the whole line and starve the slots started beside it."""
    import argparse

    path = write(tmp_path, {**CONFIG, "runner": {**RUNNER, "slots": {"m": 3}}})
    monkeypatch.setenv(host.DSN_ENV, "postgresql://")
    document = host.runtime(host.load(path), ["praxis"])
    worker = run.runner(document, argparse.Namespace(config=path, lane=None, item=None, canary=None,
                                                            probe=None))
    assert worker.draft_slots == {"m": 3}


def test_config_check_builds_the_runner_and_adapters_exactly_as_they_start(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A file that passes the check but that a worker refuses at start would fail on the host."""
    both = {"visibility": ["public", "private"]}
    covered = {**CONFIG, "runner": {**RUNNER, "models": {
        "m": {**ROW, **both, "family": "f", "draft": ["low", "mid", "high"]},
        "r": {**ROW, **both, "family": "g"}}}}
    path = write(tmp_path, covered)
    assert host.main(["--config", str(path), "config", "check"]) == 0
    assert json.loads(capsys.readouterr().out) == {"valid": True, "routes": 2, "lanes": ["m"],
                                                   "uncovered": []}
    native = host.runtime(host.load(path), ["praxis"])["native"]
    assert native["repositories"]["example/ops"] == "/srv/praxis/repos/ops"
    assert native["public_repos"] == ["example/app"] and native["timeout_seconds"] == 840
    short = write(tmp_path, {**CONFIG, "runner": {**RUNNER, "lease_seconds": 600}})
    assert host.main(["--config", str(short), "config", "check"]) == 1
    assert "lease must cover all four command timeouts" in capsys.readouterr().err


def test_the_resolver_reads_the_operators_router_registry_never_a_state_root_default(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The router's own registry file is the one home of its rows: a host that names none is
    refused, and the native adapters pass exactly the named file and the router's address and
    credential name. A router address in the clear off this host, or a credential name that is not an
    identifier, is refused."""
    router = {"base_url": "https://router.example.test:8443", "credential_secret": "FIXTURE_CONSUMER"}
    path = write(tmp_path, {**CONFIG, "adapters": {"timeout_seconds": 840, "router": router}})
    native = host.runtime(host.load(path), ["praxis"])["native"]
    assert native["router_registry"] == INTERFACES["router_registry"]
    assert native["router"] == router
    missing = write(tmp_path, {**CONFIG, "interfaces": {"services": []}})
    assert host.main(["--config", str(missing), "config", "check"]) == 1
    assert "interfaces.router_registry: Field required" in capsys.readouterr().err
    remote = write(tmp_path, {**CONFIG, "adapters": {"timeout_seconds": 840, "router": {
        **router, "base_url": "http://router.example.test"}}})
    assert host.main(["--config", str(remote), "config", "check"]) == 1
    assert "a router address is https, or http to this host's loopback" in capsys.readouterr().err
    path_name = write(tmp_path, {**CONFIG, "adapters": {"timeout_seconds": 840, "router": {
        **router, "credential_secret": "/fixture/router/key"}}})
    assert host.main(["--config", str(path_name), "config", "check"]) == 1
    assert "a router credential is named by an identifier" in capsys.readouterr().err


def own_receipts_host(tmp_path: Path, rows: dict[str, dict[str, Any]], router: bool = True) -> Path:
    """A host whose `own` dollar line reads only Praxis's own receipts, read by `rows`."""
    line = {"source": "own_receipts", "monthly_line_usd": 20.0, "reserve_usd": 0.0, "max_age_hours": 1}
    budget = {"pacing": {"pace_cap_percent": 80, "pace_hours": 120, "daily_allowance_points": 7},
              "plan_usage": f"s3://{FIXTURE}/plan.json",
              "credit": {"snapshot": f"s3://{FIXTURE}/credit.json", "ceiling_microusd": 1,
                         "period_start_day": 1},
              "lines": {"own": line}}
    adapters: dict[str, object] = {"timeout_seconds": 840}
    if router:
        adapters["router"] = {"base_url": "https://router.example.test", "credential_secret": "FIXTURE"}
    models = {**cast(dict[str, Any], RUNNER["models"]), **rows}
    return write(tmp_path, {**CONFIG, "signals": {"budget": budget}, "adapters": adapters,
                            "runner": {**RUNNER, "models": models}})


CHAT_ROW = {"family": "h", "transport": "chat", "meter": "spend", "meter_key": "own",
            "visibility": ["public"], "target": "routed-model", "provider": "litellm", "max_tokens": 8192}


@pytest.mark.parametrize(("rows", "router"), [
    ({"a": CHAT_ROW, "b": CHAT_ROW}, True),
    ({"a": {**CHAT_ROW, "transport": "credit"}}, True),
    ({"a": CHAT_ROW}, False),
    ({}, True),
])
def test_own_receipts_on_a_shared_line_or_off_the_routers_credential_is_refused(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], rows: dict[str, dict[str, Any]],
        router: bool) -> None:
    """Praxis's own receipts are the whole spend only on a line one routed chat row reads on Praxis's
    own router credential; on a shared line each row would spend the other's credit unseen."""
    host.load(own_receipts_host(tmp_path, {"a": CHAT_ROW}))
    assert host.main(["--config", str(own_receipts_host(tmp_path, rows, router)), "config", "check"]) == 1
    assert "own_receipts line own must be the spend line of exactly one chat row" in capsys.readouterr().err


def test_an_agent_command_given_a_router_key_without_a_router_is_refused(tmp_path: Path) -> None:
    """The configured router's address decides which key the command gets, so without one every step
    of such a row would fail on the host."""
    policy = ["agent", "-c", "shell_environment_policy.inherit=core"]
    row = {**ROW, "family": "h", "draft_argv": policy, "review_argv": policy,
           "router_key_env": {"ROUTER_KEY": "FIXTURE"}}
    host.load(own_receipts_host(tmp_path, {"a": CHAT_ROW, "h": row}))
    with pytest.raises(ValueError, match=r"router_key_env of model h needs adapters\.router"):
        host.load(write(tmp_path, {**CONFIG, "runner": {**RUNNER, "models": {
            **cast(dict[str, Any], RUNNER["models"]), "h": row}}}))


def test_config_check_names_every_combination_no_drafter_or_reviewer_covers(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-22: nothing showed which items the configured lanes could never carry: an item no
    drafter takes waits forever, and one that needs a review no other family may give is never
    reviewed. `config check` walks every complexity, visibility and set of the marks Praxis sets,
    and refuses naming each combination no drafter, or no other-family reviewer where one is
    needed, covers. A red line needs one at every complexity."""
    both = {"visibility": ["public", "private"]}
    marks = ["red_line", "unclassified", "over_tool_cap"]
    models = {"codex": {**ROW, **both, "family": "openai", "draft": ["high"]},
              "deepinfra": {**ROW, **both, "family": "deepseek", "draft": ["low", "mid"], "decline": marks},
              "claude-api": {**ROW, **both, "family": "anthropic", "decline": ["over_tool_cap"]}}
    runner = {**RUNNER, "models": models, "draft": ["deepinfra", "codex"], "review": ["codex", "claude-api"],
              "slots": {"deepinfra": 1, "codex": 1}}
    path = write(tmp_path, {**CONFIG, "runner": runner})
    assert host.main(["--config", str(path), "config", "check"]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    named = error.removeprefix("uncovered combinations: ").split("; ")
    sets = ["red_line", "unclassified", "over_tool_cap", "red_line+unclassified", "red_line+over_tool_cap",
            "unclassified+over_tool_cap", "red_line+unclassified+over_tool_cap"]
    undrafted = [f"{c}/{v}/{m}: no drafter may draft it"
                 for c in ("low", "mid") for v in ("public", "private") for m in sets]
    # A reviewer reads the diff alone, so `over_tool_cap` never stops claude-api reviewing codex's draft.
    assert sorted(named) == sorted(undrafted) and len(named) == 28
    # The fallback chain deepinfra -> codex -> claude-api, reviewed in reverse, covers every combination.
    chain = {"deepinfra": models["deepinfra"],
             "codex": {**ROW, **both, "family": "openai", "draft": ["low", "mid", "high"]},
             "claude-api": {**ROW, **both, "family": "anthropic", "draft": ["low", "mid", "high"],
                            "review_first": ["red_line"]}}
    covered = {**runner, "models": chain, "draft": ["deepinfra", "codex", "claude-api"],
               "slots": {"deepinfra": 1, "codex": 1, "claude-api": 1}}
    path = write(tmp_path, {**CONFIG, "runner": covered})
    assert host.main(["--config", str(path), "config", "check"]) == 0
    assert json.loads(capsys.readouterr().out)["uncovered"] == []
    # A red line is never review-free: a low red line with no other-family reviewer is uncovered.
    alone = run.coverage_gaps(table({"d": {**ROW, **both, "family": "f", "draft": ["low"]}}), ["d"], [])
    assert [gap for gap in alone if gap.startswith("low/")] == [
        f"low/{v}/{m}: needs review and no other-family reviewer may review it"
        for v in ("public", "private") for m in sets if "red_line" in m or "unclassified" in m]


def test_config_check_refuses_a_missing_commit_identity(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = CONFIG.copy()
    del config["commit_identity"]
    path = write(tmp_path, config)
    assert host.main(["--config", str(path), "config", "check"]) == 1
    result = json.loads(capsys.readouterr().err)
    assert result["valid"] is False and "commit_identity" in result["error"]


@pytest.mark.parametrize("key", ["measure_tools", "router_command"])
def test_config_check_names_the_removed_release_tool_key(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], key: str) -> None:
    path = write(tmp_path, {**CONFIG, "interfaces": {**INTERFACES, key: "obsolete"}})
    assert host.main(["--config", str(path), "config", "check"]) == 1
    result = json.loads(capsys.readouterr().err)
    assert result["valid"] is False and f"interfaces.{key}: Extra inputs are not permitted" in result["error"]


@pytest.mark.parametrize("email", ["fixture@example.test", "fixture@users.noreply.github.com.example.test"])
def test_config_check_refuses_a_commit_email_outside_github_noreply(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], email: str) -> None:
    path = write(tmp_path, {**CONFIG, "commit_identity": {**COMMIT_IDENTITY, "email": email}})
    assert host.main(["--config", str(path), "config", "check"]) == 1
    result = json.loads(capsys.readouterr().err)
    assert "commit_identity.email" in result["error"] and email not in result["error"]


def test_a_route_step_kind_is_configurable_exactly_when_it_is_registered_with_its_implementation() -> None:
    """A route key that configures a step this command cannot run would qualify a host that fails
    mid-item; a registered route step the schema refused could never be configured."""
    route_keys = set(Route.__annotations__)
    assert route_keys - ROUTE_SETTINGS == {name for name, step in host.STEPS.items() if step.scope == "route"}


@pytest.mark.parametrize("step", ["gate", "box", "landing"])
def test_a_route_configuring_an_unregistered_step_is_refused(tmp_path: Path, step: str) -> None:
    with pytest.raises(ValueError, match=f"routes.example/app.{step}"):
        host.load(write(tmp_path, {**CONFIG, "routes": {"example/app": {step: True}, "example/ops": {}}}))


def close_item(monkeypatch: pytest.MonkeyPatch, _tmp_path: Path) -> list[str]:
    """A found-done tracker item for the `close` step, against a fake tracker."""
    calls: list[str] = []

    def transport(method: str, route: str, body: object = None) -> object:
        calls.append(f"{method} {route}")
        return {"number": 7, "state": "closed"}

    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: transport)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    request = {"repo": "tracker", "issue": 7, "comment": "done"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    return calls


def policy_item(monkeypatch: pytest.MonkeyPatch, _tmp_path: Path) -> list[str]:
    """An exact head for the `policy` step, against a stand-in authority check."""
    calls: list[str] = []

    def authorize(config: object, payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(str(payload["head"]))
        return {"head": payload["head"], "allowed": True, "red_line": ""}
    monkeypatch.setattr(host, "authorize", authorize)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"repo": "example/ops", "head": "h"})))
    return calls


def queue_item(monkeypatch: pytest.MonkeyPatch, _tmp_path: Path) -> list[str]:
    """A queue route's pull request for the `queue` step's state read, against a fake GitHub."""
    calls: list[str] = []

    def state(transport: object, payload: dict[str, Any], *, root: Path, own: str) -> dict[str, Any]:
        assert own == "fixture[bot]"  # Praxis's own login, read from its commit identity
        calls.append(str(payload["pull"]))
        return {"state": "open"}
    monkeypatch.setattr(host.policy, "state", state)
    monkeypatch.setattr(host, "repo_transport", lambda config, repo: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    payload = {"repo": "example/ops", "pull": 7, "head": "h"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    return calls


def gate_item(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """A draft in its worktree for the `gate` step, whose route steps are recorded, not run."""
    calls: list[str] = []
    worktree = tmp_path / "worktree"
    subprocess.run(["git", "init", "-q", str(worktree)], check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-C", str(worktree),
                    "commit", "-q", "--allow-empty", "-m", "draft"], check=True)
    monkeypatch.chdir(worktree)

    def steps(_settings: object, base: str, reproduce: object,
              regenerated: object = None, _phases: object = None,
              _declared: object = ()) -> dict[str, object]:
        assert reproduce == [] and regenerated is None
        calls.append(base)
        return gate.passed(["publication"])

    monkeypatch.setattr(gate, "steps", steps)
    return calls


SIGNALS = {
    "budget": {"pacing": {"pace_cap_percent": 98, "pace_hours": 153, "daily_allowance_points": 5},
               "plan_usage": f"s3://{FIXTURE}/plan.json",
               "credit": {"snapshot": f"s3://{FIXTURE}/credit.json", "ceiling_microusd": 100,
                          "period_start_day": 8},
               "lines": {"m": {"source": "provider_billing", "reading": f"s3://{FIXTURE}/billing.json",
                               "monthly_line_usd": 10.0, "reserve_usd": 0.0, "max_age_hours": 2}}},
    "alerts": {"log": f"s3://{FIXTURE}/alerts/", "registry": f"s3://{FIXTURE}/registry/", "label": "alerts",
               "author": "bot", "ready_labels": ["ready"], "person_label": "triage", "priority_label": "P0",
               "apply": False},
    "metrics": {"component": "praxis", "page": f"s3://{FIXTURE}/page.json",
                "link": "https://console.example/m", "source": "producer", "alert_conditions": {
                    "stalled": {"metric": "stall_minutes", "at_least": 0, "dedup_minutes": 60,
                                "action": "Look."}}},
}


class Objects:
    """The configured object store, recording each read; a missing object is refused like the
    host role's AccessDenied."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.reads: list[str] = []

    def __call__(self, _region: str) -> "Objects":
        return self

    def read(self, url: str) -> bytes:
        self.reads.append(url)
        if url not in self.objects:
            raise OSError("AccessDenied")
        return self.objects[url]

    def keys(self, prefix: str) -> list[str]:
        self.reads.append(prefix)
        return sorted(key for key in self.objects if key.startswith(prefix))

    def write(self, url: str, body: bytes) -> None:
        self.objects[url] = body


def objects(monkeypatch: pytest.MonkeyPatch) -> Objects:
    """The one fake store every step of a test reads."""
    if not isinstance(host.S3, Objects):
        monkeypatch.setattr(host, "S3", Objects())
    return cast(Objects, host.S3)


def budget_item(monkeypatch: pytest.MonkeyPatch, _tmp_path: Path) -> list[str]:
    """A budget read for the `budget` step: every configured reading is fetched from the store."""
    return objects(monkeypatch).reads


def alert_intake_item(monkeypatch: pytest.MonkeyPatch, _tmp_path: Path) -> list[str]:
    """An alert log and published registry for the `alert_intake` tick step, against a fake tracker."""
    store = objects(monkeypatch)
    store.objects[f"s3://{FIXTURE}/alerts/dt=2026-12-21/part-1"] = b""

    def transport(_method: str, _route: str, _body: object = None) -> object:
        return []

    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: transport)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    return store.reads


def metrics_item(monkeypatch: pytest.MonkeyPatch, _tmp_path: Path) -> list[str]:
    """A declared ruleset for the `metrics` tick step; each page it sends is recorded."""
    objects(monkeypatch)
    sent = list[str]()

    def publish(message: str, **_fields: object) -> None:
        sent.append(message)

    monkeypatch.setattr(host, "alert_transport", lambda: Alerts(publish))
    return sent


def retention_item(monkeypatch: pytest.MonkeyPatch, _tmp_path: Path) -> list[str]:
    """The `retention` tick step: its pass reads the configured CLI homes (none here)."""
    read = list[str]()
    sweep = host.retention.cli_logs
    monkeypatch.setattr(host.retention, "cli_logs",
                        lambda *a, **k: (read.append("cli homes"), sweep(*a, **k))[1])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    return read


#: One item per registered step kind; a newly registered kind fails the tests below until it has one.
ITEMS = {"close": close_item, "gate": gate_item, "budget": budget_item, "alert_intake": alert_intake_item,
         "policy": policy_item, "queue": queue_item, "metrics": metrics_item,
         "retention": retention_item}
#: The base commit the runner fills a hook's `{base}` with.
BASE = "0" * 40


def test_an_item_runs_through_every_registered_step_by_its_rendered_hook(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A rendered hook this command cannot run fails only when the runner first calls it, mid-item."""
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state"), "signals": SIGNALS})
    config, prefix = host.load(path), host.hook(path)
    rendered = host.hooks(config, prefix)
    assert set(ITEMS) == set(host.STEPS) and rendered
    for where, argv in rendered.items():
        name = argv[len(prefix)]
        calls = ITEMS[name](monkeypatch, tmp_path)
        assert argv[:len(prefix)] == prefix and host.dispatches(argv[len(prefix):]), where
        assert host.main([a.replace("{base}", BASE) for a in argv[3:]]) == 0 and calls, where
        assert json.loads(capsys.readouterr().out)
    assert not host.dispatches(["gate", "--repo", "example/app"])


def test_an_item_runs_through_every_registered_tick_step(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        ledger: Ledger) -> None:
    """A registered tick step the serve loop never runs files no alert and pages nothing, silently."""
    path = write(tmp_path, {**CONFIG, "signals": SIGNALS})
    monkeypatch.setenv(host.DSN_ENV, "postgresql://unused")
    monkeypatch.setattr(host, "Ledger", lambda *_a, **_k: ledger)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    metrics._INSTALLED.clear()  # pyright: ignore[reportPrivateUsage] - this test's ledger is a new schema
    monkeypatch.setattr(host.intake, "intake", lambda *_a, **_k: {})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    ticked = {step.key: ITEMS[name](monkeypatch, tmp_path)
              for name, step in host.STEPS.items() if step.scope == "tick"}
    document: dict[str, Any] = {**host.runtime(host.load(path), ["praxis"]), "sweep_day": {}}
    report = host.tick(host.load(path), document, {}, {})
    logged = capsys.readouterr().err
    assert ticked
    for key, calls in ticked.items():
        assert report[key]["outcome"] == "ok" and len(report[key]) > 1 and calls, key
        assert f'"step": "{key}"' in logged, key


def condition(**row: object) -> dict[str, object]:
    return {"dedup_minutes": 60, "action": "Act.", **row}


@pytest.mark.parametrize(("signals", "declared"), [
    ("full", {"c": condition(metric="never_emitted", above=0)}),
    ("full", {"c": condition(metric="stall_minutes")}),
    ("full", {"c": condition(metric="chain_24h", above=0, match="(")}),
    ("full", {"c": condition(metric="intake.outcome", above=0)}),
    ("full", {"c": condition(metric="intake.outcome", below=1)}),
    ("full", {"c": condition(metric="stall_minutes", above=0, below=1)}),
    ("full", {"c": condition(metric="stall_minutes", above=0, supersedes=["never-declared"])}),
    ("full", {"c": condition(metric="stall_minutes", above=0, supersedes=["c"])}),
    ("full", {"a": condition(metric="stall_minutes", above=0, supersedes=["b"]),
              "b": condition(metric="stall_minutes", above=9, supersedes=["a"])}),
    ("no alerts", {"c": condition(metric="alert_intake.legacy_open", above=0)}),
])
def test_a_condition_on_a_metric_the_pass_never_emits_is_refused_with_the_host_file(
        tmp_path: Path, signals: str, declared: dict[str, object]) -> None:
    """A condition naming a metric the producer never emits, comparing it in a shape it cannot hold,
    or reading a step that is not configured was skipped at run time, a silent quiet; a supersedes
    cycle (a self-reference included) silenced every firing condition. The full host schema check
    refuses each against the metric registry (`records.METRICS`) and the supersession DAG."""
    metrics_spec = {**cast(dict[str, object], SIGNALS["metrics"]), "alert_conditions": declared}
    parts = {**SIGNALS, "metrics": metrics_spec}
    if signals == "no alerts":
        del parts["alerts"]
    with pytest.raises(ValueError, match="alert_conditions"):
        host.load(write(tmp_path, {**CONFIG, "signals": parts}))


def test_the_packaged_conditions_are_in_force_unless_the_host_replaces_one_or_omits_its_step(
        tmp_path: Path) -> None:
    """A host carried every condition privately, so public ones drifted per host: praxis ships them,
    a host replaces one by name, and a step the host does not run brings none of its conditions."""
    own = {"alert-intake-window": condition(metric="alert_intake.window.current", equals=True,
                                            action="Ours.")}
    full = host.load(write(tmp_path, {**CONFIG, "signals": {
        **SIGNALS, "metrics": {**cast(dict[str, object], SIGNALS["metrics"]), "alert_conditions": own}}}))
    conditions = declared_conditions(full.get("signals", {}))
    assert set(default_conditions()) <= set(conditions)
    assert conditions["alert-intake-window"]["action"] == "Ours."
    bare = {**SIGNALS, "metrics": {k: v for k, v in cast(dict[str, object], SIGNALS["metrics"]).items()
                                   if k != "alert_conditions"}}
    del bare["alerts"]
    kept = declared_conditions(host.load(write(tmp_path, {**CONFIG, "signals": bare})).get("signals", {}))
    assert kept and not any(c["metric"].startswith("alert_intake.") for c in kept.values())


def test_a_repeated_key_at_any_depth_is_refused_without_naming_it(tmp_path: Path) -> None:
    """YAML keeps the last of two equal keys, so a repeated setting would silently win. The refusal
    says where the repeating mapping starts, never the key: a private value typed in a key position
    would otherwise reach the log."""
    path = tmp_path / "config.yaml"
    text = yaml.safe_dump(CONFIG)
    path.write_text(text + "region: other-region\n")
    with pytest.raises(ValueError) as refused:
        host.load(path)
    assert str(refused.value) == "host configuration unreadable: DuplicateKeyError at line 1, column 1"
    path.write_text(text.replace("  lease_seconds: 3900\n", "  lease_seconds: 3900\n  lease_seconds: 9000\n"))
    refusal = r"^host configuration unreadable: DuplicateKeyError at line \d+, column \d+$"
    with pytest.raises(ValueError, match=refusal) as refused:
        host.load(path)
    assert "lease_seconds" not in str(refused.value)


@pytest.mark.parametrize(("change", "reason"), [
    ({"routes": {"example/app": {}, "other/app": {}}}, "share a checkout"),
    ({"github_app": {"owner": "example", "ssm_prefix": "no-slash"}}, "ssm_prefix"),
    ({"github_app": {"owner": "example", "ssm_prefix": "/p/", "modes": {}}}, "github_app.modes"),
    ({"excluded": {"example/app": "no"}}, "excluded repository has a route"),
    ({"tracker": "other/tracker"}, "belong to the GitHub App owner"),
    ({"dsn_parameter": "postgresql://user:secret@host/db"}, "dsn_parameter"),
    ({"state_root": "relative/root"}, "paths must be absolute"),
    ({"extra": 1}, "extra"),
    ({"adapters": {"timeout_seconds": 840, "repositories": {}}}, "adapters.repositories"),
])
def test_a_host_file_that_could_misroute_or_hold_a_secret_is_refused(
        tmp_path: Path, change: dict[str, object], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        host.load(write(tmp_path, {**CONFIG, **change}))


class FakeParameters:
    def __init__(self, value: str) -> None:
        self.value = value

    def get_parameter(self, *, Name: str, WithDecryption: bool) -> dict[str, Any]:
        assert Name == DSN_PARAMETER and WithDecryption
        return {"Parameter": {"Value": self.value}}


def test_a_ledger_dsn_on_the_pooled_endpoint_is_refused(tmp_path: Path) -> None:
    """Prepared statements break through a transaction-mode pooler: fail before any claim."""
    config = host.load(write(tmp_path, CONFIG))
    assert host.dsn(config, FakeParameters("postgresql://u@db.example.test/q")) == "postgresql://u@db.example.test/q"
    reason = "the ledger DSN names a pooled endpoint; configure the direct endpoint"
    with pytest.raises(Refusal, match=reason):
        host.dsn(config, FakeParameters("postgresql://u@db-pooler.example.test/q"))


class FakeSlot:
    """A worker slot that runs until SIGTERM, which it obeys at once."""

    pids = itertools.count(10_000_000)
    live: ClassVar[set[int]] = set()

    def __init__(self) -> None:
        self.signals: list[int] = []
        self.pid = next(FakeSlot.pids)

    def poll(self) -> int | None:
        return 0 if signal.SIGTERM in self.signals else None

    def send_signal(self, sig: int, /) -> None:
        self.signals.append(sig)


def test_the_tick_wakes_an_idle_slot_only_when_intake_left_it_work(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """The slot sleeps without polling the ledger, so a pass that admits and sends no wake strands
    the item; a pass between ticks that admits nothing must not wake it. The idle tick that reaches
    the ledger wakes every slot: it is a resting slot's one fallback pass."""
    config = host.load(write(tmp_path, CONFIG))
    document: dict[str, Any] = {**host.runtime(config, ["praxis"]), "sweep_day": {}, "draft": ["m"]}
    counts: dict[str, int] = {}

    def intake(*_args: object, **_kwargs: object) -> dict[str, int]:
        return dict(counts)

    monkeypatch.setenv(host.DSN_ENV, "postgresql://unused")
    monkeypatch.setattr(host, "Ledger", lambda *_a, **_k: ledger)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.intake, "intake", intake)
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.policy, "issue_classifier", lambda _policy: lambda *_args: [])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    slot = FakeSlot()
    assert host.tick(config, document, {0: slot}, {0: "m"}, steps=False)["woken"] == 0
    counts["admitted"] = 1
    assert host.tick(config, document, {0: slot}, {0: "m"}, steps=False)["woken"] == 1
    assert slot.signals == [signal.SIGUSR1]
    counts.clear()
    assert host.tick(config, document, {0: slot}, {0: "m"})["woken"] == 1


def test_an_ending_record_whose_write_failed_is_retried_by_serves_tick_with_no_slot_awake(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """Review of praxis#242: an ending record whose write failed in the last slot's pass stayed
    unwritten once the queue went quiet: pending endings did not keep serve off rest, and a quiet
    tick woke no slot to retry. Serve's tick writes them itself, counted in the read it already
    makes (`Ledger.in_flight`), and does not rest while one is left."""
    config = host.load(write(tmp_path, CONFIG))
    document: dict[str, Any] = {**host.runtime(config, ["praxis"]), "sweep_day": {}, "draft": ["m"]}
    monkeypatch.setenv(host.DSN_ENV, "postgresql://unused")
    monkeypatch.setattr(host, "Ledger", lambda *_a, **_k: ledger)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.intake, "intake", lambda *_a, **_k: {})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.policy, "issue_classifier", lambda _policy: lambda *_args: [])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    ledger.admit(issue())
    claim = ledger.claim(8460, item="example/project#1")
    assert claim is not None
    ledger.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    assert ledger.recover() == 1
    (tmp_path / "blocked").write_text("")  # a destination whose writes fail
    slot = FakeSlot()
    failing = cast(Any, {**config, "heartbeat_destination": f"file://{tmp_path}/blocked/"})
    report = host.tick(failing, document, {0: slot}, {0: "m"}, steps=False)
    assert report["endings_unpublished"] == 1 and not host.at_rest(report)
    working = cast(Any, {**config, "heartbeat_destination": f"file://{tmp_path}/beats/"})
    report = host.tick(working, document, {0: slot}, {0: "m"}, steps=False)
    assert report["endings_unpublished"] == 0 and report["woken"] == 0 and slot.signals == []
    (beat,) = (tmp_path / "beats").rglob(f"praxis/{claim.token}/main.json")
    rec = json.loads(beat.read_text())
    assert (rec["status"], rec["step"]) == ("ended", "needs_fix")


class SimulatedClock:
    """`host.time` on simulated seconds that pass only when the serve loop rests, `step` seconds a
    rest (`SimulatedStop`), so the loop's real cadence runs deterministically, whatever the wall
    clock or the machine's load."""

    def __init__(self, step: float, start: float = 1_800_000_007.0) -> None:
        self.step, self.start, self.now = step, start, start

    def time(self) -> float:
        return self.now

    @staticmethod
    def sleep(seconds: float) -> None:
        pass


class SimulatedStop:
    """`host.STOP`: each rest advances `clock` by its step; set once the clock reaches `end`."""

    def __init__(self, clock: SimulatedClock, end: float) -> None:
        self.clock, self.end = clock, end

    def is_set(self) -> bool:
        return self.clock.now >= self.end

    def wait(self, _seconds: float) -> bool:
        self.clock.now += self.clock.step
        return self.is_set()


def serve_simulated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger, clock: SimulatedClock, *,
                    span: float, slot: Callable[[float], None] | None = None,
                    github: Callable[[str, str, dict[str, Any] | None], object] | None = None,
                    rests: list[tuple[float, bool, frozenset[str], int]] | None = None,
                    runner: dict[str, object] | None = None) -> list[tuple[float, bool]]:
    """Run the real serve loop and tick over `span` simulated seconds against `ledger`, with intake
    admitting nothing, and return each ledger pass's simulated time and whether it ran the tick
    steps. A woken slot runs `slot` at the simulated time it was woken. `github` answers serve's
    own GitHub reads (none answer without it); each pass at rest is added to `rests` with whether
    it was the idle tick, the tick steps it ran, and the ledger connections it opened."""
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state"), "runner": runner or RUNNER})
    passes: list[tuple[float, bool]] = []
    tick = host.tick
    opened = [0]
    cursor = ledger._cursor  # pyright: ignore[reportPrivateUsage]

    def counted() -> Any:
        opened[0] += 1
        return cursor()

    monkeypatch.setattr(ledger, "_cursor", counted)
    # The heartbeat destination takes every write, so each run's ending is published at once.
    def published(store: Ledger, _destination: str | None, _source: str) -> int:
        return store.publish_ends(lambda _row: True)
    monkeypatch.setattr(host, "publish_ends", published)

    def recorded(*args: Any, steps: bool = True, **kwargs: Any) -> dict[str, Any]:
        before = opened[0]
        report = tick(*args, steps=steps, **kwargs)
        if kwargs.get("resting") is None:
            passes.append((clock.time(), steps))
        elif rests is not None:
            rests.append((clock.time(), steps, frozenset(kwargs["resting"]), opened[0] - before))
        return report

    class WokenSlot(FakeSlot):
        def send_signal(self, sig: int, /) -> None:
            super().send_signal(sig)
            if sig == signal.SIGUSR1 and slot is not None:
                slot(clock.time())

    def spawn(_slot: int, _lane: str) -> FakeSlot:
        return WokenSlot()

    monkeypatch.setattr(host, "time", clock)
    monkeypatch.setattr(host, "STOP", SimulatedStop(clock, clock.now + span))
    monkeypatch.setattr(host, "dsn", lambda _config: "postgresql://unused")  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "Ledger", lambda *_a, **_k: ledger)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tick", recorded)
    monkeypatch.setattr(host, "protection_refusals", lambda _config: [])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.intake, "intake", lambda *_a, **_k: {})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: github)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "repo_transport", lambda _config, _repo: github)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.policy, "issue_classifier", lambda _policy: lambda *_args: [])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    assert host.serve(path, spawn=cast(Callable[[int, str], subprocess.Popen[bytes]], spawn)) == 0
    return passes


class DrainingSlot(FakeSlot):
    """A slot that finishes its item in hand over three polls after SIGTERM; serve's own exit before
    then is what systemd's `KillMode=mixed` turns into a SIGKILL of the slot."""

    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events, self.left = events, 3

    def poll(self) -> int | None:
        if signal.SIGTERM not in self.signals:
            return None
        self.left -= 1
        if self.left > 0:
            return None
        if self.left == 0:
            self.events.append("slot exited")
        return 0


@pytest.mark.parametrize("ends", ["stop", "raise"])
def test_a_stop_drains_running_slots_before_killing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger, ends: str) -> None:
    """2026-12-24: a deploy's stop of the worker logged "Stopping", then SIGKILL of every slot in the
    same second, and seven claimed items were orphaned: under `KillMode=mixed` systemd kills what
    is left the moment serve exits. The deploy relinks `current` before its restart, and serve
    re-read its configuration through that link each loop, loading the next release's file. Serve
    now reads only the file it started from, and every exit, a raise included, drains each slot
    (SIGTERM, then wait) before serve itself exits."""
    first = tmp_path / "r1"
    first.mkdir()
    config_file = write(first, {**CONFIG, "state_root": str(tmp_path / "state")})
    link = tmp_path / "current"
    link.symlink_to(first)
    later = tmp_path / "r2"
    later.mkdir()
    (later / "config.yaml").write_text("unknown_key: true\n")  # the next release's file, refused here
    clock = SimulatedClock(5.0)
    events: list[str] = []
    publish, published = host.publish, list[int]()

    def relinking(config: host.HostConfigSpec, path: Path) -> Path:
        published.append(1)
        if len(published) == 2:  # the deploy relinks `current` while this serve still runs
            link.unlink()
            link.symlink_to(later)
        if ends == "raise" and len(published) == 3:
            raise OSError("state root unwritable")
        return publish(config, path)

    monkeypatch.setattr(host, "time", clock)
    monkeypatch.setattr(host, "STOP", SimulatedStop(clock, clock.now + 30))
    monkeypatch.setattr(host, "dsn", lambda _config: "postgresql://unused")  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "Ledger", lambda *_a, **_k: ledger)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tick", lambda *_a, **_k: {"outcome": "ok"})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "protection_refusals", lambda _config: [])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "publish", relinking)
    slots: list[DrainingSlot] = []

    def spawn(_slot: int, _lane: str) -> DrainingSlot:
        slots.append(DrainingSlot(events))
        return slots[-1]

    started = cast(Callable[[int, str], subprocess.Popen[bytes]], spawn)
    if ends == "raise":
        with pytest.raises(OSError):
            host.serve(link / config_file.name, spawn=started)
    else:
        assert host.serve(link / config_file.name, spawn=started) == 0
    events.append("serve exited")
    assert slots and all(slot.signals == [signal.SIGTERM] for slot in slots)
    assert events == ["slot exited"] * len(slots) + ["serve exited"]
    record = json.loads((tmp_path / "state" / "serve.json").read_text())
    assert record["draining"] is True and record["release"] == str(config_file.resolve())


@pytest.mark.parametrize("candidate", ["reloadable", "more slots", "invalid", "restart-only"])
def test_an_invalid_reloaded_config_keeps_the_old_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger, candidate: str) -> None:
    """SIGHUP makes serve judge the file `current` links now, as at startup. A reloadable change is
    taken at the top of the next loop with no slot stopped, every slot woken to take it at its claim
    boundary; a file that does not validate, or one that changes a restart-only key, is refused with
    its reason and serve keeps the file it runs. Either way the decision is in its record. A slot
    the reload adds is started from the new file and never woken: it may not yet handle SIGUSR1,
    whose default action ends it."""
    state = tmp_path / "state"
    first, later = tmp_path / "r1", tmp_path / "r2"
    first.mkdir()
    later.mkdir()
    config_file = write(first, {**CONFIG, "state_root": str(state)})
    changed = {"reloadable": {**CONFIG, "state_root": str(state), "cadence": {"in_flight_seconds": 120}},
               "more slots": {**CONFIG, "state_root": str(state), "runner": {**RUNNER, "slots": {"m": 2}}},
               "restart-only": {**CONFIG, "state_root": str(tmp_path / "elsewhere")}}
    if candidate == "invalid":
        (later / "config.yaml").write_text("unknown_key: true\n")
    else:
        _ = write(later, changed[candidate])
    link = tmp_path / "current"
    link.symlink_to(first)
    clock = SimulatedClock(5.0)
    publish, published = host.publish, list[int]()

    def relinking(config: host.HostConfigSpec, path: Path) -> Path:
        published.append(1)
        if len(published) == 2:  # the deploy relinks `current`, then reloads the unit
            link.unlink()
            link.symlink_to(later)
            host.RELOAD.set()
        return publish(config, path)

    monkeypatch.setattr(host, "time", clock)
    monkeypatch.setattr(host, "STOP", SimulatedStop(clock, clock.now + 30))
    monkeypatch.setattr(host, "RELOAD", threading.Event())
    monkeypatch.setattr(host, "dsn", lambda _config: "postgresql://unused")  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "Ledger", lambda *_a, **_k: ledger)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tick", lambda *_a, **_k: {"outcome": "ok"})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "protection_refusals", lambda _config: [])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "publish", relinking)
    slots: list[FakeSlot] = []

    def spawn(_slot: int, _lane: str) -> FakeSlot:
        slots.append(FakeSlot())
        return slots[-1]

    started = cast(Callable[[int, str], subprocess.Popen[bytes]], spawn)
    assert host.serve(link / config_file.name, spawn=started) == 0
    record = json.loads((state / "serve.json").read_text())
    decision = record["reload"]
    taken = candidate in {"reloadable", "more slots"}
    assert record["release"] == str((later if taken else first).resolve() / "config.yaml")
    assert decision["outcome"] == ("reloaded" if taken else "refused")
    assert decision["release"] == str(later.resolve() / "config.yaml")
    if taken:
        assert decision["keys"] == (["cadence"] if candidate == "reloadable" else ["runner.slots"])
    else:
        why = "invalid" if candidate == "invalid" else "restart-only keys changed"
        assert decision["reason"].startswith(why)
    # No slot stopped until serve's own stop; the running one woken to take a reload only when one
    # was taken, and a slot the reload added never woken.
    assert slots[0].signals == [signal.SIGUSR1] * taken + [signal.SIGTERM]
    assert [slot.signals for slot in slots[1:]] == [[signal.SIGTERM]] * (candidate == "more slots")


def test_a_reload_never_applies_mid_step(tmp_path: Path) -> None:
    """A slot takes serve's reloaded file, and the lane serve now gives its index, only at the start
    of a claim pass: a reload while a step is in hand changes nothing that pass reads, and the next
    pass runs from the new file, its slot record naming it."""
    state = tmp_path / "state"
    config = host.load(write(tmp_path, {**CONFIG, "state_root": str(state)}))
    old, new = tmp_path / "r1.yaml", tmp_path / "r2.yaml"
    for path in (old, new):
        _ = path.write_text(yaml.safe_dump({**CONFIG, "state_root": str(state)}))
    (state / "workers").mkdir(parents=True)

    def serving(release: Path, lane: str) -> None:
        host.record(config, {"release": str(release), "workers": [{"slot": 0, "lane": lane}]})

    serving(old, "m")
    slot = host.Slot(config, 0, os.getpid(), old, "m")
    ran: list[tuple[Path, str]] = []

    def step(path: Path, lane: str) -> str:
        ran.append((path, lane))
        if len(ran) == 1:
            serving(new, "r")  # serve reloads while this pass's step is in hand
            assert slot.path == old and slot.lane == "m"
        return "idle"

    assert slot.claim(step) == "idle"
    assert slot.claim(step) == "idle"
    assert ran == [(old, "m"), (new, "r")]
    written = json.loads((state / "workers/0.json").read_text())
    assert (written["release"], written["lane"]) == (str(new), "r")


def test_a_reload_mid_pass_never_changes_what_an_in_flight_item_reads(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Native adapters reopen the runner's runtime document for every step. When that document was
    the one shared `runtime.json`, serve republishing it after a reload changed what an item already
    in flight read: an `ask_label` reloaded while a red-line change was in review was put on its
    pull request at landing. Each pass runs from its own document, written once at its start and by
    no other process, so a reload changes only the passes that start after it."""
    state = tmp_path / "state"
    old = write(tmp_path, {**CONFIG, "state_root": str(state), "ask_label": "ask-before"})
    later = tmp_path / "r2"
    later.mkdir()
    new = write(later, {**CONFIG, "state_root": str(state), "ask_label": "ask-after"})
    read: list[dict[str, Any]] = []

    def runner_pass(_bind: object, argv: list[str]) -> int:
        document = Path(argv[argv.index("--config") + 1])
        read.append(json.loads(document.read_text()))
        host.publish(host.load(new), new)  # serve takes the reload while this item is in flight
        read.append(json.loads(document.read_text()))  # a later step's adapter reopens it
        Path(argv[argv.index("--result-file") + 1]).write_text(json.dumps(
            {"kind": "cycle", "lane": "m", "result": "idle", "reason": "none"}))
        return 0

    monkeypatch.setattr(host, "run_with_landing", runner_pass)
    assert host.cycle(old, "m") == "idle"
    labels = [document["native"]["github"].get("ask_label") for document in read]
    assert labels == ["ask-before", "ask-before"]
    shared = json.loads((state / "runtime.json").read_text())
    assert shared["native"]["github"]["ask_label"] == "ask-after"


def test_a_thinking_change_on_one_model_row_reaches_the_next_pass_by_reload(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-26: `thinking: low` added to one chat row restarted the service and stopped drafting
    for minutes. The deploy's judgement now takes it by reload, and the slot's next claim pass runs
    from the new file: the adapters each step builds from that pass's runtime document send the new
    level, while the pass before the reload sent none."""
    state = tmp_path / "state"
    chat: dict[str, object] = {"family": "h", "transport": "chat", "meter": "pace", "visibility": ["public"],
            "target": "t", "provider": "p", "max_tokens": 4096}

    def config(row: dict[str, object]) -> dict[str, object]:
        models = cast(dict[str, object], RUNNER["models"])
        return {**CONFIG, "state_root": str(state), "runner": {**RUNNER, "models": {**models, "c": row}}}

    first, later = tmp_path / "r1", tmp_path / "r2"
    first.mkdir()
    later.mkdir()
    old, new = write(first, config(chat)), write(later, config({**chat, "thinking": "low"}))
    plan = host.reload_plan(old, new)
    assert (plan.refusal, plan.changed) == (None, ("runner.models.c.thinking",))
    loaded = host.load(old)
    (state / "workers").mkdir(parents=True)
    host.record(loaded, {"release": str(old), "workers": [{"slot": 0, "lane": "m"}]})
    sent: list[object] = []

    def runner_pass(_bind: object, argv: list[str]) -> int:
        document = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
        built = adapters.native_adapters(load_work_policy(document))  # as each adapter step builds it
        sent.append(built.models["c"].get("thinking"))
        Path(argv[argv.index("--result-file") + 1]).write_text(json.dumps(
            {"kind": "cycle", "lane": "m", "result": "idle", "reason": "none"}))
        return 0

    monkeypatch.setattr(host, "run_with_landing", runner_pass)
    slot = host.Slot(loaded, 0, os.getpid(), old, "m")
    assert slot.claim(host.cycle) == "idle"
    host.record(loaded, {"release": str(new), "workers": [{"slot": 0, "lane": "m"}]})  # serve took it
    assert slot.claim(host.cycle) == "idle"
    assert sent == [None, "low"]


def test_a_slot_refuses_a_reloaded_file_it_cannot_load(tmp_path: Path) -> None:
    """A slot loads serve's file again before taking it; one that does not validate is never run."""
    state = tmp_path / "state"
    config = host.load(write(tmp_path, {**CONFIG, "state_root": str(state)}))
    bad = tmp_path / "bad.yaml"
    _ = bad.write_text("unknown_key: true\n")
    state.mkdir()
    host.record(config, {"release": str(bad), "workers": [{"slot": 0, "lane": "m"}]})
    kept = tmp_path / "config.yaml"
    slot = host.Slot(config, 0, os.getpid(), kept, "m")
    assert slot.take() is False and slot.path == kept


def test_serve_start_requeues_claims_of_a_worker_that_no_longer_runs(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """2026-12-24: seven items claimed by a killed generation's slots kept live leases (8460 s) that no
    worker served: each would park for a person at lease expiry and meanwhile held its files, so other
    items read "files busy". Each claim records the process holding it; serve's start releases every
    claim whose process is gone, uncounted, with a history entry naming why and which process held
    it. A landing that recorded its intent parks as uncertain, for `resolve_landings` to find by
    branch. A claim whose process still runs is left alone."""
    from praxis.ledger_sql import COUNTED, FAILURES
    from praxis.process import process_identity
    from praxis.reasons import LANDING_UNCERTAIN, RUNNER_FAILED
    machine = process_identity().split(":")[0]
    assert machine, "this test needs a readable machine and boot id"
    gone = f"{machine}:an-earlier-boot:4242:1"
    head = "a" * 40
    for number in (1, 2, 3):
        ledger.admit(issue(number))
    ledger.claim(8460, item="example/project#1", worker=gone)
    landing = ledger.claim(8460, item="example/project#2", worker=gone)
    assert landing is not None
    ledger.advance(landing, "drafted", head=head)
    ledger.advance(landing, "reviewed", head=head)
    ledger.intend_landing(landing, head=head, intent={"repo": "example/project", "branch": "work/x",
                                                      "target": "main"})
    assert ledger.claim(8460, item="example/project#3") is not None  # this process: still running
    clock = SimulatedClock(5.0)
    monkeypatch.setattr(host, "time", clock)
    monkeypatch.setattr(host, "STOP", SimulatedStop(clock, clock.now))
    monkeypatch.setattr(host, "dsn", lambda _config: "postgresql://unused")  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "Ledger", lambda *_a, **_k: ledger)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "protection_refusals", lambda _config: [])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    assert host.serve(write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state")})) == 0
    first, second, third = (ledger.get("example/project", n) for n in (1, 2, 3))
    assert (first["stage"], first["holder"], first["lease_until"]) == ("ready", "", None)
    entry = first["history"][-1]
    assert entry["reason"].startswith(f"{RUNNER_FAILED}claimed: worker gone") and entry["worker"] == gone
    assert ledger.execute("SELECT " + FAILURES + " AS f FROM praxis.issue_ledger WHERE issue=1",
                          COUNTED)[0]["f"] == []
    assert (second["stage"], second["history"][-1]["reason_code"]) == ("needs_fix", "reconcile")
    assert LANDING_UNCERTAIN in second["reason"]
    assert third["stage"] == "claimed"
    assert ledger.orphaned_claims() == []
    # The pull request the gone worker may have opened is found by branch, not left untracked.
    assert ledger.resolve_landings(lambda _intent: {"state": "opened", "pull": 7})["opened"] == 1
    assert ledger.get("example/project", 2)["stage"] == "pending_merge"


def test_a_red_check_on_an_in_flight_pull_request_is_acted_on_within_two_minutes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """2026-12-22: a pull request's checks went red at 19:03Z, Praxis read it at 19:30Z and
    redrafted at 20:00Z: every step after drafting waited for serve's 30-minute tick. While a pull
    request awaits GitHub that serve cannot read on GitHub alone (here no GitHub answers), serve
    passes every `IN_FLIGHT_SECONDS` and wakes a slot, whose pass reads it (`Runner.reconcile`); the
    red check is needs_fix, for the next pass to requeue."""
    waiting(ledger, key="tracker")
    clock = SimulatedClock(step=5)  # the serve loop rests five simulated seconds
    red_at = clock.now + 300  # the checks go red five simulated minutes in
    read: list[tuple[float, str]] = []

    def slot_pass(now: float) -> None:
        state = "checks_red" if now >= red_at else "open"
        # A real slot reads at most once per `run.READ_AGAIN_SECONDS` of the ledger's own clock; the
        # simulated minutes here pass in milliseconds, so that limit is proven on its own below.
        ledger.settle_merges(lambda _receipt: {"state": state, "reason": "required checks red: tests"},
                             read_again_seconds=0)
        read.append((now, state))

    passes = serve_simulated(tmp_path, monkeypatch, ledger, clock, span=540, slot=slot_pass)
    first_red = next(at for at, state in read if state == "checks_red")
    assert first_red - red_at <= host.IN_FLIGHT_SECONDS + clock.step
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"
    between = [at for at, steps in passes if not steps]
    limit = host.IN_FLIGHT_SECONDS + clock.step  # a pass falls due between two rests
    assert between and all(later - earlier <= limit for earlier, later in itertools.pairwise(
        [at for at, _ in passes if at <= first_red]))
    # Once nothing is in flight (the pass after the read counts none) the passes between ticks stop.
    assert len([at for at, steps in passes if not steps and at > first_red]) <= 1


def test_an_idle_queue_is_not_polled_faster_than_the_idle_tick(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """Nothing in flight: serve passes only on its idle tick's grid, running the tick steps each
    time, so a scale-to-zero ledger sleeps between ticks and GitHub sees no extra reads."""
    passes = serve_simulated(tmp_path, monkeypatch, ledger, SimulatedClock(step=60),
                             span=3 * host.TICK_SECONDS)
    assert passes and all(steps for _, steps in passes)
    # The start, then one pass per boundary of the 30-minute grid: never two in one grid period.
    assert 3 <= len(passes) <= 4
    assert len({at // host.TICK_SECONDS for at, _ in passes}) == len(passes)


class QuietGitHub:
    """GitHub as serve's look at rest reads it: the tracker's ready listing and one pull request with
    its head's checks and merge-queue timeline. A ready issue is listed from `issue_at`; the pull
    request merges at `merged_at` and is removed from the merge queue at `ejected_at`."""

    def __init__(self, clock: SimulatedClock, *, issue_at: float = float("inf"),
                 merged_at: float = float("inf"), ejected_at: float = float("inf")) -> None:
        self.clock, self.issue_at, self.merged_at, self.ejected_at = clock, issue_at, merged_at, ejected_at
        self.red_at = float("inf")

    def __call__(self, _method: str, path: str, _body: dict[str, Any] | None) -> object:
        now = self.clock.time()
        if "/timeline" in path:
            added = {"event": "added_to_merge_queue", "created_at": "2026-01-01T00:00:00Z"}
            removed = {"event": "removed_from_merge_queue", "created_at": "2026-01-02T00:00:00Z"}
            return [added, removed] if now >= self.ejected_at else [added]
        if "/issues?" in path:
            return [{"number": 9, "state": "open", "updated_at": "t", "labels": [{"name": "ready"}]}
                    ] if "page=1" in path and now >= self.issue_at else []
        if "/rules/branches/" in path:
            return [{"type": "required_status_checks",
                     "parameters": {"required_status_checks": [{"context": "tests"}]}}]
        if "/check-runs" in path:
            conclusion = "failure" if now >= self.red_at else "success"
            return {"check_runs": [{"name": "tests", "status": "completed", "conclusion": conclusion}]}
        if "/statuses" in path:
            return []
        merged = now >= self.merged_at
        return {"state": "closed" if merged else "open", "merged": merged, "mergeable_state": "blocked",
                "head": {"sha": "a" * 40}, "base": {"ref": "main"}}


def test_an_idle_tick_with_no_ready_issue_makes_no_ledger_call(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """2026-12-24: the ledger database suspends after minutes without a query, and every idle tick
    queried it, so it never slept. After one ledger pass finds nothing to do, serve asks GitHub alone
    whether a ready issue arrived, every quiet check and on each idle tick, and opens no ledger
    connection while none has; the idle tick still runs the alert intake, which needs no ledger."""
    clock = SimulatedClock(step=10)
    rests: list[tuple[float, bool, frozenset[str], int]] = []
    passes = serve_simulated(tmp_path, monkeypatch, ledger, clock, span=3 * host.TICK_SECONDS,
                             github=QuietGitHub(clock), rests=rests)
    assert len(passes) == 1 and passes[0][1]  # the first tick after a start always reads the ledger
    assert rests and all(calls == 0 for *_, calls in rests)
    assert {steps for _, full, steps, _ in rests if full} == {host.RESTING_STEPS}
    gaps = [later - earlier for (earlier, *_), (later, *_) in itertools.pairwise(rests)]
    assert max(gaps) <= host.QUIET_CHECK_SECONDS + clock.step
    record = json.loads(host.serve_record(host.load(tmp_path / "config.yaml")).read_text())
    assert record["quiet_since"] is not None


def test_a_ready_issue_is_picked_up_by_the_quiet_check_before_the_next_tick(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """A newly labelled issue (an alert's issue, most often) ends the rest at the next quiet check,
    whose ledger pass runs intake at once rather than on the idle tick's grid."""
    clock = SimulatedClock(step=10)
    arrives = clock.now + 600
    passes = serve_simulated(tmp_path, monkeypatch, ledger, clock, span=900,
                             github=QuietGitHub(clock, issue_at=arrives))
    taken = [at for at, _ in passes if at >= arrives]
    assert taken and not any(steps for at, steps in passes if at >= arrives)
    assert taken[0] - arrives <= host.QUIET_CHECK_SECONDS + clock.step


def test_a_ready_issue_on_the_tracker_ends_quiet_and_runs_intake(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """A rest never outlives a change to the ready listing, and a GitHub read that fails is a change:
    unknown runs the ledger pass, never a silent skip."""
    config = host.load(write(tmp_path, CONFIG))
    clock = SimulatedClock(step=10)
    github = QuietGitHub(clock)
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: github)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    watch = host.Watch(listing=(), prints=())
    assert watch.unchanged(config)
    github.issue_at = clock.now
    assert not watch.unchanged(config)
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    assert not host.Watch(listing=(), prints=()).unchanged(config)
    assert not host.Watch().unchanged(config)  # nothing seen yet is no rest


def test_the_first_tick_of_a_sweep_day_measures_even_when_quiet(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """A quiet day still closes: the first idle tick of a new sweep day runs the measurement step,
    so day rows close and daily alarms can fire, and no other quiet tick does."""
    clock = SimulatedClock(step=10)
    boundary = (int(clock.now) // 3600 + 1) % 24  # the hour the second idle tick after the start opens
    rests: list[tuple[float, bool, frozenset[str], int]] = []
    serve_simulated(tmp_path, monkeypatch, ledger, clock, span=3 * host.TICK_SECONDS,
                    github=QuietGitHub(clock), rests=rests,
                    runner={**RUNNER, "sweep_day": {"timezone_name": "UTC", "start_hour": boundary}})
    measured = [at for at, full, steps, _ in rests if full and "metrics" in steps]
    assert len(measured) == 1
    assert datetime.fromtimestamp(measured[0], UTC).hour == boundary


def reading_slot(ledger: Ledger, woken: list[float] | None = None) -> Callable[[float], None]:
    """A woken slot's settle of the waiting pull requests (`Runner.reconcile`), GitHub answering
    that they are still open: the ledger records each as answered."""
    def read(at: float) -> None:
        if woken is not None:
            woken.append(at)
        ledger.settle_merges(lambda _receipt: {"state": "open"}, read_again_seconds=0)
    return read


def test_a_waiting_pull_request_that_did_not_change_makes_no_ledger_call(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """2026-12-24: a pull request held for a person's approval kept serve passing every 90 seconds,
    each pass reading the ledger and waking slots. Once a slot has read it, serve looks at GitHub
    alone, backing off toward the idle tick, and opens no ledger connection while it is unchanged."""
    waiting(ledger, key="tracker")
    clock = SimulatedClock(step=10)
    rests: list[tuple[float, bool, frozenset[str], int]] = []
    passes = serve_simulated(tmp_path, monkeypatch, ledger, clock, span=3 * host.TICK_SECONDS,
                             github=QuietGitHub(clock), rests=rests, slot=reading_slot(ledger))
    assert len(passes) == 2  # the start's pass wakes a slot to read it; the next finds it read
    assert rests and all(calls == 0 for *_, calls in rests)
    looks = [at for at, full, *_ in rests if not full]
    gaps = [later - earlier for earlier, later in itertools.pairwise(looks)]
    assert len(gaps) >= 2
    assert all(later >= 2 * earlier - clock.step for earlier, later in itertools.pairwise(gaps))


def test_a_merged_waiting_pull_request_wakes_one_slot(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """When GitHub shows the waiting pull request changed, serve's next pass reads the ledger and
    wakes exactly one of the idle slots, whose pass settles it (`Runner.reconcile`)."""
    waiting(ledger, key="tracker")
    clock = SimulatedClock(step=10)
    merged_at = clock.now + 700
    woken: list[float] = []
    passes = serve_simulated(tmp_path, monkeypatch, ledger, clock, span=1500,
                             slot=reading_slot(ledger, woken),
                             github=QuietGitHub(clock, merged_at=merged_at),
                             runner={**RUNNER, "slots": {"m": 3}})
    changed = next(at for at, _ in passes if at >= merged_at)
    assert woken.count(changed) == 1
    assert woken.count(passes[0][0]) == 3  # the start's idle tick wakes every slot


def test_a_pr_ejected_from_the_merge_queue_wakes_a_slot_while_quiet(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """A pull request removed from the merge queue stays open with the same head, mergeability and
    checks; only the queue timeline a settle grades (`github.pull_state`) shows it. The look at rest
    reads the same signal, and the change, found on an idle tick here, wakes one slot, not every."""
    waiting(ledger, key="tracker")
    clock = SimulatedClock(step=10)
    ejected_at = clock.now + 1400  # the next look is the idle tick at the grid boundary
    woken: list[float] = []
    passes = serve_simulated(tmp_path, monkeypatch, ledger, clock, span=1900,
                             slot=reading_slot(ledger, woken),
                             github=QuietGitHub(clock, ejected_at=ejected_at),
                             runner={**RUNNER, "slots": {"m": 3}})
    changed = next(at for at, _ in passes if at >= ejected_at)
    assert next(steps for at, steps in passes if at == changed)  # found on the idle tick
    assert woken.count(changed) == 1


def test_a_required_check_turning_red_changes_the_quiet_fingerprint() -> None:
    """2026-12-22's red check, at rest: the look grades checks as the settle does
    (`github.open_check_state`), so a required check turning red on an unchanged head is a change."""
    clock = SimulatedClock(step=10)
    fake = QuietGitHub(clock)
    green = host.pull_print(fake, "example/project", 7, "a" * 40)
    fake.red_at = clock.now
    red = host.pull_print(fake, "example/project", 7, "a" * 40)
    assert green != red and "checks_red" in red and "open" in green


def test_a_wake_whose_reconcile_fails_is_retried_by_the_next_quiet_poll(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """A wake does not settle a pull request: the woken slot's read can fail (a 502) and leave the
    row waiting unread. Until the ledger shows it answered, serve does not rest; each later pass
    wakes a slot again, backing off, and the rest begins once a read is answered."""
    waiting(ledger, key="tracker")
    clock = SimulatedClock(step=10)
    answers_at = clock.now + 300
    woken: list[float] = []

    def flaky(at: float) -> None:
        woken.append(at)

        def inspect(_receipt: dict[str, Any]) -> dict[str, Any]:
            if at < answers_at:
                raise github.GitHubError("HTTP 502")
            return {"state": "open"}
        ledger.settle_merges(inspect, read_again_seconds=0)

    rests: list[tuple[float, bool, frozenset[str], int]] = []
    passes = serve_simulated(tmp_path, monkeypatch, ledger, clock, span=2500, slot=flaky,
                             github=QuietGitHub(clock), rests=rests)
    failed = [at for at in woken if at < answers_at]
    gaps = [later - earlier for earlier, later in itertools.pairwise(failed)]
    assert len(failed) >= 3 and gaps == sorted(gaps) and gaps[-1] > gaps[0]
    assert all(at > answers_at for at, *_ in rests)  # no rest while the wake is unanswered
    assert rests and len([at for at, _ in passes if at > answers_at]) <= 2


@pytest.mark.parametrize("woken_read", ["answers", "fails_once"])
def test_a_pass_that_read_before_an_ejection_never_acknowledges_the_wake_for_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger, woken_read: str) -> None:
    """Codex r3 on praxis#230: a slot pass read the pull request just before the merge queue ejected
    it and was still checking it when serve saw the ejection and woke a slot. The woken pass skipped
    the row under the 30-second read deduplication, the slower pass then stamped its OPEN answer,
    and serve took that newer stamp as the answer to its wake and slept, leaving the row at
    pending_merge. A wake is numbered (`Ledger.request_settle`): the deduplication never skips a row
    asked for since its last read began, and only a read that began under the wake answers it, so
    the ejection is settled whether the woken read answers or fails once and serve wakes again."""
    waiting(ledger, key="tracker")
    clock = SimulatedClock(step=10)
    ejected_at = clock.now + 600
    stale_started, stale_release = threading.Event(), threading.Event()
    stale: list[threading.Thread] = []
    in_flight = ledger.in_flight

    def stale_open(_receipt: dict[str, Any]) -> dict[str, Any]:
        stale_started.set()  # this pass read GitHub before the ejection: still open
        stale_release.wait(30)
        return {"state": "open"}

    def flight(tracker_key: str | None = None) -> dict[str, Any]:
        # The ledger pass that sees the ejection: a slower slot pass has already begun its read.
        if clock.time() >= ejected_at and not stale:
            # The last read is past the deduplication window, so the slower pass reads GitHub.
            ledger.execute("""UPDATE praxis.issue_ledger SET receipt=jsonb_set(receipt,'{inspected}',
                to_jsonb(now() - make_interval(secs => %s)))""", (run.READ_AGAIN_SECONDS + 1,))
            stale.append(threading.Thread(target=ledger.settle_merges, args=(stale_open,),
                                          kwargs={"read_again_seconds": run.READ_AGAIN_SECONDS}))
            stale[0].start()
            stale_started.wait(30)  # asserted below: a raise here is only the tick's failed step
        return in_flight(tracker_key)

    failed: list[float] = []

    def woken(at: float) -> None:
        def inspect(_receipt: dict[str, Any]) -> dict[str, Any]:
            if at < ejected_at:
                return {"state": "open"}
            if woken_read == "fails_once" and not failed:
                failed.append(at)
                raise github.GitHubError("HTTP 502")
            return {"state": "ejected"}
        ledger.settle_merges(inspect, read_again_seconds=run.READ_AGAIN_SECONDS)
        if stale and stale[0].is_alive():  # the slower pass answers OPEN after the woken one
            stale_release.set()
            stale[0].join(30)

    monkeypatch.setattr(ledger, "in_flight", flight)
    serve_simulated(tmp_path, monkeypatch, ledger, clock, span=600 + 2 * host.TICK_SECONDS,
                    github=QuietGitHub(clock, ejected_at=ejected_at), slot=woken)
    stale_release.set()
    assert stale and stale_started.is_set() and not stale[0].is_alive()
    assert bool(failed) is (woken_read == "fails_once")
    stage, = ledger.execute("SELECT stage, reason FROM praxis.issue_ledger")
    assert stage["stage"] == "needs_fix" and "merge queue ejected" in stage["reason"]


def test_the_in_flight_cadence_stretches_to_keep_github_calls_within_the_hourly_budget(
        tmp_path: Path) -> None:
    """A pass reads every pull request awaiting GitHub, so a long queue of them at the in-flight
    cadence would spend an installation's hourly rate limit; the cadence stretches instead, never
    past the idle tick, and a pass that could not count its work keeps the cadence it had."""
    config = host.load(write(tmp_path, CONFIG))
    routes = len(config["routes"])
    assert host.pass_seconds(config, {"working": 0, "awaiting_github": 0}, 90.0) is None
    assert host.pass_seconds(config, {"working": 0, "awaiting_github": 0, "requeued": 1}, None) == 90
    assert host.pass_seconds(config, {"working": 1, "awaiting_github": 1}, None) == host.IN_FLIGHT_SECONDS
    many = {"working": 0, "awaiting_github": 20}
    stretched = host.pass_seconds(config, many, None)
    assert stretched is not None and stretched > host.IN_FLIGHT_SECONDS
    calls = host.PASS_CALLS + routes + host.PULL_READ_CALLS * 20
    assert calls * 3600 / stretched == pytest.approx(host.GITHUB_CALLS_PER_HOUR)
    assert host.pass_seconds(config, {"working": 0, "awaiting_github": 10_000}, None) == host.TICK_SECONDS
    assert host.pass_seconds(config, {"outcome": "error"}, 90.0) == 90.0
    tuned = host.load(write(tmp_path, {**CONFIG, "cadence": {"in_flight_seconds": 60,
                                                             "github_calls_per_hour": 4000}}))
    assert host.pass_seconds(tuned, {"working": 1, "awaiting_github": 1}, None) == 60
    with pytest.raises(ValueError, match="in_flight_seconds"):
        host.load(write(tmp_path, {**CONFIG, "cadence": {"in_flight_seconds": 10}}))


def test_passes_back_off_while_only_pull_requests_await(tmp_path: Path) -> None:
    """2026-12-24: a pull request held for a person's approval sat at pending_merge for hours while
    serve passed every 90 seconds, each pass waking slots that found nothing to claim. While only
    pull requests await GitHub each pass doubles the interval, up to the idle tick; anything working,
    requeued or newly claimable returns to the in-flight cadence at once."""
    config = host.load(write(tmp_path, CONFIG))
    only_pulls = {"working": 0, "awaiting_github": 1}
    seconds: list[float] = []
    previous: float | None = None
    for _ in range(7):
        previous = host.pass_seconds(config, only_pulls, previous)
        assert previous is not None
        seconds.append(previous)
    assert seconds == [90, 180, 360, 720, 1440, host.TICK_SECONDS, host.TICK_SECONDS]
    for arrived in ({"working": 1}, {"requeued": 1}, {"admitted": 1}, {"refreshed": 2}, {"settling": True}):
        reset = host.pass_seconds(config, {**only_pulls, **arrived}, host.TICK_SECONDS)
        assert reset == host.IN_FLIGHT_SECONDS
    assert host.pass_seconds(config, {"working": 0, "awaiting_github": 0}, host.TICK_SECONDS) is None


def test_concurrent_slot_passes_read_a_pending_pull_request_once(ledger: Ledger) -> None:
    """Serve wakes every slot when work arrives, and each slot's pass reads; without a shared read stamp
    each woken slot read every pending pull request, multiplying GitHub calls by the slot count."""
    waiting(ledger, key="tracker")
    reads: list[int] = []

    def inspect(receipt: dict[str, Any]) -> dict[str, Any]:
        reads.append(receipt["pull"])
        return {"state": "open"}

    for _ in range(3):
        ledger.settle_merges(inspect, read_again_seconds=run.READ_AGAIN_SECONDS)
    assert reads == [7]
    ledger.execute("""UPDATE praxis.issue_ledger SET receipt=jsonb_set(receipt,'{inspected}',
        to_jsonb(now() - make_interval(secs => %s)))""", (run.READ_AGAIN_SECONDS + 1,))
    ledger.settle_merges(inspect, read_again_seconds=run.READ_AGAIN_SECONDS)
    assert reads == [7, 7]
    flight = ledger.in_flight("tracker")
    (*row, answered), = flight.pop("pulls")
    # No settle requested; no heartbeat writer here, so the run at pending_merge still owes its ending.
    assert flight == {"working": 0, "awaiting_github": 1, "endings": 1} and answered == 0
    assert row == ["tracker", 1, "example/project", 7, "a" * 40]


def test_an_idle_slot_rests_until_woken_and_a_failed_pass_does_not_end_it() -> None:
    outcomes = iter(["idle", "boom", "landed"])
    waits: list[float | None] = []
    logged: list[str] = []

    def cycle() -> str:
        outcome = next(outcomes)
        if outcome == "boom":
            raise Refusal("checkout missing")
        return outcome

    work(cycle, lane="m", stop=lambda: len(logged) == 3, wait=waits.append, clear=lambda: None,
         log=lambda outcome, _fields: logged.append(outcome))
    assert logged == ["idle", "error", "landed"] and waits == [None, PAUSES["error"]]


def test_failed_pass_logs_masked_traceback(caplog: pytest.LogCaptureFixture) -> None:
    token = "ghp_" + secrets.token_hex(16)
    logged: list[tuple[str, dict[str, object]]] = []

    def cycle() -> str:
        raise RuntimeError("claim failed") from ValueError(f"credential lookup failed with {token}")

    work(cycle, lane="m", stop=lambda: bool(logged), wait=lambda _seconds: None, clear=lambda: None,
         log=lambda outcome, fields: logged.append((outcome, fields)))

    assert logged == [("error", {"error": "RuntimeError"})]
    assert "Claim pass failed in lane m" in caplog.text
    assert "Traceback (most recent call last)" in caplog.text
    assert "ValueError: credential lookup failed with [REDACTED]" in caplog.text
    assert "RuntimeError: claim failed" in caplog.text
    assert token not in caplog.text


def test_slot_room_is_the_tightest_cgroup_limit_and_unknown_is_none(tmp_path: Path) -> None:
    """A slot started past the service's MemoryMax is OOM-killed mid-item."""
    root, proc = tmp_path / "cgroup", tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/praxis.slice/praxis.service\n")
    (proc / "meminfo").write_text("MemTotal: 9 kB\nMemAvailable:    4096 kB\n")
    groups = (("praxis.slice", "3000000", "1000000"), ("praxis.slice/praxis.service", "max", "5"))
    for group, limit, used in groups:
        (root / group).mkdir(parents=True, exist_ok=True)
        (root / group / "memory.max").write_text(limit + "\n")
        (root / group / "memory.current").write_text(used + "\n")
    assert memory_room(root, proc) == 2000000
    (proc / "meminfo").write_text("MemTotal: 9 kB\n")
    assert memory_room(root, proc) == 0


def _limited_service(tmp_path: Path, *, limit: str, current: str) -> tuple[Path, Path, Path]:
    root, proc = tmp_path / "cgroup", tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/praxis.slice/praxis.service\n")
    (proc / "meminfo").write_text("MemAvailable:    8192 kB\n")
    group = root / "praxis.slice" / "praxis.service"
    group.mkdir(parents=True)
    (group / "memory.max").write_text(limit + "\n")
    (group / "memory.current").write_text(current + "\n")
    return root, proc, group


def test_reclaimable_page_cache_does_not_hold_slots_or_fail_readiness(tmp_path: Path) -> None:
    """Gate runs and venv builds fill `inactive_file` page cache the kernel reclaims on demand;
    counting it as used leaves no room, holds every slot and fails `health --ready`."""
    root, proc, group = _limited_service(tmp_path, limit="3000000", current="2900000")
    (group / "memory.stat").write_text("anon 400000\nactive_file 500000\ninactive_file 2000000\n")
    assert memory_room(root, proc) == 2100000


@pytest.mark.parametrize("stat", [
    "anon 400000\ninactive_file 2000000",  # truncated: no line terminator
    "inactive_file 2000000\ninactive_file x\n",  # a malformed duplicate
    "inactive_file 2000000\ninactive_file 2000000\n",  # a duplicate
])
def test_malformed_memory_stat_grants_no_cache_credit(tmp_path: Path, stat: str) -> None:
    """A truncated or duplicated `inactive_file` line credited cache the stat does not prove."""
    root, proc, group = _limited_service(tmp_path, limit="3000000", current="2900000")
    (group / "memory.stat").write_text(stat)
    assert memory_room(root, proc) == 100000


@pytest.mark.parametrize("current", ["-1\n", "2900000"])
def test_malformed_memory_current_is_no_room(tmp_path: Path, current: str) -> None:
    """A signed or unterminated `memory.current` passed `int()` and added room."""
    root, proc, group = _limited_service(tmp_path, limit="3000000", current="0")
    (group / "memory.current").write_text(current)
    assert memory_room(root, proc) == 0


def test_a_mapped_cgroup_that_is_not_mounted_is_no_room(tmp_path: Path) -> None:
    """A missing cgroup directory read as unlimited granted all of host MemAvailable."""
    root, proc = tmp_path / "cgroup", tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "self" / "cgroup").write_text("0::/praxis.slice/praxis.service\n")
    (proc / "meminfo").write_text("MemAvailable:    8192 kB\n")
    root.mkdir()
    assert memory_room(root, proc) == 0


def test_checkout_uses_the_app_helper_and_the_host_commit_identity(tmp_path: Path) -> None:
    """A second helper (a global store, a stale token) would answer Git before the App's."""
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "-c", "init.defaultBranch=main"]
    subprocess.run([*git, "init", "-q", str(seed)], check=True)
    subprocess.run([*git, "-C", str(seed), "commit", "-q", "--allow-empty", "-m", "seed"], check=True)
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(origin)], check=True)
    root = tmp_path / "repos" / "app"
    identity = host.load(write(tmp_path, CONFIG))["commit_identity"]
    helper = "/bin/helper --mode push"
    assert checkout(str(origin), root, base="main", helper=helper, identity=identity) == root
    helpers = subprocess.run(["git", "-C", str(root), "config", "--local", "--get-all", "credential.helper"],
                             capture_output=True, text=True, check=True).stdout.splitlines()
    assert helpers == ["", helper]
    # Reprovisioning an existing checkout replaces its stale identity.
    updated: CommitIdentity = {**identity, "name": "Updated Fixture App"}
    assert checkout(str(origin), root, base="main", helper=helper, identity=updated) == root
    for key in ("name", "email"):
        actual = subprocess.check_output(
            ["git", "-C", str(root), "config", "--get", f"user.{key}"], text=True)
        assert actual == updated[key] + "\n"
    with pytest.raises(Refusal, match="configured checkout has a different origin"):
        checkout(str(tmp_path / "other.git"), root, base="main", helper=helper, identity=identity)
    (root / "nested").mkdir()
    with pytest.raises(Refusal, match="configured checkout is not a repository root"):
        checkout(str(origin), root / "nested", base="main", helper=helper, identity=identity)


def test_a_host_with_no_provisionable_checkout_refuses_to_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One unreachable repository is reported and left untargeted; none at all is a refusal."""
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state")})

    def fail(url: str, root: Path, **_options: object) -> Path:
        raise Refusal("configured checkout has a different origin")

    monkeypatch.setattr(host.repo_checkout, "checkout", fail)
    with pytest.raises(Refusal, match="no routed repository could be provisioned"):
        host.checkout(host.load(path), path)


class FakeStateStore:
    """The state file's store: each write kept by URL; `failing` raises as an unreachable S3 would."""

    def __init__(self, *, failing: bool = False) -> None:
        self.written: dict[str, dict[str, Any]] = {}
        self.failing = failing

    def write(self, url: str, body: bytes) -> None:
        if self.failing:
            raise OSError("unreachable")
        self.written[url] = json.loads(body)


class FakeMetrics:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def put_metric_data(self, *, Namespace: str, MetricData: list[dict[str, Any]]) -> None:
        self.sent += [{"metric": f"{Namespace}/{row['MetricName']}", "value": row["Value"]}
                      for row in MetricData]


def serve_until(path: Path, monkeypatch: pytest.MonkeyPatch, done: Callable[[dict[str, Any]], bool],
                tick: Callable[..., dict[str, object]]) -> dict[str, Any]:
    """Run the real serve loop in a thread on a fast grid until its record satisfies `done`."""
    monkeypatch.setattr(host, "dsn", lambda _config: "postgresql://unused")  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tick", tick)
    monkeypatch.setattr(host, "TICK_SECONDS", 0.02)
    monkeypatch.setattr(host, "LOOP_SECONDS", 0.01)
    def readable_protection(config: host.HostConfigSpec) -> list[str]:
        return []

    monkeypatch.setattr(host, "protection_refusals", readable_protection)
    config = host.load(path)
    def spawn(_slot: int, _lane: str) -> FakeSlot:
        return FakeSlot()

    runner_thread = threading.Thread(target=host.serve, args=(path,), kwargs={"spawn": spawn})
    runner_thread.start()
    reached = False
    try:
        deadline = time.monotonic() + 20
        while not reached and time.monotonic() < deadline:
            with suppress(OSError, ValueError):
                reached = done(json.loads(host.serve_record(config).read_text()))
            time.sleep(0.01)
    finally:
        host.STOP.set()
        runner_thread.join(10)
        host.STOP.clear()
        assert not runner_thread.is_alive()
    # Read only after serve has stopped: a record taken while it runs is overtaken by the next loop.
    written = json.loads(host.serve_record(config).read_text())
    assert reached and done(written), "the serve record never reached the expected state"
    return written


def run_slot(config: Any, slot: int, *, passed: bool, now: float, serve: int | None = None) -> int:
    """What `work` writes as a new worker process of `serve` (this process by default: serve runs
    in a thread here) for lane m; the process counts as running."""
    pid = next(FakeSlot.pids)
    FakeSlot.live.add(pid)
    host.slot_record(config, slot=slot, lane="m", serve=os.getpid() if serve is None else serve, pid=pid,
                     passed=passed, now=now)
    return pid


def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slots: int) -> tuple[Path, Any, dict[str, Any]]:
    """A served host with `slots` configured slots on lane m and a successful tick."""
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state"),
                            "runner": {**RUNNER, "slots": {"m": slots}}})

    def running(pid: object) -> bool:
        return pid in FakeSlot.live or pid == os.getpid()  # serve runs in this process

    monkeypatch.setattr(host, "running", running)
    written = serve_until(path, monkeypatch, lambda row: row["progress_at"] is not None,
                          lambda *_args, **_kwargs: {"outcome": "ok", "admitted": 0})
    return path, host.load(path), written


def raising(*_args: object, **_kwargs: object) -> dict[str, object]:
    raise Refusal("ledger unreachable")


def reporting(*_args: object, **_kwargs: object) -> dict[str, object]:
    return {"outcome": "error", "error": "Refusal: tracker unreadable"}


@pytest.mark.parametrize("failing", [raising, reporting])
def test_a_live_host_whose_intake_ticks_all_fail_is_unhealthy_and_sends_no_heartbeat(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: Callable[..., dict[str, object]]) -> None:
    """A fresh process is not a working service: a heartbeat sent by liveness alone hid a host whose
    every intake tick failed, whether the tick raised or its intake step reported the failure. The
    missing heartbeat is the page."""
    root = str(tmp_path / "state")
    path = write(tmp_path, {**CONFIG, "state_root": root, "runner": {**RUNNER, "slots": {}}})
    written = serve_until(path, monkeypatch, lambda row: row["failed_ticks"] >= host.PROGRESS_TICKS, failing)
    assert written["progress_at"] is None
    config, metrics = host.load(path), FakeMetrics()
    state = host.beat(config, metrics, now=written["at"], write=FakeStateStore().write)
    assert state["live"] and not state["progress"] and not state["healthy"] and not metrics.sent
    assert state["outcome"] == "unhealthy" and host.main(["--config", str(path), "health"]) == 1


def test_an_unreadable_red_line_policy_fails_every_intake_tick_and_the_host_goes_unhealthy(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a classifier intake once marked every item unclassified and the tick still succeeded,
    so no signal fired while the restricted lanes starved. The real tick now raises on a policy it
    cannot read: progress never advances, health is unhealthy and the heartbeat (the page) stops."""
    root = str(tmp_path / "state")
    path = write(tmp_path, {**CONFIG, "state_root": root, "runner": {**RUNNER, "slots": {}}})
    base = "a" * 40

    def send(method: str, path: str, body: dict[str, Any] | None) -> object:
        assert method == "GET"
        if path == "/repos/example/app/branches/main":
            return {"commit": {"sha": base}}
        assert path == f"/repos/example/app/contents/redline-policy.yaml?ref={base}"
        content = base64.b64encode(b"schema_version: 2\n").decode()
        return {"type": "file", "encoding": "base64", "content": content}

    def repo_transport(config: host.HostConfigSpec, repo: str) -> host.github.Transport:
        return send

    def tracker_transport(config: host.HostConfigSpec, repo: str | None = None) -> host.github.Transport:
        return send

    def intake(config: host.intake.Config, *args: object, **kwargs: object) -> dict[str, int]:
        config.classify("example/app", ["app.py"], "t", "", [])
        pytest.fail("unreadable policy must refuse before work enters ready")

    monkeypatch.setattr(host, "repo_transport", repo_transport)
    monkeypatch.setattr(host, "tracker_transport", tracker_transport)
    monkeypatch.setattr(host.intake, "intake", intake)

    def stale(row: dict[str, Any]) -> bool:
        return row["failed_ticks"] >= host.PROGRESS_TICKS

    written = serve_until(path, monkeypatch, stale, host.tick)
    # The tick report names the reason through the one failure-summary path, whether the tick raises
    # or reports its intake step as an error.
    assert written["progress_at"] is None
    assert "Unavailable: red-line policy unreadable (ValidationError)" in written["tick_outcome"]
    metrics = FakeMetrics()
    state = host.beat(host.load(path), metrics, now=written["at"], write=FakeStateStore().write)
    assert state["live"] and not state["progress"] and not state["healthy"] and not metrics.sent
    assert host.main(["--config", str(path), "health"]) == 1


def test_the_heartbeat_needs_a_live_loop_and_a_recent_intake(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each signal alone was once read as healthy: a stuck loop, and a loop whose intake fails."""
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state")})
    metrics = FakeMetrics()
    unread = host.beat(host.load(path), metrics, write=FakeStateStore().write)
    assert unread["reason"] == "no readable serve record" and not metrics.sent
    _path, config, written = served(tmp_path, monkeypatch, 1)
    run_slot(config, 0, passed=True, now=written["at"])
    assert host.beat(config, metrics, now=written["at"], write=FakeStateStore().write)["healthy"]
    assert metrics.sent == [{"metric": f"{FIXTURE}/Infra/praxis_heartbeat", "value": 1}]
    assert host.health(config, now=written["at"] + host.FRESH_SECONDS + 1)["live"] is False
    assert host.health(config, now=written["progress_at"] + host.PROGRESS_SECONDS + 1)["progress"] is False


def test_a_timestamp_slightly_ahead_of_the_reading_clock_is_fresh_and_one_far_ahead_is_not(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A record written a moment after the reading clock (a later write, or a small clock step)
    read as stale and failed a working host; one far in the future is unknown, never fresh."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    run_slot(config, 0, passed=True, now=written["at"])
    early = min(written["at"], written["progress_at"]) - host.FRESH_SECONDS / 2
    assert host.health(config, now=early)["healthy"]
    state = host.health(config, now=written["at"] - host.FRESH_SECONDS - 1)
    assert not state["live"] and not state["slots"][0]["passed"]


def test_ready_passes_on_a_fresh_start_while_progress_health_fails_until_the_first_pass(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A deploy gated on progress rolled a first install back before any slot could pass; readiness
    is the deploy's gate, and a started worker never counts as progress."""
    path, config, written = served(tmp_path, monkeypatch, 1)
    now = written["at"]
    assert not host.health(config, now=now, ready=True)["healthy"]  # no worker of this serve yet
    run_slot(config, 0, passed=False, now=now)
    ready = host.health(config, now=now, ready=True)
    assert ready["healthy"] and ready["mode"] == "ready" and ready["pid"] == os.getpid()
    # The file serve started from, resolved: a deployer tells it from a release linked since.
    assert ready["release"] == os.path.realpath(path)
    assert not host.health(config, now=now)["healthy"]
    assert host.main(["--config", str(path), "health", "--ready"]) == 0
    assert host.main(["--config", str(path), "health"]) == 1
    run_slot(config, 0, passed=True, now=now)
    assert host.health(config, now=now)["healthy"]


def test_a_slot_a_reload_moved_while_it_finishes_its_item_is_ready_but_owes_its_new_lanes_pass(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A reload that changed `runner.slots` moved a slot to another lane while it ran an item; its
    record keeps the old lane until its next claim. Readiness read that record as no worker, so the
    deployer rolled back and held a release serve had taken, whenever the item outlasted the health
    window."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    now = written["at"]
    pid = next(FakeSlot.pids)
    FakeSlot.live.add(pid)
    host.slot_record(config, slot=0, lane="old-lane", serve=os.getpid(), pid=pid, passed=True, now=now)
    ready = host.health(config, now=now, ready=True)
    assert ready["healthy"] and ready["slots"][0]["lane_pending"] == "old-lane"
    progress = host.health(config, now=now)
    assert not progress["healthy"] and not progress["slots"][0]["passed"]
    host.slot_record(config, slot=0, lane="old-lane", serve=next(FakeSlot.pids), pid=pid, passed=True,
                     now=now)
    assert not host.health(config, now=now, ready=True)["healthy"]  # another generation's is no record


def test_restart_churn_of_a_slot_with_no_completed_pass_suppresses_the_heartbeat_after_one_progress_window(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each replacement worker once opened a fresh grace window, so a slot restarting forever kept
    the heartbeat fresh; a replacement inherits the slot's last pass and never resets it."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    now, metrics = written["at"], FakeMetrics()
    window = host.TICK_SECONDS + config["runner"]["lease_seconds"] + host.FRESH_SECONDS
    run_slot(config, 0, passed=True, now=now - window + 60)
    for offset in (0, 20, 40):
        run_slot(config, 0, passed=False, now=now + offset)
    assert host.health(config, now=now)["healthy"]
    later = now + 61
    write_serve(config, at=later, progress_at=later)
    assert host.health(config, now=later, ready=True)["healthy"]  # still started, so deployable
    beaten = host.beat(config, metrics, now=later, write=FakeStateStore().write)
    assert not beaten["healthy"] and not metrics.sent


def write_serve(config: Any, *, at: float, progress_at: float, pid: int | None = None) -> None:
    """The serve record as a (re)started serve process writes it."""
    record = json.loads(host.serve_record(config).read_text())
    host.serve_record(config).write_text(json.dumps(
        {**record, "at": at, "progress_at": progress_at, "pid": os.getpid() if pid is None else pid}))


def test_serve_restart_churn_suppresses_the_heartbeat(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A serve restarting in a loop under its supervisor ticks at once each time; its slots' passes
    belong to the generation that made them, so a new serve has no progress until its own pass."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    now, metrics = written["at"], FakeMetrics()
    run_slot(config, 0, passed=True, now=now)
    assert host.health(config, now=now)["healthy"]
    restarted = next(FakeSlot.pids)
    FakeSlot.live.add(restarted)
    write_serve(config, at=now, progress_at=now, pid=restarted)
    run_slot(config, 0, passed=False, now=now, serve=restarted)
    state = host.beat(config, metrics, now=now, write=FakeStateStore().write)
    assert state["pid"] == restarted and state["started"] and not state["passed"] and not metrics.sent


def test_one_stalled_slot_among_passing_ones_or_another_lanes_record_makes_the_host_unhealthy(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Health once passed on any fresh lane file, so one healthy slot hid a stalled one; each
    configured slot is judged by its own record of this lane and generation."""
    _path, config, written = served(tmp_path, monkeypatch, 2)
    now = written["at"]
    stale = now - host.TICK_SECONDS - config["runner"]["lease_seconds"] - host.FRESH_SECONDS - 1
    run_slot(config, 0, passed=True, now=now)
    run_slot(config, 1, passed=True, now=stale)
    run_slot(config, 7, passed=True, now=now)  # not a configured slot
    state = host.health(config, now=now)
    assert not state["healthy"] and [slot["passed"] for slot in state["slots"]] == [True, False]
    run_slot(config, 1, passed=True, now=now)
    assert host.health(config, now=now)["healthy"]
    host.slot_record(config, slot=1, lane="r", serve=os.getpid(), pid=next(FakeSlot.pids), passed=True,
                     now=now)
    assert not host.health(config, now=now)["slots"][1]["passed"]


def test_an_asleep_praxis_is_healthy_without_slot_passes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Asleep, serve wakes no slot (`host.Watch`), so no slot passes while nothing is wrong; health
    reports the state and owes slot passes only while awake, where a stalled slot still fails."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    now = written["at"]
    window = host.TICK_SECONDS + config["runner"]["lease_seconds"] + host.FRESH_SECONDS
    run_slot(config, 0, passed=True, now=now)
    later = now + 3 * window
    write_serve(config, at=later, progress_at=later)
    awake = host.health(config, now=later)
    assert awake["state"] == "awake" and not awake["healthy"] and "passed false" in awake["reason"]
    record = json.loads(host.serve_record(config).read_text())
    host.serve_record(config).write_text(json.dumps({**record, "quiet_since": now + 60}))
    asleep = host.health(config, now=later)
    assert asleep["state"] == "asleep" and asleep["healthy"]


def test_every_beat_writes_the_state_file_even_when_unhealthy(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The console reads S3, never the ledger: each beat writes whether Praxis is awake or asleep,
    since when, and whether it is healthy, also when it sends no heartbeat; a failed write still
    sends the heartbeat."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    now, metrics, store = written["at"], FakeMetrics(), FakeStateStore()
    url = f"s3://{FIXTURE}/heartbeat/{host.STATE_FILE}"
    assert not host.beat(config, metrics, now=now, write=store.write)["healthy"] and not metrics.sent
    assert store.written[url]["state"] == "awake" and store.written[url]["healthy"] is False
    assert "passed false" in store.written[url]["reason"]
    record = json.loads(host.serve_record(config).read_text())
    host.serve_record(config).write_text(json.dumps({**record, "quiet_since": now - 60}))
    assert host.beat(config, metrics, now=now, write=store.write)["healthy"]
    asleep = store.written[url]
    assert asleep["state"] == "asleep" and asleep["healthy"] is True and asleep["reason"] is None
    assert asleep["since"] == datetime.fromtimestamp(now - 60, UTC).isoformat()
    assert asleep["release"] == record.get("release")
    assert asleep["at"] == datetime.fromtimestamp(now, UTC).isoformat()
    sent = len(metrics.sent)
    assert host.beat(config, metrics, now=now, write=FakeStateStore(failing=True).write)["healthy"]
    assert len(metrics.sent) == sent + 1


def test_a_stalled_state_upload_never_delays_the_heartbeat_metric(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The beat unit has a deadline; an S3 upload that stalls before the metric would cost the
    heartbeat. The metric goes first, and the state file's client is bounded by
    `STATE_WRITE_SECONDS` with a single attempt."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    now, metrics = written["at"], FakeMetrics()
    run_slot(config, 0, passed=True, now=now)
    clients: list[tuple[str, float | None]] = []

    class StalledS3:
        def put_object(self, **_kwargs: object) -> None:
            assert metrics.sent  # the heartbeat was already sent
            raise TimeoutError("read timed out")

    def aws(service: str, _region: str, *, timeout: float | None = None) -> object:
        clients.append((service, timeout))
        return metrics if service == "cloudwatch" else StalledS3()

    monkeypatch.setattr(host, "aws", aws)
    assert host.beat(config, now=now)["healthy"] and len(metrics.sent) == 1
    assert clients == [("cloudwatch", None), ("s3", host.STATE_WRITE_SECONDS)]


def test_an_unhealthy_beat_names_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The beat's line once named only which booleans were false, so an operator read the records
    by hand to learn why the heartbeat stopped. Health carries one `reason`: each failing part this
    mode judges with its fact, from the serve record, the slot views and the spool alone."""
    _path, config, written = served(tmp_path, monkeypatch, 2)
    now = written["at"]
    window = host.TICK_SECONDS + config["runner"]["lease_seconds"] + host.FRESH_SECONDS
    for slot in (0, 1):
        run_slot(config, slot, passed=True, now=now)
    assert host.health(config, now=now)["reason"] is None
    run_slot(config, 1, passed=True, now=now - window - 100)
    spool = Path(config["state_root"]) / host.GATE_RUNS
    spool.mkdir(parents=True, exist_ok=True)
    stranded = spool / "run.json"
    _ = stranded.write_text("{}")
    os.utime(stranded, (now - window - 600, now - window - 600))
    later = written["progress_at"] + host.PROGRESS_SECONDS + 1
    write_serve(config, at=later, progress_at=written["progress_at"])
    metrics = FakeMetrics()
    state = host.beat(config, metrics, now=later, write=FakeStateStore().write)
    assert state["outcome"] == "unhealthy" and not metrics.sent
    intake_age = later - written["progress_at"]
    assert state["reason"] == "; ".join([
        f"progress false: last successful intake tick {intake_age:.0f}s ago (0 failed since)",
        f"passed false: slot m-0 has no completed pass within {window:.0f}s (last {later - now:.0f}s ago); "
        f"slot m-1 has no completed pass within {window:.0f}s (last {later - now + window + 100:.0f}s ago)",
        f"drained false: oldest gate-run spool file {later - now + window + 600:.0f}s old"])
    # Each mode names only what it judges: readiness ignores passes, progress and the spool.
    assert host.health(config, now=later, ready=True)["reason"] is None
    stale = later + host.FRESH_SECONDS + 1
    assert host.health(config, now=stale, ready=True)["reason"] == (
        f"live false: serve record written {stale - later:.0f}s ago, older than {host.FRESH_SECONDS:.0f}s")
    record = json.loads(host.serve_record(config).read_text())
    record["credential_helpers"] = {"example/app": "gone"}
    host.serve_record(config).write_text(json.dumps(record))
    assert host.health(config, now=later, ready=True)["reason"] == "credential_helpers: example/app: gone"


def test_a_tick_longer_than_fresh_seconds_still_passes_ready(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-24: a release's first tick ran about 4.5 minutes (the day's `git gc` over five
    checkouts), and the serve record's `at`, written only before and after a tick, aged past
    FRESH_SECONDS: `health --ready` was false for the whole window and the deploy rolled back. The
    record is refreshed by its own timer while a tick runs, so liveness never depends on tick length."""
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state"),
                            "runner": {**RUNNER, "slots": {}}})
    monkeypatch.setattr(host, "FRESH_SECONDS", 0.3)
    release = threading.Event()
    seen: list[dict[str, Any]] = []

    def slow(*_args: object, **_kwargs: object) -> dict[str, object]:
        release.wait(10)
        return {"outcome": "ok", "admitted": 0}

    def judged(row: dict[str, Any]) -> bool:
        started = row.get("tick_started_at")
        if not seen and started is not None and time.time() - started > 3 * host.FRESH_SECONDS:
            seen.append({"row": row, "health": host.health(host.load(path), ready=True)})
            release.set()
        return bool(seen)

    serve_until(path, monkeypatch, judged, slow)
    state = seen[0]["health"]
    assert state["live"] and state["healthy"] and state["reason"] is None, state


def test_a_tick_past_its_deadline_is_not_live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The timer that keeps a long tick live would also keep a hung one live: a tick running past
    TICK_DEADLINE_SECONDS turns `live` false in both modes, naming the tick, however fresh `at` is."""
    _path, config, written = served(tmp_path, monkeypatch, 1)
    run_slot(config, 0, passed=True, now=written["at"])
    now = written["at"]
    record = json.loads(host.serve_record(config).read_text())
    assert record["tick_started_at"] is None  # between ticks
    within = now - host.TICK_DEADLINE_SECONDS + 60
    host.serve_record(config).write_text(json.dumps({**record, "tick_started_at": within}))
    assert host.health(config, now=now)["live"] and host.health(config, now=now, ready=True)["healthy"]
    stuck = now - host.TICK_DEADLINE_SECONDS - 1
    host.serve_record(config).write_text(json.dumps({**record, "tick_started_at": stuck}))
    for ready in (False, True):
        state = host.health(config, now=now, ready=ready)
        assert not state["live"] and not state["healthy"]
        assert state["reason"].startswith(
            f"live false: tick started {now - stuck:.0f}s ago, past its deadline of "
            f"{host.TICK_DEADLINE_SECONDS:.0f}s")


def test_qualify_names_each_missing_interface_and_checkout(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An incomplete installation fails here, not mid-item: a route running `tests` needs bubblewrap
    able to create user namespaces as this identity."""
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    monkeypatch.setattr(host, "sandbox_refusal", lambda: "user namespaces are unavailable: denied")
    path = write(tmp_path, CONFIG)
    answer = host.qualify(host.load(path), path)
    assert answer["qualified"] is False
    assert {"router_registry", "measure_tools.ruff", "measure_tools.uv"} <= set(answer["missing"])
    assert not [m for m in answer["missing"] if m.startswith("sandbox")]
    tested = json.loads(json.dumps(CONFIG))
    tested["routes"]["example/app"]["gate"]["steps"].append("tests")
    path = write(tmp_path, tested)
    refused = host.qualify(host.load(path), path)["missing"]
    assert "sandbox: user namespaces are unavailable: denied" in refused
    assert "checkout example/app: configured checkout is not a readable repository" in answer["missing"]


def repository(root: Path, origin: str) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "remote", "add", "origin", origin], check=True)
    return root


@pytest.fixture
def release_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "venvs" / "lock" / "bin"
    bin_dir.mkdir(parents=True)
    for name in ("ruff", "basedpyright", "python", "uv", "git-credential-github-app"):
        (bin_dir / name).touch(mode=0o755)
    monkeypatch.setattr(sys, "executable", str(bin_dir / "python"))
    return bin_dir


def test_qualify_staged_release_before_first_activation_has_no_current_link(
        tmp_path: Path, release_bin: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    release = tmp_path / "releases" / "candidate"
    (release / "config").mkdir(parents=True)
    (release / "venv").symlink_to(release_bin.parent, target_is_directory=True)
    (release_bin / "python3").touch(mode=0o755)
    monkeypatch.setattr(sys, "executable", str(release / "venv" / "bin" / "python3"))
    (release_bin / "agent").touch(mode=0o755)
    agent = {"draft_argv": [str(release_bin / "agent")], "review_argv": [str(release_bin / "agent")]}
    runner = {**RUNNER, "models": {"m": {**ROW, "family": "f", "draft": ["low"], **agent},
                                  "r": {**ROW, "family": "g", **agent}}}
    repo = "example/app"
    registry = tmp_path / "registry.yaml"
    registry.write_text("")
    checkout_root = repository(tmp_path / "repos" / "app", host.checkout_url(repo))
    for field, value in COMMIT_IDENTITY.items():
        subprocess.run(["git", "-C", str(checkout_root), "config", f"user.{field}", value], check=True)
    path = write(release / "config", {**CONFIG, "state_root": str(tmp_path), "runner": runner,
                                     "routes": {repo: {}},
                                     "interfaces": {"router_registry": str(registry)}})
    def policy_ready(_config: host.HostConfigSpec, _repo: str) -> None:
        pass

    def protection_ready(_config: host.HostConfigSpec) -> list[str]:
        return []

    monkeypatch.setattr(host, "branch_policy", policy_ready)
    monkeypatch.setattr(host, "protection_refusals", protection_ready)
    def dsn(_config: host.HostConfigSpec) -> str:
        return "unused"

    installed: list[bool] = []

    def install(_ledger: host.Ledger) -> None:
        installed.append(True)

    monkeypatch.setattr(host, "dsn", dsn)
    monkeypatch.setattr(host.Ledger, "install", install)
    current = tmp_path / "current"
    assert not current.is_symlink()
    assert host.main(["--config", str(path), "qualify"]) == 0
    assert json.loads(capsys.readouterr().out) == {"qualified": True, "missing": []}
    assert installed == []  # qualify writes nothing outside the host: a rehearsal runs it
    assert host.main(["--config", str(path), "migrate"]) == 0
    assert json.loads(capsys.readouterr().out) == {"migrated": True}
    assert installed == [True]

    old_bin = current / "venv" / "bin"
    old_bin.mkdir(parents=True)
    for name in ("ruff", "basedpyright", "python"):
        (old_bin / name).touch(mode=0o755)
    monkeypatch.setenv("PATH", str(old_bin), prepend=os.pathsep)
    (release_bin / "ruff").chmod(0o644)
    (release_bin / "basedpyright").unlink()
    (release_bin / "basedpyright").mkdir()
    (release_bin / "python").unlink()
    (release_bin / "python3").unlink()
    assert host.main(["--config", str(path), "qualify"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "qualified": False,
        "missing": ["measure_tools.basedpyright", "measure_tools.python",
                    "measure_tools.ruff", "router_command"],
    }


def test_qualify_refusal_writes_one_structured_stderr_line_naming_the_missing_check(
        tmp_path: Path, release_bin: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    """2026-12-26: a deploy keeps only structured lines from a failed command, so a free-text
    `qualify refused: ...` line left the failed check invisible. Refusal is one JSON object on
    stderr naming each missing check; the stdout result and exit code are unchanged."""
    release = tmp_path / "releases" / "candidate"
    (release / "config").mkdir(parents=True)
    (release / "venv").symlink_to(release_bin.parent, target_is_directory=True)
    (release_bin / "python3").touch(mode=0o755)
    monkeypatch.setattr(sys, "executable", str(release / "venv" / "bin" / "python3"))
    (release_bin / "agent").touch(mode=0o755)
    agent = {"draft_argv": [str(release_bin / "agent")], "review_argv": [str(release_bin / "agent")]}
    runner = {**RUNNER, "models": {"m": {**ROW, "family": "f", "draft": ["low"], **agent},
                                  "r": {**ROW, "family": "g", **agent}}}
    repo = "example/app"
    checkout_root = repository(tmp_path / "repos" / "app", host.checkout_url(repo))
    for field, value in COMMIT_IDENTITY.items():
        subprocess.run(["git", "-C", str(checkout_root), "config", f"user.{field}", value], check=True)
    path = write(release / "config", {**CONFIG, "state_root": str(tmp_path), "runner": runner,
                                     "routes": {repo: {}},
                                     "interfaces": {"router_registry": str(tmp_path / "absent.yaml")}})

    def policy_ready(_config: host.HostConfigSpec, _repo: str) -> None:
        pass

    def protection_ready(_config: host.HostConfigSpec) -> list[str]:
        return []

    monkeypatch.setattr(host, "branch_policy", policy_ready)
    monkeypatch.setattr(host, "protection_refusals", protection_ready)
    assert host.main(["--config", str(path), "qualify"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"qualified": False, "missing": ["router_registry"]}
    lines = captured.err.splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"step": "qualify", "outcome": "refused",
                                    "missing": ["router_registry"]}


def test_a_checkout_qualifies_only_as_the_routes_own_repository_by_gits_answer(tmp_path: Path) -> None:
    """Any `.git` entry, or any valid work tree, passed before: a malformed file, an empty
    directory, a subdirectory, or another repository's checkout would qualify, and the first item
    would fail or land in the wrong repository. Qualify re-reads the identity `checkout` set."""
    url = host.checkout_url("example/app")
    good = repository(tmp_path / "good", url)
    other = repository(tmp_path / "other", host.checkout_url("example/other"))
    file, empty = tmp_path / "file", tmp_path / "empty"
    file.mkdir()
    (file / ".git").write_text("not a gitdir pointer\n")
    (empty / ".git").mkdir(parents=True)
    (good / "sub").mkdir()
    verify_checkout(good, url)
    for root, reason in ((file, "not a readable repository"), (empty, "not a readable repository"),
                         (tmp_path / "absent", "not a readable repository"),
                         (good / "sub", "not a repository root"), (other, "has a different origin")):
        with pytest.raises(Refusal, match=reason):
            verify_checkout(root, url)


@pytest.mark.parametrize(("field", "stale"), [("name", "Stale name"), ("email", "stale@example.test")])
def test_qualify_refuses_a_checkout_with_a_different_commit_identity(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], field: str, stale: str) -> None:
    repo = "example/app"
    root = tmp_path / "state"
    path = write(tmp_path, {**CONFIG, "state_root": str(root), "routes": {repo: {}}})
    checkout_root = repository(root / "repos" / "app", host.checkout_url(repo))
    for key, value in {**COMMIT_IDENTITY, field: stale}.items():
        subprocess.run(["git", "-C", str(checkout_root), "config", f"user.{key}", value], check=True)
    assert host.main(["--config", str(path), "qualify"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["qualified"] is False
    reason = f"checkout {repo}: configured checkout user.{field} differs from commit_identity.{field}"
    assert reason in result["missing"]
    assert stale not in json.dumps(result)


def test_qualify_refuses_a_missing_or_unusable_program_a_stopped_service_and_unreadable_landing_data(
        tmp_path: Path, release_bin: Path) -> None:
    """The box platform another installer owns (an agent CLI, the egress proxy) and the landing
    inputs fail the deploy's qualification instead of the first item that needs them. A program
    that is present but not executable, or a registry that is a directory, is as unusable as a
    missing one: existence alone would qualify an installation whose first item then fails."""
    root = tmp_path / "state"
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "agent").touch(mode=0o755)
    (tools / "unusable").touch(mode=0o644)
    registry = tmp_path / "registry"  # a directory: no registry file the resolver can read
    registry.mkdir()
    app = repository(root / "repos" / "app", host.checkout_url("example/app"))
    ops = repository(root / "repos" / "ops", host.checkout_url("example/other"))
    for checkout_root in (app, ops):
        for field, value in COMMIT_IDENTITY.items():
            subprocess.run(["git", "-C", str(checkout_root), "config", f"user.{field}", value], check=True)
    runner = cast(dict[str, Any], CONFIG["runner"])
    agent = {"draft_argv": [str(tools / "agent")], "review_argv": [str(tools / "agent")]}
    models = {"m": {**runner["models"]["m"], **agent, "review_argv": [str(tmp_path / "gone")]},
              "r": {**runner["models"]["r"], **agent, "review_argv": [str(tools / "unusable")]}}
    interfaces = {"router_registry": str(registry),
                  "services": ["proxy.service"]}
    config = {**CONFIG, "state_root": str(root), "runner": {**runner, "models": models},
              "interfaces": interfaces}
    path = write(tmp_path, config)
    answer = host.qualify(host.load(path), path, is_active=lambda unit: False)
    assert answer["missing"] == ["model m.review_argv", "model r.review_argv", "router_registry",
                                 "checkout example/ops: configured checkout has a different origin",
                                 "service proxy.service"]
    subprocess.run(["git", "-C", str(root / "repos" / "ops"), "remote", "set-url", "origin",
                    host.checkout_url("example/ops")], check=True)
    for row in models.values():
        row["review_argv"] = [str(tools / "agent")]
    registry.rmdir()
    registry.write_text("")
    answer = host.qualify(host.load(write(tmp_path, config)), path, is_active=lambda unit: True)
    assert answer["qualified"] is False and answer["missing"][0].startswith("landing: ")


class Unreadable:
    """A store the host's role cannot read: every read and listing is refused."""

    def __init__(self, _region: str) -> None:
        pass

    def read(self, url: str) -> bytes:
        raise OSError("AccessDenied")

    def keys(self, prefix: str) -> list[str]:
        raise OSError("AccessDenied")


def test_the_host_runs_the_budget_step_and_the_alert_intake_and_reports_an_unreadable_store(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        ledger: Ledger) -> None:
    """The budget meters and the alert intake ran nowhere on the host: the runner read no meter and
    no alert was ever filed. A store the host cannot read is unknown spend and a red intake report
    with its log line, never headroom or a quiet log."""
    path = write(tmp_path, {**CONFIG, "signals": SIGNALS})
    monkeypatch.setattr(host, "S3", Unreadable)
    assert host.main(["--config", str(path), "budget"]) == 0
    assert json.loads(capsys.readouterr().out) == {"models": {"draft": {}, "review": {}, "m": {}}}
    monkeypatch.setenv(host.DSN_ENV, "postgresql://unused")
    monkeypatch.setattr(host, "Ledger", lambda *_a, **_k: ledger)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.intake, "intake", lambda *_a, **_k: {})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    document: dict[str, Any] = {**host.runtime(host.load(path), ["praxis"]), "sweep_day": {}}
    report = host.tick(host.load(path), document, {}, {})
    assert report["outcome"] == "ok" and report["alert_intake"]["status"] == "error"
    assert report["alert_intake"]["error"] == "OSError"
    assert '"step": "alert_intake", "outcome": "error"' in capsys.readouterr().err


def test_the_push_grant_is_exactly_the_routes_with_the_fixed_permissions(tmp_path: Path) -> None:
    """A second, hand-kept repository list drifts from the routes: a token for an unrouted repository,
    or a routed one that cannot push."""
    config = host.load(write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state")}))
    grants = app_grants(config)
    assert grants.modes["push"].repositories == ["app", "ops"]
    assert dict(grants.modes["push"].permissions) == PUSH_PERMISSIONS
    assert grants.modes["tracker"].repositories == ["tracker"]
    host.publish(config, tmp_path / "c.yaml")
    written = CredentialConfig.load(str(host.grants_file(config)))
    assert written == grants and str(host.grants_file(config)) in host.credential_helper(config)



def test_app_grants_reads_the_host_region_when_the_app_block_has_none(tmp_path: Path) -> None:
    config = host.load(write(tmp_path, CONFIG))
    assert "region" not in config["github_app"]
    assert app_grants(config).region == config["region"]
    app: AppIdentity = {**config["github_app"], "region": "test-region-2"}
    assert app_grants({**config, "github_app": app}).region == "test-region-2"


def test_unavailable_repository_policy_transport_refuses_classification(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(config: host.HostConfigSpec, repo: str) -> host.github.Transport:
        raise host.github.GitHubError("HTTP 403", 403)

    monkeypatch.setattr(host, "repo_transport", denied)
    config = host.load(write(tmp_path, CONFIG))
    with pytest.raises(host.policy.Unavailable) as refusal:
        host.redline_policy(config)("example/app", "a" * 40)
    assert str(refusal.value) == "red-line policy transport unavailable (GitHubError)"



def test_an_unreadable_target_branch_refuses_the_pre_draft_policy(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(config: host.HostConfigSpec, repo: str) -> host.github.Transport:
        raise host.github.GitHubError("HTTP 403", 403)

    monkeypatch.setattr(host, "repo_transport", denied)
    config = host.load(write(tmp_path, CONFIG))
    with pytest.raises(host.policy.Unavailable) as refusal:
        host.branch_policy(config, "example/app")
    assert str(refusal.value) == "red-line target base unavailable (GitHubError)"


def test_startup_refuses_a_route_whose_classic_protection_the_app_cannot_read(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write(tmp_path, CONFIG)
    def token(config: host.HostConfigSpec, mode: str, repo: str) -> str:
        return "test-token"

    monkeypatch.setattr(host, "token", token)

    def read(method: str, path: str, body: object) -> object:
        if "/rules/" in path:
            return []
        raise host.github.GitHubError("HTTP 403", 403)

    def transport(token: str, api: str) -> host.github.Transport:
        return read

    monkeypatch.setattr(host.github, "http_transport", transport)
    assert any("protection example/app/main" in reason and "403" in reason
               for reason in host.protection_refusals(host.load(path)))
    with pytest.raises(host.Refusal, match="protection example/app/main"):
        host.serve(path)


def test_a_review_only_route_without_required_checks_does_not_stop_startup(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `review_only` route never lands, so a repository with no required status checks must not
    refuse the whole host (and stop every other route) at startup or in `qualify`."""
    routes = {**cast(dict[str, object], CONFIG["routes"]),
              "example/reviewed": {"public": True, "review_only": True, "gate": {"steps": ["publication"]}}}
    path = write(tmp_path, {**CONFIG, "routes": routes})
    probed: list[str] = []

    def token(config: host.HostConfigSpec, mode: str, repo: str) -> str:
        probed.append(repo)
        return "test-token"

    monkeypatch.setattr(host, "token", token)
    monkeypatch.setattr(host.github, "http_transport", lambda token, api: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]

    def required_checks(transport: object, repo: str, branch: str) -> list[str]:
        return [] if repo == "example/reviewed" else ["ci"]

    monkeypatch.setattr(host.github, "required_checks", required_checks)
    assert host.protection_refusals(host.load(path)) == []
    assert "example/reviewed" not in probed


def release_venv(root: Path, name: str) -> Path:
    """A release virtualenv whose scripts hold the GitHub App credential helper."""
    scripts = root / "venvs" / name / "bin"
    scripts.mkdir(parents=True)
    (scripts / CREDENTIAL_PROGRAM).write_text("#!/bin/sh\nexit 0\n")
    (scripts / CREDENTIAL_PROGRAM).chmod(0o755)
    return scripts


def link_current(root: Path, name: str) -> None:
    """Point `current/venv` at release `name`'s virtualenv, as an activation does."""
    (root / "current").mkdir(exist_ok=True)
    (root / "current" / "venv").unlink(missing_ok=True)
    (root / "current" / "venv").symlink_to(root / "venvs" / name, target_is_directory=True)


def helper_values(root: Path) -> list[str]:
    return subprocess.run(["git", "-C", str(root), "config", "--local", "--get-all", "credential.helper"],
                          capture_output=True, text=True, check=True).stdout.splitlines()


def test_a_pruned_release_venv_never_breaks_a_checkouts_credential_helper(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-22: every draft push failed because each checkout stored the helper's absolute path
    in the release virtualenv that provisioned it, which `deploy.prune` removed two releases later.
    The stored value names the helper by its Git name; the worker's PATH resolves it through
    `current`, so a pruned virtualenv cannot leave it dangling."""
    deploy_root = tmp_path / "deploy"
    config = host.load(write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state")}))
    stale = release_venv(deploy_root, "old") / CREDENTIAL_PROGRAM
    release_venv(deploy_root, "a")
    link_current(deploy_root, "a")
    monkeypatch.setenv("PATH", f"{deploy_root / 'current' / 'venv' / 'bin'}{os.pathsep}{os.environ['PATH']}")
    checkout = repository(host.checkout_path(config, "example/app"), host.checkout_url("example/app"))
    subprocess.run(["git", "-C", str(checkout), "config", "credential.helper", f"{stale} --mode push"],
                   check=True)
    shutil.rmtree(stale.parent.parent)  # the provisioning release is pruned
    assert helper_refusal(checkout).endswith(str(stale))  # the incident, before the rewrite
    assert host.heal_helpers(config) == {}
    assert helper_values(checkout) == ["", host.credential_helper(config)]
    assert not host.credential_helper(config).startswith("/")
    release_venv(deploy_root, "b")  # two more releases, and the one that provisioned it pruned
    link_current(deploy_root, "b")
    shutil.rmtree(deploy_root / "venvs" / "a")
    assert helper_refusal(checkout) == "" and host.heal_helpers(config) == {}


def test_a_stale_absolute_credential_helper_is_rewritten_before_serves_first_record(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The self-heal runs in serve before the record a deploy's `health --ready` judges, so a fresh
    activation over checkouts an older release configured is ready, never rolled back."""
    scripts = release_venv(tmp_path / "deploy", "a")
    monkeypatch.setenv("PATH", f"{scripts}{os.pathsep}{os.environ['PATH']}")
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state"),
                            "runner": {**RUNNER, "slots": {}}})
    config = host.load(path)
    checkout = repository(host.checkout_path(config, "example/app"), host.checkout_url("example/app"))
    subprocess.run(["git", "-C", str(checkout), "config", "credential.helper",
                    f"{tmp_path / 'venvs' / 'pruned' / 'bin' / CREDENTIAL_PROGRAM} --mode push"], check=True)
    monkeypatch.setattr(host, "running", lambda pid: pid == os.getpid())  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    first: list[dict[str, Any]] = []

    def recorded(row: dict[str, Any]) -> bool:
        first.append(first[0] if first else {**row, "helpers": helper_values(checkout)})
        return True

    written = serve_until(path, monkeypatch, recorded,
                          lambda *_args, **_kwargs: {"outcome": "ok", "admitted": 0})
    assert first[0]["credential_helpers"] == {}
    assert first[0]["helpers"] == ["", host.credential_helper(config)]
    assert host.health(config, now=written["at"], ready=True)["healthy"]


def test_a_slow_first_tick_never_hides_the_new_generation_from_the_deployer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2026-12-22: serve wrote its first record only after its first tick, whose alert intake alone
    ran for minutes; the deployer read the record at `health_seconds`, still saw the previous
    generation's pid and held the release. The record is written once the workers start, before
    any tick, so `health --ready` judges this generation while the tick still runs."""
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state")})
    config = host.load(path)
    monkeypatch.setattr(host, "dsn", lambda _config: "postgresql://unused")  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "protection_refusals", lambda _config: [])  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "heal_helpers", lambda _config: {})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    ticking, release = threading.Event(), threading.Event()

    def blocked_tick(*_args: object, **_kwargs: object) -> dict[str, object]:
        ticking.set()
        release.wait(20)
        return {"outcome": "ok", "admitted": 0}

    def spawn(slot: int, lane: str) -> FakeSlot:
        # A started worker writes its slot record at once (`work_slot`); this one runs in-process.
        host.slot_record(config, slot=slot, lane=lane, serve=os.getpid(), pid=os.getpid(), passed=False,
                         now=time.time())
        return FakeSlot()

    monkeypatch.setattr(host, "tick", blocked_tick)
    serving = threading.Thread(target=host.serve, args=(path,), kwargs={"spawn": spawn})
    serving.start()
    try:
        assert ticking.wait(10), "the first tick never started"
        state: dict[str, Any] = {}
        deadline = time.monotonic() + 3
        while not state.get("healthy") and time.monotonic() < deadline:
            state = host.health(config, ready=True)
            time.sleep(0.01)
        assert not release.is_set()  # the first tick is still running
        assert state["healthy"] and state["pid"] == os.getpid() and state["started"]
        assert state["progress_at"] is None  # readiness, not progress: no tick has finished
    finally:
        release.set()
        host.STOP.set()
        serving.join(10)
        host.STOP.clear()
    assert not serving.is_alive()


def test_health_fails_naming_the_repo_whose_configured_credential_helper_does_not_resolve(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Health once checked the helper beside the running interpreter, not the one checkouts were
    configured with, so it stayed green while every push failed. Serve resolves each checkout's
    helper on its own PATH; one that does not resolve fails both modes and names the repository,
    so a deploy rolls back and the heartbeat stops."""
    tools = tmp_path / "tools"  # the worker's PATH: Git, and no helper
    tools.mkdir()
    (tools / "git").symlink_to(str(shutil.which("git")))
    monkeypatch.setenv("PATH", str(tools))
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state"),
                            "runner": {**RUNNER, "slots": {}}})
    config = host.load(path)
    repository(host.checkout_path(config, "example/app"), host.checkout_url("example/app"))
    monkeypatch.setattr(host, "running", lambda pid: pid == os.getpid())  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    written = serve_until(path, monkeypatch, lambda row: row["progress_at"] is not None,
                          lambda *_args, **_kwargs: {"outcome": "ok", "admitted": 0})
    why = "credential.helper does not resolve to an executable: github-app"
    assert written["credential_helpers"] == {"example/app": why}
    for ready in (True, False):
        state = host.health(config, now=written["at"], ready=ready)
        assert not state["healthy"] and state["credential_helpers"] == {"example/app": why}
    record = json.loads(host.serve_record(config).read_text())
    del record["credential_helpers"]  # a record that never checked is unknown, never healthy
    host.serve_record(config).write_text(json.dumps(record))
    assert not host.health(config, now=written["at"], ready=True)["healthy"]


def test_intake_reads_generated_files_from_the_one_issue_spec_setting(tmp_path: Path) -> None:
    """Generated files are named once, in the runner's `issue_spec`: intake leaves them out of an
    item's files before its marks from that same setting, so a baseline listed there never marks an
    item over the tool cap and no second intake list can drift from it."""
    note = "generated: fix the typing in the listed files"
    runner = {**RUNNER, "issue_spec": {"generated_files": {".basedpyright/baseline.json": note}}}
    config = host.load(write(tmp_path, {**CONFIG, "runner": runner}))
    def unmarked(_repo: str, _files: list[str], _title: str, _body: str, _labels: list[str]) -> list[Mark]:
        return []

    built = host.intake_config(config, classify=unmarked)
    assert built.generated_files == {".basedpyright/baseline.json": note}
    with pytest.raises(ValueError):  # the closed intake schema refuses a second home
        host.load(write(tmp_path, {**CONFIG, "intake": {**cast(dict[str, object], CONFIG["intake"]),
                                                        "generated_files": {"x": note}}}))


def test_the_unclaimable_report_counts_rows_a_claim_would_retire_writing_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    """The operator's read-only count, before a round, of the rows a claim would retire (the claim's
    own rule, `run.Admission`) or never take (a former tracker's), by why, stage, repository and
    issue, bounded for pasting."""
    from test_runner_ledger import issue as item

    def admitted(number: int, *, key: str = "tracker", target: str = "example/app") -> None:
        ledger.admit(replace(item(number), repo=key, target_repo=target))

    admitted(1)  # open and ready: claimable
    admitted(2)  # closed
    admitted(3)  # open, its ready label gone
    admitted(4, target="example/ops")  # a route without a landing gate
    admitted(5, key="former")  # a former tracker's row
    answers: dict[int, tuple[str, list[str]]] = {
        1: ("open", ["ready"]), 2: ("closed", ["ready"]), 3: ("open", [])}

    def tracker(method: str, path: str, body: object) -> object:
        assert method == "GET", "the report writes nothing"
        if "?" in path:
            return [{"number": 1, "state": "open", "labels": [{"name": "ready"}], "body": "Repo: app\n"}]
        number = int(path.rsplit("/", 1)[1])
        state, labels = answers[number]
        return {"number": number, "state": state, "labels": [{"name": n} for n in labels],
                "body": "Repo: app\n"}

    monkeypatch.setattr(host, "dsn", lambda _config: ledger.dsn)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: tracker)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    path = write(tmp_path, CONFIG)
    before = ledger.execute("SELECT repo,issue,stage,updated_at FROM praxis.issue_ledger ORDER BY 1,2")
    report = host.unclaimable(host.load(path), path)
    assert ledger.execute(
        "SELECT repo,issue,stage,updated_at FROM praxis.issue_ledger ORDER BY 1,2") == before
    assert (report["tracker"], report["rows"], report["unclaimable"]) == ("tracker", 5, 4)
    reasons = report["reasons"]
    assert {why: group["issues"] for why, group in reasons.items()} == {
        "closed": [2], "unlabelled": [3], "no_landing_route": [4], "other_tracker": ["former#5"]}
    assert reasons["no_landing_route"]["repos"] == {"example/ops": 1}
    assert reasons["closed"]["stages"] == {"ready": 1}
    assert len(json.dumps(report)) < host.REPORT_CHARS


def test_the_unclaimable_report_counts_stopped_and_withdrawn_rows_by_reason_code_writing_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ledger: Ledger) -> None:
    from test_runner_ledger import issue as item

    for number in range(1, 5):
        ledger.admit(replace(item(number), repo="tracker", target_repo="example/app"))
    for number, reason in enumerate(("draft checks red: tests", "draft checks red: tests",
                                     "pull request closed unmerged: https://github.example/pull/7"), 1):
        claim = ledger.claim(60, complexities=("low",), item=f"tracker#{number}")
        assert claim is not None and claim.issue == number
        ledger.advance(claim, "needs_fix", reason=reason)
    assert ledger.withdraw({("tracker", 4): "issue_required_field: acceptance missing"},
                           environment="test", now=datetime.now(UTC)) == 1

    def tracker(method: str, path: str, body: object) -> object:
        assert method == "GET", "the report writes nothing"
        assert "?" in path, "every stopped issue is already in the ready listing"
        return [{"number": number, "state": "open", "labels": [{"name": "ready"}],
                 "body": "Repo: app\n"} for number in range(1, 5)]

    monkeypatch.setattr(host, "dsn", lambda _config: ledger.dsn)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tracker_transport", lambda _config, _repo=None: tracker)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    path = write(tmp_path, CONFIG)
    before = ledger.execute("SELECT * FROM praxis.issue_ledger ORDER BY repo,issue")
    report = host.unclaimable(host.load(path), path)
    assert ledger.execute("SELECT * FROM praxis.issue_ledger ORDER BY repo,issue") == before
    assert (report["rows"], report["unclaimable"], report["reasons"]) == (3, 0, {})
    assert report["stopped"] == {"rows": 4, "reasons": {
        "checks_red": {"count": 2, "stages": {"needs_fix": 2}, "repos": {"example/app": 2},
                       "issues": [1, 2], "more": 0},
        "issue_required_field": {"count": 1, "stages": {"withdrawn": 1}, "repos": {"example/app": 1},
                                 "issues": [4], "more": 0},
        "merge_closed": {"count": 1, "stages": {"needs_fix": 1}, "repos": {"example/app": 1},
                         "issues": [3], "more": 0}}}
    assert len(json.dumps(report)) < host.REPORT_CHARS


def test_a_withdrawn_row_without_a_code_is_counted_as_withdrawn_not_draft_failed() -> None:
    assert host.stop_reason({"stage": "withdrawn", "reason": "withdrawn: closed",
                             "code": None}) == "withdrawn"
    assert host.stop_reason({"stage": "needs_fix", "reason": "pull request closed unmerged: x",
                             "code": None}) == "merge_closed"


@pytest.mark.parametrize("own", [None, "example/alerts"], ids=["host_tracker", "own_tracker"])
def test_moving_the_work_tracker_never_refiles_every_firing_alert(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own: str | None) -> None:
    """The alert intake keys its condition issues by the markers on the issues it lists, so moving
    the host's `tracker` would file every firing condition again on the new one. An alert intake
    that names its own tracker keeps listing, filing and closing there, with a token for it."""
    alerts_spec = {**SIGNALS["alerts"], **({"tracker": own} if own else {})}
    config = host.load(write(tmp_path, {**CONFIG, "signals": {**SIGNALS, "alerts": alerts_spec}}))
    where = own or "example/tracker"
    minted: list[tuple[str, str]] = []
    listed: list[str] = []

    def token(_config: host.HostConfigSpec, mode: str, repo: str) -> str:
        minted.append((mode, repo))
        return "test-token"

    def intake(spec: object, *, tracker: host.github.IssueTracker, **_kwargs: object) -> dict[str, Any]:
        listed.append(tracker.repo)
        return {}

    monkeypatch.setattr(host, "token", token)
    monkeypatch.setattr(host, "S3", lambda _region: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host.alerts, "intake", intake)
    moment = host.Tick(datetime.now(UTC), cast(Ledger, None), {})
    host.alert_intake_step(config, argparse.Namespace(tick=moment))
    assert listed == [where] and minted == [(host.TRACKER_MODE, where)]
    grants = app_grants(config).model_dump(exclude_none=True)["modes"][host.TRACKER_MODE]["repositories"]
    assert grants == (["tracker", "alerts"] if own else ["tracker"])


def test_the_production_alert_transport_can_both_page_and_clear() -> None:
    """2026-12-24 review of #213: the metrics step was handed `krepis.alerts.publish`, a bare
    function, so a firing condition's page and its recovery's clear both raised AttributeError
    and the key stayed open; the stubbed transport in the step tests hid it. The real transport
    must carry each method `metrics.Publish` calls, with the keywords it passes."""
    import inspect

    transport = host.alert_transport()
    page = inspect.signature(transport.publish).parameters
    clear = inspect.signature(transport.publish_clear).parameters
    assert {"severity", "source", "alert_class", "dedup_key", "dedup_window_min"} <= set(page)
    assert {"identity_key", "source", "alert_class"} <= set(clear)
