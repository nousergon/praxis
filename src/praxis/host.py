"""The operator's `praxis` command: host configuration loading, rendering and the host steps.

One file configures a host (`records.HostConfig`, published as `host_config.schema.json`). Every
path under its `state_root` and every hook the runner calls is derived here, so the file names each
deployment fact once. The runner and its native adapters read the rendered runtime document
(`runtime`); a hook is this command again, so no host script beside the package is needed.

`serve` is the always-on service: one worker process per configured slot (`work`) and one tick that
runs tracker intake and wakes idle slots only when intake left them work, or one slot when a waiting
pull request changed on GitHub. Each loop it rewrites its serve record; `beat` (run by the
operator's scheduler) sends the heartbeat only while `health` holds (live loop, recent intake, a
recent completed pass on every slot), so any stop shows as the alarm's gap. An idle slot makes no
database contact of its own: it rests until serve wakes it. While work is in flight serve also
passes between ticks (`pass_seconds`), so a red check, a merge or a requeue is acted on within
minutes rather than at the next tick. Once a ledger pass leaves nothing to do but wait on GitHub,
serve rests (`Watch`): it asks GitHub alone, every quiet check and on each idle tick, whether the
ready listing or a waiting pull request changed, and touches the ledger only when one did, so a
scale-to-zero ledger database sleeps for as long as Praxis has no work.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import io
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, redirect_stderr, suppress
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Any, Literal, Protocol, cast
from urllib.parse import quote

import yaml
from nousergon_lib import host_deploy
from nousergon_lib.agent_heartbeat import log
from nousergon_lib.github_app import mode_token
from nousergon_lib.yaml_strict import safe_load_unique

import praxis
from praxis import (
    adapters,
    alerts,
    deploy,
    github,
    intake,
    issue_spec,
    metrics,
    policy,
    reasons,
    records,
    retention,
    review_request,
    sandbox,
    work_policy,
)
from praxis.adapters import native_adapters
from praxis.budget import host_meters
from praxis.gate import exit_status, judge, sandbox_refusal
from praxis.ledger import Ledger
from praxis.models import table
from praxis.process import (
    CREDENTIAL_PROGRAM,
    GATE_RUN_ID,
    PACKAGE_DIR,
    REGENERATED,
    UNCLASSIFIED_CHILD_FAILURE,
    Refusal,
    WorkerProcess,
    configured_slots,
    credential_failure,
    exception_name,
    failure_summary,
    masked,
    memory_room,
    release_tools,
    start_workers,
    wake_workers,
    work,
)
from praxis.process import credential_helper as helper_value
from praxis.records import (
    HOST_CONFIG,
    PUSH_MODE,
    ROUTE_SETTINGS,
    SCHEMAS,
    TRACKER_MODE,
    CycleReport,
    GateHost,
    HostConfigSpec,
    app_grants,
    config_changes,
    declared_conditions,
    github_login,
    schema,
    validated,
)
from praxis.run import (
    Admission,
    LandingCallbacks,
    LandingRoute,
    agent_lanes,
    coverage_gaps,
    draft_order,
    drafting_rows,
    eligible_drafters,
    publish_ends,
    run_with_landing,
    runner,
    validate_order,
)
from praxis.store import S3
from praxis.sweep_day import SweepCalendar

#: The environment variable that carries the ledger DSN to the runner; the host resolves its value
#: from the configured SSM parameter, so no file holds it.
DSN_ENV = "PRAXIS_DSN"
#: The environment variable that carries the GitHub token to the runner's GitHub steps.
TOKEN_ENV = "PRAXIS_GITHUB_TOKEN"
#: The environment variables a person's or a workflow's own GitHub token is read from (`issue check`).
CALLER_TOKENS = ("GH_TOKEN", "GITHUB_TOKEN")
#: The environment variable naming the host configuration when `--config` is not given.
CONFIG_ENV = "PRAXIS_CONFIG"
#: Directories under `state_root` the landing gate shares with the runner: its run spool (the
#: runner stores it) and its host permits.
GATE_RUNS, GATE_PERMITS, GATE_CACHE = "gate-runs", "gate-permits", "gate-cache"
#: The directory under `state_root` of each worker process's cycle report (`cycle`).
REPORTS = "reports"
#: The tick: intake, and the wake of idle slots it leaves work for. Longer than the ledger
#: database's idle suspend, so between ticks nothing keeps it awake.
TICK_SECONDS = 1800
#: The defaults of the host file's `cadence` (`records.Cadence`): how soon serve passes again while
#: work is in flight (2026-12-22: a red check at 19:03Z was read at 19:30Z and redrafted at 20:00Z,
#: each retry idling up to an hour on the tick), and the GitHub calls an hour those passes may make,
#: a fifth of a GitHub App installation's floor of 5,000.
IN_FLIGHT_SECONDS = 90
GITHUB_CALLS_PER_HOUR = 1000
#: How often serve, while the ledger rests (`Watch`), asks GitHub alone whether work arrived: a newly
#: labelled issue is taken within about two minutes, and the ledger database is never woken to learn
#: that nothing did.
QUIET_CHECK_SECONDS = 120
#: The tick steps that make no ledger call, run on the idle tick while the ledger rests.
RESTING_STEPS = frozenset({"alert_intake"})
#: GitHub calls one pass makes beyond those per route: the ready listing (one page per 100 issues).
PASS_CALLS = 1
#: GitHub calls one read of a pending pull request makes at most (`adapters.GitAdapters.state`): the
#: pull request, its timeline, the base's rulesets and classic protection, the head's check runs and
#: statuses, and the auto-merge handoff with its merge-now fallback. A conflict or a moved head adds
#: a few more once. `test_a_pending_pull_request_read_makes_at_most_the_calls_serve_budgets` holds it.
PULL_READ_CALLS = 8
#: How often the serve loop runs: it starts slots and rewrites the serve record each time.
LOOP_SECONDS = 5.0
#: Liveness: the serve record is rewritten every loop, so one older than this means the process is
#: stuck or gone (24 loops: a slow config read or slot start never reaches it).
FRESH_SECONDS = 120.0
#: A tick still running this long after it started reads as stuck: `live` turns false and names it.
#: The serve record's `at` is refreshed by its own timer while a tick runs (`beating`), so a long tick
#: never reads as a dead loop (2026-12-24: a first tick of about 4.5 minutes, the day's `git gc` over
#: five checkouts, failed a deploy's health window); this deadline is what still catches a hung one.
#: No configuration key bounds a whole tick, so it is one tick period: a tick running past it has
#: already cost the next tick's intake, and it sits six times above the longest measured tick.
TICK_DEADLINE_SECONDS = TICK_SECONDS
#: Failed intake ticks tolerated before the host reads unhealthy: three in a row is 90 minutes
#: without admission. One failure is retried by the next tick on its own.
PROGRESS_TICKS = 3
#: Progress: the last successful intake tick may be at most this old (those ticks plus one loop's
#: slack). Before the first success there is no progress: unknown is never healthy.
PROGRESS_SECONDS = PROGRESS_TICKS * TICK_SECONDS + FRESH_SECONDS
#: A slot that exited is restarted no sooner than this.
RESTART_SECONDS = 60.0
MAX_SLOTS_PER_LANE = 8
#: The intake count of review requests newly waiting (`review_intake`), and of all that wait.
REVIEWS_ADMITTED, REVIEWS_WAITING = "review requests admitted", "review requests waiting"
#: The intake counts that mean an item, or a review request, became claimable.
READY_COUNTS = ("admitted", "refreshed", intake.ADOPTED, "requeued", REVIEWS_ADMITTED)
#: The steps whose GitHub calls are made on the tracker, not on the item's repository.
TRACKER_STEPS = frozenset({"file"})
#: The Git host the GitHub App serves (its credential helper refuses any other).
GIT_HOST = "github.com"

STOP = threading.Event()
WAKE = threading.Event()
#: Set by SIGHUP (`systemctl reload`): serve judges the configuration `current` links now
#: (`reloaded`) at the top of its next loop, never inside a tick.
RELOAD = threading.Event()


def load(path: Path) -> HostConfigSpec:
    """The validated host configuration at `path` (YAML or JSON), or a ValueError naming each
    failed field. A key the record does not declare, or one a mapping repeats, refuses the file.
    The one reader of the host configuration file."""
    return validated(HOST_CONFIG, parsed(path))


def beside(directory: Path, name: str) -> dict[str, bytes]:
    """Every file in a release's configuration directory but its configuration file `name`, by
    relative path, with its bytes."""
    found: dict[str, bytes] = {}
    for entry in sorted(directory.rglob("*")):
        relative = entry.relative_to(directory).as_posix()
        if entry.is_file() and relative != name:
            found[relative] = entry.read_bytes()
    return found


@dataclass(frozen=True)
class Reload:
    """Whether a worker running the configuration file `running` may take `candidate` without a
    restart (`reload_plan`): the candidate's validated configuration and the reloadable keys that
    changed, or the refusal that makes it a restart."""
    config: HostConfigSpec | None
    changed: tuple[str, ...]
    refusal: str | None


def reload_plan(running: Path, candidate: Path) -> Reload:
    """The one judgement of a configuration reload, made by the deploy that sends it and by the
    serve that takes it. The candidate is validated as at startup (`load`); it is refused when it
    is invalid, when any restart-only key changed (`records.config_changes`), or when any other file
    of its release's configuration directory differs from the running one's, which a running process
    may read by path."""
    try:
        new = load(candidate)
    except (OSError, ValueError) as invalid:
        return Reload(None, (), "invalid: " + failure_summary(invalid))
    try:
        old = load(running)
    except (OSError, ValueError) as unreadable_running:
        return Reload(None, (), "running configuration unreadable: " + failure_summary(unreadable_running))
    reloadable, restart = config_changes(old, new)
    if restart:
        return Reload(None, (), "restart-only keys changed: " + ", ".join(restart))
    others = beside(running.parent, running.name), beside(candidate.parent, candidate.name)
    if differ := sorted(name for name in others[0].keys() | others[1].keys()
                        if others[0].get(name) != others[1].get(name)):
        return Reload(None, (), "files beside the configuration changed: " + ", ".join(differ))
    return Reload(new, tuple(reloadable), None)


def reloaded(link: Path, running: Path) -> tuple[Path, dict[str, Any]]:
    """Serve's answer to SIGHUP: the configuration file it runs from next, and the record of the
    decision (`outcome` reloaded, refused or unchanged; the release it judged; the keys that
    changed; the refusal's reason). `link` is the `--config` path serve was started with, resolved
    again now; a refusal keeps `running`."""
    candidate = Path(os.path.realpath(link))
    decision: dict[str, Any] = {"at": time.time(), "release": str(candidate), "keys": [], "reason": None}
    if candidate == running:
        return running, {**decision, "outcome": "unchanged"}
    plan = reload_plan(running, candidate)
    if plan.refusal is not None:
        return running, {**decision, "outcome": "refused", "reason": plan.refusal}
    return candidate, {**decision, "outcome": "reloaded", "keys": list(plan.changed)}


def parsed(path: Path) -> object:
    """The YAML or JSON document at `path`; a repeated key, or any parse failure, is one fixed
    refusal that never quotes the file (`unreadable`)."""
    try:
        return safe_load_unique(path.read_text(encoding="utf-8"))
    except OSError:
        raise
    except Exception as error:  # noqa: BLE001 - every parse or construct failure is one fixed refusal
        raise ValueError(unreadable(error)) from None


def unreadable(error: Exception) -> str:
    """A refusal for a host configuration that does not parse: the failure's type and, for YAML,
    where it is. Never the parser's message, which can quote a key or a value (a repeated key's
    name, an over-long integer's digit count)."""
    mark = (error.problem_mark or error.context_mark) if isinstance(error, yaml.MarkedYAMLError) else None
    where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
    return f"host configuration unreadable: {type(error).__name__}{where}"


def hook(path: Path) -> list[str]:
    """The argv prefix that runs this command against the configuration at `path`."""
    return [sys.executable, "-m", "praxis.host", "--config", str(path.resolve())]


def checkout_url(repo: str) -> str:
    """The one origin a routed repository's checkout has."""
    return f"https://{GIT_HOST}/{repo}.git"


def checkouts_root(config: HostConfigSpec) -> Path:
    """The directory every routed repository's checkout lives in."""
    return Path(config["state_root"]) / "repos"


def checkout_path(config: HostConfigSpec, repo: str) -> Path:
    """The one place a routed repository's checkout lives."""
    return checkouts_root(config) / repo.split("/")[1]


@dataclass(frozen=True)
class Step:
    """A registered step kind and its implementation. A host or route step is called by the runner
    through a rendered hook, and `key` is where that hook is rendered: in the native settings for a
    host step, in each route that configures the kind for a route step (`records.Route`; `{repo}`
    in `arguments` is that route's repository). A tick step is run by the serve loop's tick after
    intake, in registry order, and `key` names its report; it is given the tick (`Tick`) as
    `args.tick` and renders no hook."""
    key: str
    scope: Literal["host", "route", "tick"]
    run: Callable[[HostConfigSpec, argparse.Namespace], dict[str, Any]]
    arguments: tuple[str, ...] = ()
    help: str = ""
    #: Optional repeatable options the command parses and no hook renders (`--name`: help).
    options: tuple[tuple[str, str], ...] = ()
    #: The command's exit status for the step's printed result (the gate's verdict is its status).
    status: Callable[[dict[str, Any]], int] = lambda _result: 0


def gate_step(config: HostConfigSpec, args: argparse.Namespace) -> dict[str, Any]:
    regenerated = os.environ.get(REGENERATED)
    return judge(gate_host(config, args.repo), args.base, args.reproduce,
                 Path(regenerated) if regenerated else None, os.environ.get(GATE_RUN_ID), args.declared)


@dataclass(frozen=True)
class Tick:
    """What a tick step is given: the tick's time, the ledger, and the reports of the steps before it."""
    now: datetime
    ledger: Ledger
    reports: Mapping[str, Mapping[str, Any]]


def close_step(config: HostConfigSpec, _args: argparse.Namespace) -> dict[str, Any]:
    return github.close_issue(tracker_transport(config), config["tracker"], json.load(sys.stdin))


def budget_step(config: HostConfigSpec, _args: argparse.Namespace) -> dict[str, Any]:
    return meters(config)


def alert_intake_step(config: HostConfigSpec, args: argparse.Namespace) -> dict[str, Any]:
    """File, update and close one tracker issue per alerting condition from the configured log."""
    spec = config.get("signals", {}).get("alerts")
    if spec is None:
        return {"status": "not configured"}
    moment = cast(Tick, args.tick)
    routable = frozenset(repo.split("/")[1] for repo in records.drafted(config["routes"]))

    def emit(run: str, name: str, outcome: str, /, **_fields: object) -> None:
        log(run, name, outcome, "praxis-serve")

    where = records.alert_tracker(config)
    tracker = github.IssueTracker(tracker_transport(config, where), where, spec["label"])
    return alerts.intake(spec, store=S3(config["region"]), tracker=tracker, routable=routable,
                         emit=emit, now=moment.now)


def policy_step(config: HostConfigSpec, _args: argparse.Namespace) -> dict[str, Any]:
    return authorize(config, json.load(sys.stdin))


def queue_step(config: HostConfigSpec, _args: argparse.Namespace) -> dict[str, Any]:
    """A queue route's landing (a payload with no pull request yet) or its state."""
    payload: dict[str, Any] = json.load(sys.stdin)
    route = queue_routes(config)[str(payload["repo"])]
    return route.state(payload) if "pull" in payload else route.land(payload)


def quarantined(config: HostConfigSpec) -> int:
    """How many spooled gate run records wait in quarantine for the operator: the drain moves a file
    there when it is not a run record, and the operator deletes it after inspecting it."""
    folder = Path(config["state_root"]) / GATE_RUNS / sandbox.QUARANTINE
    return sum(1 for _ in folder.iterdir()) if folder.is_dir() else 0


def alert_transport() -> metrics.Publish:
    """The fleet's alert transport, the `krepis.alerts` module itself (the host extra), imported on
    first use: it carries both halves `metrics.Publish` calls, `publish` and `publish_clear`."""
    return cast(metrics.Publish, importlib.import_module("krepis.alerts"))


def metrics_step(config: HostConfigSpec, args: argparse.Namespace) -> dict[str, Any]:
    """Measure what the tick saw, page each declared alert condition that holds, and rewrite the
    console page (`metrics.tick`)."""
    measured = config.get("signals", {}).get("metrics")
    if measured is None:
        return {"status": "not configured"}
    moment, store = cast(Tick, args.tick), S3(config["region"])
    conditions = declared_conditions(config.get("signals", {}))
    budget = config.get("signals", {}).get("budget")
    expected_meters: set[str] = set()
    if budget is not None:
        expected_meters = {"draft", *budget["lines"], *(["review"] if "credit" in budget else [])}
    return metrics.tick(measured, conditions, moment.ledger, store.write, alert_transport(),
                        meters=meters(config, moment.now)["models"], expected_meters=expected_meters,
                        reports={**moment.reports, "gate_runs": {"quarantined": quarantined(config)}},
                        now=moment.now, tracker_key=issue_spec.tracker_key(config["tracker"]))


def retention_step(config: HostConfigSpec, args: argparse.Namespace) -> dict[str, Any]:
    """Bound Praxis's own disk use (`retention`): release claim worktrees no live claim holds,
    bound the landing gate's whole cache while no gate runs, age out each configured CLI home's session
    and log files, compact each routed checkout's Git objects once a sweep day, and age out clone
    staging directories and cycle reports; then size the state root and each configured
    `retention.measured_roots`. Its report is the tick's log line and the measurement pass's facts."""
    moment = cast(Tick, args.tick)
    root, kept = Path(config["state_root"]), config.get("retention", {})
    days = kept.get("max_age_days", retention.MAX_AGE_DAYS)
    now, max_age = time.time(), days * retention.DAY_SECONDS
    day = moment.ledger.calendar.day(moment.now).isoformat()
    document = runtime(config, [])
    native = native_adapters(document)
    checkouts = [repo for repo in sorted(config["routes"]) if checkout_path(config, repo).is_dir()]

    def release(token: str) -> None:
        # The tree is in one checkout; each release removes it once and prunes its own metadata.
        for repo in checkouts:
            native.invoke("release", {"repo": repo, "claim": token, "run_id": f"praxis-retention:{token}"})
        if not checkouts:
            retention.remove(Path(document["native"]["worktrees"]) / token)

    sweep = retention.Sweep()
    retention.worktrees(sweep, Path(document["native"]["worktrees"]), moment.ledger.leased_tokens,
                        config["runner"]["lease_seconds"], now, release)
    slots = config["adapters"].get("gate_concurrency", GateHost.model_fields["concurrency"].default)
    # Over its bound, the gate cache pass drains the gates for as long as a gate waits for a permit:
    # the measured wait within which every normal gate run on the host ended (`records.GateHost`).
    drain = config["adapters"].get("gate_permit_wait_seconds",
                                   GateHost.model_fields["permit_wait_seconds"].default)
    retention.gate_cache(sweep, root / GATE_CACHE, root / GATE_PERMITS, slots, day=day, now=now,
                         max_age=max_age, binary=release_tools()[0]["uv"], drain_seconds=drain,
                         max_bytes=kept.get("gate_cache_max_bytes", retention.GATE_CACHE_MAX_BYTES))
    retention.cli_logs(sweep, map(Path, kept.get("cli_homes", [])), now=now, max_age=max_age)
    retention.compact(sweep, [checkout_path(config, repo) for repo in checkouts], day=day, max_age_days=days)
    routed = {checkout_path(config, repo).name for repo in config["routes"]}
    retention.stale(sweep, "clone_staging", checkouts_root(config), retention.CLONE_STAGING,
                    now=now, max_age=max_age, keep=routed)
    retention.stale(sweep, "cycle_reports", root / REPORTS, retention.CYCLE_REPORT, now=now, max_age=max_age)
    measured = map(Path, kept.get("measured_roots", []))
    return sweep.report(root, list(measured))


#: The one registry of step kinds the runner or the tick calls. Rendering, dispatch and
#: qualification read only this, so a hook is rendered exactly when this command runs it; a route
#: step kind is accepted by the closed `records.Route` only once it is registered here
#: (`records.ROUTE_SETTINGS`).
STEPS: dict[str, Step] = {
    "close": Step("close_command", "host", close_step, help="close one tracker issue found done (stdin)"),
    "gate": Step("check", "route", gate_step, ("--repo", "{repo}", "--base", "{base}"),
                 help="the route's landing gate on the draft worktree (cwd)", status=exit_status,
                 options=(("--reproduce", "only run this pytest node, for a review finding; repeatable"),
                          ("--declared", "one check the issue declares, run when it is static; repeatable"))),
    "budget": Step("budget_command", "host", budget_step,
                   help="every budget meter the runner reads (the budget adapter's hook)"),
    "alert_intake": Step("alert_intake", "tick", alert_intake_step),
    "policy": Step("policy_command", "host", policy_step, help="authorize one exact head (stdin)"),
    "queue": Step("landing_command", "route", queue_step,
                  help="land a queue route's pull request, or read its state (stdin)"),
    "retention": Step("retention", "tick", retention_step),
    "metrics": Step("metrics", "tick", metrics_step),
}


def hooks(config: HostConfigSpec, prefix: Sequence[str]) -> dict[str, list[str]]:
    """Pure. Every hook a host renders, by where it is rendered (`<key>` or `<repo> <key>`)."""
    found: dict[str, list[str]] = {}
    for name, step in STEPS.items():
        if step.scope == "tick":
            continue
        if step.scope == "host":
            found[step.key] = [*prefix, name, *step.arguments]
            continue
        for repo, route in config["routes"].items():
            if name in route:
                arguments = (argument.replace("{repo}", repo) for argument in step.arguments)
                found[f"{repo} {step.key}"] = [*prefix, name, *arguments]
    return found


def grants_file(config: HostConfigSpec) -> Path:
    """The derived App grants (`records.app_grants`), written where the credential helper reads them."""
    return Path(config["state_root"]) / "github-app.yaml"


def credential_helper(config: HostConfigSpec) -> str:
    """The Git `credential.helper` value for every checkout: the GitHub App helper by its Git name,
    minting push-mode tokens from the derived grants. Git finds it on the worker's PATH, which leads
    with the running release's scripts (`deploy.units`), so no stored value names a release's
    virtualenv, which the deployer prunes (2026-12-22: every draft push failed on a pruned one)."""
    return helper_value(grants_file(config), PUSH_MODE)


def heal_helpers(config: HostConfigSpec) -> dict[str, str]:
    """Make every provisioned routed checkout's credential helper `credential_helper`, rewriting one
    another release left (`adapters.configure_helper`, the write `checkout` makes), then resolve
    each as Git will for this process's children. Returns why, by repository, each one that cannot
    run cannot; serve records it and `health` is red while any is named. A checkout not yet
    provisioned is `qualify`'s and intake's to report, not this one's."""
    helper, refused = credential_helper(config), dict[str, str]()
    for repo in sorted(config["routes"]):
        root = checkout_path(config, repo)
        if not root.exists():
            continue
        try:
            if adapters.configure_helper(root, helper):
                log("praxis-startup", "credential_helper", f"{repo}: rewritten", "praxis-serve")
        except (OSError, subprocess.SubprocessError) as exc:
            refused[repo] = f"credential.helper not rewritten: {type(exc).__name__}"
            continue
        if why := adapters.helper_refusal(root):
            refused[repo] = why
    return refused


def runtime(config: HostConfigSpec, prefix: Sequence[str]) -> dict[str, Any]:
    """Pure. The runtime document the runner and its native adapters read, with every host path
    and hook derived; `prefix` runs this command (`hook`). The runner and adapter settings are
    closed records, so none can name a derived key. Hooks come only from `STEPS`."""
    root = Path(config["state_root"])
    rendered = hooks(config, prefix)
    routes: dict[str, Any] = {}
    for repo, route in config["routes"].items():
        routes[repo] = {"base": "main", "target": "main",
                        **{k: v for k, v in route.items() if k in ROUTE_SETTINGS - {"public"}},
                        **{STEPS[k].key: rendered[f"{repo} {STEPS[k].key}"] for k in route if k in STEPS}}
    interfaces = config["interfaces"]
    native = {
        "repositories": {repo: str(checkout_path(config, repo)) for repo in config["routes"]},
        "routes": routes,
        "public_repos": [repo for repo, route in config["routes"].items() if route.get("public")],
        "publication_patterns": config.get("publication_patterns", {}),
        "worktrees": str(root / "worktrees"),
        "trace_spool": str(root / "trace-spool"),
        "gate_runs_spool": str(root / GATE_RUNS),
        "router_registry": interfaces["router_registry"],
        "github": {"tracker_repo": config["tracker"], "ready_label": config["intake"]["ready_label"],
                   "token_env": TOKEN_ENV,
                   "api": config.get("github_api", github.API),
                   "login": github_login(config["commit_identity"]),
                   **({"ask_label": label} if (label := config.get("ask_label")) else {})},
        **{key: argv for key, argv in rendered.items() if " " not in key},
    }
    top: dict[str, Any] = {"dsn_env": DSN_ENV, "heartbeat": {"destination": config["heartbeat_destination"]},
                           "native": native,
                           **({"review_requests": dict(requests)}
                              if (requests := config.get("review_requests")) is not None else {}),
                           **({"review_app": {"region": config["region"], **app}}
                              if (app := config.get("review_app", {})).get("enabled") else {})}
    return {**config["runner"], **top, "native": {**config["adapters"], **native}}


def write(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=target.parent, prefix=f".{target.name}-",
                                     delete=False) as handle:
        handle.write(text)
    os.replace(handle.name, target)


def publish(config: HostConfigSpec, path: Path, target: Path | None = None) -> Path:
    """Write the derived files, atomically: the runtime document (`<state_root>/runtime.json`, or
    `target`; returned) and the App grants the credential helper reads."""
    grants = app_grants(config).model_dump(exclude_none=True)
    write(grants_file(config), yaml.safe_dump({"github_app": grants}))
    target = target or Path(config["state_root"]) / "runtime.json"
    write(target, json.dumps(runtime(config, hook(path)), sort_keys=True))
    return target


def pass_runtime(config: HostConfigSpec, lane: str) -> Path:
    """The runtime document of this process's claim pass, beside its cycle report: written once at
    the pass's start and read by its runner and every adapter child it starts (each reopens it per
    step), and written by no other process. So a reload that serve or another slot publishes while
    an item is in flight never changes a setting that item's steps read."""
    return Path(config["state_root"]) / REPORTS / f"runtime-{lane}-{os.getpid()}.json"


def gate_host(config: HostConfigSpec, repo: str) -> GateHost:
    """What the routed repository `repo`'s landing gate reads on this host (`gate.host`): the
    permit count and wait are the adapters' typed `gate_concurrency` and `gate_permit_wait_seconds`
    when configured, else `GateHost`'s defaults. A repository whose route has no gate refuses."""
    gate = config["routes"].get(repo, {}).get("gate")
    if gate is None:
        raise ValueError(f"{repo} has no gated route")
    root, adapters = Path(config["state_root"]), config["adapters"]
    settings: dict[str, int] = {}
    if "gate_concurrency" in adapters:
        settings["concurrency"] = adapters["gate_concurrency"]
    if "gate_permit_wait_seconds" in adapters:
        settings["permit_wait_seconds"] = adapters["gate_permit_wait_seconds"]
    return GateHost.model_validate({
        "repo": repo, "gate": gate, "cache": str(root / GATE_CACHE),
        "permits": str(root / GATE_PERMITS), "spool": str(root / GATE_RUNS),
        "patterns": config.get("publication_patterns", {}), **settings})


def check(path: Path) -> dict[str, Any]:
    """Validate the host configuration, then build what starts from it exactly as it starts: the
    native adapters, and the runner of every configured lane through `run.runner`. The runner
    touches no database while it is built, so a stand-in DSN is enough; a refusal here is the one a
    worker would meet at start."""
    config = load(path)
    document = runtime(config, hook(path))
    native_adapters(document)
    # A slot lane outside today's drafting order rests as `disabled`; every other one must start.
    lanes = [None, *sorted(lane for lane, count in config["runner"]["slots"].items()
                           if count and drafts(document, lane))]
    previous = os.environ.get(DSN_ENV)
    os.environ[DSN_ENV] = previous or "postgresql://"
    try:
        built = [runner(document, argparse.Namespace(config=path, lane=lane, item=None, canary=None,
                                                     probe=None)) for lane in lanes]
    finally:
        if previous is None:
            del os.environ[DSN_ENV]
    # Every combination an item may have, and whether a drafter, and where it needs one a reviewer of
    # another family, may take it (`run.coverage_gaps`). `config check` refuses on any; qualification,
    # which a deploy runs, reports them without refusing a release.
    whole = built[0]
    return {"valid": True, "routes": len(config["routes"]), "lanes": lanes[1:],
            "uncovered": coverage_gaps(whole.models, whole.configured, whole.reviewers)}


def aws(service: str, region: str, *, timeout: float | None = None) -> object:
    """An AWS client on the host's instance role (boto3 ships with nousergon-lib); with `timeout`,
    botocore's connect and read timeouts at that many seconds and a single attempt."""
    boto3: Any = importlib.import_module("boto3")
    if timeout is None:
        return boto3.client(service, region_name=region)
    config: Any = importlib.import_module("botocore.config").Config(
        connect_timeout=timeout, read_timeout=timeout, retries={"total_max_attempts": 1})
    return boto3.client(service, region_name=region, config=config)


class Parameters(Protocol):
    def get_parameter(self, *, Name: str, WithDecryption: bool) -> dict[str, Any]: ...


def dsn(config: HostConfigSpec, ssm: Parameters | None = None) -> str:
    """The ledger DSN, read from the configured SSM parameter. A pooled endpoint is refused: the
    ledger's prepared statements and advisory locks need a direct session."""
    if ssm is None:
        ssm = cast(Parameters, aws("ssm", config["region"]))
    value = str(ssm.get_parameter(Name=config["dsn_parameter"], WithDecryption=True)["Parameter"]["Value"])
    if "-pooler." in value:
        raise Refusal("the ledger DSN names a pooled endpoint; configure the direct endpoint")
    return value


def token(config: HostConfigSpec, mode: str, repo: str) -> str:
    """An installation token for one repository, with exactly the mode's permissions."""
    return mode_token(app_grants(config), mode, repo.split("/")[1])


def tracker_transport(config: HostConfigSpec, repo: str | None = None) -> github.Transport:
    """A tracker-mode transport for the host's tracker, or for `repo` (the alert intake's own)."""
    return github.http_transport(token(config, TRACKER_MODE, repo or config["tracker"]),
                                 api=config.get("github_api", github.API))


def bind(config: HostConfigSpec) -> LandingCallbacks:
    """The runner's credential callbacks: a GitHub step gets a token for the item's repository, or
    for the tracker when it files there."""
    def step_token(step: str, payload: dict[str, Any]) -> str:
        if step in TRACKER_STEPS:
            return token(config, TRACKER_MODE, config["tracker"])
        return token(config, PUSH_MODE, str(payload["repo"]))

    return LandingCallbacks(github_token=step_token, tracker_repo=config["tracker"],
                            tracker_transport=tracker_transport(config), routes=queue_routes(config),
                            repo_transport=lambda repo: repo_transport(config, repo))


def repo_transport(config: HostConfigSpec, repo: str) -> github.Transport:
    return github.http_transport(token(config, PUSH_MODE, repo), api=config.get("github_api", github.API))


#: Opens a routed repository's GitHub transport: `repo_transport`'s App token, or a caller's own.
Connect = Callable[[HostConfigSpec, str], github.Transport]


def redline_policy(config: HostConfigSpec, connect: Connect | None = None) -> policy.PolicyReader:
    def read(repo: str, base: str) -> policy.RedLinePolicy:
        route = config["routes"][repo]
        try:
            transport = (connect or repo_transport)(config, repo)
        except Exception as exc:  # noqa: BLE001 - unavailable App grants fail closed as policy inputs.
            reason = f"red-line policy transport unavailable ({type(exc).__name__})"
            raise policy.Unavailable(reason) from None
        return policy.target_rules(transport, repo, base, policy_file=route.get("policy_file"),
                                   authority_inventory=route.get("authority_inventory"))
    return read


def branch_policy(config: HostConfigSpec, repo: str, connect: Connect | None = None) -> policy.RedLinePolicy:
    """Resolve a route's current base once for work that has no pull request yet."""
    branch = config["routes"][repo].get("base", "main")
    try:
        transport = (connect or repo_transport)(config, repo)
        answer = transport("GET", f"/repos/{repo}/branches/{quote(branch, safe='')}", None)
    except Exception as exc:  # noqa: BLE001 - an unreadable branch must refuse before drafting.
        reason = f"red-line target base unavailable ({type(exc).__name__})"
        raise policy.Unavailable(reason) from None
    row: dict[str, object] = cast(dict[str, object], answer) if isinstance(answer, dict) else {}
    commit = row.get("commit")
    base = cast(dict[str, object], commit).get("sha") if isinstance(commit, dict) else None
    if not isinstance(base, str) or not records.SHA.fullmatch(base):
        problem = "invalid revision"
        raise policy.Unavailable(f"red-line target base unavailable ({problem})")
    return redline_policy(config, connect)(repo, base)


def authorize(config: HostConfigSpec, payload: dict[str, Any]) -> dict[str, Any]:
    """The `policy` step: the authority check on one exact head (`policy.policy`)."""
    repo, tracker = str(payload["repo"]), config["tracker"]

    def read_issue(name: str, number: int) -> dict[str, Any]:
        if name not in (tracker, tracker.split("/")[1]):
            raise ValueError("unconfigured tracker")
        return github.read_issue(tracker_transport(config), tracker, number)
    return policy.policy(redline_policy(config), payload, root=checkout_path(config, repo),
                         ready_label=config["intake"]["ready_label"],
                         found_done_gate=config["adapters"].get("found_done_gate", False),
                         read_issue=read_issue)


def queue_routes(config: HostConfigSpec) -> dict[str, LandingRoute]:
    """The routes that land through the repository's merge queue (`Route.queue`): their policy,
    landing and state steps run here, over the repository's own push-mode token."""
    def land(payload: dict[str, Any]) -> dict[str, Any]:
        repo = str(payload["repo"])
        message = adapters.commit_message(payload, dict(config["routes"][repo]))
        return policy.land(redline_policy(config), repo_transport(config, repo), payload,
                           root=checkout_path(config, repo), message=message,
                           own=github_login(config["commit_identity"]),
                           ask_label=config.get("ask_label"))

    def state(payload: dict[str, Any]) -> dict[str, Any]:
        repo = str(payload["repo"])
        return policy.state(repo_transport(config, repo), payload, root=checkout_path(config, repo),
                            own=github_login(config["commit_identity"]))

    return {repo: LandingRoute(policy=lambda payload: authorize(config, payload), land=land, state=state)
            for repo, route in config["routes"].items() if route.get("queue")}


def environment(config: HostConfigSpec) -> str:
    """What a landing gate's ability to run depends on, as a digest: every route and the installed
    package's code. An item held because its gate could not run is released when this changes, not
    only on its backoff clock."""
    digest = hashlib.sha256(json.dumps(config["routes"], sort_keys=True).encode())
    for source in sorted(PACKAGE_DIR.glob("*.py")):
        digest.update(source.name.encode() + b"\0" + source.read_bytes())
    return digest.hexdigest()[:16]


def intake_drafters(config: HostConfigSpec, now: datetime, *,
                    reviewed: bool) -> tuple[dict[str, list[str]], ...]:
    """Every configured drafter's rows (`run.drafting_rows`), as the runner reads the configuration
    (its work policy applied): with `reviewed`, paired with the configured reviewers as `pick` claims;
    else its own rows. What intake judges an item against."""
    document = work_policy.load(dict(config["runner"]))
    models = table(document.get("models"))
    reviewers = validate_order(document.get("review"), "review", models) if reviewed else None
    return drafting_rows(models, eligible_drafters(document, now, models), reviewers)


def intake_agent_lanes(config: HostConfigSpec, now: datetime) -> tuple[dict[str, list[str]], ...]:
    """Every agent-job filter a configured agent lane may claim with (`run.agent_lanes`), as the runner
    reads the configuration (its work policy applied): whether a stop's agent job may be taken."""
    document = work_policy.load(dict(config["runner"]))
    models = table(document.get("models"))
    return agent_lanes(models, eligible_drafters(document, now, models), document.get("agent_lanes") or [],
                       validate_order(document.get("review"), "review", models))


def intake_config(config: HostConfigSpec, classify: intake.Classifier) -> intake.Config:
    settings = config["intake"]
    frozen = settings.get("frozen_list")
    drafted = records.drafted(config["routes"])
    return intake.Config(
        tracker=config["tracker"], tracker_key=issue_spec.tracker_key(config["tracker"]),
        checkouts={repo: checkout_path(config, repo) for repo in drafted},
        stale_after=timedelta(hours=settings["stale_after_hours"]),
        ready_label=settings["ready_label"], urgent_labels=tuple(settings.get("urgent_labels", ())),
        priority_labels=tuple(settings["priority_labels"]), unpushable=tuple(settings.get("unpushable", ())),
        excluded_targets=frozenset(config.get("excluded", {})),
        review_only_targets=frozenset(config["routes"].keys() - set(drafted)),
        frozen_list=Path(frozen) if frozen else None,
        frozen_adoption_note=settings.get("frozen_adoption_note", ""),
        max_issue_size=settings.get("max_issue_size", intake.DEFAULT_MAX_ISSUE_SIZE),
        base_refs={repo: f"refs/remotes/origin/{config['routes'][repo].get('base', 'main')}"
                   for repo in drafted}, classify=classify,
        claimable=intake_drafters(config, datetime.now(UTC), reviewed=True),
        drafters=intake_drafters(config, datetime.now(UTC), reviewed=False),
        agent_lanes=intake_agent_lanes(config, datetime.now(UTC)),
        generated_files=config["runner"].get("issue_spec", {}).get("generated_files", {}),
        readable_repos=frozenset(settings.get("readable_repos", ())))


def issue_check(config: HostConfigSpec, body: str, *, title: str, labels: Sequence[str]) -> dict[str, Any]:
    """Whether intake would admit an issue with this text (`intake.check`), for whoever is about to file
    it. It needs no host: the repository the issue names is cloned with the caller's own Git credentials,
    and its red-line policy read with the caller's GitHub token (`CALLER_TOKENS`)."""
    token = next((value for name in CALLER_TOKENS if (value := os.environ.get(name))), None)
    if token is None:
        raise Refusal(f"the red-line policy is read from GitHub, so set {' or '.join(CALLER_TOKENS)}")
    transport = github.http_transport(token, api=config.get("github_api", github.API))
    classify = policy.issue_classifier(
        lambda repo: branch_policy(config, repo, lambda _config, _repo: transport))
    with tempfile.TemporaryDirectory() as scratch:
        settings = intake_config(config, classify)
        settings = replace(settings, checkouts={repo: Path(scratch, repo.split("/")[1])
                                                for repo in settings.checkouts})
        named = issue_spec.repo_lines(body, repo_org=settings.repo_org)
        for repo, path in settings.checkouts.items():
            if named == {path.name}:
                subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch",
                                config["routes"][repo].get("base", "main"), checkout_url(repo), str(path)],
                               check=True, capture_output=True, timeout=intake.BASE_FETCH_SECONDS)
        return intake.check(settings, body, title=title, labels=labels)


def drafts(document: dict[str, Any], lane: str) -> bool:
    """Whether the lane is in the drafting order now, so a dated order needs no restart."""
    return lane in draft_order(document, datetime.now(UTC), table(document.get("models")))


def failure_report(exc: BaseException) -> dict[str, Any]:
    """Every tick step's failure fields: the masked summary and, when
    a GitHub App token was refused or not minted, the sanitized `credential_<outcome>:<reason>` the
    `credential-tick` condition pages."""
    summary = failure_summary(exc)
    # A tick step runs in this process, so what it raised is no child's: its class is named, never
    # left as an unclassified child failure (2026-12-24: the metrics step logged only that, every tick).
    named = exception_name(exc) if summary == UNCLASSIFIED_CHILD_FAILURE else summary
    report: dict[str, Any] = {"error": named}
    if (credential := credential_failure(exc)) is not None:
        report["credential"] = f"{credential.code}:{credential.reason}"
    return report


def pass_seconds(config: HostConfigSpec, report: Mapping[str, Any], previous: float | None) -> float | None:
    """Pure. Seconds from a serve pass that reported `report` to the next: None while nothing is in
    flight (no item working or awaiting GitHub, none requeued), so only the idle tick passes; else
    the in-flight cadence, stretched so the pass's GitHub calls (the ready listing, a base read per
    route, `PULL_READ_CALLS` per pull request awaiting GitHub) stay within the hourly budget. While
    only pull requests await GitHub (none working, nothing requeued or newly claimable, no slot just
    woken to settle one: `settling`), a wait a person may hold for hours, each pass doubles
    `previous` (exponential backoff polling); anything working or arriving returns to the in-flight
    cadence. Never past the idle tick. A pass that could not count its items in flight keeps
    `previous`: unknown is neither idle nor busy."""
    counts = [report.get(key) for key in ("working", "awaiting_github")]
    if any(type(count) is not int for count in counts):
        return previous
    working, awaiting = cast(list[int], counts)
    requeued = report.get("requeued")
    if not (working or awaiting or (type(requeued) is int and requeued)):
        return None
    arrived = report.get("settling") is True or any(
        type(count := report.get(key)) is int and count for key in READY_COUNTS)
    cadence = config.get("cadence", {})
    calls = PASS_CALLS + len(config["routes"]) + PULL_READ_CALLS * awaiting
    budgeted = calls * 3600 / cadence.get("github_calls_per_hour", GITHUB_CALLS_PER_HOUR)
    seconds = max(cadence.get("in_flight_seconds", IN_FLIGHT_SECONDS), budgeted)
    if not (working or arrived) and previous is not None:
        seconds = max(seconds, 2 * previous)
    return float(min(seconds, TICK_SECONDS))


def resting_seconds(config: HostConfigSpec, pulls: int, previous: float | None) -> float:
    """Pure. Seconds to the next GitHub-only look while the ledger rests (`Watch`): the quiet check
    when no pull request waits, else `pass_seconds`'s backoff for pull requests alone."""
    if not pulls:
        return float(config.get("cadence", {}).get("quiet_check_seconds", QUIET_CHECK_SECONDS))
    return cast(float, pass_seconds(config, {"working": 0, "awaiting_github": pulls}, previous))


def at_rest(report: Mapping[str, Any]) -> bool:
    """Pure. Whether a ledger pass left nothing for the ledger to do until GitHub changes: it
    succeeded, nothing is working, nothing arrived or was requeued, no agent job or stop notice
    waits, no slot was just woken to settle a pull request (`settling`, `retrying`: a later pass
    sees what it did), no run's ending record is left unpublished (`endings_unpublished`, which only
    a ledger tick retries), and everything awaiting GitHub is a pull request serve watches (`watched`)."""
    return (report.get("outcome") == "ok" and report.get("working") == 0 and report.get("settling") is False
            and report.get("retrying") is False and report.get("endings_unpublished") == 0
            and type(report.get("watched")) is int and report.get("awaiting_github") == report["watched"]
            and not any(report.get(key) for key in (*READY_COUNTS, "agent jobs queued",
                                                     intake.STOP_NOTICE_FAILED, intake.TRACKER_UNREADABLE)))


def listing_print(transport: github.Transport, tracker: str, label: str) -> tuple[tuple[int, str], ...]:
    """The ready listing intake reads (`github.issues_with_label`), as each issue's number and when
    it last changed: a labelled, relabelled or edited issue changes it."""
    return tuple(sorted((int(issue["number"]), str(issue.get("updated_at")))
                        for issue in github.issues_with_label(transport, tracker, label)))


def pull_print(transport: github.Transport, repo: str, pull: int, head: str) -> tuple[object, ...]:
    """A waiting pull request as its settle grades it (`adapters.GitAdapters.state`), through the
    same readers: `github.pull_state` (merged, closed, ejected from the merge queue, or a head
    other than `head`) and, while open, `github.open_check_state` (its base's required checks on
    `head`), with the mergeability a conflict is read from. The state step itself is not called
    here: it acts (holds, updates the branch, hands off to merge). An unreadable read raises."""
    found = transport("GET", f"/repos/{repo}/pulls/{pull}", None)
    if not isinstance(found, dict):
        raise github.GitHubError("invalid pull request read")
    read = cast(dict[str, Any], found)
    state = github.pull_state(transport, repo=repo, number=pull, expected_head=head, pull=read)
    graded = (github.open_check_state(transport, repo=repo, sha=head, pull=read) if state == "open"
              else (state, ""))
    if graded[1].startswith("required checks unreadable"):
        raise github.GitHubError(graded[1])
    return (repo, pull, state, *graded, read.get("mergeable"), read.get("mergeable_state"))


@dataclass
class Watch:
    """Serve's view of GitHub while the ledger rests, so an idle Praxis makes no ledger call: the
    ready listing read before the last ledger pass, each pull request that pass left waiting with
    GitHub's state of it, and the state the ledger has acted on (`settled`). A ledger pass reads
    them (`tick`); while `at_rest` holds, a look at GitHub alone (`unchanged`) stands in for the next
    pass until any of them changes. Any read that fails is a change: an unknown is a pass. A wake to
    settle is unacknowledged (`asked`: the state it was sent for and each row's settle request
    number, `Ledger.request_settle`) until a later ledger pass shows every row answered for that
    request or a newer one (`answered`, as Kubernetes' `observedGeneration` against `generation`):
    only a read that began after the request answers it, never a slower pass that read GitHub before
    serve saw the change. Until then each pass wakes a slot again."""
    listing: tuple[tuple[int, str], ...] | None = None
    pulls: tuple[tuple[Any, ...], ...] = ()
    prints: tuple[tuple[object, ...], ...] | None = None
    settled: tuple[tuple[object, ...], ...] | None = None
    asked: tuple[tuple[tuple[object, ...], ...], tuple[object, ...]] | None = None
    since: float | None = None
    #: The review list as the last ledger pass read it (`review_request.list_print`), and how many
    #: review requests that pass left waiting.
    reviews: tuple[object, ...] | None = None
    waiting: int = 0

    def read_reviews(self, config: HostConfigSpec) -> tuple[object, ...] | None:
        """The review list's print, or None when none is configured or it is unreadable (a change)."""
        if (settings := config.get("review_requests")) is None:
            return None
        try:
            return review_request.list_print(tracker_transport(config, settings["repo"]), settings)
        except Exception:  # noqa: BLE001 - unreadable is a change, so the ledger pass runs.
            return None

    def read_listing(self, config: HostConfigSpec) -> tuple[tuple[int, str], ...] | None:
        try:
            return listing_print(tracker_transport(config), config["tracker"],
                                 config["intake"]["ready_label"])
        except Exception:  # noqa: BLE001 - unreadable is a change, so the ledger pass runs.
            return None

    def read_pulls(self, config: HostConfigSpec,
                   pulls: Sequence[Sequence[Any]]) -> tuple[tuple[object, ...], ...] | None:
        """Each waiting pull request's `pull_print`; None when any is unreadable or has no pull
        number or head recorded: unknown is a change, so a slot settles them."""
        if any(type(row[3]) is not int or not isinstance(row[4], str) for row in pulls):
            return None
        try:
            return tuple(pull_print(repo_transport(config, row[2]), row[2], row[3], row[4]) for row in pulls)
        except Exception:  # noqa: BLE001 - unreadable is a change, so a slot settles them.
            return None

    def unchanged(self, config: HostConfigSpec) -> bool:
        """Whether GitHub still shows what the last ledger pass left: the same ready listing and the
        same state of every waiting pull request."""
        return (self.listing is not None and self.read_listing(config) == self.listing
                and self.read_pulls(config, self.pulls) == self.prints
                and ("review_requests" not in config
                     or (self.reviews is not None and self.read_reviews(config) == self.reviews)))

    def busy(self, config: HostConfigSpec) -> bool:
        """Whether the listing holds an issue other than a waiting pull request's, which intake may
        act on by time alone (a retry's backoff, a blocker closed), so the idle tick gives it intake."""
        tracker = issue_spec.tracker_key(config["tracker"])
        waiting = {issue for issue_repo, issue, *_ in self.pulls if issue_repo == tracker}
        # A review request left waiting (no reviewer could run) is retried on each idle tick.
        return bool(self.waiting) or any(number not in waiting for number, _ in self.listing or ())

    def settle(self, prints: tuple[tuple[object, ...], ...] | None,
               answered: tuple[object, ...]) -> tuple[bool, bool]:
        """Pure but for this record. Whether the waiting pull requests need a slot's settle: a new
        state (`settling`) or an earlier wake the ledger does not yet show answered (`retrying`). A
        wake is acknowledged once every row's answered request number reached the one it was sent
        with."""
        if (self.asked is not None and prints is not None and prints == self.asked[0]
                and len(answered) == len(self.asked[1])
                and all(type(now) is int and type(then) is int and now >= then
                        for now, then in zip(answered, self.asked[1], strict=True))):
            self.settled, self.asked = prints, None
        moved = prints is None or prints != self.settled
        retrying = moved and self.asked is not None and prints == self.asked[0]
        return moved and not retrying, retrying


def tick(config: HostConfigSpec, document: dict[str, Any], processes: Mapping[int, WorkerProcess],
         lanes: dict[int, str], *, steps: bool = True, watch: Watch | None = None,
         resting: Collection[str] | None = None, every: bool | None = None) -> dict[str, Any]:
    """Admit and requeue from the tracker, count the items in flight (`Ledger.in_flight`) and wake the
    slots when intake left them claimable work, or one slot when a pull request awaits GitHub (any
    slot's pass reads them all first, `Runner.reconcile`; `wake_workers`); then, with `steps` (the
    idle tick, not a pass between ticks), each registered tick step (`STEPS`). `every` (default:
    `steps`) wakes every slot, the idle slots' one fallback pass. Each step's failure is its own
    report and log line, so one failed step never hides the next."""
    ledger = Ledger(os.environ[DSN_ENV], calendar=SweepCalendar(**document["sweep_day"]))
    now = datetime.now(UTC)
    run_id = f"praxis-tick:{now:%Y%m%dT%H%M}"
    reports: dict[str, dict[str, Any]] = {}

    def step(name: str, run: Callable[[], dict[str, Any]]) -> None:
        try:
            reports[name] = {"outcome": "ok", **run()}
        except Exception as exc:  # noqa: BLE001 - the next tick retries; the summary is masked.
            reports[name] = {"outcome": "error", **failure_report(exc)}
        outcome = str(reports[name].get("status", reports[name]["outcome"]))
        error = reports[name].get("error")
        log(run_id, name, f"{outcome}: {error}" if outcome == "error" and error else outcome, "praxis-serve")

    # The landing policy classifies intake too; an unreadable one fails the tick (`policy.Unavailable`)
    # rather than admitting work unclassified.
    @cache
    def current_policy(repo: str) -> policy.RedLinePolicy:
        return branch_policy(config, repo)

    classify = policy.issue_classifier(current_policy)

    def admit() -> dict[str, Any]:
        settings = intake_config(config, classify)
        listing = watch.read_listing(config) if watch else None  # before intake: what arrives later is new
        counts = intake.intake(settings, ledger, tracker_transport(config), environment=environment(config))
        flight = ledger.in_flight(settings.tracker_key)
        # Runs ended with no ending record (the write failed in every slot's pass, or no slot passed):
        # serve writes them itself, with no slot to wake, and stays off rest until none is left
        # (`at_rest`), so each idle tick retries them; counted in `in_flight`'s one statement.
        if endings := flight.pop("endings"):
            endings -= publish_ends(ledger, config["heartbeat_destination"], "praxis-serve")
        pulls = tuple(tuple(row) for row in flight.pop("pulls"))
        prints = watch.read_pulls(config, pulls) if watch else None
        # A slot settles the waiting pull requests only when GitHub's state of them moved since the
        # ledger last acted on it, or an earlier wake is not yet acknowledged by the ledger.
        awaiting = bool(flight["awaiting_github"])
        settling, retrying = (True, False) if watch is None else watch.settle(
            prints, tuple(row[5] for row in pulls))
        settling, retrying = awaiting and settling, awaiting and retrying
        counts = {**counts, **flight, "watched": len(prints or ()), "settling": settling,
                  "retrying": retrying, "endings_unpublished": endings}
        # Numbered before the wake, after GitHub was read: the woken pass's read answers it.
        requested = ledger.request_settle() if settling or retrying else {}
        woken = wake_workers(processes, lanes, ready=any(counts.get(name) for name in READY_COUNTS),
                             agent_jobs=bool(counts.get("agent jobs queued")),
                             awaiting_github=settling or retrying, every=steps if every is None else every,
                             agent_lanes=document.get("agent_lanes") or [],
                             drafts=lambda lane: drafts(document, lane))
        if watch is not None:
            watch.listing, watch.pulls, watch.prints = listing, pulls, prints
            if not awaiting:
                watch.settled, watch.asked = prints, None
            elif woken and (settling or retrying) and prints is not None:
                watch.asked = (prints, tuple(requested.get((row[0], row[1])) for row in pulls))
        if "review_requests" not in config:
            return {**counts, "woken": woken}
        # After the items' intake and wake, so an unreadable review list fails this step without
        # holding back an item; a request it admitted or left waiting wakes the slots, any of which
        # answers it (`reviews_wake`).
        reviews = review_intake(config, ledger, watch)
        if reviews_wake(reviews):
            woken += wake_workers(processes, lanes, ready=True, agent_jobs=False, awaiting_github=False,
                                  agent_lanes=document.get("agent_lanes") or [],
                                  drafts=lambda lane: drafts(document, lane))
        return {**counts, **reviews, "woken": woken}

    if resting is None:
        step("intake", admit)
    for registered in STEPS.values() if steps else ():
        if registered.scope == "tick" and (resting is None or registered.key in resting):
            context = argparse.Namespace(tick=Tick(now, ledger, dict(reports)))
            step(registered.key, lambda run=registered.run, context=context: run(config, context))
    return {**reports.pop("intake", {"outcome": "ok", "resting": True}), **reports}


def reviews_wake(reviews: Mapping[str, int]) -> bool:
    """Pure. Whether a ledger pass's review intake wakes the slots: a request it admitted, or one
    still waiting because no reviewer could run when last claimed (a spend, credit or route refusal
    that may since have cleared). The idle tick's pass forced by `Watch.busy` reads the list
    unchanged and admits nothing, so waking on admissions alone would retry a waiting request at most
    once; waking on waiting requests retries it on every idle tick."""
    return bool(reviews[REVIEWS_ADMITTED] or reviews[REVIEWS_WAITING])


def review_intake(config: HostConfigSpec, ledger: Ledger, watch: Watch | None) -> dict[str, int]:
    """Read the review list into the ledger (`review_request.intake`) when its print changed since
    the last pass read it (always without a `watch`), and count the requests waiting. Called only
    from a ledger pass, so a resting serve never reaches it."""
    settings = config.get("review_requests")
    if settings is None:
        return {REVIEWS_ADMITTED: 0, REVIEWS_WAITING: 0}
    transport = tracker_transport(config, settings["repo"])
    printed = review_request.list_print(transport, settings)
    admitted = 0
    if watch is None or printed != watch.reviews:
        admitted = review_request.intake(transport, ledger, settings, config["routes"])
    waiting = ledger.waiting_requests()
    if watch is not None:
        watch.reviews, watch.waiting = printed, waiting
    return {REVIEWS_ADMITTED: admitted, REVIEWS_WAITING: waiting}


def meters(config: HostConfigSpec, now: datetime | None = None) -> dict[str, Any]:
    """The `budget` step: every meter the runner's budget adapter reads (`budget.host_meters`). With
    no budget inputs configured every meter is unknown, so no dollar-line or paced model is admitted."""
    inputs = config.get("signals", {}).get("budget")
    if inputs is None:
        return {"models": {}}
    return {"models": host_meters(inputs, S3(config["region"]), now or datetime.now(UTC))}


def serve_record(config: HostConfigSpec) -> Path:
    return Path(config["state_root"]) / "serve.json"


def worker_records(config: HostConfigSpec) -> Path:
    return Path(config["state_root"]) / "workers"


def record(config: HostConfigSpec, fields: dict[str, Any]) -> None:
    """Rewrite the serve record atomically. `at` is liveness (the loop, or its timer during a tick,
    ran); `tick_started_at` is when the tick in hand started (None between ticks); `progress_at` is
    the last successful intake tick and `failed_ticks` the failures since it."""
    write(serve_record(config), json.dumps({"at": time.time(), "pid": os.getpid(), **fields}, sort_keys=True))


class ServeRecord:
    """The serve record's one writer: the loop sets its fields and the tick's timer (`beating`)
    rewrites them with a fresh `at`, one write at a time under the lock."""

    def __init__(self, config: HostConfigSpec) -> None:
        self.lock = threading.Lock()
        self.config, self.fields = config, cast(dict[str, Any], {})

    def write(self, config: HostConfigSpec, fields: dict[str, Any]) -> None:
        with self.lock:
            self.config, self.fields = config, fields
            record(config, fields)

    def refresh(self) -> None:
        with self.lock:
            record(self.config, self.fields)


@contextmanager
def beating(written: ServeRecord, seconds: float) -> Generator[None]:
    """Refresh `written` every `seconds` while the block runs, so liveness never depends on how long
    a tick takes; the record's `tick_started_at` and TICK_DEADLINE_SECONDS judge a stuck one."""
    done = threading.Event()

    def beat() -> None:
        while not done.wait(seconds):
            written.refresh()

    timer = threading.Thread(target=beat, name="praxis-serve-record", daemon=True)
    timer.start()
    try:
        yield
    finally:
        done.set()
        timer.join()


def slot_record(config: HostConfigSpec, *, slot: int, lane: str, serve: int, pid: int, passed: bool,
                now: float, release: str | None = None) -> None:
    """Logical slot `slot`'s record, `workers/<slot>.json`, written by its worker process `pid`
    (child of serve `serve`) when its loop starts, when it takes a reload, and after every pass.
    `passed_at` is the slot's last completed pass in this serve generation: a replacement process
    inherits it and never resets it, so restarting a failing worker cannot look like progress.
    `release` is the configuration file its passes run from (`in_use`)."""
    path = worker_records(config) / f"{slot}.json"
    prior: dict[str, Any] = {}
    with suppress(OSError, ValueError):
        prior = json.loads(path.read_text())
    same = prior.get("serve") == serve and prior.get("lane") == lane
    write(path, json.dumps({"slot": slot, "lane": lane, "serve": serve, "pid": pid, "release": release,
                            "passed_at": now if passed else prior.get("passed_at") if same else None},
                           sort_keys=True))


@dataclass
class Slot:
    """One worker slot's configuration file and lane, which change only at a claim boundary
    (`claim`): never while a pass, and so a step, is in hand."""
    config: HostConfigSpec
    index: int
    serve: int
    path: Path
    lane: str

    def take(self) -> bool:
        """Take what this slot's own serve (`serve`) now runs: the configuration file serve took on
        a reload, loaded again as at startup (one it cannot load is refused and kept from), and the
        lane serve now gives this slot index. Whether anything changed; an unreadable record, or
        one another serve wrote, changes nothing."""
        try:
            written = json.loads(serve_record(self.config).read_text())
            if written.get("pid") != self.serve:
                return False
            release = written["release"]
            lanes = {int(entry["slot"]): str(entry["lane"]) for entry in written.get("workers", [])}
        except (OSError, ValueError, KeyError, TypeError):
            return False
        path = Path(release) if isinstance(release, str) and release else self.path
        if path != self.path:
            try:
                _ = load(path)
            except (OSError, ValueError) as invalid:
                log(f"praxis-reload:{self.index}", "refused", failure_summary(invalid), "praxis-" + self.lane)
                path = self.path
        lane = lanes.get(self.index, self.lane)
        if (path, lane) == (self.path, self.lane):
            return False
        log(f"praxis-reload:{self.index}", "reloaded", json.dumps(
            {"slot": self.index, "release": str(path), "lane": lane, "was": self.lane}), "praxis-" + lane)
        self.path, self.lane = path, lane
        return True

    def claim(self, run: Callable[[Path, str], str | tuple[str, float]]) -> str | tuple[str, float]:
        """One claim pass, run with the file and lane taken at its start."""
        if self.take():
            slot_record(self.config, slot=self.index, lane=self.lane, serve=self.serve, pid=os.getpid(),
                        passed=False, now=time.time(), release=str(self.path))
        return run(self.path, self.lane)


def running(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def prune(config: HostConfigSpec, slots: Iterable[int]) -> None:
    """Drop the records of logical slots the configuration no longer has, once their worker has
    exited: a slot configured away by a reload finishes its item in hand first (`in_use`)."""
    keep = {str(slot) for slot in slots}
    for entry in worker_records(config).glob("*.json"):
        if entry.stem not in keep:
            with suppress(OSError, ValueError, AttributeError):
                if running(json.loads(entry.read_text()).get("pid")):
                    continue
            entry.unlink(missing_ok=True)


def in_use(config: HostConfigSpec) -> set[Path]:
    """The release directories whose configuration a running worker process reads: serve's file
    and each running slot's. After a reload a slot runs its item in hand from the file it started
    with, so a deploy prunes none of these (`praxis in-use`, the shared deployer's `deploy.reload.in_use`).
    A record that exists but cannot be read raises: a partial list would let prune remove a release
    a slot still reads, and the deployer prunes nothing when this fails. A record removed while it
    is read was a stopped process's."""
    files: list[str] = []
    for path in (serve_record(config), *sorted(worker_records(config).glob("*.json"))):
        try:
            written = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as unreadable:
            raise ValueError(f"{path.name}: unreadable record") from unreadable
        if not isinstance(written, dict):
            raise ValueError(f"{path.name}: unreadable record")  # noqa: TRY004 - one refusal for both
        record = cast(dict[str, Any], written)
        if running(record.get("pid")):
            release = record.get("release")
            if not isinstance(release, str) or not release:  # a running process whose file is unknown
                raise ValueError(f"{path.name}: a running process names no release")
            files.append(release)
    # `<release>/config/<file>`: the release is two levels up.
    return {Path(file).parent.parent for file in files}


def fresh(at: object, now: float, limit: float) -> bool:
    """A record time is fresh when it is at most `limit` old. One up to FRESH_SECONDS ahead of the
    reading clock is fresh too (written after the reader took `now`, or across a small clock step);
    one further ahead is unknown, and unknown is never fresh."""
    return isinstance(at, (int, float)) and -FRESH_SECONDS <= now - at <= limit


def slot_view(config: HostConfigSpec, slot: dict[str, Any], serve: int, now: float,
              window: float) -> dict[str, Any]:
    """One configured slot judged for serve generation `serve`: `started` (its worker of this
    generation runs) and `passed` (it completed a pass of this lane inside the window). A record of
    another generation is no record. One of this generation on another lane is a slot a reload moved
    while it finished its item in hand (`Slot.take` moves it at its next claim): it is started, so a
    deploy's readiness never rolls back a reload serve took, but its passes are not this lane's
    (`lane_pending` names the lane it still runs)."""
    entry: dict[str, Any] = {}
    with suppress(OSError, ValueError):
        entry = json.loads((worker_records(config) / f"{slot['slot']}.json").read_text())
    if entry.get("serve") != serve:
        entry = {}
    pending = entry.get("lane") if entry and entry.get("lane") != slot["lane"] else None
    passed_at = None if pending else entry.get("passed_at")
    return {**slot, "pid": entry.get("pid"), "passed_at": passed_at, "started": running(entry.get("pid")),
            "passed": fresh(passed_at, now, window), "lane_pending": pending}


def age(at: object, now: float) -> str:
    return f"{now - at:.0f}s ago" if isinstance(at, (int, float)) else "never"


def overdue(written: Mapping[str, Any], now: float) -> bool:
    """Whether the tick in hand has run past TICK_DEADLINE_SECONDS: stuck, however fresh `at` is."""
    started = written.get("tick_started_at")
    return isinstance(started, (int, float)) and now - started > TICK_DEADLINE_SECONDS


def stale_loop(written: Mapping[str, Any], pid: int, now: float) -> str:
    """Why `live` is false: the serve process is gone, its tick is past its deadline, or its record
    is older than FRESH_SECONDS."""
    if not running(pid):
        return f"serve process {pid} is not running"
    if overdue(written, now):
        return (f"tick started {age(written['tick_started_at'], now)}, past its deadline of "
                f"{TICK_DEADLINE_SECONDS:.0f}s")
    return f"serve record written {age(written['at'], now)}, older than {FRESH_SECONDS:.0f}s"


def intake_age(progress_at: object, now: float, written: Mapping[str, Any]) -> str:
    """Why `progress` is false, from the serve record's own `progress_at` and `failed_ticks`."""
    ticks = written.get("failed_ticks", 0)
    if not isinstance(progress_at, (int, float)):
        return f"no successful intake tick in this serve generation ({ticks} failed)"
    return f"last successful intake tick {age(progress_at, now)} ({ticks} failed since)"


def idle(slots: Sequence[Mapping[str, Any]], field: str, now: float, window: float = 0.0) -> str:
    """Each slot view whose `field` is false, with its fact: no running worker of this generation,
    or no completed pass within the window (and when its last one was)."""
    def why(slot: Mapping[str, Any]) -> str:
        name = f"slot {slot['lane']}-{slot['slot']}"
        if field == "started":
            return f"{name} has no running worker of this serve generation"
        last = "" if slot["passed_at"] is None else f" (last {age(slot['passed_at'], now)})"
        return f"{name} has no completed pass within {window:.0f}s{last}"
    return "; ".join(why(slot) for slot in slots if not slot[field])


def health(config: HostConfigSpec, now: float | None = None, *, ready: bool = False) -> dict[str, Any]:
    """Whether the service works, from its records alone, judged for one serve generation, `pid`
    (the process that wrote the serve record; it must still run, and `progress_at` is that run's own).

    Progress (default; the paging signal): `live` (the serve loop ran within FRESH_SECONDS and no
    tick has run past TICK_DEADLINE_SECONDS),
    `progress` (an intake tick succeeded within PROGRESS_SECONDS) and `passed` (every configured
    slot completed a pass within a tick plus a lease, owed only while `awake`: `asleep`, serve rests
    (`quiet_since`) and wakes no slot, so its live loop and quiet checks are the progress) and
    `drained` (no gate run record has waited in the spool longer than that window); `state` names
    which. A started worker never counts, so restart churn of a slot, or of serve itself, stops the
    heartbeat. Readiness (`ready`, deploy only):
    `live` and `started` (every configured slot has a running worker of this generation), so a
    fresh install deploys before its first pass. Both modes also need `credential_helpers` empty: no
    routed checkout whose Git credential helper serve found unrunnable (`heal_helpers`). Unreadable
    is unknown, and unknown is never healthy. `version` is this process's installed `praxis-sweep`
    (`praxis.__version__`, `0+unknown` when unreadable): run from a release, the version it runs.
    `reason` names each failing part this mode judges with its fact, from the records and slot
    views alone, joined by `; ` (None when healthy), so the beat's line says why it sent nothing."""
    now = time.time() if now is None else now
    mode = "ready" if ready else "progress"
    try:
        written = json.loads(serve_record(config).read_text())
        pid = int(written["pid"])
        live = fresh(float(written["at"]), now, FRESH_SECONDS) and running(pid) and not overdue(written, now)
        progress_at = written.get("progress_at")
        configured = list(written.get("workers", []))
        refused = dict(written["credential_helpers"])
    except (OSError, ValueError, KeyError, TypeError):
        return {"mode": mode, "healthy": False, "pid": None, "release": None, "live": False,
                "progress": False, "started": False, "passed": False, "drained": False, "slots": [],
                "credential_helpers": None, "reason": "no readable serve record"}
    progress = fresh(progress_at, now, PROGRESS_SECONDS)
    window = TICK_SECONDS + config["runner"]["lease_seconds"] + FRESH_SECONDS
    # Asleep (`Watch`: serve rests and wakes no slot), no slot passes, so none is owed one.
    state = "asleep" if isinstance(quiet := written.get("quiet_since"), (int, float)) else "awake"
    since = quiet if state == "asleep" else written.get("awake_since")
    slots = [slot_view(config, slot, pid, now, window) for slot in configured]
    started = all(slot["started"] for slot in slots)
    passed = state == "asleep" or all(slot["passed"] for slot in slots)
    # Stranded telemetry: every pass that ran the gate, and every claim, drains the spool, and a
    # passing slot passes within `window`, so a file older than it is one no drain stored.
    backlog = sandbox.backlog(Path(config["state_root"]) / GATE_RUNS, now)
    drained = backlog.oldest_seconds is None or backlog.oldest_seconds <= window
    # A checkout whose helper cannot run fails every push (2026-12-22): red in both modes, so a
    # deploy rolls back and the heartbeat stops, naming the repository.
    working = live and started if ready else live and progress and passed and drained
    # One reason for the journal: each failing part this mode judges, with its fact.
    failing = [] if live else ["live false: " + stale_loop(written, pid, now)]
    if ready and (not_started := idle(slots, "started", now)):
        failing.append(f"started false: {not_started}")
    if not ready and not progress:
        failing.append(f"progress false: {intake_age(progress_at, now, written)}")
    if not ready and not passed and (not_passed := idle(slots, "passed", now, window)):
        failing.append(f"passed false: {not_passed}")
    if not ready and not drained:
        failing.append(f"drained false: oldest gate-run spool file {backlog.oldest_seconds or 0:.0f}s old")
    if refused:
        named = (f"{repo}: {why}" for repo, why in sorted(refused.items()))
        failing.append("credential_helpers: " + "; ".join(named))
    return {"mode": mode, "healthy": working and not refused, "reason": "; ".join(failing) or None,
            "credential_helpers": refused, "version": praxis.__version__,
            "pid": pid, "release": written.get("release"), "reload": written.get("reload"), "state": state,
            "since": since if isinstance(since, (int, float)) else None, "live": live, "progress": progress,
            "started": started, "passed": passed,
            "slots": slots, "progress_at": progress_at, "failed_ticks": written.get("failed_ticks", 0),
            "drained": drained, "spool_files": backlog.files,
            "oldest_spool_age_seconds": backlog.oldest_seconds}


#: The state file under `heartbeat_destination` the console reads (it never reads the ledger).
STATE_FILE = "praxis/state.json"
#: The state file write's connect and read timeouts, one attempt: well inside the beat unit's
#: deadline, so a stalled upload, made after the metric, never costs a heartbeat.
STATE_WRITE_SECONDS = 5


def state_file(state: Mapping[str, Any], now: float) -> bytes:
    """Pure. The state file's body from a `health` answer: awake or asleep since when, healthy, the
    failing checks, the serve release and when it was written. Nothing health does not already say."""
    def iso(at: object) -> str | None:
        return datetime.fromtimestamp(at, UTC).isoformat() if isinstance(at, (int, float)) else None

    return json.dumps({"state": state.get("state"), "since": iso(state.get("since")),
                       "healthy": bool(state["healthy"]), "reason": state.get("reason"),
                       "release": state.get("release"), "at": iso(now)}, sort_keys=True).encode()


def beat(config: HostConfigSpec, cloudwatch: object | None = None,
         now: float | None = None, *, write: Callable[[str, bytes], None] | None = None) -> dict[str, Any]:
    """Publish the heartbeat, the one paging signal; no database is touched. It is sent only while
    the service is healthy (`health`), so its missing-data alarm pages for every way the host stops
    working: a dead or stuck loop, failing intake, gate run records stranded in the spool, or a slot
    with no completed pass while awake, however often its worker or serve restarts. `health` names
    which. Every beat, healthy or not, then writes the state file (`STATE_FILE`) the console reads,
    bounded by `STATE_WRITE_SECONDS`; a failed write is logged, after the heartbeat was sent."""
    now = time.time() if now is None else now
    state = health(config, now)
    if state["healthy"]:
        metric = config["heartbeat_metric"]
        client: Any = aws("cloudwatch", config["region"]) if cloudwatch is None else cloudwatch
        client.put_metric_data(Namespace=metric["namespace"],
                               MetricData=[{"MetricName": metric["name"], "Value": 1, "Unit": "Count"}])
    url = config["heartbeat_destination"].rstrip("/") + "/" + STATE_FILE
    try:
        if write is None:
            write = S3(config["region"], aws("s3", config["region"], timeout=STATE_WRITE_SECONDS)).write
        write(url, state_file(state, now))
    except Exception as exc:  # noqa: BLE001 - the console's file is not the paging signal.
        log("praxis-beat", "state_file", f"error: {failure_summary(exc)}", "praxis-serve")
    return {"outcome": "ok" if state["healthy"] else "unhealthy", **state}


def protection_refusals(config: HostConfigSpec) -> list[str]:
    """Probe each route that lands, using the same repository App grant as the landing step. A
    `review_only` route never lands, so its branch protection is not a landing precondition."""
    refused: list[str] = []
    for repo, route in sorted(config["routes"].items()):
        if route.get("review_only"):
            continue
        branch = route.get("target", "main")
        try:
            transport = github.http_transport(token(config, PUSH_MODE, repo),
                                              api=config.get("github_api", github.API))
            if not github.required_checks(transport, repo=repo, branch=branch):
                refused.append(f"protection {repo}/{branch}: no required status checks")
        except Exception as exc:  # noqa: BLE001 - credential and API failures both refuse startup.
            refused.append(f"protection {repo}/{branch}: {failure_summary(exc)}")
    return refused


def programs(document: Mapping[str, Any]) -> dict[str, Path]:
    """Every agent program a listed model runs (the first word of each of its `*_argv`): the CLIs
    another installer puts on the host, such as a pinned agent CLI."""
    rows: dict[str, Any] = document.get("models") or {}
    listed = {*document.get("draft", []), *document.get("review", [])}
    return {f"model {name}.{key}": Path(str(cast(list[object], argv)[0]))
            for name, row in sorted(rows.items()) if name in listed
            for key, argv in sorted(row.items()) if key.endswith("_argv") and isinstance(argv, list) and argv}


def active(unit: str) -> bool:
    ran = subprocess.run(["systemctl", "is-active", "--quiet", unit], check=False, timeout=30)
    return ran.returncode == 0


def qualify(config: HostConfigSpec, path: Path, *,
            is_active: Callable[[str], bool] = active) -> dict[str, Any]:
    """Whether this installation can run, without a model call or a database write: the
    configuration validates and every rendered hook dispatches; the running release's tools and
    the host interfaces are usable (each program an executable regular file, the router
    registry a file, each declared service active, and, when a route runs `tests`, bubblewrap able
    to create its namespaces as this identity); every routed checkout is a Git work tree with the
    configured commit identity; and the red-line policy for each routed target reads at its base.
    Programs are checked with access(2) as the identity running this command, so the deploy runs it
    as the worker."""
    check(path)
    rendered = hooks(config, hook(path))
    missing = [f"hook {where}" for where, argv in sorted(rendered.items())
               if not dispatches(argv[len(hook(path)):])]
    interfaces = config["interfaces"]
    tools, router = release_tools()
    executables = {"router_command": Path(router[0]),
                   # The release ships it beside its interpreter; activated, that is `current`'s PATH.
                   "credential_helper": Path(sys.executable).parent / CREDENTIAL_PROGRAM,
                   **{f"measure_tools.{name}": tool for name, tool in tools.items()},
                   **programs(config["runner"])}
    # A bare program name is found on PATH (which itself requires an executable); any other path
    # must be a regular file this identity may execute: present but unusable is not installed.
    missing += sorted(name for name, need in executables.items()
                      if not (shutil.which(str(need)) if len(need.parts) == 1
                              else need.is_file() and os.access(need, os.X_OK)))
    if not Path(interfaces["router_registry"]).is_file():
        missing.append("router_registry")
    for repo in config["routes"]:  # the identity `checkout` established, re-read as the worker
        try:
            adapters.verify_checkout(checkout_path(config, repo), checkout_url(repo),
                                     identity=config["commit_identity"])
        except Refusal as exc:
            missing.append(f"checkout {repo}: {exc}")
    missing += [f"service {unit}" for unit in interfaces.get("services", []) if not is_active(unit)]
    # A route's `tests` step runs draft code only under bubblewrap, a system package: proven here.
    if any("tests" in route.get("gate", {}).get("steps", []) for route in config["routes"].values()) and (
            why := sandbox_refusal()):
        missing.append(f"sandbox: {why}")
    if not missing:
        for repo in config["routes"]:
            try:
                branch_policy(config, repo)
            except policy.Unavailable as exc:
                missing.append(f"landing: {repo}: {exc}")
    if not missing:
        missing.extend(protection_refusals(config))
    return {"qualified": not missing, "missing": missing}


def serve(path: Path, *, spawn: Callable[[int, str], subprocess.Popen[bytes]] | None = None) -> int:
    """The always-on service: start each configured slot within the memory its cgroup allows,
    restart one that exits, run the tick on its grid, pass between ticks while work is in flight
    (`pass_seconds`) and beat each minute. SIGTERM stops every slot
    after its item in hand, beating while they drain. Its record names the configuration file this
    process started from, resolved through any link once (`release`), so a deployer can tell an
    older process still running from the release it linked since.

    It reads only that resolved file, never the link again: a deploy relinks `current` before it
    restarts the worker, and a loop that re-read the link loaded the next release's configuration,
    which this release may refuse. Whatever ends the loop, a stop or a raise, the slots drain
    before serve exits (`drain`): under `KillMode=mixed` systemd kills every process left the
    moment serve's own exits, so an exit before the drain kills each slot's item in hand
    (2026-12-24: a deploy's stop killed seven claimed items' slots in the same second). Before any
    slot starts, every claim whose holding process is gone is released (`Ledger.release_orphans`),
    so an item a killed generation held never waits for its lease.

    SIGHUP (`systemctl reload`, the unit's `ExecReload`) is the one exception to reading only that
    file: at the top of the next loop serve resolves the link it was started with again and takes
    that file only when `reload_plan` finds only reloadable keys changed, keeping its file
    otherwise; the decision is logged once and kept in the record (`reload`). Each slot takes the
    new file, and the lane its slot index now has, at its own next claim boundary (`Slot`), so no
    step in hand ever sees a change; every running slot is woken to reach that boundary, and a slot
    the configuration no longer has is stopped after its item in hand."""
    link = path
    release = os.path.realpath(path)
    path = Path(release)
    config = load(path)
    if refused := protection_refusals(config):
        log("praxis-startup", "protection", json.dumps(refused), "praxis-serve")
        raise Refusal("; ".join(refused))
    os.environ[DSN_ENV] = dsn(config)
    try:
        released = Ledger(dsn(config)).release_orphans()
        said = f"released {len(released)}" + (": " + ", ".join(released) if released else "")
    except Exception as exc:  # noqa: BLE001 - every slot's pass releases them too; never blocks a start.
        said = "error: " + failure_summary(exc)
    log("praxis-startup", "release_orphans", said, "praxis-serve")
    # Before the first record, so the `health --ready` a deploy judges this generation by has
    # already seen every checkout's helper rewritten and resolved on this unit's PATH.
    helpers = heal_helpers(config)

    def slot(index: int, lane: str) -> subprocess.Popen[bytes]:
        return subprocess.Popen([*hook(path), "work", "--lane", lane, "--slot", str(index)])

    start = spawn or slot
    processes: dict[int, subprocess.Popen[bytes]] = {}
    started: dict[int, float] = {}
    last_tick, outcome = -1.0, "not run"
    interval: float | None = None
    next_pass: float | None = None
    watch = Watch()
    awake_since = time.time()  # when serve last woke: its start, or the end of its last rest
    measured_day: date | None = None  # the sweep day the last `metrics` step measured
    progress_at: float | None = None
    failed_ticks = 0
    workers: list[dict[str, Any]] = []
    written = ServeRecord(config)
    last_reload: dict[str, Any] | None = None
    retired: set[int] = set()  # the pids asked to stop because their slot was configured away

    def snapshot(config: HostConfigSpec, lanes: dict[int, str], held: object,
                 tick_started_at: float | None = None) -> None:
        """This generation's serve record, as the loop stands now."""
        prune(config, lanes)
        written.write(config, {"release": release, "slots": len(lanes), "workers": workers,
                               "alive": sum(process.poll() is None for process in processes.values()),
                               "held": held, "tick": int(last_tick), "tick_outcome": outcome,
                               "tick_started_at": tick_started_at, "progress_at": progress_at,
                               "failed_ticks": failed_ticks, "draining": False, "next_pass_at": next_pass,
                               "pass_seconds": interval, "quiet_since": watch.since,
                               "state": "awake" if watch.since is None else "asleep",
                               "awake_since": awake_since,
                               "credential_helpers": helpers, "reload": last_reload})

    try:
        while not STOP.is_set():
            woken: list[subprocess.Popen[bytes]] = []
            if RELOAD.is_set():
                RELOAD.clear()
                adopted, last_reload = reloaded(link, path)
                log(f"praxis-reload:{int(time.time())}", last_reload["outcome"],
                    json.dumps(last_reload, sort_keys=True), "praxis-serve")
                # Only slots already running are woken: one started below may not yet have its
                # SIGUSR1 handler, and it starts from the new file anyway.
                woken = [process for process in processes.values()
                         if process.poll() is None and process.pid not in retired] if adopted != path else []
                path, release = adopted, str(adopted)
            config = load(path)
            document = json.loads(publish(config, path).read_text())
            lanes = dict(enumerate(configured_slots(document.get("slots", {}),
                                                    max_per_lane=MAX_SLOTS_PER_LANE)))
            for index, process in processes.items():
                if index not in lanes and process.poll() is None and process.pid not in retired:
                    process.send_signal(signal.SIGTERM)  # after its item in hand, as `drain` asks
                    retired.add(process.pid)
            held = start_workers(lanes, processes, started, size_mib=document.get("slot_memory_mib"),
                                 room_bytes=memory_room(), restart_after_seconds=RESTART_SECONDS,
                                 spawn=start)
            workers = [{"slot": index, "lane": lane} for index, lane in lanes.items()]  # draining keeps them
            # Before the tick, so this generation is live the moment its workers start: a deploy's
            # `health --ready` never waits on intake (2026-12-22: a first tick of two minutes and more
            # left the previous generation's record in place past the health window, twice).
            snapshot(config, lanes, held)
            for process in woken:  # each takes the new file at its next claim boundary (`Slot`)
                if process.poll() is None and process.pid not in retired:
                    process.send_signal(signal.SIGUSR1)
            now = time.time()
            full = (grid := now // TICK_SECONDS) > last_tick
            if full or (next_pass is not None and now >= next_pass):
                if full:
                    helpers = heal_helpers(config)
                snapshot(config, lanes, held, tick_started_at=time.time())
                day = SweepCalendar(**document["sweep_day"]).day(datetime.fromtimestamp(now, UTC))
                # At rest, GitHub alone is asked whether anything changed; only a change (or an idle
                # tick with a listed issue intake may act on by time) reaches the ledger.
                resting = (watch.since is not None and not (full and watch.busy(config))
                           and watch.unchanged(config))
                # A change that ends a rest wakes only the slots it gives work (`wake_workers`).
                woke = not resting and watch.since is not None
                if woke:
                    watch.since, awake_since = None, time.time()
                try:
                    # Intake's own failure is a report, not a raise (`tick`): it is what fails the tick.
                    with beating(written, LOOP_SECONDS):
                        report = tick(config, document, processes, lanes, steps=full, watch=watch,
                                      every=full and not woke,
                                      resting=None if not resting else
                                      RESTING_STEPS | {"metrics"} if day != measured_day else RESTING_STEPS)
                    if full:
                        measured_day = day
                    outcome = (f"quiet since {watch.since:.0f}: ready listing and waiting pull requests"
                               " unchanged; ledger untouched" if resting else f"{report['outcome']}")
                    outcome += ": " + json.dumps(report, sort_keys=True)
                except Exception as exc:
                    trace = masked("".join(traceback.format_exception(exc)))
                    logging.getLogger(__name__).exception(
                        "Serve tick %d failed\n%s", int(grid), trace, exc_info=False,
                    )
                    report, outcome = {"outcome": "error"}, "error: " + failure_summary(exc)
                if report["outcome"] == "ok":
                    progress_at, failed_ticks = time.time(), 0
                else:
                    failed_ticks += 1
                if resting or (at_rest(report) and watch.listing is not None):
                    watch.since = watch.since or time.time()
                    interval = resting_seconds(config, len(watch.pulls), interval)
                else:
                    interval = pass_seconds(config, report, interval)
                next_pass = None if interval is None else time.time() + interval
                log(f"praxis-tick:{int(grid)}" if full else f"praxis-pass:{int(now)}", "intake",
                    f"{outcome}; next pass in {'tick' if interval is None else f'{interval:.0f}s'}",
                    "praxis-serve")
                if full:
                    last_tick = grid
                snapshot(config, lanes, held)
            STOP.wait(LOOP_SECONDS)
    finally:
        # Every exit drains, a raise included: the raise propagates once no slot is left.
        drain(processes, lambda alive: written.write(config, {
            "release": release, "workers": workers, "alive": alive, "progress_at": progress_at,
            "failed_ticks": failed_ticks, "draining": True, "credential_helpers": helpers,
            "reload": last_reload}))
    return 0


def drain(processes: Mapping[int, subprocess.Popen[bytes]], beat: Callable[[int], None]) -> None:
    """Ask every running slot to stop after its item in hand (SIGTERM), then wait until none runs,
    calling `beat` with how many still run each loop, so a long item in hand never reads as a dead
    service. The one way serve stops its slots."""
    for process in processes.values():
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
    while alive := sum(process.poll() is None for process in processes.values()):
        beat(alive)
        time.sleep(LOOP_SECONDS)


#: The unclaimable report's bound, so an operator can paste it whole (`unclaimable`).
REPORT_CHARS = 24_000


def stop_reason(row: Mapping[str, Any]) -> str:
    """Prefer the recorded code; legacy withdrawals have no failure code."""
    return row.get("code") or ("withdrawn" if row["stage"] == "withdrawn" else reasons.code(row["reason"]))


def report_groups(found: Mapping[str, list[dict[str, Any]]], key: str, limit: int) -> dict[str, Any]:
    """Count each reason's stages and targets, bounding its issue list."""
    return {why: {"count": len(listed_rows),
                  "stages": dict(Counter(str(r["stage"]) for r in listed_rows)),
                  "repos": dict(Counter(str(r["target"]) for r in listed_rows)),
                  "issues": [r["issue"] if r["repo"] == key else f"{r['repo']}#{r['issue']}"
                             for r in listed_rows][:limit],
                  "more": max(0, len(listed_rows) - limit)}
            for why, listed_rows in sorted(found.items())}


def unclaimable(config: HostConfigSpec, path: Path) -> dict[str, Any]:
    """Read only: every unleased ready or needs_fix row a claim would retire (`run.Admission`, the
    rule each claim applies) or never take (a former tracker's), counted by why, ledger stage and
    target repository, plus stopped and withdrawn rows by reason code, with their issue numbers,
    in under REPORT_CHARS characters. The ledger uses read-only transactions
    (`Ledger.claimable_rows`, `Ledger.stopped_rows`); the tracker through its one ready
    listing, then one read per row not in it, with the tracker token intake already uses. An
    adopted pull request is the operator's route, never re-read."""
    key = issue_spec.tracker_key(config["tracker"])
    rows = Ledger(dsn(config)).claimable_rows(key)
    stopped_rows = Ledger(dsn(config)).stopped_rows()
    stopped: dict[str, list[dict[str, Any]]] = {}
    for row in stopped_rows:
        stopped.setdefault(stop_reason(row), []).append(row)
    routes: dict[str, object] = runtime(config, hook(path))["native"]["routes"]
    transport = tracker_transport(config)
    listed = {issue["number"]: issue for issue in github.issues_with_label(
        transport, config["tracker"], config["intake"]["ready_label"])}

    def read(number: int) -> dict[str, Any]:
        return listed.get(number) or github.read_issue(transport, config["tracker"], number)

    admission = Admission(tracker=config["tracker"], ready_label=config["intake"]["ready_label"],
                          routable=frozenset(repo for repo, route in routes.items()
                                             if issue_spec.draft_route(route)), read_issue=read)
    found: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["adopted"]:
            continue
        if row["other_tracker"]:
            why = "other_tracker"
        else:
            try:
                refused = admission.refusal(int(row["issue"]), str(row["target"]))
            except Exception:  # noqa: BLE001 - an unread issue is reported, never guessed.
                why = "unreadable"
            else:
                if refused is None:
                    continue
                why = refused[1] if refused[0] == "issue_not_ready" else refused[0]
        found.setdefault(why, []).append(row)

    def report(limit: int) -> dict[str, Any]:
        return {"tracker": key, "rows": len(rows), "unclaimable": sum(len(v) for v in found.values()),
                "reasons": report_groups(found, key, limit),
                "stopped": {"rows": len(stopped_rows), "reasons": report_groups(stopped, key, limit)}}

    limit = max((len(v) for v in (*found.values(), *stopped.values())), default=0)
    while len(json.dumps(report(limit), sort_keys=True)) >= REPORT_CHARS and limit:
        limit //= 2
    return report(limit)


def cycle(path: Path, lane: str) -> str | tuple[str, float]:
    """One claim pass on `lane` through the runner, with the configuration re-read; its outcome
    from the pass's typed report (`records.CycleReport`), with GitHub's retry time when it named one."""
    config = load(path)
    report = Path(config["state_root"]) / REPORTS / f"{lane}-{os.getpid()}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    runtime_path = publish(config, path, pass_runtime(config, lane))
    if not drafts(json.loads(runtime_path.read_text()), lane):
        return "disabled"
    run_with_landing(lambda _document: bind(config),
                     ["--config", str(runtime_path), "--lane", lane, "--result-file", str(report)])
    answer = CycleReport.model_validate_json(report.read_text())
    return answer.result if answer.retry_at is None else (answer.result, answer.retry_at)


def work_slot(path: Path, lane: str, slot: int) -> int:
    """One slot: claim passes until SIGTERM, resting until SIGUSR1 (serve's wake, `wake_workers`)
    whenever the queue gave it nothing."""
    config = load(path)
    os.environ[DSN_ENV] = dsn(config)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: (STOP.set(), WAKE.set()))
    signal.signal(signal.SIGUSR1, lambda _signum, _frame: WAKE.set())
    serve_pid, pid = os.getppid(), os.getpid()
    held = Slot(config, slot, serve_pid, path, lane)
    slot_record(config, slot=slot, lane=lane, serve=serve_pid, pid=pid, passed=False, now=time.time(),
                release=str(path))

    def passed(outcome: str, fields: dict[str, object]) -> None:
        slot_record(config, slot=slot, lane=held.lane, serve=serve_pid, pid=pid, passed=outcome != "error",
                    now=time.time(), release=str(held.path))
        log(f"praxis-work:{held.lane}:{os.getpid()}", "pass",
            outcome + (f": {fields['error']}" if fields else ""), "praxis-" + held.lane)

    work(lambda: held.claim(cycle), lane=lane, stop=STOP.is_set, clear=WAKE.clear, log=passed, wait=WAKE.wait)
    return 0


def checkout(config: HostConfigSpec, path: Path) -> dict[str, Any]:
    """Provision or verify every routed repository's checkout. One that fails is reported and
    left untargeted (intake counts its issues as unreadable); only when none succeeds is it refused."""
    publish(config, path)
    helper = credential_helper(config)
    done: dict[str, str] = {}
    failed: dict[str, str] = {}
    for repo, route in config["routes"].items():
        try:
            done[repo] = str(adapters.checkout(checkout_url(repo), checkout_path(config, repo),
                                               base=route.get("base", "main"), helper=helper,
                                               identity=config["commit_identity"]))
        except Exception as exc:  # noqa: BLE001 - reported by type; the next run retries.
            failed[repo] = failure_summary(exc)
    if not done:
        raise Refusal("no routed repository could be provisioned")
    return {"checkouts": done, "failed": failed}


def command_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="praxis", description=__doc__)
    parser.add_argument("--config", type=Path, default=os.environ.get(CONFIG_ENV),
                        help=f"host configuration (default: ${CONFIG_ENV})")
    steps = parser.add_subparsers(dest="step", required=True)
    config_step = steps.add_parser("config", help="validate, render or describe the host configuration")
    config_step.add_argument("action", choices=("check", "render", "schema"))
    issues = steps.add_parser("issue", help="check an issue before it is filed, or write its form"
                              ).add_subparsers(dest="action", required=True)
    check_step = issues.add_parser("check", help="whether intake would admit an issue with this text")
    check_step.add_argument("body", type=Path, help="the issue's text, or - for standard input")
    check_step.add_argument("--title", default="")
    check_step.add_argument("--label", action="append", default=[], help="a label it will carry; repeatable")
    issues.add_parser("form", help="print GitHub's issue form for this configuration").add_argument(
        "--check", type=Path, help="compare this file with the form instead; exit 1 when they differ")
    steps.add_parser("serve", help="the always-on service: worker slots, the intake tick and the beat")
    work_step = steps.add_parser("work", help="one worker slot (started by serve)")
    work_step.add_argument("--lane", required=True)
    work_step.add_argument("--slot", type=int, required=True)
    steps.add_parser("checkout", help="provision or verify every routed repository's checkout")
    steps.add_parser("beat", help="publish the heartbeat while every slot is progressing")
    steps.add_parser("health", help="whether every slot is progressing (read only)").add_argument(
        "--ready", action="store_true", help="deploy readiness: serve live and every slot started")
    steps.add_parser("qualify", help="check this release, without a database write")
    steps.add_parser("migrate", help="install this release's ledger schema (the deploy's last qualification)")
    steps.add_parser("reload-check", help="exit 0 when the worker running --running may take this "
                     "configuration by reload (`reload_plan`), else 1 with the reason").add_argument(
        "--running", type=Path, required=True, help="the configuration file the worker runs now")
    steps.add_parser("in-use", help="print the release directories running worker processes read, "
                     "one per line")
    steps.add_parser("unclaimable",
                     help="count rows a claim would retire, plus stopped and withdrawn rows "
                          "by reason code (read only)")
    steps.add_parser("deploy", help="bring this host to its configuration (the shared deployer), or with "
                     "--render write this release's systemd units").add_argument(
        "--render", type=Path, help="the directory to write the units to")
    for name, step in STEPS.items():
        if step.scope == "tick":
            continue
        hooked = steps.add_parser(name, help=step.help)
        for index, argument in enumerate(step.arguments):
            if argument.startswith("--"):
                hooked.add_argument(argument, required=True)
            elif index == 0 or not step.arguments[index - 1].startswith("--"):
                hooked.add_argument(f"argument{index}")
        for option, text in step.options:
            hooked.add_argument(option, action="append", default=[], help=text)
    return parser


def dispatches(argv: Sequence[str]) -> bool:
    """Whether a hook's arguments (after the `--config` prefix) name a registered step this command
    parses; qualification refuses a rendered hook that does not."""
    try:
        with redirect_stderr(io.StringIO()):
            args = command_parser().parse_args(["--config", "-", *argv])
    except SystemExit:
        return False
    return args.step in STEPS


def main(argv: Sequence[str] | None = None) -> int:
    parser = command_parser()
    args = parser.parse_args(argv)
    if args.step == "config" and args.action == "schema":
        sys.stdout.write(schema(SCHEMAS["host_config.schema.json"]))
        return 0
    if args.config is None:
        parser.error(f"--config or ${CONFIG_ENV} is required")
    path = Path(args.config)
    with suppress(OSError, ValueError):
        # One home for the region: every AWS client here and in each child reads it from this.
        region = load(path)["region"]
        os.environ["AWS_REGION"] = os.environ["AWS_DEFAULT_REGION"] = region
    if args.step == "issue" and args.action == "form":
        form = issue_spec.issue_template(tuple(records.drafted(load(path)["routes"])))
        if args.check is None:
            sys.stdout.write(form)
            return 0
        if args.check.is_file() and args.check.read_bytes() == form.encode():
            return 0
        print(f"{args.check} is not the current form; write it with `praxis issue form`", file=sys.stderr)
        return 1
    if args.step == "issue":
        try:
            body = sys.stdin.read() if str(args.body) == "-" else args.body.read_text(encoding="utf-8")
            result = issue_check(load(path), body, title=args.title, labels=args.label)
        except Exception as exc:  # noqa: BLE001 - no answer is not a refusal: it has its own status.
            print(json.dumps({"step": args.step, "error": failure_summary(exc)}), file=sys.stderr)
            return 2
        print(json.dumps(result, sort_keys=True))
        return 0 if result["accepted"] else 1
    if args.step == "deploy" and args.render is not None:
        return deploy.render(load(path), path, args.render)
    if args.step == "deploy":
        # The deploy unit's command, and the very command Praxis's own deployer's unit runs, so a
        # host whose systemd still has that unit loaded starts the shared deployer of this release.
        return host_deploy.main(["--config", str(path), "deploy"])
    if args.step == "reload-check":
        plan = reload_plan(args.running, path)
        print(json.dumps({"reloadable": plan.refusal is None, "keys": list(plan.changed),
                          "reason": plan.refusal}))
        return 0 if plan.refusal is None else 1
    if args.step == "in-use":
        try:
            using = in_use(load(path))
        except (OSError, ValueError) as unknown:  # a partial list is no answer: the deployer prunes nothing
            print(json.dumps({"step": args.step, "error": failure_summary(unknown)}), file=sys.stderr)
            return 1
        sys.stdout.write("".join(f"{release}\n" for release in sorted(using)))
        return 0
    if args.step == "serve":
        signal.signal(signal.SIGTERM, lambda _signum, _frame: STOP.set())
        signal.signal(signal.SIGHUP, lambda _signum, _frame: RELOAD.set())
        return serve(path)
    if args.step == "work":
        return work_slot(path, args.lane, args.slot)
    if args.step == "config":
        try:
            result = check(path) if args.action == "check" else runtime(load(path), hook(path))
        except (OSError, ValueError) as error:
            # A refusal names each failed field and rule, never the value (`records.refusal`).
            print(json.dumps({"valid": False, "error": str(error)}), file=sys.stderr)
            return 1
        if result.get("uncovered"):
            # Each combination no drafter, or no other-family reviewer where one is needed, takes.
            error = "uncovered combinations: " + "; ".join(result["uncovered"])
            print(json.dumps({"valid": False, "error": error}), file=sys.stderr)
            return 1
        print(json.dumps(result, sort_keys=True))
        return 0
    try:
        result: dict[str, Any]
        if args.step == "checkout":
            result = checkout(load(path), path)
        elif args.step == "beat":
            result = beat(load(path))
        elif args.step == "health":
            result = health(load(path), ready=args.ready)
        elif args.step == "unclaimable":
            result = unclaimable(load(path), path)
        elif args.step == "qualify":
            result = qualify(load(path), path)
            if not result["qualified"]:  # the structured line a deploy's failure keeps (system-ops#533)
                print(json.dumps({"step": "qualify", "outcome": "refused", "missing": result["missing"]},
                                 sort_keys=True), file=sys.stderr)
        elif args.step == "migrate":
            # The one step of a deploy that changes something outside the host, so the deploy section
            # lists it last and counts it in `qualify_changes`: a rehearsal leaves it out.
            config = load(path)
            Ledger(dsn(config)).install()
            result = {"migrated": True}
        else:
            result = STEPS[args.step].run(load(path), args)
            print(json.dumps(result, sort_keys=True))
            return STEPS[args.step].status(result)
    except Exception as exc:  # noqa: BLE001 - one masked summary; credential text never reaches a journal.
        print(json.dumps({"step": args.step, "error": failure_summary(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return int(result.get("healthy") is False or result.get("qualified") is False)


if __name__ == "__main__":
    sys.exit(main())
