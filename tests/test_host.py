"""The operator's host configuration: one file, every host path and hook derived from it."""
import io
import json
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from nousergon_lib.github_app import CredentialConfig

from praxis import host
from praxis.adapters import checkout
from praxis.process import PAUSES, Refusal, memory_room, work
from praxis.records import PUSH_PERMISSIONS, ROUTE_SETTINGS, Route, app_grants

#: Deployment-shaped values are generated per run, so no fixture reads as a real parameter or bucket.
FIXTURE = secrets.token_hex(4)
DSN_PARAMETER = f"/{FIXTURE}/ledger/dsn"
ROW = {"transport": "cli", "meter": "pace", "visibility": ["public"],
       "draft_argv": ["m"], "review_argv": ["m"]}
CONFIG: dict[str, object] = {
    "state_root": "/srv/praxis",
    "region": "test-region-1",
    "tracker": "example/tracker",
    "dsn_parameter": DSN_PARAMETER,
    "github_app": {"owner": "example", "ssm_prefix": f"/{FIXTURE}/app/"},
    "heartbeat_destination": f"s3://{FIXTURE}/heartbeat/",
    "heartbeat_metric": {"namespace": f"{FIXTURE}/Infra", "name": "praxis_heartbeat"},
    "intake": {"ready_label": "ready", "priority_labels": ["P0", "P1"], "stale_after_hours": 48},
    "interfaces": {"gate_toolchain": "/srv/toolchain/bin",
                   "measure_tools": {"ruff": "/srv/tools/ruff", "basedpyright": "/srv/tools/basedpyright",
                                     "python": "/srv/tools/python"},
                   "router_command": ["python", "-m", "router"]},
    "routes": {"example/app": {"public": True}, "example/ops": {"base": "develop"}},
    "excluded": {"example/trading": "propose-only"},
    "runner": {"command_timeout_seconds": 900, "lease_seconds": 3900,
               "sweep_day": {"timezone_name": "UTC", "start_hour": 0},
               "models": {"m": {**ROW, "family": "f", "draft": ["low"]}, "r": {**ROW, "family": "g"}},
               "draft": ["m"], "review": ["r"], "slots": {"m": 1}, "slot_memory_mib": 128},
    "adapters": {"timeout_seconds": 840},
}


def write(tmp_path: Path, config: dict[str, object]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_config_check_builds_the_runner_and_adapters_exactly_as_they_start(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A file that passes the check but that a worker refuses at start would fail on the host."""
    path = write(tmp_path, CONFIG)
    assert host.main(["--config", str(path), "config", "check"]) == 0
    assert json.loads(capsys.readouterr().out) == {"valid": True, "routes": 2, "lanes": ["m"]}
    native = host.runtime(host.load(path), ["praxis"])["native"]
    assert native["repositories"]["example/ops"] == "/srv/praxis/repos/ops"
    assert native["public_repos"] == ["example/app"] and native["timeout_seconds"] == 840
    runner = cast(dict[str, object], CONFIG["runner"])
    short = write(tmp_path, {**CONFIG, "runner": {**runner, "lease_seconds": 600}})
    assert host.main(["--config", str(short), "config", "check"]) == 1
    assert "lease must cover all four command timeouts" in capsys.readouterr().err


def test_a_route_step_kind_is_configurable_exactly_when_it_is_registered_with_its_implementation() -> None:
    """A route key that configures a step this command cannot run would qualify a host that fails
    mid-item; a registered route step the schema refused could never be configured."""
    route_keys = set(Route.__annotations__)
    assert route_keys - ROUTE_SETTINGS == {name for name, step in host.STEPS.items() if step.scope == "route"}


@pytest.mark.parametrize("step", ["gate", "queue", "box", "landing"])
def test_a_route_configuring_an_unregistered_step_is_refused(tmp_path: Path, step: str) -> None:
    with pytest.raises(ValueError, match=f"routes.example/app.{step}"):
        host.load(write(tmp_path, {**CONFIG, "routes": {"example/app": {step: True}, "example/ops": {}}}))


def close_item(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A found-done tracker item for the `close` step, against a fake tracker."""
    calls: list[str] = []

    def transport(method: str, route: str, body: object = None) -> object:
        calls.append(f"{method} {route}")
        return {"number": 7, "state": "closed"}

    monkeypatch.setattr(host, "tracker_transport", lambda _config: transport)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    request = {"repo": "tracker", "issue": 7, "comment": "done"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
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


def objects(monkeypatch: pytest.MonkeyPatch) -> Objects:
    """The one fake store every step of a test reads."""
    if not isinstance(host.S3, Objects):
        monkeypatch.setattr(host, "S3", Objects())
    return cast(Objects, host.S3)


def budget_item(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A budget read for the `budget` step: every configured reading is fetched from the store."""
    return objects(monkeypatch).reads


def alert_intake_item(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """An alert log and published registry for the `alert_intake` tick step, against a fake tracker."""
    store = objects(monkeypatch)
    store.objects[f"s3://{FIXTURE}/alerts/dt=2026-12-21/part-1"] = b""

    def transport(_method: str, _route: str, _body: object = None) -> object:
        return []

    monkeypatch.setattr(host, "tracker_transport", lambda _config: transport)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    return store.reads


#: One item per registered step kind; a newly registered kind fails the tests below until it has one.
ITEMS = {"close": close_item, "budget": budget_item, "alert_intake": alert_intake_item}


def test_an_item_runs_through_every_registered_step_by_its_rendered_hook(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A rendered hook this command cannot run fails only when the runner first calls it, mid-item."""
    path = write(tmp_path, {**CONFIG, "signals": SIGNALS})
    config, prefix = host.load(path), host.hook(path)
    rendered = host.hooks(config, prefix)
    assert set(ITEMS) == set(host.STEPS) and rendered
    for where, argv in rendered.items():
        name = argv[len(prefix)]
        calls = ITEMS[name](monkeypatch)
        assert argv[:len(prefix)] == prefix and host.dispatches(argv[len(prefix):]), where
        assert host.main(argv[3:]) == 0 and calls, where
        assert json.loads(capsys.readouterr().out)
    assert not host.dispatches(["gate", "--repo", "example/app"])


def test_an_item_runs_through_every_registered_tick_step(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A registered tick step the serve loop never runs files no alert and pages nothing, silently."""
    path = write(tmp_path, {**CONFIG, "signals": SIGNALS})
    monkeypatch.setenv(host.DSN_ENV, "postgresql://unused")
    monkeypatch.setattr(host.intake, "intake", lambda *_a, **_k: {})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    ticked = {step.key: ITEMS[name](monkeypatch) for name, step in host.STEPS.items() if step.scope == "tick"}
    document: dict[str, Any] = {**host.runtime(host.load(path), ["praxis"]), "sweep_day": {}}
    report = host.tick(host.load(path), document, {}, {})
    logged = capsys.readouterr().err
    assert ticked
    for key, calls in ticked.items():
        assert report[key]["outcome"] == "ok" and "status" in report[key] and calls, key
        assert f'"step": "{key}"' in logged, key


def test_a_repeated_key_at_any_depth_is_refused(tmp_path: Path) -> None:
    """YAML keeps the last of two equal keys, so a repeated setting would silently win."""
    path = tmp_path / "config.yaml"
    text = yaml.safe_dump(CONFIG)
    path.write_text(text + "region: other-region\n")
    with pytest.raises(ValueError, match="host configuration mapping repeats the key region"):
        host.load(path)
    path.write_text(text.replace("  lease_seconds: 3900\n", "  lease_seconds: 3900\n  lease_seconds: 9000\n"))
    with pytest.raises(ValueError, match="host configuration mapping repeats the key lease_seconds"):
        host.load(path)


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
    def __init__(self) -> None:
        self.signals: list[int] = []

    def poll(self) -> int | None:
        return None

    def send_signal(self, sig: int, /) -> None:
        self.signals.append(sig)


def test_the_tick_wakes_an_idle_slot_only_when_intake_left_it_work(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The slot sleeps without polling the ledger, so a tick that admits and sends no wake strands
    the item until the next boundary; one that admits nothing must not wake it."""
    config = host.load(write(tmp_path, CONFIG))
    document: dict[str, Any] = {**host.runtime(config, ["praxis"]), "sweep_day": {}, "draft": ["m"]}
    counts: dict[str, int] = {}

    def intake(*_args: object, **_kwargs: object) -> dict[str, int]:
        return dict(counts)

    monkeypatch.setenv(host.DSN_ENV, "postgresql://unused")
    monkeypatch.setattr(host.intake, "intake", intake)
    monkeypatch.setattr(host, "tracker_transport", lambda _config: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    slot = FakeSlot()
    assert host.tick(config, document, {0: slot}, {0: "m"})["woken"] == 0
    counts["admitted"] = 1
    assert host.tick(config, document, {0: slot}, {0: "m"})["woken"] == 1
    assert slot.signals == [signal.SIGUSR1]


def test_an_idle_slot_rests_until_woken_and_a_failed_pass_does_not_end_it() -> None:
    outcomes = iter(["idle", "boom", "landed"])
    waits: list[float | None] = []
    logged: list[str] = []

    def cycle() -> str:
        outcome = next(outcomes)
        if outcome == "boom":
            raise Refusal("checkout missing")
        return outcome

    work(cycle, stop=lambda: len(logged) == 3, wait=waits.append, clear=lambda: None,
         log=lambda outcome, _fields: logged.append(outcome))
    assert logged == ["idle", "error", "landed"] and waits == [None, PAUSES["error"]]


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


def test_checkout_answers_only_through_the_app_helper(tmp_path: Path) -> None:
    """A second helper (a global store, a stale token) would answer Git before the App's."""
    origin = tmp_path / "origin.git"
    seed = tmp_path / "seed"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "-c", "init.defaultBranch=main"]
    subprocess.run([*git, "init", "-q", str(seed)], check=True)
    subprocess.run([*git, "-C", str(seed), "commit", "-q", "--allow-empty", "-m", "seed"], check=True)
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(origin)], check=True)
    root = tmp_path / "repos" / "app"
    assert checkout(str(origin), root, base="main", helper="/bin/helper --mode push") == root
    helpers = subprocess.run(["git", "-C", str(root), "config", "--local", "--get-all", "credential.helper"],
                             capture_output=True, text=True, check=True).stdout.splitlines()
    assert helpers == ["", "/bin/helper --mode push"]
    assert checkout(str(origin), root, base="main", helper="/bin/helper --mode push") == root  # idempotent
    with pytest.raises(Refusal, match="configured checkout has a different origin"):
        checkout(str(tmp_path / "other.git"), root, base="main", helper="h")
    (root / "nested").mkdir()
    with pytest.raises(Refusal, match="configured checkout is not a repository root"):
        checkout(str(origin), root / "nested", base="main", helper="h")


def test_a_host_with_no_provisionable_checkout_refuses_to_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One unreachable repository is reported and left untargeted; none at all is a refusal."""
    path = write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state")})

    def fail(url: str, root: Path, **_options: object) -> Path:
        raise Refusal("configured checkout has a different origin")

    monkeypatch.setattr(host.adapters, "checkout", fail)
    with pytest.raises(Refusal, match="no routed repository could be provisioned"):
        host.checkout(host.load(path), path)


class FakeMetrics:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def put_metric_data(self, *, Namespace: str, MetricData: list[dict[str, Any]]) -> None:
        self.sent.append(f"{Namespace}/{MetricData[0]['MetricName']}")


def test_beat_vouches_only_for_a_serve_loop_that_is_still_running(tmp_path: Path) -> None:
    """A stuck loop that kept beating would hide a dead service from the off-host alarm."""
    config = host.load(write(tmp_path, {**CONFIG, "state_root": str(tmp_path / "state")}))
    metrics = FakeMetrics()
    assert host.beat(config, metrics) == {"outcome": "stale", "reason": "no readable serve record"}
    (tmp_path / "state").mkdir()
    host.record(config, {"alive": 2})
    assert host.beat(config, metrics)["outcome"] == "ok"
    assert host.beat(config, metrics, now=time.time() + host.FRESH_SECONDS + 1)["outcome"] == "stale"
    assert metrics.sent == [f"{FIXTURE}/Infra/praxis_heartbeat"]


def test_qualify_names_each_missing_interface_and_checkout(tmp_path: Path) -> None:
    """An installation missing what another installer owns fails here, not mid-item."""
    path = write(tmp_path, CONFIG)
    answer = host.qualify(host.load(path), path)
    assert answer["qualified"] is False
    assert {"gate_toolchain", "checkout example/app", "measure_tools.ruff"} <= set(answer["missing"])


class Unreadable:
    """A store the host's role cannot read: every read and listing is refused."""

    def __init__(self, _region: str) -> None:
        pass

    def read(self, url: str) -> bytes:
        raise OSError("AccessDenied")

    def keys(self, prefix: str) -> list[str]:
        raise OSError("AccessDenied")


def test_the_host_runs_the_budget_step_and_the_alert_intake_and_reports_an_unreadable_store(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The budget meters and the alert intake ran nowhere on the host: the runner read no meter and
    no alert was ever filed. A store the host cannot read is unknown spend and a red intake report
    with its log line, never headroom or a quiet log."""
    path = write(tmp_path, {**CONFIG, "signals": SIGNALS})
    monkeypatch.setattr(host, "S3", Unreadable)
    assert host.main(["--config", str(path), "budget"]) == 0
    assert json.loads(capsys.readouterr().out) == {"models": {"draft": {}, "review": {}, "m": {}}}
    monkeypatch.setenv(host.DSN_ENV, "postgresql://unused")
    monkeypatch.setattr(host.intake, "intake", lambda *_a, **_k: {})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(host, "tracker_transport", lambda _config: None)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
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
