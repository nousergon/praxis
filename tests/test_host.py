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

from praxis import host
from praxis.adapters import checkout
from praxis.process import PAUSES, Refusal, memory_room, work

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
    "github_app": {"owner": "example", "ssm_prefix": f"/{FIXTURE}/app/",
                   "modes": {"push": {"permissions": {"contents": "write"}, "repositories": ["app", "ops"]},
                             "issues": {"permissions": {"issues": "write"}, "repositories": ["tracker"]}}},
    "push_mode": "push",
    "tracker_mode": "issues",
    "heartbeat_destination": f"s3://{FIXTURE}/heartbeat/",
    "heartbeat_metric": {"namespace": f"{FIXTURE}/Infra", "name": "praxis_heartbeat"},
    "intake": {"ready_label": "ready", "priority_labels": ["P0", "P1"], "stale_after_hours": 48},
    "interfaces": {"gate_toolchain": "/srv/toolchain/bin",
                   "measure_tools": {"ruff": "/srv/tools/ruff", "basedpyright": "/srv/tools/basedpyright",
                                     "python": "/srv/tools/python"},
                   "router_command": ["python", "-m", "router"]},
    "landing": {"redline_policy": "/srv/config/redline-policy.yaml", "repository": "example/ops",
                "holds": "governance/holds.json", "restrictions": "governance/restrictions.json",
                "approver": "example-approver", "agent_login": "example-app[bot]"},
    "routes": {"example/app": {"gate": ["publication"], "public": True},
               "example/ops": {"gate": ["credentials", "box"], "queue": True, "box": ["make", "check"]}},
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


def test_every_rendered_hook_dispatches_to_a_step_of_this_command(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A hook the command cannot dispatch fails only when the runner first calls it, mid-item."""
    path = write(tmp_path, CONFIG)
    native = host.runtime(host.load(path), host.hook(path))["native"]
    hooks = {key: value for key, value in native.items()
             if key.endswith("_command") and key != "router_command"}
    hooks |= {f"{repo} {key}": value for repo, route in native["routes"].items()
              for key, value in route.items() if key in ("check", "landing_command")}
    assert list(hooks) == ["close_command", "policy_command"]
    monkeypatch.setattr(host, "authorize", lambda config, payload: {"head": payload["head"], "allowed": True})  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"repo": "example/ops", "head": "h"})))
    assert host.main(hooks["policy_command"][3:]) == 0
    assert json.loads(capsys.readouterr().out) == {"head": "h", "allowed": True}
    argv = hooks["close_command"]
    assert argv[:3] == [sys.executable, "-m", "praxis.host"]
    calls: list[str] = []

    def transport(method: str, route: str, body: object = None) -> object:
        calls.append(f"{method} {route}")
        return {"number": 7, "state": "closed"}

    monkeypatch.setattr(host, "tracker_transport", lambda _config: transport)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    request = {"repo": "tracker", "issue": 7, "comment": "done"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    assert host.main(argv[3:]) == 0
    assert json.loads(capsys.readouterr().out)["closed"] is True and calls


def test_a_repeated_key_at_any_depth_is_refused(tmp_path: Path) -> None:
    """YAML keeps the last of two equal keys, so a repeated setting would silently win."""
    path = tmp_path / "config.yaml"
    text = yaml.safe_dump(CONFIG)
    path.write_text(text + "region: other-region\n")
    with pytest.raises(ValueError, match="host configuration repeats the key region"):
        host.load(path)
    path.write_text(text.replace("  lease_seconds: 3900\n", "  lease_seconds: 3900\n  lease_seconds: 9000\n"))
    with pytest.raises(ValueError, match="host configuration repeats the key lease_seconds"):
        host.load(path)


@pytest.mark.parametrize(("change", "reason"), [
    ({"routes": {"example/app": {"gate": ["tests"], "public": True}}}, "public route must run"),
    ({"routes": {"example/app": {"gate": ["box"]}, "example/ops": {"gate": ["tests"]}}}, "box gate step"),
    ({"routes": {"example/app": {"gate": ["tests"]}, "other/app": {"gate": ["tests"]}}}, "share a checkout"),
    ({"routes": {"example/app": {"gate": ["tests"]}}}, "exactly the push mode's repositories"),
    ({"tracker_mode": "push"}, "tracker mode's repositories"),
    ({"excluded": {"example/app": "no"}}, "excluded repository has a route"),
    ({"landing": {**cast(dict[str, object], CONFIG["landing"]), "repository": "example/other"}},
     "landing authority repository must be routed"),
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
    path = write(tmp_path, CONFIG)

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


def test_qualify_refuses_a_missing_agent_cli_a_stopped_service_and_unreadable_landing_data(
        tmp_path: Path) -> None:
    """The box platform another installer owns (an agent CLI, the egress proxy) and the landing
    inputs fail the deploy's qualification instead of the first item that needs them."""
    root = tmp_path / "state"
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("ruff", "basedpyright", "python", "router", "agent"):
        (tools / name).touch()
    for repo in ("app", "ops"):
        (root / "repos" / repo / ".git").mkdir(parents=True)
    runner = cast(dict[str, Any], CONFIG["runner"])
    agent = {"draft_argv": [str(tools / "agent")], "review_argv": [str(tools / "agent")]}
    models = {"m": {**runner["models"]["m"], **agent, "review_argv": [str(tmp_path / "gone")]},
              "r": {**runner["models"]["r"], **agent}}
    config = {**CONFIG, "state_root": str(root), "runner": {**runner, "models": models},
              "interfaces": {"gate_toolchain": str(tools), "router_command": [str(tools / "router")],
                             "measure_tools": {k: str(tools / k) for k in ("ruff", "basedpyright", "python")},
                             "services": ["proxy.service"]}}
    path = write(tmp_path, config)
    helper = Path(host.credential_helper(host.load(path), path).split(" ")[0])
    if not helper.exists():
        pytest.skip("the credential helper is not installed beside this interpreter")
    answer = host.qualify(host.load(path), path, is_active=lambda unit: False)
    assert answer["missing"] == ["model m.review_argv", "service proxy.service"]
    models["m"]["review_argv"] = [str(tools / "agent")]
    answer = host.qualify(host.load(write(tmp_path, config)), path, is_active=lambda unit: True)
    assert answer["qualified"] is False and answer["missing"][0].startswith("landing: ")
