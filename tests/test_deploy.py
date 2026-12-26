"""`praxis deploy --render`: the units the shared deployer (`nousergon_lib.host_deploy`) installs.

They take the worker's identity and the release root from the deployer's own `deploy` section, read
through its loader, and Praxis's additions from `systemd`; what they render is what that deployer
accepts, and each unit carries its own memory cap."""
import json
import os
from pathlib import Path
from typing import Any, Literal, cast

import pytest
import yaml
from nousergon_lib import host_deploy
from nousergon_lib.host_release import Refused, Units
from test_host import CONFIG, write

from praxis import deploy, host
from praxis.process import failure_summary
from praxis.records import (
    CAP_CEILING,
    CAP_FLOORS,
    HOST_CONFIG,
    SERVE_ALLOWANCE,
    SIZE_REFUSAL,
    HostConfigSpec,
    validated,
)

Caps = dict[str, dict[str, str]]
CAPS: Caps = {"worker": {"high": "3G", "max": "4G"}, "deploy": {"high": "1G", "max": "2G"},
              "beat": {"high": "128M", "max": "256M"}}
CAPPED = {"worker": deploy.WORKER, "deploy": deploy.DEPLOY, "beat": deploy.BEAT}
PRAXIS = "{release}/venv/bin/praxis"


class Host:
    """A host configuration file: the shared deployer's section as an operator writes it for Praxis,
    and Praxis's own `systemd` additions."""

    def __init__(self, tmp_path: Path) -> None:
        self.path = tmp_path / "praxis" / "config.yaml"
        self.path.parent.mkdir()
        self.root, self.home = tmp_path / "opt", tmp_path / "home"
        self.systemd: dict[str, Any] = {"service": {"Slice": "batch.slice", "TimeoutStopSec": "70min"}}
        self.section: dict[str, Any] = {
            "product": "praxis", "user": "worker", "group": "worker", "home": str(self.home),
            "root": str(self.root), "python": "/usr/bin/python3", "package": "praxis-sweep",
            "lock_asset": "praxis-host.lock", "release": {"version": "1.0", "lock_sha256": "a" * 64},
            "source": {"repository": "example/host-config", "config": "praxis/config.yaml"},
            "metric": {"namespace": "Example/Infra", "region": "test-region-1"},
            "workers": [deploy.WORKER], "enable": [deploy.TIMER, deploy.BEAT_TIMER],
            "render": [PRAXIS, "--config", "{config}", "deploy", "--render", "{units}"],
            "qualify": [[PRAXIS, "--config", "{config}", step]
                        for step in ("checkout", "qualify", "migrate")],
            "qualify_changes": 1,
            "health": {"report": [PRAXIS, "--config", "{config}", "health", "--ready"]},
        }

    @property
    def document(self) -> dict[str, object]:
        return {**CONFIG, "deploy": self.section, "systemd": self.systemd}

    @property
    def config(self) -> HostConfigSpec:
        return HOST_CONFIG.validate_python(self.document)

    def write(self) -> Path:
        """The file, where the deployer reads it."""
        _ = self.path.write_text(yaml.safe_dump(self.document))
        return self.path

    def units(self) -> dict[str, str]:
        return deploy.units(self.config, self.write())


def directives(caps: Caps | None) -> dict[str, list[str]]:
    """The memory directives each capped unit renders from `caps`."""
    return {unit: [f"MemoryHigh={caps[key]['high']}", f"MemoryMax={caps[key]['max']}"]
            if caps and key in caps else [] for key, unit in CAPPED.items()}


def test_the_rendered_units_are_what_the_shared_deployer_accepts_for_its_section(tmp_path: Path) -> None:
    """The section names the worker and the timers it enables; the render ships exactly those units
    with an [Install] that starts them and no other unit that would be linked and never started."""
    fake = Host(tmp_path)
    assert host.main(["--config", str(fake.write()), "deploy", "--render", str(tmp_path / "units")]) == 0
    section = host_deploy.load(fake.path)
    Units(section.workers, section.enable).check(tmp_path / "units")
    host_deploy.check(fake.path, section)
    assert sorted(p.name for p in (tmp_path / "units").iterdir()) == sorted(
        [deploy.WORKER, deploy.DEPLOY, deploy.TIMER, deploy.BEAT, deploy.BEAT_TIMER])


def test_the_deploy_unit_runs_the_command_of_the_replaced_deployers_unit_with_its_writes(
        tmp_path: Path) -> None:
    """A cutover moves `current` before systemd reloads, so the next timer run can be either
    release's loaded deploy unit. Both run the same command through `current` (Praxis's own
    deployer's, byte for byte, here as it rendered it), so the deployer that starts is the one of
    the release `current` names, under either sandbox: each may write what the other's deployer
    writes, the replaced deployer's checkout among them (`systemd.deploy_paths`)."""
    fake = Host(tmp_path)
    fake.systemd["deploy_paths"] = ["/srv/config-checkout"]
    unit = fake.units()[deploy.DEPLOY]
    current = f"{fake.root}/current"
    replaced = f"ExecStart={current}/venv/bin/praxis --config {current}/config/config.yaml deploy\n"
    assert replaced in unit
    assert "ExecStopPost=-/usr/bin/systemctl daemon-reload\n" in unit  # never outlives a run
    replaced_writes = {str(fake.root), "/srv/config-checkout", "/etc/systemd/system", str(fake.home),
                       CONFIG["state_root"]}
    writes = next(line for line in unit.splitlines() if line.startswith("ReadWritePaths="))
    assert {path.lstrip("-") for path in writes.removeprefix("ReadWritePaths=").split()} >= replaced_writes


def test_praxis_deploy_as_the_replaced_deployers_unit_calls_it_runs_the_shared_deployer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """That unit, still loaded after its deployer moved `current` here, ran `praxis deploy` with no
    `--render`, which this release refused: the cutover stopped until systemd was reloaded."""
    path = Host(tmp_path).write()
    called: list[list[str]] = []
    def shared(argv: list[str]) -> int:
        called.append(list(argv))
        return 0

    monkeypatch.setattr(host.host_deploy, "main", shared)
    assert host.main(["--config", str(path), "deploy"]) == 0
    assert called == [["--config", str(path), "deploy"]]


def test_a_deploy_section_the_shared_deployer_refuses_renders_nothing(tmp_path: Path) -> None:
    """One schema for the section: the deployer's. A key it does not know is refused by the render too."""
    fake = Host(tmp_path)
    fake.section["health_seconds"] = 120
    with pytest.raises(Refused, match="unknown key"):
        _ = fake.units()


def test_the_worker_unit_takes_its_identity_from_config_and_keeps_its_sandbox(tmp_path: Path) -> None:
    fake = Host(tmp_path)
    worker = fake.units()[deploy.WORKER]
    assert "User=worker\nGroup=worker\n" in worker and "Slice=batch.slice\n" in worker
    assert "ProtectSystem=strict\n" in worker and "NoNewPrivileges=yes\n" in worker
    assert f"PATH={fake.root}/current/venv/bin:{deploy.SYSTEM_PATH}\n" in worker
    for directive in ("ProtectSystem", "ExecReload"):
        fake.systemd["service"] = {directive: "no"}
        with pytest.raises(ValueError, match=directive):
            _ = fake.units()


def test_the_worker_reloads_by_sighup_to_serve_alone(tmp_path: Path) -> None:
    """`systemctl reload` reaches serve, which takes a reloadable change between claims."""
    worker = Host(tmp_path).units()[deploy.WORKER]
    assert "ExecReload=/bin/kill -HUP $MAINPID\nKillMode=mixed\n" in worker


def test_the_shared_deployer_accepts_praxis_reload_check_and_in_use_as_its_reload(tmp_path: Path) -> None:
    fake = Host(tmp_path)
    fake.section["reload"] = {
        "check": [PRAXIS, "--config", "{config}", "reload-check", "--running", "{origin}"],
        "in_use": [PRAXIS, "--config", "{config}", "in-use"], "seconds": 1800}
    host_deploy.check(fake.write(), host_deploy.load(fake.path))


@pytest.mark.parametrize("change", ["reloadable", "restart-only", "file beside"])
def test_reload_check_admits_only_what_serve_would_take_by_reload(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], change: str) -> None:
    """The deployer asks the candidate release the same question serve answers on SIGHUP
    (`host.reload_plan`), so a reload it sends is never one serve refuses."""
    running, candidate = tmp_path / "r1", tmp_path / "r2"
    running.mkdir()
    candidate.mkdir()
    base = {**CONFIG, "state_root": str(tmp_path / "state")}
    old = write(running, base)
    new = write(candidate, {"reloadable": {**base, "cadence": {"in_flight_seconds": 120}},
                            "restart-only": {**base, "state_root": str(tmp_path / "elsewhere")},
                            "file beside": base}[change])
    if change == "file beside":
        _ = (candidate / "policy.yaml").write_text("x: 1\n")
    status = host.main(["--config", str(new), "reload-check", "--running", str(old)])
    answer = json.loads(capsys.readouterr().out)
    assert (status, answer["reloadable"]) == ((0, True) if change == "reloadable" else (1, False))
    assert answer["keys"] == (["cadence"] if change == "reloadable" else [])


def test_in_use_prints_the_release_each_running_worker_process_reads(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The shared deployer prunes none of these: a slot finishes its item in hand from the
    release it started on, after serve took a reload."""
    state = tmp_path / "state"
    (state / "workers").mkdir(parents=True)
    path = write(tmp_path, {**CONFIG, "state_root": str(state)})
    releases = tmp_path / "releases"
    _ = (state / "serve.json").write_text(json.dumps(
        {"pid": os.getpid(), "release": str(releases / "new" / "config" / "config.yaml")}))
    for slot, (release, pid) in enumerate([("old", os.getpid()), ("gone", 2**22 + 1)]):
        _ = (state / "workers" / f"{slot}.json").write_text(json.dumps(
            {"pid": pid, "release": str(releases / release / "config" / "config.yaml")}))
    assert host.main(["--config", str(path), "in-use"]) == 0
    assert capsys.readouterr().out == f"{releases / 'new'}\n{releases / 'old'}\n"


@pytest.mark.parametrize("caps", [CAPS, {"worker": CAPS["worker"]}, None], ids=["all", "worker only", "none"])
def test_each_unit_renders_its_own_cap_and_a_unit_without_one_renders_none(
        tmp_path: Path, caps: Caps | None) -> None:
    fake = Host(tmp_path)
    if caps is not None:
        fake.systemd["caps"] = caps
    rendered = fake.units()
    assert {unit: [line for line in rendered[unit].splitlines() if line.startswith("Memory")]
            for unit in CAPPED.values()} == directives(caps)
    for unit in CAPPED.values():  # a cap bounds the [Service] section, where systemd reads it
        assert all(rendered[unit].index(line) > rendered[unit].index("[Service]")
                   for line in rendered[unit].splitlines() if line.startswith("Memory"))


SYNTAX = f"systemd.caps.deploy.high: {SIZE_REFUSAL}"
CEILING = f"systemd.caps.deploy: a unit's memory cap is above the {CAP_CEILING} ceiling"


@pytest.mark.parametrize(("cap", "refusal"), [
    *[({"high": value, "max": "4G"}, SYNTAX)
      for value in ("infinity", "50%", "1.5G", "2P", "0", "2 G", "2g", str(2**64 - 2), "1" * 14, "9" * 4301)],
    ({"high": 2048, "max": "4G"}, "systemd.caps.deploy.high: Input should be a valid string"),
    ({"high": "1G"}, "systemd.caps.deploy.max: Field required"),
    ({"high": "1G", "max": "4G", "hostile-key-text": "1G"},
     "systemd.caps.deploy: unknown key in systemd.caps.deploy"),
    ({"high": "1G", "max": str(2**40 + 1)}, CEILING),
    ({"high": "1G", "max": "1025G"}, CEILING),
], ids=["infinity", "percentage", "fraction", "unsupported suffix", "zero", "inner blank",
        "lower-case suffix", "page-counter maximum", "fourteen digits", "4301 digits", "bare number",
        "partial cap", "unknown key", "one byte past the ceiling", "ceiling by suffix"])
def test_a_cap_the_kernel_would_not_enforce_as_written_is_refused(
        tmp_path: Path, cap: dict[str, object], refusal: str) -> None:
    """A cap of `infinity`, a percentage, a size the kernel reads as no limit, a digit string too
    long to convert, a missing bound or an unknown key. The refusal names the field and the rule,
    never the rejected value or key."""
    fake = Host(tmp_path)
    fake.systemd["caps"] = {"deploy": cap}
    with pytest.raises(ValueError) as refused:
        _ = validated(HOST_CONFIG, fake.document)
    assert str(refused.value) == refusal


@pytest.mark.parametrize("hostile", ["duplicate key", "4301 unquoted digits"])
def test_a_config_that_does_not_parse_is_refused_without_its_key_or_value(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], hostile: str) -> None:
    """The real file through the real loader: `config check` and the render both read it with
    `host.load`. A repeated key's name or an over-long integer's conversion error would reach
    stderr and the deploy log; only the failure's type and position do."""
    fake = Host(tmp_path)
    secret, digits = "hostile-key-text", "9" * 4301
    fake.systemd["caps"] = {"worker": {"high": "3G", "max": "PLACEHOLDER", secret: "1"}}
    text = yaml.safe_dump(fake.document)
    if hostile == "duplicate key":
        line = next(line for line in text.splitlines(keepends=True) if secret in line)
        text = text.replace(line, line * 2)
    else:
        text = text.replace("PLACEHOLDER", digits)
    path = tmp_path / "config.yaml"
    _ = path.write_text(text)
    assert host.main(["--config", str(path), "config", "check"]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    kind = "DuplicateKeyError" if hostile == "duplicate key" else "ValueError"
    assert error.startswith(f"host configuration unreadable: {kind}")
    with pytest.raises(ValueError) as refused:
        _ = host.load(path)
    logged = failure_summary(refused.value)
    for text_out in (error, str(refused.value), logged):
        assert secret not in text_out and "9999" not in text_out and "4301" not in text_out
    assert logged == f"ValueError: {error}"


def test_an_unknown_unit_in_caps_is_refused_without_its_name(tmp_path: Path) -> None:
    fake = Host(tmp_path)
    fake.systemd["caps"] = {"hostile-unit-text": CAPS["worker"]}
    with pytest.raises(ValueError) as refused:
        _ = validated(HOST_CONFIG, fake.document)
    assert str(refused.value) == "systemd.caps: unknown key in systemd.caps"


def test_a_cap_at_the_ceiling_is_rendered(tmp_path: Path) -> None:
    fake = Host(tmp_path)
    fake.systemd["caps"] = {"deploy": {"high": "1G", "max": CAP_CEILING}}
    assert f"MemoryMax={CAP_CEILING}\n" in fake.units()[deploy.DEPLOY]


def test_the_floors_themselves_load(tmp_path: Path) -> None:
    fake = Host(tmp_path)
    fake.systemd["caps"] = {unit: dict(floors) for unit, floors in CAP_FLOORS.items()}
    for unit, floors in CAP_FLOORS.items():
        assert f"MemoryHigh={floors['high']}\nMemoryMax={floors['max']}\n" in fake.units()[CAPPED[unit]]


@pytest.mark.parametrize(("unit", "cap", "key"), [
    ("deploy", {"high": "1", "max": "1"}, "high"),
    ("deploy", {"high": str(1024 * 1048576 - 1), "max": "1536M"}, "high"),
    ("deploy", {"high": "1G", "max": str(1536 * 1048576 - 1)}, "max"),
    ("beat", {"high": "1", "max": "1"}, "high"),
    ("beat", {"high": str(64 * 1048576 - 1), "max": "64M"}, "high"),
], ids=["deploy one byte", "deploy high below", "deploy max below", "beat one byte", "beat high below"])
def test_a_deploy_or_beat_cap_below_its_floor_is_refused(
        tmp_path: Path, unit: str, cap: dict[str, str], key: Literal["high", "max"]) -> None:
    """A one-byte cap rounds to zero pages and kills the unit on every start; a deploy cap under the
    measured build peak would throttle or kill the unit that recovers an activation."""
    fake = Host(tmp_path)
    fake.systemd["caps"] = {unit: cap}
    with pytest.raises(ValueError) as refused:
        _ = validated(HOST_CONFIG, fake.document)
    floor = CAP_FLOORS[unit][key]
    expected = f"the {unit} unit's memory cap has {key} below its {floor} floor"
    assert str(refused.value) == f"systemd.caps.{unit}: {expected}"


ROOM = f"systemd.caps.worker: high is below runner.slot_memory_mib plus the {SERVE_ALLOWANCE} serve allowance"


@pytest.mark.parametrize(("slot_mib", "cap", "accepted"), [
    (128, {"high": "256M", "max": "256M"}, True),
    (1024, {"high": "1152M", "max": "2G"}, True),
    (128, {"high": str(256 * 1048576 - 1), "max": "4G"}, False),
    (128, {"high": "1", "max": "4G"}, False),
    (1024, {"high": "1G", "max": "4G"}, False),
    (129, {"high": "256M", "max": "256M"}, False),
], ids=["at the room", "above the room", "one byte short", "one byte", "one slot short",
        "room grows past the cap"])
def test_a_worker_cap_below_slot_memory_mib_plus_the_serve_allowance_is_refused(
        tmp_path: Path, slot_mib: int, cap: dict[str, str], accepted: bool) -> None:
    """A worker capped below one slot and serve is throttled (`high`) or killed (`max`) as its first
    slot starts, on every restart; a `high` of one byte rounds to zero pages and throttles every
    charge. `max` is never below `high`, so holding `high` to the room holds both."""
    fake = Host(tmp_path)
    fake.systemd["caps"] = {"worker": cap}
    document = {**fake.document, "runner": {**cast(dict[str, object], fake.document["runner"]),
                                            "slot_memory_mib": slot_mib}}
    if accepted:
        rendered = deploy.units(validated(HOST_CONFIG, document), fake.write())[deploy.WORKER]
        assert f"MemoryHigh={cap['high']}\nMemoryMax={cap['max']}\n" in rendered
    else:
        with pytest.raises(ValueError) as refused:
            _ = validated(HOST_CONFIG, document)
        assert str(refused.value) == ROOM


@pytest.mark.parametrize(("high", "accepted"), [("3G", False), ("2049M", False), ("2147483649", False),
                                                ("2G", True), ("2048M", True), ("2097152K", True)])
def test_a_cap_with_high_above_max_is_refused_across_suffixes(
        tmp_path: Path, high: str, accepted: bool) -> None:
    """Compared as bytes, so a mix of suffixes is neither refused nor passed by its spelling."""
    fake = Host(tmp_path)
    fake.systemd["caps"] = {"beat": {"high": high, "max": "2G"}}
    if accepted:
        assert f"MemoryHigh={high}\nMemoryMax=2G\n" in fake.units()[deploy.BEAT]
    else:
        refusal = r"^systemd\.caps\.beat: a unit's memory cap has high above max$"
        with pytest.raises(ValueError, match=refusal):
            _ = validated(HOST_CONFIG, fake.document)


@pytest.mark.parametrize("directive", ["MemoryHigh", "MemoryMax"])
def test_a_worker_cap_also_set_in_the_service_map_is_refused(tmp_path: Path, directive: str) -> None:
    """Two homes for the worker's cap: the unit would load whichever line systemd reads last."""
    fake = Host(tmp_path)
    fake.systemd["service"] = {**fake.systemd["service"], directive: "4G"}
    assert f"{directive}=4G" in fake.units()[deploy.WORKER]
    fake.systemd["caps"] = {"worker": CAPS["worker"]}
    with pytest.raises(ValueError, match=rf"^systemd: caps\.worker and service both set {directive}$"):
        _ = validated(HOST_CONFIG, fake.document)
    fake.systemd["caps"] = {"deploy": CAPS["deploy"]}  # only the worker has a service map
    assert f"{directive}=4G" in fake.units()[deploy.WORKER]


@pytest.mark.parametrize("unreadable", ["serve.json", "workers/1.json", "running, no release"])
def test_in_use_refuses_on_an_unreadable_record_so_the_deployer_prunes_nothing(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], unreadable: str) -> None:
    """A record it could not read was skipped, so the list looked whole and prune could remove a
    release a slot still read."""
    state = tmp_path / "state"
    (state / "workers").mkdir(parents=True)
    path = write(tmp_path, {**CONFIG, "state_root": str(state)})
    _ = (state / "serve.json").write_text(json.dumps({"pid": os.getpid(), "release": "/r/new/config/c.yaml"}))
    if unreadable == "running, no release":  # a partial list too: skipped, it looked whole
        _ = (state / "workers/1.json").write_text(json.dumps({"pid": os.getpid()}))
    else:
        _ = (state / unreadable).write_text("{not json")
    assert host.main(["--config", str(path), "in-use"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "in-use" in err
