"""The offline test sandbox command line and wire records."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from nousergon_lib.agent_heartbeat import log
from psycopg2.extras import Json
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from praxis.process import locked
from praxis.records import CLOSED

if TYPE_CHECKING:
    from praxis.ledger import Ledger

NO_VERDICT = 2
RESULT_PATH = Path("/praxis-result.json")
_TAG_LENGTH = 16
_NAME_LENGTH = 12


@dataclass(frozen=True)
class RunFlags:
    required: tuple[str, ...]
    forbidden_prefixes: tuple[str, ...]


# The runner emits the required flags. Worker allowlists also apply the forbidden
# prefixes and their own restrictions on host paths and engine subcommands.
RUN_FLAGS = RunFlags(
    required=(
        "--pull=never",
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
    ),
    forbidden_prefixes=(
        "--privileged",
        "--cap-add",
        "--device",
        "--pid=",
        "--ipc",
        "--uts",
        "--userns",
        "--security-opt=seccomp",
        "--security-opt=label",
        "--volume",
        "--mount",
        "--network=h",
        "--cgroup",
        "--entrypoint",
        "--env-file",
        "--secret",
    ),
)


@dataclass(frozen=True)
class SandboxConfig:
    """Image recipe and engine settings supplied by the operator."""

    image_repository: str
    home: str
    request_path: str
    uid: int
    name: str = "sandbox"
    src: str = "/src"
    fleet: str = "/fleet"
    memory: str = "2g"
    coverage_memory: str = "4g"
    pids_limit: str = "4096"
    default_environment: Mapping[str, str] = field(default_factory=dict[str, str])
    podman_wrappers: tuple[str, ...] = ()
    pull_hint: str = "provision the image"


def input_digest(root: Path, inputs: Sequence[tuple[str, str]], *, context: Path | None = None) -> str:
    """Hash a recipe's declared (checkout path, context name) pairs in order.

    A historical recipe supplies its own list. When staging a build, pass a new
    context path to write exactly the files and bytes included in the digest.
    """
    names = [name for _, name in inputs]
    if ("Containerfile" not in names or len(set(names)) != len(names)
            or any(Path(name).name != name or name in ("", ".", "..") for name in names)):
        raise ValueError("image inputs must declare Containerfile and distinct flat context names")

    digest = hashlib.sha256()
    if context is not None:
        context.mkdir()
    for path, name in inputs:
        content = (root / path).read_bytes()
        digest.update(name.encode() + b"\0" + content + b"\0")
        if context is not None:
            with (context / name).open("xb") as staged:
                staged.write(content)
    return digest.hexdigest()


def tag(digest: str, *, repository: str) -> str:
    """Local alias for an input digest."""
    return f"{repository}:{digest[:_TAG_LENGTH]}"


def registry_tag(digest: str, *, repository: str) -> str:
    """Qualified repository with the full input digest as its tag."""
    return f"{repository}:{digest}"


def image_ref_pattern(repository: str) -> re.Pattern[str]:
    """Match a local image alias using fullmatch in the worker allowlist."""
    return re.compile(rf"{re.escape(repository)}:[0-9a-f]{{{_TAG_LENGTH}}}")


def run_name_pattern(name: str) -> re.Pattern[str]:
    """Match a generated name using fullmatch in the worker allowlist."""
    return re.compile(rf"{re.escape(name)}-[0-9a-f]{{{_NAME_LENGTH}}}")


def find_engine(override: str = "", *, which: Callable[[str], str | None] = shutil.which) -> str | None:
    """Honor an explicit engine or find Podman first, then Docker."""
    if override:
        return override if which(override) else None
    return next((engine for engine in ("podman", "docker") if which(engine)), None)


def is_podman(eng: str, config: SandboxConfig) -> bool:
    return Path(eng).name in ("podman", *config.podman_wrappers)


def image_id(eng: str, ref: str) -> str | None:
    """The engine's id (sha256:...) for `ref`, or None when absent."""
    proc = subprocess.run(
        [eng, "image", "inspect", "--format", "{{.Id}}", ref], capture_output=True, text=True, check=False
    )
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and out else None


def build_argv(
    eng: str, context: Path, digest: str, *, config: SandboxConfig, proxy: str = "", ca: str = ""
) -> list[str]:
    """Pure. The build command. A proxy, when the host has one, is reached on the host network."""
    podman = is_podman(eng, config)
    # Pull the digest-pinned base only when absent. Podman spells it --pull=missing; Docker's
    # default already is (it takes no `missing`).
    pull = ["--pull=missing"] if podman else []
    argv = [
        eng,
        "build",
        *pull,
        "-f",
        str(context / "Containerfile"),
        "-t",
        tag(digest, repository=config.image_repository),
        "--build-arg",
        f"INPUT_DIGEST={digest}",
    ]
    # Podman installations without nftables cannot create the build bridge.
    if proxy or podman:
        argv += ["--network=host"]
    if proxy:
        argv += ["--build-arg", f"https_proxy={proxy}", "--build-arg", f"HTTPS_PROXY={proxy}"]
    if ca:
        argv += ["--secret", f"id=ca,src={ca}"]
    return [*argv, str(context)]


def _engine_argv(eng: str, config: SandboxConfig, cgroup_parent: str) -> list[str]:
    if is_podman(eng, config) and cgroup_parent.endswith(".slice"):
        return [eng, "--cgroup-manager=systemd", "--runtime=runc"]
    return [eng]


def run_argv(
    eng: str,
    image: str,
    *,
    config: SandboxConfig,
    request: Path,
    result: Path,
    clone: Path,
    siblings: str,
    name: str,
    environment: Mapping[str, str] | None = None,
    sibling_names: Sequence[str] = (),
    cgroup_parent: str = "",
    extra_mounts: Sequence[tuple[str, str]] = (),
    memory: str | None = None,
) -> list[str]:
    """Build argv for a gate with read-only inputs and tmpfs at /tmp and HOME."""
    owner = "U" if is_podman(eng, config) else f"uid={config.uid},gid={config.uid}"
    argv = [
        *_engine_argv(eng, config, cgroup_parent),
        "run",
        *RUN_FLAGS.required[:2],
        "--name",
        name,
        *RUN_FLAGS.required[2:],
        f"--memory={config.memory if memory is None else memory}",
        f"--pids-limit={config.pids_limit}",
        "--tmpfs",
        "/tmp:rw,exec,mode=1777",
        "--tmpfs",
        f"{config.home}:rw,exec,mode=0700,{owner}",
        "-e",
        f"HOME={config.home}",
        "-e",
        f"STATE_DIRECTORY={config.home}",
    ]
    for key, value in config.default_environment.items():
        argv += ["-e", f"{key}={value}"]
    argv += [
        "-e",
        "GIT_TERMINAL_PROMPT=0",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{request}:{config.request_path}:ro",
        "-v",
        f"{result}:{RESULT_PATH}:rw",
        "-v",
        f"{clone}:{config.src}:ro",
    ]
    for source, dest in extra_mounts:
        argv += ["-v", f"{source}:{dest}:ro"]
    if cgroup_parent:
        argv += [f"--cgroup-parent={cgroup_parent}"]
    if siblings:
        if sibling_names:
            for sibling in sibling_names:
                argv += ["-v", f"{Path(siblings) / sibling}:{config.fleet}/{sibling}:ro"]
        else:
            argv += ["-v", f"{siblings}:{config.fleet}:ro"]
        argv += ["-e", f"FLEET_ROOT={config.fleet}", "-e", f"FLEET_CHECKOUT_DIR={config.fleet}"]
    for key, value in sorted((environment or {}).items()):
        argv += ["-e", f"{key}={value}"]
    return [*argv, image, config.request_path]


class RunRequest(BaseModel):
    """Runner fields and the image's own request payload."""

    model_config = ConfigDict(extra="allow", strict=True, revalidate_instances="always")
    clone: str | None = None
    siblings: str | None = None
    timeout_s: int | float | None = None
    coverage: bool | None = None


def container_request(request: RunRequest, *, config: SandboxConfig) -> dict[str, object]:
    """Rewrite host paths and retain the image-specific request fields."""
    return {
        **request.model_dump(exclude_unset=True),
        "clone": config.src,
        "siblings": config.fleet if request.siblings else "",
    }


class ResultRecord(BaseModel):
    """One image result. The image owns any additional diagnostic fields."""

    model_config = ConfigDict(extra="allow", strict=True, revalidate_instances="always")
    ok: bool
    network_attempt: bool = False
    harness: str = ""
    failing: list[str] = Field(default_factory=list[str])


def write_result(record: ResultRecord) -> None:
    """Publish the image's one result document. Set network_attempt on a blocked network operation."""
    # The engine mounts this file itself, so write in place.
    RESULT_PATH.write_text(record.model_dump_json(exclude_unset=True), encoding="utf-8")


HarnessReason = Literal["missing_result", "invalid_result", "network_attempt"]


class Outcome(BaseModel):
    """The image's result, its identity, and the run's wall time."""

    model_config = CLOSED
    code: int
    result: dict[str, object]
    input_digest: str
    image_id: str
    seconds: float
    engine: str
    harness_reason: HarnessReason | None = None

    @property
    def verdict(self) -> Literal["green", "red", "no-verdict"]:
        if self.code == 0:
            return "green"
        return "red" if self.code == 1 else "no-verdict"


def run(
    request: RunRequest,
    clone: Path,
    *,
    config: SandboxConfig,
    engine: str | None,
    resolve_digest: Callable[[], str],
    cache_dir: Path,
    timeout_s: float | None = None,
    provision_image: Callable[[], str] | None = None,
    environment: Mapping[str, str] | None = None,
    sibling_names: Sequence[str] = (),
    cgroup_parent: str = "",
    extra_mounts: Sequence[tuple[str, str]] = (),
) -> Outcome:
    """Execute a gate offline with a preinstalled image and caller-supplied mounts."""
    started = time.monotonic()
    if engine is None:
        return Outcome(
            code=NO_VERDICT,
            result={
                "ok": False,
                "harness": "no container engine (podman or docker): "
                f"the gate runs only in {config.name}, never on the host",
            },
            input_digest="",
            image_id="",
            seconds=0.0,
            engine="",
        )

    digest = ""

    def outcome(
        code: int, result: dict[str, object], installed_id: str = "", reason: HarnessReason | None = None,
    ) -> Outcome:
        return Outcome(
            code=code,
            result={**result, "ok": False, "harness": reason} if reason is not None else result,
            input_digest=digest,
            image_id=installed_id,
            seconds=round(time.monotonic() - started, 1),
            engine=engine,
            harness_reason=reason,
        )

    try:
        digest = resolve_digest()
        ref = tag(digest, repository=config.image_repository)
        installed_id = provision_image() if provision_image is not None else image_id(engine, ref)
    except (SystemExit, OSError, subprocess.SubprocessError) as exc:
        operation = "provisioning" if provision_image is not None else "inspection"
        return outcome(
            NO_VERDICT,
            {
                "ok": False,
                "harness": f"GateCouldNotRun: {config.name} image {operation} failed ({type(exc).__name__})",
            },
        )

    if installed_id is None:
        return outcome(
            NO_VERDICT,
            {
                "ok": False,
                "harness": f"GateCouldNotRun: {ref} not installed; {config.pull_hint} "
                "before the offline gate; runtime downloads are forbidden",
            },
        )

    budget = float(request.timeout_s or 1200) if timeout_s is None else timeout_s
    name = f"{config.name}-{uuid.uuid4().hex[:_NAME_LENGTH]}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{config.name}-run-", dir=cache_dir) as tmp:
        path = Path(tmp) / "request.json"
        path.write_text(json.dumps(container_request(request, config=config)))
        path.chmod(0o644)
        result_path = Path(tmp) / RESULT_PATH.name
        result_path.touch()
        # The image UID can differ from the runner UID. The host directory stays private.
        result_path.chmod(0o622)
        argv = run_argv(
            engine,
            ref,
            config=config,
            request=path,
            result=result_path,
            clone=clone.resolve(),
            siblings=request.siblings or "",
            name=name,
            environment=environment,
            sibling_names=sibling_names,
            cgroup_parent=cgroup_parent,
            extra_mounts=extra_mounts,
            memory=config.coverage_memory if request.coverage else config.memory,
        )
        try:
            proc = subprocess.run(argv, capture_output=True, check=False, timeout=budget + 120)
        except subprocess.TimeoutExpired:
            subprocess.run(
                [*_engine_argv(engine, config, cgroup_parent), "kill", name],
                capture_output=True,
                check=False,
            )
            return outcome(
                NO_VERDICT,
                {"ok": False, "harness": f"{config.name} overran {int(budget) + 120}s"},
                installed_id,
            )

        code, result, reason = _run_result(result_path, proc.returncode, config.name)
    return outcome(code, result, installed_id, reason)


def _run_result(
    path: Path, returncode: int, name: str,
) -> tuple[int, dict[str, object], HarnessReason | None]:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        payload = b""
    except OSError:
        return NO_VERDICT, {}, "invalid_result"
    if not payload:
        return NO_VERDICT, {}, "missing_result"
    try:
        record = ResultRecord.model_validate_json(payload)
    except ValidationError:
        return NO_VERDICT, {}, "invalid_result"

    result = record.model_dump(exclude_unset=True)
    if record.network_attempt:
        return NO_VERDICT, result, "network_attempt"
    code = returncode if returncode in (0, 1, NO_VERDICT) else NO_VERDICT
    if (code == 0) != record.ok:
        result.update(ok=False, harness=f"{name} exit {returncode} contradicts its result")
        return NO_VERDICT, result, None
    return code, result, None


class RunRecord(BaseModel):
    """A run observation, including defaults for fields absent in older spool files."""

    model_config = CLOSED
    run_id: str
    observed_at: str
    repo: str
    commit_sha: str
    base_sha: str
    environment: str
    image_input_digest: str
    image_id: str
    engine: str
    verdict: Literal["green", "red", "no-verdict"]
    seconds: float
    failing: list[str]
    harness: str
    queue_seconds: float | None = None
    placement: str = ""
    tests_collected: int | None = None
    tests_passed: int | None = None
    covered_statements: int | None = None
    statements: int | None = None
    covered_branches: int | None = None
    branches: int | None = None
    #: Where a landing gate run's seconds went (`records.GatePhases`): one column per phase, null
    #: where the phase did not run or the run is not a landing gate's.
    install_seconds: float | None = None
    ruff_seconds: float | None = None
    basedpyright_seconds: float | None = None
    pytest_seconds: float | None = None
    environment_reused: bool | None = None


def row(
    outcome: Outcome,
    *,
    repo: str,
    sha: str,
    base: str,
    environment: str,
    observed_at: str | None = None,
    queue_seconds: float | None = None,
    placement: str = "",
    run_id: str | None = None,
    phases: Mapping[str, object] | None = None,
) -> RunRecord:
    """Build the observation. The record destination owns its environment names; a landing gate
    run carries its `phases` (`records.GatePhases`, seconds by phase)."""
    result = outcome.result
    spent = dict(phases or {})
    return RunRecord(
        run_id=run_id or uuid.uuid4().hex,
        observed_at=observed_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        repo=repo,
        commit_sha=sha,
        base_sha=base,
        environment=environment,
        image_input_digest=outcome.input_digest,
        image_id=outcome.image_id,
        engine=outcome.engine,
        verdict=outcome.verdict,
        seconds=outcome.seconds,
        failing=[str(item) for item in cast(list[object], result.get("failing") or [])],
        harness=str(result.get("harness") or ""),
        queue_seconds=queue_seconds,
        placement=placement,
        tests_collected=_count(result.get("tests_collected")),
        tests_passed=_count(result.get("tests_passed")),
        covered_statements=_count(result.get("covered_statements")),
        statements=_count(result.get("statements")),
        covered_branches=_count(result.get("covered_branches")),
        branches=_count(result.get("branches")),
        install_seconds=_seconds(spent.get("install_s")),
        ruff_seconds=_seconds(spent.get("ruff_s")),
        basedpyright_seconds=_seconds(spent.get("basedpyright_s")),
        pytest_seconds=_seconds(spent.get("pytest_s")),
        environment_reused=reused if isinstance(reused := spent.get("environment_reused"), bool) else None,
    )


def _seconds(value: object) -> float | None:
    return round(float(value), 1) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def spool(record: RunRecord, directory: Path) -> Path:
    """Atomically publish a complete JSON file to the caller's spool directory."""
    if re.fullmatch(r"[a-zA-Z0-9_-]+", record.run_id) is None:
        raise ValueError("run_id is not a spool filename")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{record.run_id}.json"
    body = json.dumps(record.model_dump(exclude_unset=True), sort_keys=True) + "\n"
    pending = directory / f".{record.run_id}-{uuid.uuid4().hex}.tmp"
    try:
        with pending.open("x") as stream:
            stream.write(body)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


#: The run record's store: the operator's existing `test_gate_runs` table, whose owner keeps its
#: schema. A row already stored (the same run id) is left as it is and counts as no insert.
_COLUMNS = ", ".join(RunRecord.model_fields)
_VALUES = ", ".join(["%s"] * len(RunRecord.model_fields))
INSERT = (f"INSERT INTO test_gate_runs ({_COLUMNS}) VALUES ({_VALUES}) "
          "ON CONFLICT (run_id) DO NOTHING RETURNING run_id")
#: The drain's lock file in the spool: one drainer at a time holds `flock(2)` on it for the whole
#: drain, and the kernel releases it when that process ends, so nothing is left to recover.
DRAIN_LOCK = ".drain.lock"
#: The spool's subdirectory for files that are not run records. The drain never retries one: it
#: would fail the same way and hold back every later record.
QUARANTINE = "quarantine"
#: Why a spooled file was quarantined: it does not decode or validate as a `RunRecord`.
QuarantineReason = Literal["invalid_run_record"]


@dataclass(frozen=True)
class Backlog:
    """What a spool holds after a drain: its run-record files and the oldest one's age (None when
    empty). A file older than a drain interval is stranded telemetry (`host.health`)."""
    files: int
    oldest_seconds: float | None


@dataclass(frozen=True)
class Stored:
    """One drain pass: the rows it inserted, each file it quarantined with its reason, and the
    spool's backlog after it."""
    rows: int
    quarantined: dict[str, QuarantineReason]
    backlog: Backlog


def backlog(directory: Path, now: float) -> Backlog:
    """The spool's run-record files and the oldest one's age from its modification time."""
    ages: list[float] = []
    paths: list[Path] = sorted(directory.glob("*.json")) if directory.is_dir() else []
    for path in paths:
        with suppress(FileNotFoundError):
            ages.append(max(0.0, now - path.stat().st_mtime))
    return Backlog(len(ages), max(ages) if ages else None)


def store(ledger: Ledger, directory: Path, *, source: str) -> Stored:
    """Store every spooled run record under the spool's drain lock: read each file, insert its row
    or quarantine it, then remove it. A file that is not a run record is moved to `QUARANTINE` and
    logged with its reason before the next file is read, so neither it nor a later failure hides
    another record. A storage failure raises and leaves the file in place for the next pass."""
    rows, quarantined = 0, dict[str, QuarantineReason]()
    directory.mkdir(parents=True, exist_ok=True)
    with locked(directory / DRAIN_LOCK):
        for path in sorted(directory.glob("*.json")):
            try:
                record = RunRecord.model_validate_json(path.read_bytes())
            except ValidationError:
                (directory / QUARANTINE).mkdir(exist_ok=True)
                path.rename(directory / QUARANTINE / path.name)
                quarantined[path.name] = "invalid_run_record"
                log(path.stem, "gate_runs_quarantine", "invalid_run_record", source)
                continue
            values = record.model_dump()
            rows += len(ledger.execute(INSERT, tuple(Json(v) if k == "failing" else v
                                                     for k, v in values.items())))
            path.unlink()
    return Stored(rows, quarantined, backlog(directory, time.time()))
