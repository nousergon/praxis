"""The offline test sandbox command line and wire records."""

from __future__ import annotations

import ast
import base64
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, TypeAdapter

from praxis.records import CLOSED, json_lines

NO_VERDICT = 2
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


def image_inputs(root: Path, candidates: Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    """Select ordered checkout paths and context names for a flat build recipe.

    The first pair identifies the Containerfile. Include retired candidates when
    older revisions need to build their original inputs.
    """
    containerfile = (root / candidates[0][0]).read_text()
    return tuple(
        (path, name)
        for path, name in candidates
        if name == "Containerfile" or f"COPY {name} " in containerfile or f"COPY {name}\n" in containerfile
    )


def input_digest(root: Path, candidates: Sequence[tuple[str, str]]) -> str:
    """Hash the input names and bytes, each NUL-terminated, in recipe order."""
    digest = hashlib.sha256()
    for path, name in image_inputs(root, candidates):
        digest.update(name.encode() + b"\0" + (root / path).read_bytes() + b"\0")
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


class Outcome(BaseModel):
    """The image's result, its identity, and the run's wall time."""

    model_config = CLOSED
    code: int
    result: dict[str, object]
    input_digest: str
    image_id: str
    seconds: float
    engine: str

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

    def outcome(code: int, result: dict[str, object], installed_id: str = "") -> Outcome:
        return Outcome(
            code=code,
            result=result,
            input_digest=digest,
            image_id=installed_id,
            seconds=round(time.monotonic() - started, 1),
            engine=engine,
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
        Path(tmp).chmod(0o755)
        argv = run_argv(
            engine,
            ref,
            config=config,
            request=path,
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
            proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=budget + 120)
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

    code, result = _run_result(proc, config.name)
    return outcome(code, result, installed_id)


def _run_result(proc: subprocess.CompletedProcess[str], name: str) -> tuple[int, dict[str, object]]:
    result: dict[str, object] = parse_result(proc.stdout)
    code = proc.returncode if proc.returncode in (0, 1, NO_VERDICT) else NO_VERDICT
    if not result:
        code = NO_VERDICT
        detail = proc.stderr.strip()[-600:]
        result.update(ok=False, harness=f"{name} exited {proc.returncode} with no result: {detail}")
    elif (code == 0) != bool(result.get("ok")):
        code = NO_VERDICT
        result.update(ok=False, harness=f"{name} exit {proc.returncode} contradicts its result")
    if code != 0:
        try:
            download = runtime_download(result, proc.stderr)
        except (ValueError, OSError):
            return NO_VERDICT, {"ok": False, "harness": "GateCouldNotRun: unreadable gate log"}
        if download:
            return NO_VERDICT, {
                **result,
                "ok": False,
                "harness": f"GateCouldNotRun: runtime download forbidden in offline gate: {download}",
            }
    return code, result


_RESULT_PAYLOAD = TypeAdapter(dict[str, object])


def parse_result(stdout: str) -> dict[str, object]:
    """Read the last complete result object from the legacy container stream."""
    results = json_lines(_RESULT_PAYLOAD, stdout, last_record=True)
    return results[0] if results else {}


def runtime_download_url(text: str) -> str:
    """First download URL, before log truncation, with userinfo and signed queries removed."""
    text = re.sub(r"\\\r?\n\s*", " ", text)
    for line in text.splitlines():
        match = re.search(
            r"\b(?:curl|wget|downloading|fetching)\b[^\n]*?"
            r"(https?://[^\s\\\"'<>]+)",
            line,
            re.I,
        )
        if not match:
            continue
        # pytest quotes source, assertion values and failure summaries here. They describe
        # the test, not a download; captured stdout/stderr remains eligible below.
        if re.match(r"^\s*(?:>\s|E\s|FAILED\s)", line):
            continue
        if line[:1].isspace():
            try:
                ast.parse(line.strip())
            except SyntaxError:
                pass
            else:
                continue  # indented Python source in a traceback, including unmarked lines
        parsed = urllib.parse.urlsplit(match[1].rstrip(";,)"))
        return urllib.parse.urlunsplit((parsed.scheme, parsed.hostname or "", parsed.path, "", ""))
    return ""


def runtime_download(result: dict[str, object], stderr: str) -> str:
    """Read the full compressed logs before discarding artifacts."""
    text = stderr + "\n" + str(result.get("detail") or "")
    if url := runtime_download_url(text):
        return url
    for name, packed in cast(dict[str, str], result.get("artifacts") or {}).items():
        if name.endswith("_log"):
            log = gzip.decompress(base64.b64decode(packed)).decode(errors="replace")
            if url := runtime_download_url(log):
                return url
    return ""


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
) -> RunRecord:
    """Build the observation. The record destination owns its environment names."""
    result = outcome.result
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
    )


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
