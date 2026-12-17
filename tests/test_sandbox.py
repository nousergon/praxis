"""Regressions for the command line and records crossing the sandbox boundary."""
from __future__ import annotations

import base64
import gzip
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from praxis import sandbox
from praxis.sandbox import Outcome, RunRecord, RunRequest, SandboxConfig

DIGEST = "0123456789abcdef" * 4
IMAGE = "gate:0123456789abcdef"
NAME = "gate-0123456789ab"
CONFIG = SandboxConfig(
    image_repository="gate", name="gate", home="/home/gate", request_path="/run/gate/request.json",
    uid=10001, default_environment={"EXAMPLE_METADATA_DISABLED": "true", "EXAMPLE_REGION": "test"},
    podman_wrappers=("gate-engine",),
)


@pytest.mark.parametrize("engine", ["podman", "/bin/podman", "/bin/gate-engine", "docker"])
def test_wrong_mount_owner_or_missing_seal_refuses_an_offline_run(engine: str) -> None:
    owner = "uid=10001,gid=10001" if engine == "docker" else "U"
    argv = sandbox.run_argv(
        engine, IMAGE, config=CONFIG, request=Path("/work/request.json"), clone=Path("/work/clone"),
        siblings="/work/siblings", name=NAME, environment={"Z": "last", "A": "first"},
    )
    assert argv == [
        engine, "run", "--pull=never", "--rm", "--name", NAME, "--network=none", "--read-only",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--memory=2g", "--pids-limit=4096",
        "--tmpfs", "/tmp:rw,exec,mode=1777", "--tmpfs", f"/home/gate:rw,exec,mode=0700,{owner}",
        "-e", "HOME=/home/gate", "-e", "STATE_DIRECTORY=/home/gate",
        "-e", "EXAMPLE_METADATA_DISABLED=true", "-e", "EXAMPLE_REGION=test",
        "-e", "GIT_TERMINAL_PROMPT=0", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", "/work/request.json:/run/gate/request.json:ro", "-v", "/work/clone:/src:ro",
        "-v", "/work/siblings:/fleet:ro", "-e", "FLEET_ROOT=/fleet", "-e", "FLEET_CHECKOUT_DIR=/fleet",
        "-e", "A=first", "-e", "Z=last", IMAGE, "/run/gate/request.json",
    ]
    assert set(sandbox.RUN_FLAGS.required) <= set(argv)
    assert not any(arg.startswith(sandbox.RUN_FLAGS.forbidden_prefixes) for arg in argv)


def test_named_siblings_do_not_expose_the_whole_fleet_or_make_extra_mounts_writable() -> None:
    argv = sandbox.run_argv(
        "podman", IMAGE, config=CONFIG, request=Path("/work/r"), clone=Path("/work/c"), name=NAME,
        siblings="/work/fleet", sibling_names=("example-lib",), extra_mounts=(("/work/tools", "/tools"),),
    )
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "-v"] == [
        "/work/r:/run/gate/request.json:ro", "/work/c:/src:ro",
        "/work/tools:/tools:ro", "/work/fleet/example-lib:/fleet/example-lib:ro",
    ]


@pytest.mark.parametrize("engine", ["podman", "/bin/podman"])
def test_slice_parent_fails_with_cgroupfs_and_an_empty_fleet_needs_no_mount(engine: str) -> None:
    argv = sandbox.run_argv(
        engine, IMAGE, config=CONFIG, request=Path("/work/r"), clone=Path("/work/c"),
        siblings="", name=NAME, cgroup_parent="batch.slice",
    )
    assert argv[:4] == [engine, "--cgroup-manager=systemd", "--runtime=runc", "run"]
    assert "--cgroup-parent=batch.slice" in argv
    assert all("/fleet" not in arg for arg in argv)


@pytest.mark.parametrize("engine", ["podman", "/bin/podman", "/bin/gate-engine", "docker"])
@pytest.mark.parametrize("proxy", ["", "http://proxy.invalid:80"])
def test_build_uses_the_platform_pull_and_network_options(engine: str, proxy: str) -> None:
    argv = [engine, "build"]
    if engine != "docker":
        argv += ["--pull=missing"]
    argv += ["-f", "/context/Containerfile", "-t", IMAGE, "--build-arg", f"INPUT_DIGEST={DIGEST}"]
    if engine != "docker" or proxy:
        argv += ["--network=host"]
    if proxy:
        argv += ["--build-arg", f"https_proxy={proxy}", "--build-arg", f"HTTPS_PROXY={proxy}"]
    argv += ["--secret", "id=ca,src=/cert", "/context"]
    build = sandbox.build_argv(engine, Path("/context"), DIGEST, config=CONFIG, proxy=proxy, ca="/cert")
    assert build == argv


def test_image_tag_cannot_drift_from_the_workers_local_image_pattern() -> None:
    assert sandbox.tag(DIGEST, repository="gate") == IMAGE
    assert sandbox.registry_tag(DIGEST, repository="registry.invalid/project/gate") == (
        f"registry.invalid/project/gate:{DIGEST}"
    )
    pattern = sandbox.image_ref_pattern("example.test")
    assert pattern.fullmatch(sandbox.tag(DIGEST, repository="example.test"))
    assert not pattern.fullmatch(f"example-test:{DIGEST[:16]}")
    assert not pattern.fullmatch(f"example.test:{DIGEST}")
    assert sandbox.run_name_pattern("gate").fullmatch(NAME)


def test_historical_recipes_hash_their_own_inputs_and_ignore_runtime_locks(tmp_path: Path) -> None:
    candidates = (("recipe", "Containerfile"), ("current", "current.lock"), ("retired", "retired.lock"))
    recipe = tmp_path / "recipe"
    recipe.write_bytes(b"COPY retired.lock /inputs/\n")
    old_lock = tmp_path / "retired"
    old_lock.write_bytes(b"old\n")
    digest = sandbox.input_digest(tmp_path, candidates)
    # Golden digest for Containerfile\\0<bytes>\\0retired.lock\\0old\\n\\0.
    assert digest == "8059b0bbd17eeb1854aaf154d4bf641409755efeea5b33e53bb6393bf2f57a36"
    (tmp_path / "siblings.lock").write_text("runtime-only")
    (tmp_path / "current").write_text("new")
    assert sandbox.input_digest(tmp_path, candidates) == digest
    old_lock.write_text("changed")
    assert sandbox.input_digest(tmp_path, candidates) != digest
    recipe.write_bytes(b"COPY current.lock /inputs/\n")
    old_lock.unlink()
    assert sandbox.image_inputs(tmp_path, candidates) == candidates[:2]
    assert sandbox.input_digest(tmp_path, candidates) != digest


@pytest.mark.parametrize(("siblings", "mount"), [("/host/fleet", "/fleet"), ("", "")])
def test_request_json_does_not_leak_host_paths_or_drop_recipe_fields(siblings: str, mount: str) -> None:
    payload = {"clone": "/host/checkout", "siblings": siblings, "sha": "a", "steps": ["suite"]}
    assert sandbox.container_request(RunRequest.model_validate(payload), config=CONFIG) == {
        **payload, "clone": "/src", "siblings": mount,
    }


def test_parser_keeps_the_last_object_amid_console_output() -> None:
    assert sandbox.parse_result('{"ok": false}\n{"ok": true}\n[]\nnoise\n') == {"ok": True}
    assert sandbox.parse_result("not json\n") == {}


def test_explicit_engine_never_falls_back_when_missing() -> None:
    available = {"podman": "/bin/podman", "docker": "/bin/docker", "wrapper": "/bin/wrapper"}
    assert sandbox.find_engine(which=available.get) == "podman"
    assert sandbox.find_engine("wrapper", which=available.get) == "wrapper"
    assert sandbox.find_engine("missing", which=available.get) is None
    del available["podman"]
    assert sandbox.find_engine(which=available.get) == "docker"


def test_no_engine_never_provisions_or_falls_back_to_a_host_run(tmp_path: Path) -> None:
    resolve_digest = Mock(side_effect=AssertionError("no engine available"))
    out = sandbox.run(
        RunRequest(), tmp_path, config=CONFIG, engine=None, resolve_digest=resolve_digest, cache_dir=tmp_path,
    )
    assert out.code == 2 and out.verdict == "no-verdict"
    resolve_digest.assert_not_called()


def test_missing_image_does_not_pull_or_start_a_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = Mock(return_value=subprocess.CompletedProcess([], 1, "", "image absent"))
    monkeypatch.setattr(sandbox.subprocess, "run", command)
    outcome = sandbox.run(
        RunRequest(), tmp_path, config=CONFIG, engine="podman", resolve_digest=lambda: DIGEST,
        cache_dir=tmp_path,
    )
    command.assert_called_once_with(
        ["podman", "image", "inspect", "--format", "{{.Id}}", IMAGE],
        capture_output=True, text=True, check=False,
    )
    assert outcome.verdict == "no-verdict"
    assert outcome.input_digest == DIGEST


def test_timeout_kills_the_named_container_in_the_same_slice_and_cleans_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    expired = subprocess.TimeoutExpired([], 130)
    command = Mock(side_effect=[expired, subprocess.CompletedProcess([], 0, "", "")])
    monkeypatch.setattr(sandbox.subprocess, "run", command)
    outcome = sandbox.run(
        RunRequest(timeout_s=10, coverage=True), tmp_path, config=CONFIG, engine="podman",
        resolve_digest=lambda: DIGEST, cache_dir=tmp_path, provision_image=lambda: "sha256:built",
        cgroup_parent="batch.slice",
    )
    call, kill = command.call_args_list
    argv = call.args[0]
    name = argv[argv.index("--name") + 1]
    assert sandbox.run_name_pattern("gate").fullmatch(name)
    assert "--memory=4g" in argv and call.kwargs["timeout"] == 130
    assert kill.args[0] == [*argv[:3], "kill", name]
    assert outcome.code == 2 and outcome.image_id == "sha256:built"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("exit_code", "result", "stderr", "verdict", "harness"),
    [
        (0, {"ok": True}, "", "green", ""),
        (1, {"ok": False}, "", "red", ""),
        (1, {"ok": True}, "", "no-verdict", "gate exit 1 contradicts its result"),
        (125, {}, "not started", "no-verdict", "gate exited 125 with no result: not started"),
        (1, {"ok": False}, "fetching https://user@download.invalid/pkg?key=x", "no-verdict",
         "GateCouldNotRun: runtime download forbidden in offline gate: https://download.invalid/pkg"),
    ],
)
def test_inconsistent_exit_or_offline_download_never_reports_a_gate_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_code: int, result: dict[str, object],
    stderr: str, verdict: str, harness: str,
) -> None:
    command = Mock(return_value=subprocess.CompletedProcess([], exit_code, json.dumps(result), stderr))
    monkeypatch.setattr(sandbox.subprocess, "run", command)
    outcome = sandbox.run(
        RunRequest(), tmp_path, config=CONFIG, engine="docker", resolve_digest=lambda: DIGEST,
        cache_dir=tmp_path, provision_image=lambda: "sha256:built",
    )
    assert outcome.verdict == verdict
    assert outcome.result.get("harness", "") == harness


def test_compressed_log_reveals_download_hidden_from_the_result_tail() -> None:
    quoted = "    subprocess.run(['curl', 'https://example.invalid/quoted'])"
    assert sandbox.runtime_download_url(quoted) == ""
    log = b"fetching https://download.invalid/pkg?key=x"
    packed = base64.b64encode(gzip.compress(log)).decode()
    assert sandbox.runtime_download({"artifacts": {"suite_log": packed}}, quoted) == "https://download.invalid/pkg"


def test_spool_preserves_exact_wire_keys_and_unknown_counts(tmp_path: Path) -> None:
    out = Outcome(
        code=1, result={"failing": ["test_x.py::test_y"], "tests_collected": 3, "tests_passed": True,
                        "covered_branches": 1, "branches": 2},
        input_digest=DIGEST, image_id="sha256:built", seconds=12.5, engine="podman",
    )
    record = sandbox.row(
        out, repo="example", sha="a", base="b", environment="gate", observed_at="2026-01-01T00:00:00Z",
        run_id="known-id",
    )
    path = sandbox.spool(record, tmp_path)
    expected = {
        "run_id": "known-id", "observed_at": "2026-01-01T00:00:00Z", "repo": "example",
        "commit_sha": "a", "base_sha": "b", "environment": "gate", "image_input_digest": DIGEST,
        "image_id": "sha256:built", "engine": "podman", "verdict": "red", "seconds": 12.5,
        "failing": ["test_x.py::test_y"], "harness": "", "queue_seconds": None, "placement": "",
        "tests_collected": 3, "tests_passed": None, "covered_statements": None, "statements": None,
        "covered_branches": 1, "branches": 2,
    }
    assert path.name == "known-id.json"
    assert path.read_text() == json.dumps(expected, sort_keys=True) + "\n"
    assert list(tmp_path.iterdir()) == [path]
    ordinary = tmp_path / "ordinary"
    ordinary.write_text("use the process umask")
    assert path.stat().st_mode == ordinary.stat().st_mode
    older = {key: value for key, value in expected.items() if key not in ("placement", "tests_collected")}
    restored = RunRecord.model_validate(older)
    assert restored.placement == "" and restored.tests_collected is None
    assert restored.model_dump(exclude_unset=True) == older
