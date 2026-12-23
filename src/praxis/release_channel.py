"""Verify CI and bind the tested wheel to a Praxis release candidate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import time
from email.message import Message
from email.parser import BytesParser
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

MANIFEST = "praxis-wheel.json"
HOST_LOCK = "praxis-host.lock"
HOST_DEPS = "host-deps.txt"
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:\.post[0-9]+)?")
FIRST_ANCHOR = "praxis-version/0.0.1"
FIRST_ANCHOR_COMMIT = "28a27740ce4fc3117d7c9bca57cfe64ef6fb8f3e"


#: Where releases are served, and the host lock each one publishes beside its wheel: every transitive
#: pin of the `host` extra with its hashes (CI compiles them into `HOST_DEPS`), then the wheel itself.
def releases(metadata: Message) -> str:
    repositories = [value.strip() for header in metadata.get_all("Project-URL", [])
                    for label, _, value in [header.partition(",")]
                    if label.strip() == "Repository"]
    if len(repositories) != 1 or not re.fullmatch(
        r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repositories[0],
    ):
        raise ValueError("the wheel declares no GitHub Repository URL")
    return repositories[0] + "/releases/download"


def installed_releases() -> str:
    return releases(cast(Message, importlib.metadata.metadata("praxis-sweep")))


def ensure_version_anchor() -> None:
    """Restore the initial anchor locally when the checkout has no reachable version tag."""
    describe = subprocess.run(
        ["git", "describe", "--tags", "--abbrev=0", "--match", "praxis-version/*"],
        capture_output=True, text=True, timeout=30,
    )
    if describe.returncode == 0:
        anchor = describe.stdout.strip()
        if not re.fullmatch(r"praxis-version/(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", anchor):
            raise ValueError("invalid Praxis version anchor")
        if anchor == "praxis-version/0.0.0":
            raise ValueError("Praxis version anchor must be greater than 0.0.0")
        return
    subprocess.run(["git", "merge-base", "--is-ancestor", FIRST_ANCHOR_COMMIT, "HEAD"],
                   check=True, timeout=30)
    subprocess.run(["git", "tag", FIRST_ANCHOR, FIRST_ANCHOR_COMMIT], check=True, timeout=30)


def github(path: str) -> Any:  # noqa: ANN401 - GitHub JSON wire result
    return json.loads(subprocess.check_output(["gh", "api", path], text=True, timeout=30))


def verify_release(repo: str, sha: str, tag: str, wheel: str, digest: str) -> None:
    root = f"repos/{repo}"
    release = github(f"{root}/releases/tags/{tag}")
    if release.get("immutable") is not True:
        subprocess.run(["gh", "release", "delete", tag, "--repo", repo, "--cleanup-tag", "--yes"],
                       check=True, timeout=60)
        raise ValueError(
            f"Release {tag} was not immutable and was deleted with its tag. Enable release immutability."
        )
    if github(f"{root}/git/ref/tags/{tag}")["object"]["sha"] != sha:
        raise ValueError(f"Release {tag} tag does not match the source SHA")
    if release["draft"] is not False or not any(
        asset.get("name") == wheel and asset.get("digest") == digest for asset in release["assets"]
    ):
        raise ValueError(f"Release {tag} does not contain the published tested wheel")


def successful_checks(run: dict[str, Any], jobs: list[dict[str, Any]], repo: str, sha: str) -> None:
    if (run["head_sha"] != sha or run["head_branch"] != "main" or run["event"] != "push"
            or run["head_repository"]["full_name"] != repo or run["path"] != ".github/workflows/ci.yml"
            or run["status"] != "completed" or run["conclusion"] != "success"):
        raise ValueError("main CI did not succeed at the exact source SHA")
    checks = [job for job in jobs if job["name"] == "checks"]
    if (len(checks) != 1 or checks[0]["head_sha"] != sha
            or checks[0]["status"] != "completed" or checks[0]["conclusion"] != "success"):
        raise ValueError("required checks job did not succeed at the exact source SHA")


def wait_for_ci(repo: str, sha: str) -> tuple[int, int]:
    root = f"repos/{repo}/actions"
    end = time.monotonic() + 720
    while time.monotonic() < end:
        matched = github(f"{root}/workflows/ci.yml/runs?branch=main&event=push&head_sha={sha}")
        if matched["total_count"] > 1:
            raise ValueError("multiple main CI runs for the same source SHA")
        if matched["total_count"] == 1:
            run = matched["workflow_runs"][0]
            if run["status"] == "completed":
                run_id, attempt = int(run["id"]), int(run["run_attempt"])
                jobs = github(f"{root}/runs/{run_id}/attempts/{attempt}/jobs?per_page=100")
                if jobs["total_count"] != len(jobs["jobs"]):
                    raise ValueError("incomplete CI jobs response")
                successful_checks(run, jobs["jobs"], repo, sha)
                return run_id, attempt
        time.sleep(10)
    raise ValueError("timed out waiting for main CI at the exact source SHA")


def wheel_metadata(directory: Path) -> tuple[Path, Message]:
    wheels = list(directory.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("expected exactly one tested wheel")
    wheel = wheels[0]
    with ZipFile(wheel) as archive:
        metadata, = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        headers = BytesParser().parsebytes(archive.read(metadata), headersonly=True)
    return wheel, headers


def wheel_binding(directory: Path, sha: str) -> dict[str, str]:
    wheel, headers = wheel_metadata(directory)
    version = headers["Version"]
    if (headers["Name"] != "praxis-sweep" or not version or not VERSION.fullmatch(version)
            or version.split(".post", 1)[0] == "0.0.0"
            or not re.fullmatch(rf"praxis_sweep-{re.escape(version)}-[A-Za-z0-9_.-]+[.]whl", wheel.name)):
        raise ValueError("invalid Praxis wheel metadata")
    with wheel.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    return {"version": version, "source_sha": sha, "sha256": digest, "wheel": wheel.name}


def verify_binding(directory: Path, sha: str) -> dict[str, str]:
    actual = wheel_binding(directory, sha)
    if json.loads((directory / MANIFEST).read_text(encoding="utf-8")) != actual:
        raise ValueError("tested wheel manifest does not match the wheel and source SHA")
    return actual


def host_lock(directory: Path, sha: str) -> None:
    """Write `HOST_LOCK`: the compiled dependencies, then the tested wheel at its release URL."""
    wheel = verify_binding(directory, sha)
    _, headers = wheel_metadata(directory)
    root = releases(headers)
    deps = (directory / HOST_DEPS).read_text(encoding="utf-8")
    line = (f"praxis-sweep @ {root}/v{wheel['version']}/{wheel['wheel']} \\\n"
            f"    --hash=sha256:{wheel['sha256']}\n")
    _ = (directory / HOST_LOCK).write_text(deps.rstrip("\n") + "\n" + line, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ensure-version-anchor")
    wait_ci = commands.add_parser("wait-ci")
    wait_ci.add_argument("repo")
    wait_ci.add_argument("sha")
    verify = commands.add_parser("verify-release")
    verify.add_argument("repo")
    verify.add_argument("sha")
    verify.add_argument("tag")
    verify.add_argument("wheel")
    verify.add_argument("digest")
    for operation in ("record-wheel", "verify-wheel", "host-lock"):
        command = commands.add_parser(operation)
        command.add_argument("directory", type=Path)
        command.add_argument("sha")
    args = parser.parse_args()
    if args.command == "ensure-version-anchor":
        ensure_version_anchor()
        return
    if not re.fullmatch(r"[0-9a-f]{40}", args.sha):
        parser.error("expected the full lowercase source SHA")
    if args.command == "wait-ci":
        run_id, attempt = wait_for_ci(args.repo, args.sha)
        print(run_id, attempt)
    elif args.command == "verify-release":
        try:
            verify_release(args.repo, args.sha, args.tag, args.wheel, args.digest)
        except (ValueError, subprocess.SubprocessError) as exc:
            parser.exit(1, f"release verification failed: {exc}\n")
    elif args.command == "record-wheel":
        manifest = wheel_binding(args.directory, args.sha)
        (args.directory / MANIFEST).write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    elif args.command == "host-lock":
        host_lock(args.directory, args.sha)
    else:
        print(json.dumps(verify_binding(args.directory, args.sha), sort_keys=True))


if __name__ == "__main__":
    main()
