"""Release refusal paths use deterministic GitHub response and artifact fixtures."""
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

from praxis import release_channel, release_review
from praxis.release_channel import (
    MANIFEST,
    successful_checks,
    verify_binding,
    wheel_binding,
)

SHA = "a" * 40
HEAD = "b" * 40
OLD = "c" * 40
REPO = "example/project"
URL = "https://github.com/example/project/pull/7#issuecomment-12"
WRITER, OUTSIDER = "maintainer", "drive-by"


def comment(body: str, login: str = WRITER, kind: str = "User", url: str = URL) -> dict[str, Any]:
    return {"user": {"login": login, "type": kind}, "body": body, "html_url": url}


CHANGE = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+new\n"
OTHER = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-old\n+other\n"
PARENT = "d" * 40


def verified(*comments: dict[str, Any], head: str = HEAD, landed: str = CHANGE, reviewed: str = CHANGE,
             labels: tuple[str, ...] = ("complexity:mid",),
             writers: frozenset[str] = frozenset({WRITER})) -> str:
    """`release_review.release_review` over fixed GitHub answers: one PR merged at SHA with `head`."""
    root = f"repos/{REPO}"
    responses: dict[str, object] = {
        f"{root}/commits/{SHA}/pulls?per_page=100": [[{"number": 7, "merge_commit_sha": SHA}]],
        f"{root}/pulls/7": {"number": 7, "merge_commit_sha": SHA, "merged_at": "2026-01-01T00:00:00Z",
                            "head": {"sha": head}, "base": {"ref": "main", "repo": {"full_name": REPO}},
                            "labels": [{"name": label} for label in labels]},
        f"{root}/commits/{SHA}": {"parents": [{"sha": PARENT}]},
        f"{root}/issues/7/comments?per_page=100": [list(comments)],
    }

    def github(path: str, *, paginate: bool = False) -> object:
        assert paginate == ("per_page" in path)
        if path.startswith(f"{root}/collaborators/"):
            login = path.split("/")[-2]
            return {"permission": "write" if login in writers else "read"}
        return responses[path]

    diffs = {f"{root}/commits/{SHA}": landed, f"{root}/compare/{PARENT}...{head}": reviewed}

    def diff(path: str) -> str:
        if path not in diffs:
            raise subprocess.CalledProcessError(1, ["gh", "api", path])
        return diffs[path]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(release_review, "gh_api", github)
        patch.setattr(release_review, "gh_diff", diff)
        return release_review.release_review(REPO, SHA, release_review.judge(REPO))


def refused(reason: str, *comments: dict[str, Any], **kwargs: Any) -> None:
    with pytest.raises(release_review.Refused) as caught:
        verified(*comments, **kwargs)
    assert caught.value.reason == reason


def test_the_newest_writer_pass_at_the_exact_head_releases_and_links_that_comment() -> None:
    older = "https://github.com/example/project/pull/7#issuecomment-1"
    newer = comment(f"PASS at head {HEAD}\n\nnotes")
    assert verified(comment(f"PASS at head {HEAD}", url=older), newer) == URL


def test_no_comment_is_refused() -> None:
    refused("no_pass_at_head")


def test_a_pass_at_a_different_head_is_refused() -> None:
    refused("no_pass_at_head", comment(f"PASS at head {OLD}"))


def test_a_fail_newer_than_the_pass_is_refused() -> None:
    refused("non_pass_verdict", comment(f"PASS at head {HEAD}"), comment(f"FAIL at head {HEAD}"))


def test_a_pass_from_an_identity_without_write_access_is_refused() -> None:
    refused("no_pass_at_head", comment(f"PASS at head {HEAD}", login=OUTSIDER))


def test_an_outsiders_fail_does_not_override_a_writers_pass() -> None:
    assert verified(comment(f"PASS at head {HEAD}"), comment(f"FAIL at head {HEAD}", login=OUTSIDER)) == URL


def test_an_app_comment_never_clears_a_release_even_with_write_access() -> None:
    refused("no_pass_at_head", comment(f"PASS at head {HEAD}", login="robot[bot]", kind="Bot"),
            writers=frozenset({"robot[bot]"}))


def test_a_verdict_not_on_the_first_line_is_not_a_verdict() -> None:
    refused("no_pass_at_head", comment(f"Looks fine.\nPASS at head {HEAD}"))


def test_a_squash_onto_a_newer_main_with_the_same_change_releases() -> None:
    newer_context = CHANGE.replace("@@ -1 +1 @@", "@@ -7 +7 @@")
    assert verified(comment(f"PASS at head {HEAD}"), landed=newer_context) == URL


def test_a_landed_change_that_differs_from_the_reviewed_head_is_refused() -> None:
    refused("landed_change_differs", comment(f"PASS at head {HEAD}"), landed=OTHER)


def test_an_unreadable_diff_is_refused() -> None:
    refused("diff_unreadable", comment(f"PASS at head {HEAD}"), landed="")
    refused("diff_unreadable", comment(f"PASS at head {HEAD}"), reviewed="not a diff\n")


def test_a_writers_pass_on_the_landed_commit_releases_a_changed_merge() -> None:
    assert verified(comment(f"PASS at head {SHA}"), landed=OTHER) == URL


def test_a_writers_fail_on_the_landed_commit_outweighs_a_pass_at_the_head() -> None:
    refused("non_pass_verdict", comment(f"PASS at head {HEAD}"), comment(f"FAIL at head {SHA}"))


def test_a_pass_at_the_landed_commit_counts_when_it_is_the_head() -> None:
    assert verified(comment(f"PASS at head {SHA}"), head=SHA) == URL


def test_unreadable_write_access_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def github(path: str, *, paginate: bool = False) -> object:
        raise subprocess.CalledProcessError(1, ["gh", "api", path])

    monkeypatch.setattr(release_review, "gh_api", github)
    with pytest.raises(release_review.Refused) as caught:
        release_review.judge(REPO)("someone")
    assert caught.value.reason == "permission_unreadable"


def test_a_main_commit_with_no_single_merged_pull_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def github(path: str, *, paginate: bool = False) -> object:
        return [list[object]()]

    monkeypatch.setattr(release_review, "gh_api", github)
    with pytest.raises(release_review.Refused) as caught:
        release_review.release_review(REPO, SHA, release_review.judge(REPO))
    assert caught.value.reason == "not_one_merged_pull"


@pytest.mark.parametrize("labels,waived", [
    (["complexity:low"], True),
    ([], False),
    (["complexity:mid"], False),
    (["complexity:high"], False),
    (["complexity:low", "complexity:mid"], False),
    (["complexity:unknown"], False),
])
def test_only_a_review_free_complexity_releases_without_a_review(labels: list[str], waived: bool) -> None:
    if waived:
        assert verified(labels=tuple(labels)) == "waived: [7]"
    else:
        refused("no_pass_at_head", labels=tuple(labels))


def test_mutable_release_deletes_release_and_tag_and_fails_job(monkeypatch: pytest.MonkeyPatch) -> None:
    tag = "v0.0.1"
    calls: list[list[str]] = []

    def github(path: str) -> dict[str, bool]:
        assert path == f"repos/{REPO}/releases/tags/{tag}"
        return {"immutable": False}

    def delete(args: list[str], *, check: bool, timeout: int) -> None:
        assert check and timeout > 0
        calls.append(args)

    monkeypatch.setattr(release_channel, "github", github)
    monkeypatch.setattr(release_channel.subprocess, "run", delete)
    command = ["release_channel", "verify-release", REPO, SHA, tag, "wheel", "sha256:test"]
    monkeypatch.setattr(sys, "argv", command)

    with pytest.raises(SystemExit) as failure:
        release_channel.main()
    assert failure.value.code == 1
    assert calls == [["gh", "release", "delete", tag, "--repo", REPO, "--cleanup-tag", "--yes"]]


def test_immutable_release_still_requires_exact_tag_and_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    tag = "v0.0.1"
    release = {"immutable": True, "draft": False, "assets": [{"name": "wheel", "digest": "sha256:test"}]}
    responses: dict[str, object] = {
        f"repos/{REPO}/releases/tags/{tag}": release,
        f"repos/{REPO}/git/ref/tags/{tag}": {"object": {"sha": SHA}},
    }

    def refuse_deletion(*_args: object, **_kwargs: object) -> None:
        pytest.fail("immutable releases must never be deleted")

    monkeypatch.setattr(release_channel, "github", responses.__getitem__)
    monkeypatch.setattr(release_channel.subprocess, "run", refuse_deletion)
    release_channel.verify_release(REPO, SHA, tag, "wheel", "sha256:test")
    with pytest.raises(ValueError, match="tag does not match the source SHA"):
        release_channel.verify_release(REPO, OLD, tag, "wheel", "sha256:test")
    with pytest.raises(ValueError, match="does not contain the published tested wheel"):
        release_channel.verify_release(REPO, SHA, tag, "wheel", "sha256:wrong")


def test_green_run_requires_exact_main_commit_and_green_checks_job():
    result = {"head_sha": SHA, "status": "completed", "conclusion": "success"}
    run = {**result, "head_branch": "main", "event": "push",
           "head_repository": {"full_name": REPO}, "path": ".github/workflows/ci.yml"}
    check = {**result, "name": "checks"}
    successful_checks(run, [check], REPO, SHA)
    with pytest.raises(ValueError, match="main CI did not succeed"):
        successful_checks({**run, "head_sha": OLD}, [check], REPO, SHA)
    with pytest.raises(ValueError, match="required checks job"):
        successful_checks(run, [{**check, "conclusion": "skipped"}], REPO, SHA)


def test_missing_version_anchor_is_recreated_from_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.PIPE, timeout=30).strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    git("commit", "-qm", "Main ancestor", "--allow-empty")
    base = git("rev-parse", "HEAD")
    monkeypatch.setattr(release_channel, "FIRST_ANCHOR_COMMIT", base)
    git("commit", "-qm", "Landed source", "--allow-empty")
    git("tag", "v1.0.0")
    assert git("tag", "--list", "praxis-version/*") == ""

    release_channel.ensure_version_anchor()
    assert git("rev-parse", release_channel.FIRST_ANCHOR) == base
    assert git("describe", "--long", "--tags", "--match", "praxis-version/*").startswith(
        f"{release_channel.FIRST_ANCHOR}-1-"
    )
    git("tag", "praxis-version/0.0.2")
    release_channel.ensure_version_anchor()
    assert git("describe", "--tags", "--match", "praxis-version/*") == "praxis-version/0.0.2"


def test_wheel_version_digest_and_source_sha_are_bound(tmp_path: Path):
    version = "0.0.1.post2"
    wheel = tmp_path / f"praxis_sweep-{version}-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(f"praxis_sweep-{version}.dist-info/METADATA",
                         f"Name: praxis-sweep\nVersion: {version}\n"
                         f"Project-URL: Repository, https://github.com/{REPO}\n")
    manifest = wheel_binding(tmp_path, SHA)
    assert manifest["version"] == version and manifest["wheel"] == wheel.name
    (tmp_path / MANIFEST).write_text(json.dumps(manifest))
    assert verify_binding(tmp_path, SHA) == manifest
    with pytest.raises(ValueError, match="manifest does not match"):
        verify_binding(tmp_path, OLD)
    with ZipFile(wheel, "a") as archive:
        archive.writestr("praxis/example.py", "print('changed after CI')")
    with pytest.raises(ValueError, match="manifest does not match"):
        verify_binding(tmp_path, SHA)


def lock_artifacts(directory: Path, project_urls: list[str]) -> dict[str, str]:
    version = "0.0.1.post2"
    wheel = directory / f"praxis_sweep-{version}-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(f"praxis_sweep-{version}.dist-info/METADATA",
                         f"Name: praxis-sweep\nVersion: {version}\n"
                         + "".join(f"Project-URL: {value}\n" for value in project_urls))
    manifest = wheel_binding(directory, SHA)
    (directory / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    (directory / release_channel.HOST_DEPS).write_text("# compiled host dependencies\n", encoding="utf-8")
    return manifest


def test_the_host_lock_carries_the_repository_the_wheel_declares(tmp_path: Path):
    owner, name = "example", "renamed"
    repository = f"https://github.com/{owner}/{name}"
    manifest = lock_artifacts(
        tmp_path, ["Documentation, https://example.invalid", f"Repository, {repository}"],
    )
    release_channel.host_lock(tmp_path, SHA)
    assert (tmp_path / release_channel.HOST_LOCK).read_text(encoding="utf-8") == (
        "# compiled host dependencies\n"
        f"praxis-sweep @ {repository}/releases/download/v{manifest['version']}/{manifest['wheel']} \\\n"
        f"    --hash=sha256:{manifest['sha256']}\n"
    )


def test_a_wheel_without_a_repository_url_publishes_no_lock(tmp_path: Path):
    lock_artifacts(tmp_path, [])
    with pytest.raises(ValueError, match=r"^the wheel declares no GitHub Repository URL$"):
        release_channel.host_lock(tmp_path, SHA)
    assert not (tmp_path / release_channel.HOST_LOCK).exists()


@pytest.mark.parametrize("project_urls", [
    [f"Repository, https://github.com/{REPO}"] * 2,
    ["Repository", f"Repository, https://github.com/{REPO}"],
    ["Homepage, https://github.com/example/project"],
    ["Repository, http://github.com/example/project"],
    ["Repository, https://example.invalid/example/project"],
    ["Repository, https://github.com/example/project/"],
    ["Repository, https://github.com/example/project?ref=main"],
    ["Repository, https://github.com/example/project#main"],
    ["Repository, https://github.com/example"],
    ["Repository, https://github.com/example/project/extra"],
    ["Repository, https://github.com/example/pro ject"],
    ["Repository, "],
])
def test_an_ambiguous_or_invalid_repository_url_publishes_no_lock(tmp_path: Path, project_urls: list[str]):
    lock_artifacts(tmp_path, project_urls)
    with pytest.raises(ValueError, match=r"^the wheel declares no GitHub Repository URL$"):
        release_channel.host_lock(tmp_path, SHA)
    assert not (tmp_path / release_channel.HOST_LOCK).exists()
