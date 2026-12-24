"""Release refusal paths use deterministic GitHub response and artifact fixtures."""
import json
import subprocess
import sys
import tomllib
from email.message import Message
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
PUBLISHER = "reviewer[bot]"
PUBLISHERS = {PUBLISHER}
FAMILIES = {"openai", "anthropic"}
URL = "https://github.com/example/project/pull/7#pullrequestreview-12"


def record(head: str = HEAD, author: str = "openai", reviewer: str = "anthropic",
           verdict: str = "pass") -> dict[str, Any]:
    return {"author_family": author, "reviewer_family": reviewer,
            "review_verdict": {"head": head, "verdict": verdict, "reason": "Reviewed", "findings": []}}


def submitted(body: str, commit: str = HEAD, login: str = PUBLISHER) -> dict[str, Any]:
    return {"state": "COMMENTED", "user": {"login": login}, "submitted_at": "2026-01-01T00:00:00Z",
            "html_url": URL, "commit_id": commit, "body": body}


def pass_review(*reviews: dict[str, Any], same_tree: bool = True) -> str:
    return release_review.pass_review(reviews, sha=SHA, head=HEAD, same_tree=same_tree,
                                      publishers=PUBLISHERS, families=FAMILIES)


def test_only_trusted_fenced_comment_is_release_evidence():
    good = submitted(release_review.fenced(record()))
    assert pass_review(good) == URL
    with pytest.raises(ValueError, match="missing exact-SHA"):
        pass_review({**good, "state": "APPROVED"}, submitted(good["body"], login="untrusted"),
                    submitted("PASS"))


def test_missing_verdict_is_refused():
    with pytest.raises(ValueError, match="missing exact-SHA"):
        pass_review()


@pytest.mark.parametrize("login", ["repository-owner", "other-app[bot]"])
def test_unlisted_publisher_verdict_is_ignored(login: str) -> None:
    policy = release_review.load_policy(release_review.POLICY_PATH)
    assert policy["review_publishers"] == ["ne-groomer[bot]"]
    with pytest.raises(ValueError, match="missing exact-SHA"):
        release_review.pass_review(
            [submitted(release_review.fenced(record()), login=login)], sha=SHA, head=HEAD, same_tree=True,
            publishers=policy["review_publishers"], families=policy["families"],
        )


def test_stale_verdict_is_refused():
    with pytest.raises(ValueError, match="missing exact-SHA"):
        pass_review(submitted(release_review.fenced(record(OLD)), commit=OLD))
    with pytest.raises(ValueError, match="stale verdict SHA"):
        pass_review(submitted(release_review.fenced(record(OLD))))


def test_same_family_verdict_is_refused():
    with pytest.raises(ValueError, match="same-family"):
        pass_review(submitted(release_review.fenced(record(reviewer="openai"))))


def test_changed_tree_requires_review_of_landed_sha():
    with pytest.raises(ValueError, match="missing exact-SHA"):
        pass_review(submitted(release_review.fenced(record())), same_tree=False)
    assert pass_review(submitted(release_review.fenced(record(SHA))), same_tree=False) == URL


def test_a_current_non_pass_verdict_refuses_publication_even_with_a_pass():
    with pytest.raises(ValueError, match="non-PASS"):
        pass_review(submitted(release_review.fenced(record())),
                    submitted(release_review.fenced(record(verdict="unclear"))))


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


def test_committed_release_policy_matches_schema() -> None:
    release_review.load_policy(release_review.POLICY_PATH)


@pytest.mark.parametrize("invalid", [
    {"families": ["openai"]},
    {"families": ["openai", "openai"]},
    {"families": ["openai", "anthropic\n"]},
    {"review_publishers": []},
    {"review_publishers": ["operator"]},
    {"review_publishers": ["--operator"]},
    {"review_publishers": ["Operator"]},
    {"unexpected": []},
])
def test_malformed_release_policy_is_refused(tmp_path: Path, invalid: dict[str, list[str]]) -> None:
    path = tmp_path / "release-policy.json"
    policy = {"families": sorted(FAMILIES), "review_publishers": sorted(PUBLISHERS), **invalid}
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="does not match the release policy schema"):
        release_review.load_policy(path)


def test_verdict_command_posts_comment_on_exact_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any] | None]] = []

    def github(path: str, *, body: dict[str, Any] | None = None) -> dict[str, Any]:
        calls.append((path, body))
        if body is None:
            return {"state": "open", "head": {"sha": HEAD}}
        return {"state": "COMMENTED", "commit_id": HEAD, "html_url": URL}

    monkeypatch.setattr(release_review, "gh_api", github)
    assert release_review.post_record(REPO, 7, HEAD, record(), FAMILIES) == URL
    assert calls[-1] == (f"repos/{REPO}/pulls/7/reviews",
                         {"commit_id": HEAD, "event": "COMMENT", "body": release_review.fenced(record())})
    with pytest.raises(ValueError, match="stale PR head"):
        release_review.post_record(REPO, 7, OLD, record(OLD), FAMILIES)
    with pytest.raises(ValueError, match="same-family"):
        release_review.post_record(REPO, 7, HEAD, record(reviewer="openai"), FAMILIES)
    malformed = record()
    malformed["review_verdict"].pop("findings")
    with pytest.raises(ValueError, match="shipped schema"):
        release_review.post_record(REPO, 7, HEAD, malformed, FAMILIES)
    assert len([body for _, body in calls if body is not None]) == 1


def test_release_review_requires_github_association_and_checks_trees(monkeypatch: pytest.MonkeyPatch) -> None:
    root = f"repos/{REPO}"
    responses: dict[str, object] = {
        f"{root}/commits/{SHA}/pulls?per_page=100": [[{"number": 7, "merge_commit_sha": SHA}]],
        f"{root}/pulls/7": {"number": 7, "merge_commit_sha": SHA, "merged_at": "2026-01-01T00:00:00Z",
                            "head": {"sha": HEAD}, "base": {"ref": "main", "repo": {"full_name": REPO}}},
        f"{root}/git/commits/{HEAD}": {"tree": {"sha": "shared"}},
        f"{root}/git/commits/{SHA}": {"tree": {"sha": "shared"}},
        f"{root}/pulls/7/reviews?per_page=100": [[submitted(release_review.fenced(record()))]],
    }

    def github(path: str, *, paginate: bool = False) -> object:
        assert paginate == ("per_page" in path)
        return responses[path]

    monkeypatch.setattr(release_review, "gh_api", github)
    assert release_review.release_review(REPO, SHA, PUBLISHERS, FAMILIES) == URL
    responses[f"{root}/git/commits/{SHA}"] = {"tree": {"sha": "changed"}}
    with pytest.raises(ValueError, match="missing exact-SHA"):
        release_review.release_review(REPO, SHA, PUBLISHERS, FAMILIES)
    responses[f"{root}/commits/{SHA}/pulls?per_page=100"] = [[]]
    with pytest.raises(ValueError, match="associated PR"):
        release_review.release_review(REPO, SHA, PUBLISHERS, FAMILIES)


@pytest.mark.parametrize("labels,waived", [
    (["complexity:low"], True),
    ([], False),
    (["complexity:mid"], False),
    (["complexity:high"], False),
    (["complexity:low", "complexity:mid"], False),
    (["complexity:unknown"], False),
])
def test_release_without_a_review_record_verifies_only_for_review_free_complexity(
    monkeypatch: pytest.MonkeyPatch, labels: list[str], waived: bool,
) -> None:
    root = f"repos/{REPO}"
    responses: dict[str, object] = {
        f"{root}/commits/{SHA}/pulls?per_page=100": [[{"number": 7, "merge_commit_sha": SHA}]],
        f"{root}/pulls/7": {"number": 7, "merge_commit_sha": SHA, "merged_at": "2026-01-01T00:00:00Z",
                            "head": {"sha": SHA}, "base": {"ref": "main", "repo": {"full_name": REPO}},
                            "labels": [{"name": label} for label in labels]},
    }
    if not waived:
        responses[f"{root}/pulls/7/reviews?per_page=100"] = [[]]

    def github(path: str, *, paginate: bool = False) -> object:
        assert paginate == ("per_page" in path)
        return responses[path]

    monkeypatch.setattr(release_review, "gh_api", github)
    if waived:
        assert release_review.release_review(REPO, SHA, PUBLISHERS, FAMILIES) == "waived: [7]"
    else:
        with pytest.raises(ValueError, match="missing exact-SHA cross-family PASS"):
            release_review.release_review(REPO, SHA, PUBLISHERS, FAMILIES)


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


def test_the_declared_repository_is_the_one_the_installed_package_reports():
    project_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(project_path.read_text(encoding="utf-8"))
    metadata = Message()
    metadata["Project-URL"] = f"Repository, {project['project']['urls']['Repository']}"
    assert release_channel.installed_releases() == release_channel.releases(metadata)
