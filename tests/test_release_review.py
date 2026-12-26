"""A release verifies every change merged since the previous release, using GitHub response fixtures."""
import subprocess
from typing import Any

import pytest
from test_release_channel import FAMILIES, HEAD, PUBLISHERS, REPO, SHA, URL, record, submitted

from praxis import release_review

ROOT = f"repos/{REPO}"
BASE = "d" * 40
MID = "e" * 40
MID_HEAD = "f" * 40
TIP_URL = URL
MID_URL = "https://github.com/example/project/pull/6#pullrequestreview-11"


def pull(number: int, merge: str, head: str, labels: list[str]) -> dict[str, Any]:
    return {"number": number, "merge_commit_sha": merge, "merged_at": "2026-01-01T00:00:00Z",
            "head": {"sha": head}, "base": {"ref": "main", "repo": {"full_name": REPO}},
            "labels": [{"name": label} for label in labels]}


def merged(responses: dict[str, object], number: int, merge: str, head: str, labels: list[str],
           reviews: list[dict[str, Any]] | None = None) -> None:
    association = [[{"number": number, "merge_commit_sha": merge}]]
    responses[f"{ROOT}/commits/{merge}/pulls?per_page=100"] = association
    responses[f"{ROOT}/pulls/{number}"] = pull(number, merge, head, labels)
    responses[f"{ROOT}/git/commits/{head}"] = {"tree": {"sha": f"tree-{merge}"}}
    responses[f"{ROOT}/git/commits/{merge}"] = {"tree": {"sha": f"tree-{merge}"}}
    responses[f"{ROOT}/pulls/{number}/reviews?per_page=100"] = [reviews or []]


def since_release(mid_labels: list[str], mid_reviews: list[dict[str, Any]] | None = None,
                  tip_labels: list[str] | None = None) -> dict[str, object]:
    """A previous release at BASE, then PR 6 merged at MID (a merge commit) and PR 7 squashed at SHA."""
    responses: dict[str, object] = {
        f"{ROOT}/releases?per_page=1": [{"tag_name": "v1"}],
        f"{ROOT}/releases/latest": {"body": f"- Version: 1\n- Source SHA: {BASE}\n- Wheel SHA-256: x\n"},
        f"{ROOT}/compare/{BASE}...{SHA}?per_page=100": [{"status": "ahead", "total_commits": 3, "commits": [
            {"sha": MID_HEAD, "parents": [{"sha": BASE}]},
            {"sha": MID, "parents": [{"sha": BASE}, {"sha": MID_HEAD}]},
            {"sha": SHA, "parents": [{"sha": MID}]},
        ]}],
    }
    merged(responses, 6, MID, MID_HEAD, mid_labels, mid_reviews)
    merged(responses, 7, SHA, HEAD, tip_labels or ["complexity:low"])
    return responses


def verify(monkeypatch: pytest.MonkeyPatch, responses: dict[str, object]) -> str:
    def github(path: str, *, paginate: bool = False) -> object:
        assert paginate == path.endswith("per_page=100")
        if isinstance(response := responses[path], Exception):
            raise response
        return response

    monkeypatch.setattr(release_review, "gh_api", github)
    return release_review.release_review(REPO, SHA, PUBLISHERS, FAMILIES)


def mid_pass() -> dict[str, Any]:
    return {**submitted(release_review.fenced(record(MID_HEAD)), commit=MID_HEAD), "html_url": MID_URL}


def test_waived_tip_does_not_release_an_unreviewed_earlier_change(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match=r"#6: missing exact-SHA cross-family PASS") as refused:
        verify(monkeypatch, since_release(["complexity:mid"]))
    assert "#7" not in str(refused.value)


def test_release_evidence_lists_every_change_since_the_last_release(monkeypatch: pytest.MonkeyPatch) -> None:
    assert verify(monkeypatch, since_release(["complexity:low"])) == "waived: [6]\nwaived: [7]"
    responses = since_release(["complexity:mid"], [mid_pass()], tip_labels=["complexity:high"])
    responses[f"{ROOT}/pulls/7/reviews?per_page=100"] = [[submitted(release_review.fenced(record()))]]
    assert verify(monkeypatch, responses) == f"{MID_URL}\n{TIP_URL}"


def test_first_parent_commit_without_a_merged_pull_request_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = since_release(["complexity:low"])
    responses[f"{ROOT}/commits/{MID}/pulls?per_page=100"] = [[]]
    with pytest.raises(ValueError, match=f"merged at main SHA {MID}"):
        verify(monkeypatch, responses)


@pytest.mark.parametrize("change", ["no source line", "diverged", "truncated", "unreached"])
def test_release_range_without_a_verified_previous_source_is_refused(
    monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    responses = since_release(["complexity:low"])
    compare: list[dict[str, Any]] = responses[f"{ROOT}/compare/{BASE}...{SHA}?per_page=100"]  # pyright: ignore[reportAssignmentType]
    if change == "no source line":
        responses[f"{ROOT}/releases/latest"] = {"body": "- Version: 1\n"}
    elif change == "diverged":
        compare[0]["status"] = "diverged"
    elif change == "truncated":
        compare[0]["total_commits"] = 300
    else:
        compare[0]["commits"][1]["parents"] = [{"sha": "0" * 40}]
    with pytest.raises(ValueError, match="source"):
        verify(monkeypatch, responses)


def test_unreadable_latest_release_is_not_read_as_a_first_release(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = since_release(["complexity:low"])
    responses[f"{ROOT}/releases/latest"] = subprocess.CalledProcessError(1, ["gh", "api"])
    with pytest.raises(subprocess.CalledProcessError):
        verify(monkeypatch, responses)


def first_release(labels: list[str], reviews: list[dict[str, Any]] | None = None) -> dict[str, object]:
    responses: dict[str, object] = {f"{ROOT}/releases?per_page=1": []}
    merged(responses, 7, SHA, HEAD, labels, reviews)
    return responses


def test_first_release_verifies_the_pull_request_merged_at_the_tip(monkeypatch: pytest.MonkeyPatch) -> None:
    assert verify(monkeypatch, first_release(["complexity:low"])) == "waived: [7]"
    responses = first_release(["complexity:mid"], [submitted(release_review.fenced(record()))])
    assert verify(monkeypatch, responses) == TIP_URL
    responses[f"{ROOT}/git/commits/{SHA}"] = {"tree": {"sha": "changed"}}
    with pytest.raises(ValueError, match="#7: missing exact-SHA"):
        verify(monkeypatch, responses)
    responses[f"{ROOT}/commits/{SHA}/pulls?per_page=100"] = [[]]
    with pytest.raises(ValueError, match="associated PR"):
        verify(monkeypatch, responses)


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
    if waived:
        assert verify(monkeypatch, first_release(labels)) == "waived: [7]"
    else:
        with pytest.raises(ValueError, match="#7: missing exact-SHA cross-family PASS"):
            verify(monkeypatch, first_release(labels))
