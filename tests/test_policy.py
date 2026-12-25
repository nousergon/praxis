"""What may land: the shared red-line classifier over the operator's policy file (`policy`)."""
import base64
import json
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
from adapter_support import RUBRIC, update_merge
from nousergon_lib.pr_rubric import check_rubric

from praxis import policy
from praxis.github import SUPERSEDED, GitHubError, HoldUnconfirmed

REPO = "example/ops"
#: Praxis's own GitHub login, as `records.github_login` reads it from the commit identity.
OWN = "praxis-fixture[bot]"
#: A person's login: whoever approves a red line and hands it to GitHub's merge.
PERSON = "a-person"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def commit(root: Path, path: str, text: str, message: str) -> str:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text)
    git(root, "add", path)
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, Path, str]:
    """The red-line policy file, and a target repository at its first commit."""
    root = tmp_path / "root"
    git(tmp_path, "init", "-q", "-b", "main", str(root))
    for key, value in (("user.name", "Example"), ("user.email", "test@example.invalid")):
        git(root, "config", key, value)
    (tmp_path / "redline.yaml").write_text("schema_version: 1\nguard_code: [scripts/guard.py]\n"
                                           "authority_paths: ['cost_gate/*']\n")
    return tmp_path / "redline.yaml", root, commit(root, "README.md", "x\n", "start")


def local_policy(redline: Path) -> policy.PolicyReader:
    def read(repo: str, base: str) -> policy.RedLinePolicy:
        try:
            return policy.load_policy(redline)
        except ValueError as exc:
            raise policy.Unavailable(f"red-line policy unreadable ({type(exc).__name__})") from None
    return read


def verdict(redline: Path, root: Path, base: str, head: str) -> dict[str, Any]:
    change = {"repo": REPO, "base": base, "head": head, "tracker_repo": "tracker", "tracker_issue": 1}
    return policy.policy(local_policy(redline), change,
                         root=root, ready_label="ready", found_done_gate=False,
                         read_issue=lambda repo, number: {"state": "open", "labels": [{"name": "ready"}]})


def test_an_ordinary_change_lands_and_a_red_line_is_reported_from_the_policy_file(
        setup: tuple[Path, Path, str]) -> None:
    """A red line (a trailer, an authority-bearing path, guard code) is reported with its lines and is
    no refusal: the landing opens it and never hands it to GitHub's merge (`landing_red_lines`)."""
    redline, root, base = setup
    plain = commit(root, "app.py", "x = 1\n", "plain")
    assert verdict(redline, root, base, plain) == {"head": plain, "allowed": True, "red_line": "",
                                                   "red_lines": []}
    declared = commit(root, "app.py", "x = 2\n", "declared\n\nRed-line: 1")
    assert verdict(redline, root, plain, declared)["red_line"].startswith("red line 1")
    assert verdict(redline, root, plain, declared)["red_lines"] == [1]
    bearing = commit(root, "cost_gate/rule.py", "y = 1\n", "cost gate")
    found = verdict(redline, root, declared, bearing)
    assert found["allowed"] is True and "authority-bearing" in found["red_line"]
    guard = commit(root, "scripts/guard.py", "z = 1\n", "guard")
    assert "red line 3" in verdict(redline, root, bearing, guard)["red_line"]


def test_an_unreadable_policy_file_refuses_the_head_instead_of_landing_it(
        setup: tuple[Path, Path, str]) -> None:
    redline, root, base = setup
    redline.write_text("schema_version: 2\n")
    refused = verdict(redline, root, base, commit(root, "app.py", "x = 1\n", "plain"))
    assert refused["allowed"] is False and refused["reason"].startswith("red-line policy unreadable (")


def test_intake_marks_red_line_work_from_the_landing_policy_and_an_unreadable_one_fails_the_tick(
        setup: tuple[Path, Path, str]) -> None:
    """Intake reads the same policy file as landing, so an issue is marked by the rules its draft
    will land under; one it cannot read raises, failing the tick."""
    redline, _, base = setup
    classify = policy.issue_classifier(lambda repo: local_policy(redline)(repo, base))
    assert classify(REPO, ["scripts/guard.py"], "t", "", []) == ["red_line"]
    assert classify(REPO, ["cost_gate/rule.py"], "t", "", []) == ["red_line"]
    assert classify(REPO, ["app.py"], "t", "", ["ready"]) == []
    redline.write_text("schema_version: 2\n")
    with pytest.raises(policy.Unavailable):
        classify(REPO, ["app.py"], "t", "", ["ready"])


class FakeGitHub:
    """A queue repository's pull request and GitHub's auto-merge answer."""

    def __init__(self, head: str, *, refuse: bool = False) -> None:
        self.head, self.refuse = head, refuse
        self.body, self.armed = "", False
        self.contexts = ["ci"]
        self.conclusion = "success"
        self.mergeable_state: str | None = None
        #: Whether the pull request merges while its auto-merge is being turned off.
        self.merges_on_disable, self.merged = False, False
        self.comments: list[object] = []
        #: The pull request's timeline events (merge-queue additions and removals).
        self.timeline: list[dict[str, object]] = []
        #: Who armed, queued or merged it, as GitHub reports the actor (None: unreadable).
        self.actor: str | None = OWN
        #: Whether the branch's pull request already exists (a landing that reuses it).
        self.existing = False
        #: Commits by SHA, three-dot comparisons by spec, and the update-branch requests received.
        self.commits: dict[str, object] = {}
        self.compares: dict[str, object] = {}
        self.updates: list[object] = []
        self.arm_calls = 0
        #: Dequeue requests received, and whether GitHub refuses to confirm them.
        self.dequeues, self.dequeue_refused = 0, False
        #: Whether the merge queue lands the pull request while the dequeue is being asked.
        self.merges_on_dequeue = False
        #: Ask-label requests received, and whether GitHub refuses them.
        self.asked: list[object] = []
        self.label_refused = False

    def __call__(self, method: str, path: str, body: object) -> Any:
        if method == "PUT" and path == f"/repos/{REPO}/pulls/7/update-branch":
            self.updates.append(body)
            return {}
        if path.startswith(f"/repos/{REPO}/commits/") and path.count("/") == 5:
            return self.commits.get(path.rsplit("/", 1)[1], {})
        if path.startswith(f"/repos/{REPO}/compare/"):
            return self.compares.get(path.rsplit("/compare/", 1)[1], {})
        if method == "POST" and path == f"/repos/{REPO}/issues/7/comments":
            self.comments.append(body)
            return body
        if method == "GET" and path.startswith(f"/repos/{REPO}/issues/7/comments?"):
            return self.comments
        if path.startswith(f"/repos/{REPO}/pulls?state=all"):
            return [{"number": 7, "state": "open", "html_url": "https://x/7"}] if self.existing else []
        if method == "POST" and path == f"/repos/{REPO}/pulls":
            self.body = str(cast(dict[str, object], body)["body"])
            return {"number": 7, "html_url": "https://x/7"}
        if method == "POST" and path == f"/repos/{REPO}/issues/7/labels":
            if body == {"labels": ["complexity:low"]}:
                return [{"name": "complexity:low"}]
            self.asked.append(body)
            if self.label_refused:
                raise GitHubError("label refused", 403)
            return [{"name": "complexity:low"}, *({"name": n} for n in cast(Any, body)["labels"])]
        if path == f"/repos/{REPO}/pulls/7":
            return {"number": 7, "node_id": "N", "state": "closed" if self.merged else "open",
                    "merged": self.merged, "head": {"sha": self.head},
                    "mergeable_state": self.mergeable_state, "draft": False,
                    "base": {"ref": "main"},
                    "merged_by": {"login": self.actor} if self.merged and self.actor else None,
                    "auto_merge": {"enabled_by": {"login": self.actor} if self.actor else None}
                    if self.armed else None}
        if path.startswith(f"/repos/{REPO}/rules/branches/main?"):
            return [{"type": "required_status_checks", "parameters": {
                "required_status_checks": [{"context": context} for context in self.contexts]}}]
        if path == f"/repos/{REPO}/branches/main":
            return {"protection": {"required_status_checks": {"contexts": []}}}
        if "/check-runs?" in path:
            return {"check_runs": [{"name": "ci", "status": "completed", "conclusion": self.conclusion}]}
        if "/statuses?" in path:
            return []
        if "/timeline" in path:
            return self.timeline
        if path == "/graphql" and "dequeuePullRequest" in str(body):
            self.dequeues += 1
            self.merged = self.merged or self.merges_on_dequeue
            if self.dequeue_refused:
                return {"errors": [{"message": "not removed"}]}
            self.timeline.append({"event": "removed_from_merge_queue", "created_at": "2026-01-01T00:05:00Z",
                                  "actor": {"login": "github-merge-queue[bot]"}})
            return {"data": {"dequeuePullRequest": {"mergeQueueEntry": {"id": "MQE"}}}}
        if path == "/graphql" and "disablePullRequestAutoMerge" in str(body):
            self.armed, self.merged = False, self.merges_on_disable
            return {"data": {"disablePullRequestAutoMerge": {"pullRequest": {"autoMergeRequest": None}}}}
        if path == "/graphql":
            self.arm_calls += 1
        if path == "/graphql" and not self.refuse:
            self.armed = True
            return {"data": {"enablePullRequestAutoMerge": {"pullRequest": {"autoMergeRequest": {}}}}}
        if path == "/graphql":
            return {"errors": [{"message": "no"}]}
        raise AssertionError(path)


def queued(actor: str | None) -> dict[str, object]:
    """A merge-queue addition timeline event by `actor` (None: GitHub names none)."""
    return {"event": "added_to_merge_queue", "created_at": "2026-01-01T00:00:00Z",
            **({"actor": {"login": actor}} if actor else {})}


def payload(base: str, head: str, marks: list[str] | None = None) -> dict[str, Any]:
    return {"repo": REPO, "base": base, "head": head, "target": "main", "branch": "praxis/c",
            "specification": {"marks": marks or [], "complexity": "low"}, "rubric": RUBRIC}


@pytest.mark.parametrize(("message", "marks"), [("plain", []), ("declared\n\nRed-line: 1", []),
                                               ("plain", ["red_line"]), ("plain", ["unclassified"])])
def test_a_red_line_pull_request_is_never_handed_to_github_on_any_route(
        setup: tuple[Path, Path, str], message: str, marks: list[str]) -> None:
    """2026-12-22: the queue route armed GitHub's auto-merge on every pull request, red line or not,
    relying on a red-line check the target repositories do not run. A red line found on the exact
    range, or named by the item's marks, is opened with its `Red-line:` trailer and left open for a
    person: never armed, recorded `auto_merge: false`. The native route's half is
    `test_an_unmarked_item_whose_diff_crosses_a_red_line_is_not_armed`."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", message)
    gh = FakeGitHub(head)
    receipt = policy.land(local_policy(redline), gh, payload(base, head, marks), root=root,
                          message="Implement x\n\nTracker: t", own=OWN)
    lines = [1] if message != "plain" else [3] if marks else []
    red = bool(lines)
    assert receipt["red_lines"] == lines and receipt["auto_merge"] is not red and gh.armed is not red
    assert (f"Red-line: {lines[0]}" in gh.body) if red else "Red-line" not in gh.body
    assert gh.arm_calls == (0 if red else 1)
    assert gh.body.startswith("Tracker: t") and check_rubric(gh.body) == []
    item = {**payload(base, head, marks), **receipt}
    assert policy.state(gh, item, root=root, own=OWN) == {"state": "open"}
    assert gh.armed is not red
    gh.head = "e" * 40
    assert policy.state(gh, {**payload(base, head, marks), **receipt}, root=root, own=OWN) == {
        "state": "ejected", "reason": (
            "pull request no longer matches the recorded head" if red else
            "the head moved by a commit that is not GitHub's update merge of its base")}


@pytest.mark.parametrize(("receipt", "handed"), [
    ({"auto_merge": True, "red_lines": []}, True),
    ({"auto_merge": True, "red_lines": [1]}, False),
    ({"auto_merge": True, "red_lines": [3]}, False),
    ({"auto_merge": True, "red_lines": [1, 2]}, False),
    ({"auto_merge": False, "red_lines": []}, False),
    ({"auto_merge": None, "red_lines": []}, False),
    ({"auto_merge": True}, False),
    ({"auto_merge": True, "red_lines": None}, False),
    ({"red_lines": []}, False),
    ({"auto_merge": True, "red_lines": "1"}, False),
    ({"auto_merge": True, "reviewed_red_line": True}, False),
    ({}, False),
])
def test_the_queue_route_and_the_native_route_agree_on_a_handed_merge(
        setup: tuple[Path, Path, str], receipt: dict[str, object], handed: bool) -> None:
    """The queue state step reads a receipt handed to GitHub's merge through `policy.hands_merge`,
    the rule `landing_step` and the native state step use, instead of re-deriving it: the same
    receipt gives the same answer through both. A handed one is kept armed and waiting; any other
    is held as on the native route (`landing_red_lines` names a red line, or the receipt records
    none, as a recovered or older landing), so the two rule copies cannot drift apart."""
    _, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    item = {**payload(base, head), "pull": 7, **receipt}
    assert policy.hands_merge(item) is handed
    gh = FakeGitHub(head)
    gh.armed = True
    assert policy.state(gh, item, root=root, own=OWN) == {"state": "open"}
    # Praxis's own auto-merge survives exactly when the shared rule hands the pull request.
    assert gh.armed is handed
    if not handed:
        assert gh.arm_calls == 0


@pytest.mark.parametrize(("marks", "label"), [(["red_line"], "ask"), ([], "ask"), (["red_line"], None)])
def test_a_held_red_line_pull_request_carries_the_ask_label(
        setup: tuple[Path, Path, str], marks: list[str], label: str | None) -> None:
    """A pull request Praxis holds for a person because its change is on a red line is labelled
    with the operator's ask label once, so it is on the person's list of asks; one handed to
    GitHub's merge is not, no label configured puts none on, and no state pass adds or removes it."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    receipt = policy.land(local_policy(redline), gh, payload(base, head, marks), root=root,
                          message="Implement x\n\nTracker: t", own=OWN, ask_label=label)
    assert gh.asked == ([{"labels": [label]}] if marks and label else [])
    item = {**payload(base, head, marks), **receipt}
    assert policy.state(gh, item, root=root, own=OWN) == {"state": "open"}
    assert len(gh.asked) == (1 if marks and label else 0)


def test_a_label_failure_never_changes_the_hold(
        setup: tuple[Path, Path, str], caplog: pytest.LogCaptureFixture) -> None:
    """GitHub refusing the ask label is logged with its reason; the pull request is still held:
    opened with its trailer, never armed, recorded `auto_merge: false`."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    gh.label_refused = True
    with caplog.at_level("WARNING", logger="praxis.github"):
        receipt = policy.land(local_policy(redline), gh, payload(base, head, ["red_line"]), root=root,
                              message="Implement x\n\nTracker: t", own=OWN, ask_label="ask")
    assert receipt["red_lines"] == [3] and receipt["auto_merge"] is False and not gh.armed
    assert gh.arm_calls == 0 and "Red-line: 3" in gh.body
    assert "outcome=failed reason=label refused (403)" in caplog.text


@pytest.mark.parametrize("recorded", [{"red_lines": [1]}, {"reviewed_red_line": True}, {}])
def test_an_armed_queue_red_line_found_at_state_is_disarmed(
        setup: tuple[Path, Path, str], recorded: dict[str, object]) -> None:
    """A red line armed before the one rule (its receipt names its red lines, or records them the
    old way, or not at all, as a recovered landing) is disarmed at the next state pass and never
    re-armed. The native route's half is `test_an_armed_red_line_found_at_state_is_disarmed`."""
    _, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    gh.armed = True
    item = {**payload(base, head), "pull": 7, "auto_merge": True, **recorded}
    assert policy.state(gh, item, root=root, own=OWN) == {"state": "open"}
    assert not gh.armed and gh.arm_calls == 0


def test_a_queue_pull_request_behind_its_base_is_updated_before_its_old_checks_settle_it(
        setup: tuple[Path, Path, str]) -> None:
    """2026-12-22: an armed Praxis pull request waited for hours `behind` a base that requires
    up-to-date branches, its required check red for a cause since fixed on the base; auto-merge
    never updates a branch. The queue state step asks GitHub to update it pinned to the recorded
    head before any decision from the old head's checks: it stays armed and waiting. A red line is
    never updated: its approval is at its exact head."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    item = payload(base, head)
    receipt = policy.land(local_policy(redline), gh, item, root=root, message="Implement x", own=OWN)
    gh.mergeable_state, gh.conclusion = "behind", "failure"
    assert policy.state(gh, {**item, **receipt}, root=root, own=OWN) == {"state": "open"}
    assert gh.updates == [{"expected_head_sha": head}] and gh.armed
    gh.updates.clear()
    red_line = {**item, **receipt, "red_lines": [1], "auto_merge": False}
    assert policy.state(gh, red_line, root=root, own=OWN)["state"] == "checks_red"
    assert gh.updates == []


def _moved(setup: tuple[Path, Path, str], tmp_path: Path, variant: str) -> tuple[FakeGitHub, dict[str, Any]]:
    """A queue landing whose head GitHub's update-branch moved (`adapter_support.update_merge`)."""
    redline, root, _ = setup
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "-q", "origin", "main")
    head, upstream, moved = update_merge(remote, tmp_path / "author", variant)
    git(root, "fetch", "-q", "origin", "refs/pull/7/head")  # the reviewed head, as the draft left it
    gh = FakeGitHub(head)
    item = {**payload(git(root, "rev-parse", "HEAD"), head), "branch": "feature"}
    receipt = policy.land(local_policy(redline), gh, {**item, "base": head}, root=root,
                          message="Implement x", own=OWN)
    gh.head = moved
    gh.commits[moved] = {"parents": [{"sha": head}, {"sha": upstream}]}
    gh.compares[f"{upstream}...main"] = {"status": "identical"}
    return gh, {**item, **receipt}


def test_a_queue_head_moved_by_githubs_update_merge_is_followed_and_rearmed(
        setup: tuple[Path, Path, str], tmp_path: Path) -> None:
    """The merge Git computes of the base into the recorded head is the moved head's exact tree:
    it is followed, graded and returned for the ledger, and auto-merge is handed that head."""
    gh, item = _moved(setup, tmp_path, "true")
    gh.armed = False
    assert policy.state(gh, item, root=setup[1], own=OWN) == {"state": "open", "head": gh.head}
    assert gh.armed


def test_a_followed_queue_head_already_merged_settles_merged_without_rearming(
        setup: tuple[Path, Path, str], tmp_path: Path) -> None:
    """Codex on #173 round 2: auto-merge can complete between the update and the next poll. The
    followed head's terminal state is read and settled first; a merged pull request is never handed
    to auto-merge again (GitHub refuses that, which would read as a retry forever)."""
    gh, item = _moved(setup, tmp_path, "true")
    gh.merged, gh.refuse, gh.armed, gh.arm_calls = True, True, False, 0
    answer = policy.state(gh, item, root=setup[1], own=OWN)
    assert answer["state"] == "merged" and answer["head"] == gh.head
    assert gh.arm_calls == 0


@pytest.mark.parametrize("variant", ["both_sides", "dropped"])
def test_a_queue_update_merge_whose_tree_is_not_the_true_merge_is_never_followed(
        setup: tuple[Path, Path, str], tmp_path: Path, variant: str) -> None:
    """Codex on #173: a path both sides changed given other content, or a base-only change dropped,
    has the right parents but not the merge's tree; it is not followed and never re-armed."""
    gh, item = _moved(setup, tmp_path, variant)
    answer = policy.state(gh, item, root=setup[1], own=OWN)
    assert answer == {"state": "ejected", "reason": (
        "the moved head's tree is not the merge of its base into the reviewed head")}
    assert not gh.armed


def test_a_queue_red_line_receipt_is_never_followed(setup: tuple[Path, Path, str], tmp_path: Path) -> None:
    """A red line stays pinned to the head its approval names, even for a true update merge."""
    gh, item = _moved(setup, tmp_path, "true")
    assert policy.state(gh, {**item, "red_lines": [1], "auto_merge": False}, root=setup[1], own=OWN) == {
        "state": "ejected", "reason": "pull request no longer matches the recorded head"}


@pytest.mark.parametrize("recorded", [{"red_lines": [1], "auto_merge": False}, {"auto_merge": True}])
def test_a_red_line_already_in_the_merge_queue_is_removed_from_it(
        setup: tuple[Path, Path, str], recorded: dict[str, object]) -> None:
    """Codex on #181: the hold turned auto-merge off, but the asynchronous merge enqueues a pull
    request with no auto-merge request to turn off, so a red line the old code had queued stayed in
    the merge queue and landed once its checks passed. The hold removes it from the queue, counted
    only on GitHub's confirmation; the queue's removal is the hold's own, so the pull request still
    waits open for a person. Unconfirmed, the state step fails (`HoldUnconfirmed`) and never reads
    the hold as done."""
    _, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    gh.timeline = [queued(OWN)]
    item = {**payload(base, head), "pull": 7, **recorded}
    assert policy.state(gh, item, root=root, own=OWN) == {"state": "open"}
    assert gh.dequeues == 1 and gh.timeline[-1]["event"] == "removed_from_merge_queue"
    assert policy.state(gh, item, root=root, own=OWN) == {"state": "open"} and gh.dequeues == 1
    refusing = FakeGitHub(head)
    refusing.timeline, refusing.dequeue_refused = list(gh.timeline[:1]), True
    with pytest.raises(HoldUnconfirmed):
        policy.state(refusing, item, root=root, own=OWN)
    # The queue lands it while the dequeue is asked (GitHub refusing, or confirming, the removal):
    # a red line merged with no approval, never reported held.
    for refused in (True, False):
        merging = FakeGitHub(head)
        merging.timeline, merging.merges_on_dequeue = list(gh.timeline[:1]), True
        merging.dequeue_refused = refused
        assert policy.state(merging, item, root=root, own=OWN) == {
            "state": "unapproved_merge", "reason": "Praxis's own identity merged it while Praxis held it"}


@pytest.mark.parametrize("armed", [False, True])
def test_a_red_line_a_person_put_in_the_merge_queue_is_left_there(
        setup: tuple[Path, Path, str], armed: bool) -> None:
    """Codex on #181 at 71272f41: the hold dequeued every merge-queue entry, reading only the event's
    name and time, so a red line Brian approved and queued himself (the normal path) was taken out
    again at the next state pass. Only what Praxis's own login did is undone: a person's entry, or
    auto-merge a person turned on, is their handoff, left and recorded with their login, never
    paged. An actor GitHub does not name fails closed: nothing is dequeued and the hold is
    unconfirmed (`merge_hold_unconfirmed`), never an unapproved merge."""
    _, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    item = {**payload(base, head), "pull": 7, "red_lines": [1], "auto_merge": False}
    gh = FakeGitHub(head)
    gh.actor, gh.armed = PERSON, armed
    gh.timeline = [] if armed else [queued(PERSON)]
    assert policy.state(gh, item, root=root, own=OWN) == {
        "state": "open", "handoff": PERSON, "reason": f"handed off: {PERSON} handed it to GitHub's merge"}
    assert gh.dequeues == 0 and gh.armed is armed
    unread = FakeGitHub(head)
    unread.actor, unread.armed = None, armed
    unread.timeline = [] if armed else [queued(None)]
    with pytest.raises(HoldUnconfirmed):
        policy.state(unread, item, root=root, own=OWN)
    assert unread.dequeues == 0 and unread.armed is armed


@pytest.mark.parametrize(("merger", "answer"), [
    (PERSON, {"state": "merged", "merged_by": PERSON, "reason": f"merged by {PERSON}"}),
    (OWN, {"state": "unapproved_merge", "reason": "Praxis's own identity merged it while Praxis held it"}),
    (None, HoldUnconfirmed)])
def test_a_held_red_line_is_settled_by_who_merged_it(
        setup: tuple[Path, Path, str], merger: str | None, answer: object) -> None:
    """Codex on #181 at 71272f41: a merge of a held pull request was called unapproved without
    reading who merged it. A person's merge (`merged_by`) is their handoff, landed with their login;
    Praxis's own is unapproved and pages; an unread one is an unconfirmed hold, never unapproved."""
    _, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    item = {**payload(base, head), "pull": 7, "red_lines": [1], "auto_merge": False}
    gh = FakeGitHub(head)
    gh.actor, gh.merged = merger, True
    if isinstance(answer, dict):
        assert policy.state(gh, item, root=root, own=OWN) == answer
    else:
        with pytest.raises(HoldUnconfirmed):
            policy.state(gh, item, root=root, own=OWN)


@pytest.mark.parametrize("marks", [["red_line"], []])
def test_a_red_check_never_cancels_a_persons_auto_merge(setup: tuple[Path, Path, str],
                                                        marks: list[str]) -> None:
    """Codex on #181 at 7c0762e0: a landing that reused its existing pull request, and every state
    pass after it, turned auto-merge off on a failed required check without asking who turned it
    on, so a maintainer's auto-merge on a red line was cancelled on every land while checks stayed
    red. Only Praxis's own auto-merge is ever turned off (`github.release`). The native half is
    `test_a_native_red_check_never_cancels_a_persons_auto_merge`."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    gh.existing, gh.armed, gh.actor, gh.conclusion = True, True, PERSON, "failure"
    item = payload(base, head, marks)
    receipt = policy.land(local_policy(redline), gh, item, root=root, message="Implement x", own=OWN)
    assert receipt["reason"] == "required checks red: ci" and gh.armed and gh.arm_calls == 0
    answer = policy.state(gh, {**item, **receipt, "pull": 7}, root=root, own=OWN)
    assert answer["state"] in ("open", "checks_red") and gh.armed
    handed: dict[str, Any] = {**item, "pull": 7, "red_lines": list[int](), "auto_merge": True}
    assert policy.state(gh, handed, root=root, own=OWN)["state"] == "checks_red" and gh.armed
    gh.actor = OWN
    assert policy.state(gh, handed, root=root, own=OWN)["state"] == "checks_red" and not gh.armed


def test_the_queue_state_step_marks_a_pull_request_conflicting_with_its_base_superseded(
        setup: tuple[Path, Path, str]) -> None:
    """A queue route's pull request whose base now conflicts with it (`mergeable_state` dirty) is
    never read as open with green checks: its auto-merge is off, it is commented `SUPERSEDED` and
    left open, and it reads conflicted."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    item = payload(base, head)
    receipt = policy.land(local_policy(redline), gh, item, root=root, message="Implement x", own=OWN)
    gh.mergeable_state = "dirty"
    assert policy.state(gh, {**item, **receipt}, root=root, own=OWN) == {"state": "conflicted"}
    assert gh.comments == [{"body": SUPERSEDED}] and not gh.armed


def test_a_dirty_pr_still_in_the_merge_queue_keeps_waiting(setup: tuple[Path, Path, str]) -> None:
    """Codex on #163 round 4: `merge-async` queues a pull request without auto-merge, so turning
    auto-merge off does not stop it; a dirty one still queued could land after its item was
    redrafted. It waits open until the queue removes it."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    item = payload(base, head)
    receipt = policy.land(local_policy(redline), gh, item, root=root, message="Implement x", own=OWN)
    gh.mergeable_state = "dirty"
    gh.timeline = [queued(OWN)]
    assert policy.state(gh, {**item, **receipt}, root=root, own=OWN)["state"] != "conflicted"


def test_a_conflicted_queue_pr_that_merges_before_its_auto_merge_is_off_settles_merged(
        setup: tuple[Path, Path, str]) -> None:
    """Codex on #163: a conflicted pull request that landed while Praxis acted on it must not settle
    superseded; the read after auto-merge is off says merged at the reviewed head."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    item = payload(base, head)
    receipt = policy.land(local_policy(redline), gh, item, root=root, message="Implement x", own=OWN)
    gh.armed, gh.mergeable_state, gh.merges_on_disable = True, "dirty", True
    assert policy.state(gh, {**item, **receipt}, root=root, own=OWN) == {"state": "merged"}


def test_queue_refuses_unprotected_landing_and_disarms_when_its_required_check_fails(
        setup: tuple[Path, Path, str]) -> None:
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    gh.contexts = []
    item = payload(base, head)
    receipt = policy.land(local_policy(redline), gh, item, root=root, message="Implement x", own=OWN)
    assert not gh.armed and not receipt["auto_merge"]
    assert policy.state(gh, {**item, **receipt}, root=root, own=OWN) == {
        "state": "unknown", "reason": "its base branch requires no status check: main",
    }

    gh.contexts = ["ci"]
    receipt = policy.land(local_policy(redline), gh, item, root=root, message="Implement x", own=OWN)
    assert gh.armed
    gh.conclusion = "failure"
    assert policy.state(gh, {**item, **receipt}, root=root, own=OWN) == {
        "state": "checks_red", "reason": "required checks red: ci",
    }
    assert not gh.armed


def test_an_unreadable_or_unclassified_range_lands_as_red_line_3(setup: tuple[Path, Path, str]) -> None:
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    policy.land(local_policy(redline), gh, payload(base, head, ["unclassified"]),
                root=root, message="Implement x", own=OWN)
    assert "Red-line: 3" in gh.body
    redline.write_text("schema_version: 2\n")
    gh = FakeGitHub(head)
    policy.land(local_policy(redline), gh, payload(base, head), root=root, message="Implement x", own=OWN)
    assert "Red-line: 3" in gh.body


def test_github_refusing_auto_merge_fails_the_landing_step(setup: tuple[Path, Path, str]) -> None:
    """No receipt claims a hand-over GitHub refused: the step fails, and the runner's step-failure
    path reports it."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    with pytest.raises(GitHubError, match="GitHub refused auto-merge"):
        policy.land(local_policy(redline), FakeGitHub(head, refuse=True), payload(base, head),
                    root=root, message="x", own=OWN)
    assert policy.state(lambda method, path, body: {"head": None}, {**payload(base, head), "pull": 7},
                        root=root, own=OWN) == {"state": "unknown"}



@pytest.mark.parametrize("inventory_present", [True, False])
def test_target_authority_only_path_and_missing_inventory_use_the_exact_base(
        setup: tuple[Path, Path, str], inventory_present: bool) -> None:
    _, root, base = setup
    head = commit(root, "role/authority-only.txt", "x", "plain")

    def read(method: str, path: str, body: object) -> object:
        assert method == "GET" and path.endswith(f"?ref={base}")
        if "/contents/redline-policy.yaml?" in path:
            data = "schema_version: 1"
        elif inventory_present:
            data = json.dumps({"schema": "never-merge-sets/1", "authority_bearing_repo": REPO,
                               "authority_bearing_paths": ["role/authority-only.txt"],
                               "repo_authority_bearing_paths": {}})
        else:
            raise GitHubError("HTTP 404", 404)
        return {"type": "file", "encoding": "base64", "content": base64.b64encode(data.encode()).decode()}

    def rules(repo: str, revision: str) -> policy.RedLinePolicy:
        return policy.target_rules(read, repo, revision, authority_inventory="authority.json")

    found = policy.policy(rules, {**payload(base, head), "tracker_repo": "tracker", "tracker_issue": 1},
                          root=root, ready_label="ready", found_done_gate=False,
                          read_issue=lambda repo, number: {"state": "open", "labels": [{"name": "ready"}]})
    assert found["red_line"].startswith("red line 3")
    assert found["allowed"] is inventory_present
    if inventory_present:
        assert "authority-bearing" in found["red_line"]
    else:
        assert "authority inventory unreadable" in found["reason"]



def test_unreadable_range_refuses_with_a_red_line_and_the_cause(tmp_path: Path) -> None:
    change = {**payload("a" * 40, "b" * 40), "tracker_repo": "tracker", "tracker_issue": 1}
    def unavailable_issue(repo: str, number: int) -> dict[str, Any]:
        pytest.fail("the unreadable range must refuse first")

    result = policy.policy(lambda repo, sha: policy.DEFAULT_POLICY, change, root=tmp_path,
                           ready_label="ready", found_done_gate=False, read_issue=unavailable_issue)
    assert result["allowed"] is False
    assert result["reason"] == "the range could not be classified (CalledProcessError)"
    assert result["red_line"].startswith("red line 3")



class FakeTransport:
    """A `Transport` answering a target's redline-policy.yaml and the Git tree and blobs it names,
    recording every read so a test can check the revision each one was pinned to."""

    def __init__(self, base: str, files: dict[str, str], *, truncated: bool = False) -> None:
        self.base, self.files, self.truncated = base, files, truncated
        self.reads: list[str] = []

    def __call__(self, method: str, path: str, body: object) -> Any:
        assert method == "GET", method
        self.reads.append(path)
        if "/contents/" in path:
            assert path.endswith(f"?ref={self.base}"), path
            target = path.split("/contents/", 1)[1].split("?", 1)[0]
            if target not in self.files:
                raise GitHubError("HTTP 404", 404)
            data = self.files[target]
            return {"type": "file", "encoding": "base64",
                    "content": base64.b64encode(data.encode()).decode()}
        if "/git/trees/" in path:
            assert path.endswith(f"?recursive=1&ref={self.base}") or f"?ref={self.base}" in path, path
            return {"sha": self.base, "truncated": self.truncated,
                    "tree": [{"path": path, "type": "blob", "sha": "0" * 40} for path in self.files]}
        raise AssertionError(path)


REDLINE_WITH_GLOBS = "schema_version: 1\nruleset_globs: ['rulesets/*.json']\n"
RULESET_WITH_GATE = ("schema_version: 1\nrules: [{type: required_status_checks, "
                     "parameters: {required_status_checks: [{context: gate}]}}]\n")


def test_target_rules_read_ruleset_globs_at_the_exact_base_and_fail_closed() -> None:
    """A target's `ruleset_globs` are staged from the exact base and their required status checks
    become the red-line guard contexts; a truncated tree or a glob that leaves the policy directory
    is a red-line policy unreadable, never a silently weaker classifier."""
    base = "a" * 40
    transport = FakeTransport(base, {"redline-policy.yaml": REDLINE_WITH_GLOBS,
                                     "rulesets/main.json": RULESET_WITH_GATE})
    found = policy.target_rules(transport, REPO, base)
    assert found.required_contexts == ["gate"]
    assert transport.reads and all(path.endswith(f"ref={base}") for path in transport.reads)

    truncated = FakeTransport(base, {"redline-policy.yaml": REDLINE_WITH_GLOBS,
                                     "rulesets/main.json": RULESET_WITH_GATE}, truncated=True)
    with pytest.raises(policy.Unavailable, match=r"red-line policy unreadable \(GitHubError\)"):
        policy.target_rules(truncated, REPO, base)

    escaping = FakeTransport(base, {"redline-policy.yaml": "schema_version: 1\nruleset_globs: ['../x/*.json']\n",
                                    "../x/main.json": RULESET_WITH_GATE})
    with pytest.raises(policy.Unavailable, match=r"red-line policy unreadable \(ValueError\)"):
        policy.target_rules(escaping, REPO, base)


def test_only_an_undeclared_and_absent_policy_uses_the_release_default() -> None:
    base = "a" * 40

    def absent(method: str, path: str, body: object) -> object:
        if path == f"/repos/{REPO}/git/commits/{base}":
            return {"sha": base}
        raise GitHubError("HTTP 404", 404)

    assert policy.target_rules(absent, REPO, base) == policy.DEFAULT_POLICY
    with pytest.raises(policy.Unavailable, match="red-line policy unreadable"):
        policy.target_rules(absent, REPO, base, policy_file=policy.DEFAULT_FILE)


@pytest.mark.parametrize("rubric", [None, {**RUBRIC, "1d": {"status": "unknown", "evidence": "not seen"}}])
def test_a_queue_landing_without_a_passing_rubric_opens_no_pull_request(
        setup: tuple[Path, Path, str], rubric: object) -> None:
    """The fleet's rubric check turns a pull request red when its body lacks a passing block, so a
    queue landing opens none without one: the same refusal code a draft records."""
    redline, root, base = setup
    head = commit(root, "app.py", "x = 1\n", "plain")
    gh = FakeGitHub(head)
    receipt = policy.land(local_policy(redline), gh, {**payload(base, head), "rubric": rubric},
                          root=root, message="Implement x", own=OWN)
    assert receipt["landed"] is False and receipt["pushed"] is False
    assert receipt["reason"].startswith("rubric_incomplete: ") and gh.body == ""
