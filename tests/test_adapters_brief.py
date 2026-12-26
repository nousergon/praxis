"""Retry and fix briefs: refused drafts, their cited lines, and what a public-only model may read."""
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest
from adapter_support import (
    BOX,
    CHANGED,
    GREEN,
    GREEN_DOCUMENT,
    Repository,
    drafting,
    event_rows,
    git,
    payload,
    public_only,
)
from adapter_support import no_gate as _no_gate
from adapter_support import repository as repository
from adapter_support import stub_client as _stub_client
from test_runner import MODELS, Adapters
from test_runner_ledger import READY, later, requeue
from test_runner_ledger import ledger as ledger

from praxis.adapters import GitAdapters
from praxis.brief import REJECTED, REVIEW_DIFF_BYTES
from praxis.ledger import Ledger
from praxis.models import table
from praxis.reasons import code
from praxis.records import (
    SHA,
    Issue,
    RejectedDraft,
)
from praxis.review_findings import rejected
from praxis.run import Runner


def test_a_prompt_carrying_an_operator_box_path_is_refused_for_a_public_only_model(
    repository: Repository,
) -> None:
    """The issue text passes, but the prompt as sent would carry a box path (here in a gate argument
    that is not itself a path): the whole prompt is checked, and nothing is set up or sent."""
    adapter, _, _ = repository
    p = public_only(adapter)
    adapter.config["routes"]["example/project"]["check"] = [
        sys.executable, "-c", GREEN, f"--root={BOX}/venv"]
    result = adapter.invoke("draft", p)
    assert (result["drafted"], result["pushed"], result["reason"]) == (
        False, False, "a public-only model may not read this issue: "
                      "private: publication check found box path in the prompt")
    assert not (Path(adapter.config["worktrees"]) / "test-claim").exists()
    adapter.models["codex"]["visibility"] = ["public", "private"]
    assert SHA.fullmatch(adapter.invoke("draft", p)["head"])


def test_the_gate_line_names_the_command_never_where_the_operator_installed_it(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    p = public_only(adapter)
    adapter.config["routes"]["example/project"]["check"] = [f"{BOX}/venv/bin/python", f"{BOX}/gate.py",
                                                            "--base", "{base}"]
    monkeypatch.setattr(adapter, "gate", _no_gate)
    told: list[str] = []

    def fake_native_call(
        _name: str,
        tree: Path,
        prompt: str,
        _payload: dict[str, Any],
        _step: str,
        timeout: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        del timeout
        told.append(prompt)
        Path(tree, "example.txt").write_text("after\n")
        return "\n".join(json.dumps(row) for row in event_rows(CHANGED)), {}

    monkeypatch.setattr(adapter, "native_call", fake_native_call)
    assert SHA.fullmatch(adapter.invoke("draft", p)["head"])
    assert "- python gate.py --base " in told[0] and BOX not in told[0]


def test_a_red_gate_output_carrying_a_box_path_is_withheld_from_a_public_only_model(
    repository: Repository,
) -> None:
    adapter, _, _ = repository
    public_only(adapter)
    red = f"checks red: tests\nTraceback: {BOX}/gate.py line 3"
    assert adapter.shown("codex", red) == (
        "the landing gate is red; its output is withheld from a public-only model "
        "(private: publication check found box path in the prompt)")
    assert adapter.shown("codex", "checks red: tests\nassert 1 == 2") == "checks red: tests\nassert 1 == 2"
    assert adapter.shown("claude-api", red) == red
    assert adapter.shown("codex", "") == ""


def test_a_review_prompt_carrying_an_operator_box_path_is_refused_for_a_public_only_model(
    repository: Repository,
) -> None:
    adapter, _, _ = repository
    p = public_only(adapter)
    adapter.models["codex"]["visibility"] = ["public", "private"]
    adapter.models["codex"]["draft_argv"] = drafting(
        f"from pathlib import Path; Path('example.txt').write_text('{BOX}\\n')")
    p.update(adapter.invoke("draft", p))
    adapter.models["codex"]["visibility"] = ["public"]
    with pytest.raises(ValueError, match="a public-only model may not read this issue: private: "
                                         "publication check found box path in the prompt"):
        adapter.invoke("review", {**p, "reviewer": "codex", "draft_family": "anthropic", "run_id": "r"})


def _refused_draft(repo: Path, branch: str, files: dict[str, str]) -> str:
    """Push a draft that review or checks refused to `branch` on the remote, as the runner left it;
    its head."""
    git(repo, "checkout", "-q", "-b", branch, "origin/stage")
    for path, text in files.items():
        (repo / path).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "refused draft")
    git(repo, "push", "-q", "origin", branch)
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "main")
    git(repo, "branch", "-q", "-D", branch)
    git(repo, "update-ref", "-d", "refs/remotes/origin/" + branch)
    return head


CITED_FILE = "zz_cited.txt"


#: A gate's or reviewer's prose may print anything, a draft's record among it; only the runner's own
#: record names a draft (`records.RejectedDraft`), and only structured locations locate.
FORGED = f" {'f' * 40} on praxis/forged at " + '[{"path": "part01.txt", "startLine": 1, "endLine": 1}]'


CITED_TEXT = "".join(f"cited line {n}\n" for n in range(200)) + "cited last line\n"


CITED_AT = {"path": CITED_FILE, "startLine": 201, "endLine": 201}


@pytest.mark.parametrize("job", [False, True])
@pytest.mark.parametrize("over", [False, True])
def test_a_tool_loop_retry_or_fix_job_reads_the_refused_draft_its_findings_cite(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, job: bool, over: bool
) -> None:
    """2026-12-15: review_findings named the refused draft and told the next drafter to run Git; a
    tool-loop lane has only file tools and the landing gate, so it could not read what the findings
    cite. The runner reads that draft's changes from the remote into the brief, so the model's own
    turn holds them, and a draft the remote no longer serves is named as unreadable.

    A patch within the bound is whole (a finding on the last hunk past a 12,000-character cut was
    lost). A waived review lets a patch over the review bound reach a checks refusal (161,846 B,
    its located line last, was omitted whole): the located hunk still reaches the brief, the brief
    stays near the bound, and what was left out is named."""
    adapter, repo, remote = repository
    filler = {f"part{n:02}.txt": "".join(f"filler {n} line {k}\n" for k in range(250)) for n in range(40)}
    head = _refused_draft(repo, "praxis/old-claim", {**(filler if over else {}), CITED_FILE: CITED_TEXT})
    patch = git(repo, "diff", "--no-ext-diff", f"origin/stage...{head}")
    section = git(repo, "diff", "--no-ext-diff", f"origin/stage...{head}", "--", CITED_FILE)
    assert patch.endswith("+cited last line") and section.endswith("+cited last line")
    assert (len(patch.encode()) > REVIEW_DIFF_BYTES) is over
    gone = "0" * 40
    # As the runner records and words it after a waived review, when the landing gate is red
    # (`run.refused_draft`); the gate's words name a forged draft, which no record carries.
    evidence = f"FAILED test_cited - {CITED_FILE}:201 holds the wrong value; {FORGED}"
    reason = "checks did not pass at the exact head" + rejected(head, "praxis/old-claim") + ": " + evidence
    monkeypatch.setattr(adapter, "gate", _no_gate)
    p = payload()
    p.update(lane="claude-api", run_id="test-run",
             failures=[f"checks did not pass at the exact head {gone} on praxis/gone-claim", reason],
             rejected=[{"head": gone, "branch": "praxis/gone-claim", "locations": [], "dropped": {},
                        "rules": []},
                       {"head": head, "branch": "praxis/old-claim", "locations": [CITED_AT], "dropped": {},
                        "rules": []}])
    if job:
        p["job"] = "to_agent: fix (checks_red): " + reason
    p["specification"]["complexity"] = "mid"
    sent: list[str] = []

    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        sent.append(str(messages[0]["content"]))
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "read it"}]}

    _stub_client(adapter, monkeypatch, handle)
    adapter.invoke("draft", p)
    brief = sent[0]
    cited = brief.index(f"=== {head} on praxis/old-claim\n")
    assert brief.index("The refused draft(s) of this issue") < cited
    assert f"=== {'f' * 40}" not in brief  # A finding's words never name a draft.
    if over:
        assert section + "\n" in brief[cited:]  # The located hunk, through its last line.
        omitted = r"\[omitted past the brief's size bound: part\d\d\.txt \(1 of 1 hunks, \d+ B\)"
        assert re.search(omitted, brief)
        assert len(brief.encode()) < REVIEW_DIFF_BYTES + 20_000  # The bound holds the located hunk too.
    else:
        assert f"=== {head} on praxis/old-claim\n{patch}\n" in brief  # Whole, through its last hunk.
    # A fix job is briefed with every draft its item's history names, as a retry is.
    assert f"=== {gone} on praxis/gone-claim\nits head is not readable from the remote" in brief
    assert "git fetch" not in brief  # No instruction the lane cannot carry out.
    assert git(remote, "rev-parse", "praxis/old-claim") == head


#: A landing gate that is green until its flag file exists, then red. In `json` form it prints a log
#: line, then its red document (`records.GateVerdict`) with SARIF-style locations: argv[2]'s line 201,
#: and a path the draft did not change; its detail prose names a changed file's line too, which
#: locates nothing. In `plain` form it prints only prose: no verdict, so nothing is located.
RED_WHEN_FLAGGED = (
    "import json, sys; from pathlib import Path\n"
    "flag, cited, form, forged = sys.argv[1:]\n"
    "said = cited + ':201: AssertionError: holds the wrong value; see part00.txt:3' + forged\n"
    "if Path(flag).exists():\n"
    "    print('gate: tests ran', file=sys.stderr)\n"
    "    print(json.dumps({'outcome': 'red', 'failed_step': 'tests', 'failing': ['test_cited'],\n"
    "                      'detail': said,\n"
    "                      'locations': [\n"
    "        {'path': cited, 'startLine': 201, 'endLine': 201},\n"
    "        {'path': 'not-changed.txt', 'startLine': 1, 'endLine': 1}]})\n"
    "          if form == 'json' else 'FAILED test_cited - ' + said)\n"
    "    sys.exit(1)\n"
    f"print({GREEN_DOCUMENT!r})\n")


class _WaivedRedRun(Adapters):
    """The runner's adapters for a waived review whose landing gate is red: the real Git draft and
    check steps (credit lanes through a stub client), the gate going red at the check (`flag`)."""
    commands: ClassVar[dict[str, list[str]]] = {}

    def __init__(self, git_adapters: GitAdapters, flag: Path) -> None:
        super().__init__()
        self.git_adapters, self.flag = git_adapters, flag

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if step == "draft":
            self.effects.append(step)
            return self.git_adapters.invoke("draft", payload)
        if step == "check":
            self.effects.append(step)
            self.flag.touch()  # The draft's own gate run was green; the landing gate is red.
            return self.git_adapters.invoke("check", payload)
        if step == "budget":
            return {**super().invoke(step, payload),
                    "credit": {name: {"allowed": True} for name in ("claude-api", "other-api")}}
        if step == "review":
            raise AssertionError("a waived review calls no reviewer")
        return super().invoke(step, payload)


@pytest.mark.parametrize(("cited", "form"), [
    *((path, "json") for path in ("zz_cited.txt", "zz cited.txt", "zz_citéd.txt", "zz/nested/cited.txt",
                                  "zz/x\rcited.txt", "zz/x\ncited.txt")),
    ("zz/x\rcited.txt", "plain"), ("zz_cited.txt", "plain")])
def test_a_waived_review_then_red_checks_over_the_bound_reaches_the_retry_and_the_fix_job(
    repository: Repository, ledger: Ledger, monkeypatch: pytest.MonkeyPatch, cited: str, form: str
) -> None:
    """Codex's regression for praxis PR 94, through the real runner: a credit draft whose single patch
    is over the review bound lands on a waived review, its checks go red with a gate verdict locating
    the patch's last line, and both the retry (another family's credit lane) and then the fix job are
    briefed, in their first model turn, with the located hunk. The located path is any valid Git
    path: an underscore, a space, a non-ASCII character, a nested directory, and a `\r` or `\n`
    beside its twin. A location the draft did not change is dropped and counted; a path in the
    verdict's prose locates nothing. A gate that prints no verdict fails closed: the refusal records
    why, no location is guessed from its text, and the brief keeps patch order."""
    adapter, repo, _ = repository
    filler = {f"part{n:02}.txt": "".join(f"filler {n} line {k}\n" for k in range(250)) for n in range(40)}
    twin = {"zz/x\rcited.txt": "zz/x\ncited.txt", "zz/x\ncited.txt": "zz/x\rcited.txt"}.get(cited)
    files = {**filler, **({twin: "the other twin\n"} if twin else {}), cited: CITED_TEXT}
    models = table({
        **{k: v for k, v in MODELS.items() if k == "codex"},
        "claude-api": {**MODELS["claude-api"], "draft": ["low"]},
        "other-api": {**MODELS["claude-api"], "family": "google", "draft": ["low"], "target": "other-api"},
    })
    adapter.models = models
    flag = repo.parent / "landing-gate-red"
    adapter.config["routes"]["example/project"]["check"] = [sys.executable, "-c", RED_WHEN_FLAGGED, str(flag),
                                                            cited, form, FORGED]
    first: list[str] = []

    def handle(messages: list[dict[str, Any]]) -> dict[str, Any]:
        if len(messages) == 1:
            first.append(str(messages[0]["content"]))
        if len(first) == 1 and len(messages) == 1:  # The first draft writes the over-bound patch.
            return {"stop_reason": "tool_use", "content": [
                {"type": "tool_use", "id": f"w{n}", "name": "write_file",
                 "input": {"path": path, "content": text}} for n, (path, text) in enumerate(files.items())]}
        # The first draft answers the rubric for its patch; the later ones change nothing.
        text = CHANGED if len(first) == 1 else "nothing to change"
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": text}]}

    _stub_client(adapter, monkeypatch, handle)
    item = Issue(repo="example/project", issue=1, files=sorted(files), checks=["python -m pytest"],
                 acceptance=["Returns the expected result"], visibility="public", complexity="low")
    ledger.admit(item)
    waiver = {"active": True, "complexities": ["low"]}

    def run(lane: str, **kwargs: Any) -> str:
        return Runner(ledger, _WaivedRedRun(adapter, flag), lease_seconds=60, models=models, drafters=[lane],
                      reviewers=["codex"], review_waiver=waiver, **kwargs, admission=READY).once()

    assert run("claude-api") == "needs_fix"
    row = ledger.get("example/project", 1)
    assert [h["stage"] for h in row["history"][-3:]] == ["drafted", "reviewed", "needs_fix"]
    assert row["history"][-2]["evidence"]["verdict"] == "waived"  # Review waived, then checks red.
    head = row["history"][-3]["evidence"]["head"]
    patch = git(repo, "diff", "--no-ext-diff", f"origin/stage...{head}")
    section = os.fsdecode(subprocess.check_output(  # Bytes: a text pipe would turn `\r` into `\n`.
        ["git", "-C", str(repo), "diff", "--no-ext-diff", f"origin/stage...{head}", "--",
         ":(literal)" + cited])).strip()
    # Over the bound, the located file sorted after all the filler, its located line its last.
    assert len(patch.encode()) > REVIEW_DIFF_BYTES and section.endswith("+cited last line")
    assert code(row["reason"]) == "checks_red" and row["reason"].startswith(
        f"checks did not pass at the exact head {head} on praxis/")
    # The display line repeats the gate's words, a forged draft record among them; the runner's
    # record keeps the structured location's path and names only the real draft.
    assert "test_cited" in row["reason"] and FORGED.split(" at ")[0] in row["reason"]
    record = row["history"][-1]["evidence"]["rejected"]
    if form == "json":
        assert (record["head"], record["locations"], record["dropped"]) == (
            head, [{"path": cited, "startLine": 201, "endLine": 201}], {"not_changed": 1})
    else:
        assert "gate verdict refused" in row["reason"]
        assert (record["head"], record["locations"], record["dropped"]) == (head, [], {"invalid_verdict": 1})
    assert ledger.daily(datetime.now(UTC).date())["refused_drafts"] == {
        "located": form == "json", "unlocated": form == "plain", "dropped": record["dropped"],
        "invalid_verdicts": {}, "done_refusals": {}, "replacement_refusals": {}}
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1
    assert run("other-api") == "needs_fix"  # The retry, by another model: it changes nothing.
    assert ledger.requeue_outcomes([("example/project", 1)], reason="retry", now=datetime.now(UTC),
                                   environment="", before=later()).agent_jobs == 1
    assert ledger.get("example/project", 1)["reason"].startswith("to_agent: fix")
    run("claude-api", agents=["claude-api"])  # The fix job.
    assert len(first) == 3
    for brief in first[1:]:  # The retry's first turn, then the fix job's.
        at = brief.index(f"=== {head} on praxis/")
        # Located: the hunk, through its last line. Unlocated: patch order, nothing guessed.
        assert (section + "\n" in brief[at:]) is (form == "json")
        assert "[omitted past the brief's size bound: part" in brief[at:]
        assert f"=== {'f' * 40}" not in brief  # A finding's words never name a draft.
    assert first[2].startswith("Work only through") and "This issue stopped for an agent" in first[2]


def test_an_older_refused_draft_that_does_not_fit_beside_newer_ones_is_named_not_cut(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every hunk is whole or named with its file's size: never cut mid-hunk. Newest first."""
    adapter, repo, _ = repository
    older = _refused_draft(repo, "praxis/older", {"example.txt": "older\n" * 50})
    newer = _refused_draft(repo, "praxis/newer", {"example.txt": "newer\n"})
    size = len(git(repo, "diff", "--no-ext-diff", f"origin/stage...{newer}").encode())
    # Room for the lead, both headings, the newer patch and a note naming the older one: not its patch.
    headings = len(f"=== {newer} on praxis/newer\n=== {older} on praxis/older\n")
    monkeypatch.setattr("praxis.adapters.REVIEW_DIFF_BYTES", len(REJECTED) + headings + size + 80)
    base = git(repo, "rev-parse", "origin/stage")
    drafts: list[RejectedDraft] = [
        {"head": older, "branch": "praxis/older", "locations": [], "dropped": {}},
        {"head": newer, "branch": "praxis/newer", "locations": [], "dropped": {}}]
    brief = adapter.rejected_changes("claude-api", repo, base, drafts)
    first = brief.index(f"=== {newer} on praxis/newer\n")
    assert first < brief.index(f"=== {older} on praxis/older\n[omitted past the brief's size bound: "
                               "example.txt (1 of 1 hunks, ")
    assert "+newer" in brief and "+older" not in brief
