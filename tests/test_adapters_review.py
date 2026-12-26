"""The review step and its verdict contract, and the review brief's located findings."""
import json
import os
import random
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from adapter_support import MET, Repository, payload
from adapter_support import repository as repository
from adapter_support import stub_client as _stub_client
from nousergon_lib import review_rubric
from pydantic import ValidationError
from test_runner import HEAD, MODELS, Adapters
from test_runner_ledger import READY, issue
from test_runner_ledger import ledger as ledger

from praxis.adapters import GitAdapters
from praxis.brief import (
    REJECTED,
    Brief,
    gate_facts,
    issue_checks,
    locate,
    patch_brief,
    rejected_brief,
    reviewer_rubric,
)
from praxis.credit import CreditClient
from praxis.ledger import Ledger
from praxis.models import Transport
from praxis.process import STDOUT_BYTES, CommandFailed
from praxis.records import (
    LINE_MAX,
    REVIEW_VERDICT_SCHEMA,
    GateVerdict,
    Location,
    Refused,
    ReviewVerdict,
    pushed_draft,
)
from praxis.run import CommandAdapters, Runner, review_result


def test_review_uses_exact_diff_and_records_usage(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    from test_credit import ANSWER, client
    answer: dict[str, Any] = {"head": None, "verdict": "pass", "reason": "Meets acceptance", "findings": [],
                              "acceptance": MET}
    verdict = {**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": answer}]}
    api, calls, _ = client(verdict)

    def get_client(_name: str, _payload: dict[str, Any] | None = None) -> CreditClient:
        return api

    monkeypatch.setattr(adapter, "client", get_client)
    adapter.config["review"] = {"max_tokens": 1000}
    p["reviewer"] = "claude-api"
    # A listed file the draft left unchanged reaches the reviewer with the drafter's reason to judge.
    p["untouched"] = {"keep.txt": "it already holds the new value"}
    result = adapter.invoke("review", p)
    assert result["head"] == p["head"]
    assert result["family"] == "anthropic"
    assert result["usage"]["input_tokens"] == 10
    assert result["locations"] == [] and result["dropped"] == {}
    body = calls[0][1]
    assert body is not None
    prompt = body["messages"][0]["content"]
    assert p["head"] in prompt and "+after" in prompt and "File has the new value" in prompt
    assert 'unchanged, each with the drafter\'s stated reason' in prompt
    # Each acceptance line is numbered for the verdict to answer by its number.
    assert "1. File has the new value\n" in prompt
    assert '{"keep.txt": "it already holds the new value"}' in prompt
    # The reviewer judges by the fleet's pass/fail rule, read from the installed library, not
    # by a praxis copy of it; the author-only answering instructions stay out.
    assert "**Real trigger:**" in review_rubric.render() and "**Real trigger:**" in prompt
    assert "## How to answer" not in prompt and "**1a Fail closed.**" in prompt
    # The verdict is a forced, schema-shaped tool call, never free text to be parsed.
    assert body["tool_choice"] == {"type": "tool", "name": "verdict"}
    assert [tool["name"] for tool in body["tools"]] == ["verdict"]


SKIPPED_OR_UNMET: list[tuple[list[dict[str, Any]], str]] = [
    ([MET[0]], "unanswered_acceptance"),
    ([MET[0], MET[0]], "unanswered_acceptance"),
    ([MET[0], {"line": 2, "met": False, "evidence": "old.py is still there"}], "unmet_acceptance"),
]


@pytest.mark.parametrize(("answers", "kind"), SKIPPED_OR_UNMET)
def test_a_verdict_that_skips_an_acceptance_line_is_a_fail(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, answers: list[dict[str, Any]], kind: str,
) -> None:
    """2026-12-25: an item closed as landed while the files its issue asked to change were still
    there. A pass that skips a numbered acceptance line, or leaves one unmet, is no verdict: never a
    pass, whatever the model says, at the adapter and again at the runner's boundary."""
    adapter, _, _ = repository
    p = payload()
    p["specification"]["acceptance"] = ["- File has the new value\n- `old.py` is deleted"]
    p.update(adapter.invoke("draft", p))
    answer = {"head": None, "verdict": "pass", "reason": "r", "findings": [], "acceptance": answers}
    with pytest.raises(ValidationError) as refused:
        ReviewVerdict.model_validate(answer, context={"head": HEAD, "head_bound": True, "acceptance": 2})
    assert refused.value.errors()[0]["type"] == kind
    _stub_client(adapter, monkeypatch, lambda _: {
        "content": [{"type": "tool_use", "name": "verdict", "input": answer}], "usage": {}, "model": "m"})
    result = adapter.invoke("review", {**p, "reviewer": "claude-api"})
    assert "verdict" not in result and result["invalid_verdict"]["code"] == kind
    whole = {**answer, "acceptance": [MET[0], {"line": 2, "met": True, "evidence": "old.py deleted"}]}
    assert review_result({**whole, "head": p["head"]}, {**p, "head": p["head"]}) is None
    assert review_result({**answer, "head": p["head"]}, p) is not None


@pytest.mark.parametrize("dropped", ["**Pass or fail.**", "## How to answer"])
def test_a_shared_rubric_without_its_pass_fail_rule_refuses_to_load(dropped: str) -> None:
    # A library release that renames or drops the rule, or the section a reviewer must not read,
    # stops praxis at import instead of sending reviewers a rubric without the rule.
    rendered = review_rubric.render()
    assert dropped in rendered
    with pytest.raises(ValueError, match="pass/fail rule"):
        reviewer_rubric(rendered.replace(dropped, "Elsewhere."))


@pytest.mark.parametrize("text", [
    '```json\n{"verdict": "findings", "reason": "missing test"}\n```\nThe test for X is absent.',
    'Here is my review.\n{"verdict": "findings", "reason": "missing test"}',
    '{"verdict": "findings", "reason": "missing test"} Also see a.py:3.',
    "no json here",
    '{"verdict": "pass", "reason": "a"} {"verdict": "findings", "reason": "b"}',
])
def test_a_verdict_embedded_in_prose_is_refused(text: str) -> None:
    """The whole answer is one verdict or none: a verdict-shaped object in a fence, after a preamble
    or before a note is not searched for (`ReviewVerdict`)."""
    with pytest.raises(ValidationError, match="Invalid JSON"):
        ReviewVerdict.model_validate_json(text, context={"head": "a" * 40})


@pytest.mark.parametrize(("answer", "refused"), [
    ({"verdict": "findings", "reason": "r", "findings": ["a.py:3 is wrong"]}, "findings[0]"),
    ({"verdict": "findings", "reason": "r", "locations": []}, "locations"),
    ({"verdict": "findings", "reason": "r", "findings": [{"message": "m", "locations": [
        {"path": "a.py", "startLine": 9, "endLine": 3}]}]}, "startLine to endLine"),
    ({"verdict": "findings", "reason": "r", "findings": [{"message": "m", "locations": [
        {"path": "../a.py", "startLine": 3, "endLine": 3}]}]}, "repository-relative"),
    ({"verdict": "findings", "reason": "r", "findings": [{"message": "m", "locations": [
        {"path": "a.py", "startLine": "3", "endLine": 3}]}]}, "startLine"),
    ({"verdict": "maybe", "reason": "r"}, "verdict"),
])
def test_a_verdict_off_the_findings_contract_is_refused_with_its_reason(
    answer: dict[str, Any], refused: str
) -> None:
    """Fail closed: a reviewer answer that is not the typed findings contract (`records.ReviewVerdict`:
    a loose finding string, an undeclared field, a reversed or escaping location, a string line) is
    refused with the failed field named, never read as text for what it might mean."""
    from praxis.records import refusal
    with pytest.raises(ValidationError) as error:
        ReviewVerdict.model_validate({"head": "a" * 40, **answer}, context={"head": "a" * 40})
    assert refused in refusal(error.value)


def _events(text: object, completed: bool = True) -> list[dict[str, Any]]:
    turn = {"type": "turn.completed", "usage": {"input_tokens": 8, "output_tokens": 4}}
    return [{"type": "item.completed", "item": {"type": "agent_message", "text": text}},
            *([turn] if completed else [])]


#: One real exit per refusal code: what the `codex` CLI prints (or how it fails) for each.
REFUSAL_EXITS: dict[str, str] = {
    "command_failed": "import sys; sys.stderr.write('invalid_json_schema'); sys.exit(1)",
    "malformed_envelope": "print('{\"type\": \"item.completed\", \"item\": {\"type\": \"agent_message\"'"
                          " + ', \"text\": 5}}\\n{\"type\": \"turn.completed\"}')",
}


@pytest.mark.parametrize("code", sorted(REFUSAL_EXITS))
def test_cli_review_failure_before_validation_is_reported(repository: Repository, code: str) -> None:
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    p.update(lane="claude-api", draft_family="anthropic", run_id="test-run", reviewer="codex")
    adapter.models["codex"]["review_argv"] = [sys.executable, "-c", REFUSAL_EXITS[code]]
    result = adapter.invoke("review", p)
    assert "verdict" not in result and result["invalid_verdict"]["code"] == code
    Refused.model_validate(result["invalid_verdict"])


@pytest.fixture(params=["cli", "chat", "credit", "command"])
def verdict_transport(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def submit_verdict(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, verdict_transport: str,
    request: pytest.FixtureRequest,
) -> Callable[[dict[str, Any]], str]:
    adapter, _, _ = repository

    def submit(answer: dict[str, Any]) -> str:
        if verdict_transport == "command":
            # Run the actual JSON command step and inspect the runner's invalid-verdict alarm.
            store: Ledger = request.getfixturevalue("ledger")
            item = issue(complexity="mid")
            store.admit(item)
            executed = Adapters()
            replies = {step: executed.invoke(step, {})
                       for step in ("budget", "draft", "check", "land", "state")}
            replies["review"] = {"family": "anthropic", **answer}
            commands = {step: [sys.executable, "-c", f"print({json.dumps(result)!r})"]
                        for step, result in replies.items()}
            runner = Runner(store, CommandAdapters(commands, 5), lease_seconds=60, models=MODELS,
                            admission=READY)
            assert runner.once() == "setup_hold"  # No valid verdict: held uncounted.
            row = store.get(item.repo, item.issue)
            assert row["reviewed_sha"] == ""
            counts = row["history"][-1]["evidence"]["invalid_verdicts"]
            assert sum(counts.values()) == 1
            return str(next(iter(counts)))
        text = json.dumps(answer)
        match verdict_transport:
            case "cli":
                name = "codex"
                events = "\n".join(json.dumps(row) for row in _events(text))
                adapter.models[name]["review_argv"] = [sys.executable, "-c", f"print({events!r})"]
            case "chat":
                name = "gemini"
                _stub_client(adapter, monkeypatch, lambda _: {
                    "content": [{"type": "text", "text": text}], "usage": {}, "model": name})
            case "credit":
                name = "claude-api"
                _stub_client(adapter, monkeypatch, lambda _: {
                    "content": [{"type": "tool_use", "name": "verdict", "input": answer}],
                    "usage": {}, "model": name})
            case _:
                raise AssertionError(verdict_transport)
        result, _, _ = adapter.ask(name, repository[1], "review", {"claim": "contract-test"}, HEAD)
        assert isinstance(result, Refused)
        return result.code

    return submit


PASS_ANSWER: dict[str, Any] = {"head": HEAD, "verdict": "pass", "reason": "ok", "findings": []}


CONTRADICTORY: list[tuple[str, list[object]]] = [
    ("pass", [{"message": "missing test", "locations": []}]), ("findings", []),
]


@pytest.mark.parametrize("verdict,findings", CONTRADICTORY)
def test_contradictory_verdict_is_refused(
    submit_verdict: Callable[[dict[str, Any]], str], verdict: str, findings: list[object],
) -> None:
    assert submit_verdict({**PASS_ANSWER, "verdict": verdict, "findings": findings}) == "contract_refused"


@pytest.mark.parametrize("missing", ["head", "reason", "findings", "verdict"])
def test_incomplete_verdict_is_refused(
    submit_verdict: Callable[[dict[str, Any]], str], missing: str,
) -> None:
    answer = {key: value for key, value in PASS_ANSWER.items() if key != missing}
    assert submit_verdict(answer) == "contract_refused"


@pytest.mark.parametrize(("verdict_transport", "wrong_head"), [
    ("cli", "b" * 40), ("chat", "b" * 40), ("credit", "b" * 40), ("command", "b" * 40),
    ("cli", None), ("chat", None), ("command", None),
], indirect=["verdict_transport"])
def test_wrong_head_verdict_is_refused(
    submit_verdict: Callable[[dict[str, Any]], str], wrong_head: str | None,
) -> None:
    assert submit_verdict({**PASS_ANSWER, "head": wrong_head}) == "wrong_head"


def test_a_malformed_chat_or_credit_envelope_is_a_refusal_not_an_exception() -> None:
    """The transport envelopes are typed (`verdict.envelope`): a reply of the wrong shape is a
    ValueError the choke point counts as `malformed_envelope`, never a KeyError or TypeError."""
    from praxis.verdict import envelope
    cases: list[tuple[Transport, object]] = [
        ("chat", {"content": [{"type": "text"}]}), ("chat", {"content": "x"}),
        ("credit", {"content": [{"type": "tool_use", "name": "verdict"}]}), ("credit", {}),
        ("cli", "not json")]
    for transport, reply in cases:
        with pytest.raises(ValueError):
            envelope(transport, reply, "events")
    assert envelope("chat", {"content": [{"type": "text", "text": "a"}, {"type": "x"}]}, "events") == "a"


def _at(path: str, first: int, last: int | None = None) -> Location:
    return Location(path=path, startLine=first, endLine=first if last is None else last)


def test_a_patch_over_the_bound_keeps_the_located_hunks_then_whole_hunks_and_names_the_rest() -> None:
    """Pure: within the room, the located hunk first, then the located file's other hunks, then any
    other whole hunk that fits; nothing past the room, and what is left out is named. A patch within
    the room is returned as it is."""
    def hunk(start: int, body: str) -> str:
        return f"@@ -{start},1 +{start},1 @@\n-old\n+{body}\n"
    a = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n" + hunk(1, "a1" * 20) + hunk(50, "a50")
    b = "diff --git a/b.py b/b.py\n--- a/b.py\n+++ b/b.py\n" + hunk(1, "b1" * 40)
    patch = [("a.py", a), ("b.py", b)]
    assert _brief(patch, [], len(a + b)) == (a + b, len(a + b))
    # No exemption from the bound: with no room for even the note, nothing is emitted.
    assert _brief(patch, [_at("a.py", 50)], 1) == ("", 0)
    assert _brief(patch, [_at("a.py", 50)], 10) == ("[omitted]\n", 10)
    every = "[omitted past the brief's size bound: a.py (2 of 2 hunks, 91 B); b.py (1 of 1 hunks, 103 B)]\n"
    assert _brief(patch, [_at("a.py", 50)], len(every)) == (every, len(every))
    head_a = len(a.split("@@")[0])
    note = "[omitted past the brief's size bound: a.py (1 of 2 hunks, 63 B); b.py (1 of 1 hunks, 103 B)]\n"
    text, _ = _brief(patch, [_at("a.py", 50)], head_a + 28 + len(note))
    assert "+a50" in text and "+a1a1" not in text and "+b1" not in text and text.endswith(note)
    rest_b = "[omitted past the brief's size bound: b.py (1 of 1 hunks, 103 B)]\n"
    text, _ = _brief(patch, [_at("a.py", 50)], len(a) + len(rest_b))
    assert "+a1a1" in text and "+a50" in text and text.endswith(rest_b)  # Located file next.
    text, _ = _brief(patch, [], len(a) + len(rest_b))
    assert text.startswith(a) and text.endswith(rest_b)  # No location: patch order.
    # Lines 0-0 locate the whole file; a range locates each hunk it overlaps.
    rest_a = "[omitted past the brief's size bound: a.py (2 of 2 hunks, 91 B)]\n"
    text, _ = _brief(patch, [_at("b.py", 0)], len(b) + len(rest_a))
    assert text.startswith(b.split("@@")[0]) and "+b1" in text and text.endswith(rest_a)
    text, _ = _brief(patch, [_at("a.py", 1, LINE_MAX)], len(a) + len(rest_b))
    assert "+a1a1" in text and "+a50" in text and text.endswith(rest_b)


def _brief(files: list[tuple[str, str]], cited: list[Location], room: int) -> tuple[str, int]:
    brief = Brief(room)
    patch_brief(files, cited, brief)
    return brief.text, brief.used


def test_every_emitted_brief_byte_is_accounted_within_the_bound() -> None:
    """Property, over many generated patches, locations, drafts and rooms (0 included): what a
    brief emits is exactly the bytes it accounts, never past its room, and every hunk in it is whole
    (2026-12-16: with no room left a brief reported 0 bytes used and emitted 62, an omission note
    and a draft heading that were never counted)."""
    rng = random.Random(94)
    for _ in range(400):
        drafts: list[tuple[str, str, list[tuple[str, str]] | None, list[Location]]] = []
        for d in range(rng.randrange(0, 4)):
            files: list[tuple[str, str]] = []
            for f in range(rng.randrange(0, 4)):
                path = rng.choice(["a.py", "dir/b é.py", f"f{f}.txt"])
                bodies = ["x", "é" * 9, "y" * 70]
                hunks = "".join(f"@@ -{n * 10},1 +{n * 10},1 @@\n-old\n+{rng.choice(bodies)}\n"
                                for n in range(1, rng.randrange(1, 5)))
                files.append((path, f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n" + hunks))
            cited = [_at(rng.choice(["a.py", "f0.txt", "other.py"]), rng.randrange(0, 40))
                     for _ in range(rng.randrange(0, 3))]
            read = None if rng.random() < 0.2 else files
            drafts.append((f"{d:040x}", f"praxis/d{d}", read, cited))
        whole = sum(len("".join(diff for _, diff in read or []).encode()) for _, _, read, _ in drafts)
        for room in (0, 1, 9, 10, rng.randrange(0, whole + 400), whole + 400):
            for _, _, read, cited in drafts:
                text, used = _brief(read or [], cited, room)
                assert used == len(text.encode()) <= room
                hunks = [re.split(r"(?m)^(?:diff --git|\[omitted)", h)[0]
                         for h in re.split(r"(?m)^(?=@@ )", text)[1:]]
                assert all(h in "".join(d for _, d in read or []) for h in hunks)
            text = rejected_brief(drafts, room)
            assert len(text.encode()) <= room
            assert text == "" or text.startswith(REJECTED)


def test_only_a_changed_path_is_located_once_under_the_cap() -> None:
    """Pure (`brief.locate`): a location's path must be byte-equal to one the draft changed, else
    it is dropped as `not_changed`; a duplicate is kept once; past 50, `over_cap`. Nothing is read
    from text: the given list is already the validated contract."""
    changed = {os.fsencode(path) for path in ("a.py", "x\rb.py", "é.py", "pkg/mod.py")}
    found, dropped = locate(changed, [
        _at("a.py", 3), _at("a.py", 3), _at("x\rb.py", 1), _at("x\nb.py", 1), _at("é.py", 2),
        _at("mod.py", 4), _at("other-a.py", 3)])
    assert found == [_at("a.py", 3), _at("x\rb.py", 1), _at("é.py", 2)]
    assert dropped == {"not_changed": 3}  # A twin, a bare name and a longer name are other paths.
    found, dropped = locate(changed, [_at("pkg/mod.py", n) for n in range(1, 60)])
    assert len(found) == 50 and found[0] == _at("pkg/mod.py", 1) and dropped == {"over_cap": 9}
    assert locate(changed, []) == ([], {})


def test_a_reviewer_finding_with_locations_is_located_and_its_prose_is_not(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A review's findings carry SARIF-style locations (`records.Finding`): the ones on a changed path
    are recorded, one on another path is dropped and counted, and a finding whose message names a
    changed line but gives no location locates nothing. The credit reviewer is forced to the
    contract's own schema."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    from test_credit import ANSWER, client
    located: dict[str, Any] = {"ruleId": "correctness",
                               "message": "example.txt:1 holds the old value; other.txt:9 too",
                               "locations": [{"path": "example.txt", "startLine": 1, "endLine": 1},
                                             {"path": "other.txt", "startLine": 9, "endLine": 9}],
                               "trigger": "reading the file", "wrong_result": "the old value"}
    prose: dict[str, Any] = {"message": "see example.txt:2 and example.txt",
                             "locations": [], "trigger": "t", "wrong_result": "w"}
    answer = {"head": None, "verdict": "findings", "reason": "example.txt:1 is wrong",
              "findings": [located, prose], "acceptance": MET}
    verdict = {**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": answer}]}
    api, calls, _ = client(verdict)

    def get_client(_name: str, _payload: dict[str, Any] | None = None) -> CreditClient:
        return api

    monkeypatch.setattr(adapter, "client", get_client)
    adapter.config["review"] = {"max_tokens": 1000}
    p["reviewer"] = "claude-api"
    result = adapter.invoke("review", p)
    assert result["locations"] == [{"path": "example.txt", "startLine": 1, "endLine": 1}]
    assert result["dropped"] == {"not_changed": 1}
    # History keeps each finding as the reviewer gave it; the record keeps the filtered locations.
    assert result["findings"] == [located, prose]
    body = calls[0][1]
    assert body is not None
    assert body["tools"][0]["input_schema"] == REVIEW_VERDICT_SCHEMA
    # An answer off the contract is no verdict: recorded with its reason, never read for meaning.
    loose = {**answer, "findings": ["example.txt:1 holds the old value"]}
    api, _, _ = client({**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": loose}]})
    invalid = adapter.invoke("review", p)
    assert "verdict" not in invalid and "locations" not in invalid
    assert invalid["invalid_verdict"]["code"] == "contract_refused"
    assert invalid["invalid_verdict"]["detail"].startswith("review verdict refused: findings[0]")
    # A findings verdict whose only line is in a path neither changed nor at the head names no
    # defect in the code under review: no verdict.
    invented = {**answer, "findings": [{**located, "locations": [
        {"path": "invented.py", "startLine": 4, "endLine": 4}]}]}
    api, _, _ = client({**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": invented}]})
    invalid = adapter.invoke("review", p)
    assert "verdict" not in invalid and invalid["invalid_verdict"]["code"] == "contract_refused"
    assert "no finding locates a line" in invalid["invalid_verdict"]["detail"]


def test_a_finding_whose_second_location_is_concrete_counts(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex review of praxis#193: only a finding's first line was checked against the tree, so a
    finding citing a generated copy where the failure shows, then the changed line that causes it,
    was refused as unlocated and a later PASS could land a known defect. Every line counts."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    from test_credit import ANSWER, client
    finding = {"ruleId": None, "message": "the old value is read", "trigger": "reading the file",
               "wrong_result": "the old value", "locations": [
                   {"path": "build/generated.txt", "startLine": 4, "endLine": 4},
                   {"path": "example.txt", "startLine": 1, "endLine": 1}]}
    answer = {"head": None, "verdict": "findings", "reason": "r", "findings": [finding], "acceptance": MET}
    api, _, _ = client({**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": answer}]})

    def get_client(_name: str, _payload: dict[str, Any] | None = None) -> CreditClient:
        return api

    monkeypatch.setattr(adapter, "client", get_client)
    adapter.config["review"] = {"max_tokens": 1000}
    p["reviewer"] = "claude-api"
    result = adapter.invoke("review", p)
    assert "invalid_verdict" not in result and result["verdict"] == "findings"
    assert result["findings"] == [{k: v for k, v in finding.items() if k != "ruleId"}]
    assert result["locations"] == [{"path": "example.txt", "startLine": 1, "endLine": 1}]


def test_a_codex_reviewer_is_given_the_shipped_verdict_schema(
    repository: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An `events` (codex exec) CLI reviewer gets the shipped `review_verdict.schema.json` as its
    structured-output schema; a draft step does not."""
    from praxis.brief import REVIEW_SCHEMA
    adapter, repo, _ = repository
    seen: list[list[str]] = []

    def command(argv: list[str], *_args: Any, **_kwargs: Any) -> str:
        seen.append(argv)
        return ""

    monkeypatch.setattr(adapter, "command", command)
    for step in ("review", "draft"):
        adapter.native_call("codex", repo, "prompt", {"claim": "c", "run_id": "r"}, step)
    assert seen[0][-2:] == ["--output-schema", REVIEW_SCHEMA] and "--output-schema" not in seen[1]
    adapter.models["codex"]["review_argv"] = ["codex", "exec", "--json", "-"]
    adapter.native_call("codex", repo, "prompt", {"claim": "c", "run_id": "r"}, "review")
    assert seen[2] == ["codex", "exec", "--json", "--output-schema", REVIEW_SCHEMA, "-"]
    assert json.loads(Path(REVIEW_SCHEMA).read_text())["title"] == "ReviewVerdict"


def test_no_brief_builder_reads_a_prose_field() -> None:
    """Since praxis#94, locations come only from the typed contracts' fields, never out of a prose or
    summary field, and an answer is parsed whole or not at all. Every function that turns a refusal
    or a done claim into the next brief (its record, its locations, its patch selection, its
    excerpts) is read here, and none may touch a prose field (a finding's `message`, a verdict's
    `reason`, a gate's `detail` or `failing`, a claim's `evidence`, a refusal's reason text) except
    to mask it for display. No ingress (a reviewer's, gate's or drafter's answer) searches a reply
    for JSON. The retired text matchers are gone."""
    import ast
    import inspect
    import textwrap

    import praxis.adapters
    import praxis.brief
    import praxis.verdict
    from praxis import run
    prose = {"message", "reason", "detail", "failing", "findings", "evidence", "output"}
    builders = [praxis.brief.locate, praxis.brief.patch_brief, GitAdapters.located,
                GitAdapters.rejected_changes, GitAdapters.done_evidence, run.refused_draft]
    ingress = [praxis.brief.gate_document, praxis.brief.drafter_answer,
               GitAdapters.ask, GitAdapters.review, GitAdapters.check]
    scavenging = {"raw_decode", "JSONDecoder", "loads", "find", "index", "findall", "finditer", "search"}

    def tree_of(function: Callable[..., Any]) -> ast.AST:
        return ast.parse(textwrap.dedent(inspect.getsource(function)))

    for builder in builders:
        tree = tree_of(builder)
        masked = {id(node) for call in ast.walk(tree) if isinstance(call, ast.Call)
                  and ast.unparse(call.func) == "failure_tail" for node in ast.walk(call)}
        names = {node.attr for node in ast.walk(tree)
                 if isinstance(node, ast.Attribute) and id(node) not in masked}
        # A prose key read: `x["reason"]`, `x.get("reason")` or `"reason" in x`.
        read = [node.slice for node in ast.walk(tree) if isinstance(node, ast.Subscript)]
        read += [node.args[0] for node in ast.walk(tree) if isinstance(node, ast.Call) and node.args
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "get"]
        read += [node.left for node in ast.walk(tree) if isinstance(node, ast.Compare)]
        keys = {node.value for node in read if isinstance(node, ast.Constant) and node.value in prose}
        assert not (names & prose) and not keys, builder.__name__
    for function in ingress:
        calls = {ast.unparse(node.func).rsplit(".", 1)[-1] for node in ast.walk(tree_of(function))
                 if isinstance(node, ast.Call)}
        assert not (calls & scavenging), (function.__name__, calls & scavenging)
    for retired in ("citations", "cited_lines", "CITED_LINE", "gate_evidence", "_path_char", "CITED_LINES",
                    "CITED_TEST", "CITED_COMMIT", "CITED_PULL", "one_object"):
        assert not hasattr(praxis.adapters, retired) and not hasattr(praxis.brief, retired), retired
    for retired in ("object_text", "one_object", "verdict_object", "VERDICTS"):
        assert not hasattr(praxis.verdict, retired), retired
    # The gate's document is the contract or a refusal: its prose is display only.
    def refused(output: str) -> tuple[str, str]:
        found = praxis.brief.gate_document(output, 1)
        assert isinstance(found, tuple), found
        return found
    assert refused("FAILED a.py:3 is wrong\n")[0] == "verdict_invalid"
    row: dict[str, object] = {"pin_replay_row": {}}
    red = {"outcome": "red", "failed_step": "lint", "detail": "a.py:3"}
    assert refused(json.dumps({**red, **row})) == (
        "verdict_invalid", "red.pin_replay_row: Extra inputs are not permitted")
    bagged = json.dumps({**red, "properties": row}) + "\n"
    assert praxis.brief.gate_document(bagged, 1) == GateVerdict(
        outcome="red", failed_step="lint", detail="a.py:3", properties=row)
    # The whole stdout is the one document: a log line before it, or a second document, refuses it.
    assert refused("log\n" + bagged)[1].startswith("Invalid JSON")
    assert refused(bagged + bagged)[1].startswith("Invalid JSON")
    # Over the size bound: refused by its size, never cut to a tail that happens to parse.
    over = " " * (STDOUT_BYTES + 1 - len(bagged)) + bagged
    assert refused(over) == ("verdict_invalid", f"stdout over limit: {STDOUT_BYTES + 1} bytes")


#: A finding of a defect in the changed file whose wrong result is a test that fails at the head.
FAILING_TEST: dict[str, Any] = {
    "ruleId": None, "message": "the handler for the new value is missing", "trigger": "reading the file",
    "wrong_result": "tests/test_example.py::test_value fails",
    "locations": [{"path": "example.txt", "startLine": 1, "endLine": 1},
                  {"path": "tests/test_example.py", "startLine": 4, "endLine": 4}],
    "reproduce": "tests/test_example.py::test_value", "test": None}


def reproducing(tmp_path: Path, failing: list[str], status: int | None = None) -> tuple[list[str], Path]:
    """A route gate that, given `--reproduce` nodes, logs them and fails exactly the ones in `failing`
    (exit 1 with a red document naming them, else exit 0 green), or exits `status` could not run."""
    log = tmp_path / "reproduced.jsonl"
    script = (
        "import json, sys\n"
        f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        f"if {status!r} is not None:\n"
        "    print(json.dumps({'outcome': 'could_not_run', 'could_not_run': 'tests', 'reason': 'no sandbox',"
        " 'reason_code': 'gate_step_failed'}))\n"
        f"    sys.exit({status!r})\n"
        f"failing = [node for node in sys.argv[2::2] if node in {failing!r}]\n"
        "print(json.dumps({'outcome': 'red', 'failed_step': 'tests', 'failing': failing} if failing else"
        " {'outcome': 'green', 'steps': ['tests']}))\n"
        "sys.exit(1 if failing else 0)\n")
    return [sys.executable, "-c", script], log


def reviewed(repository: Repository, monkeypatch: pytest.MonkeyPatch, findings: list[dict[str, Any]],
             gate: list[str], gated: list[str] | None = None) -> dict[str, Any]:
    """The review step's result for a credit reviewer answering `findings` on the repository's one
    draft, with the route's gate `gate` and the draft's record of the test modules its gate ran
    green (`gated`)."""
    adapter, _, remote = repository
    drafted = remote.parent / "drafted.json"
    if not drafted.exists():
        p = payload()
        drafted.write_text(json.dumps({**p, **adapter.invoke("draft", p)}))
    p = {**json.loads(drafted.read_text()), **({"gated_tests": gated} if gated is not None else {})}
    adapter.config["routes"]["example/project"]["check"] = gate
    from test_credit import ANSWER, client
    answer = {"head": None, "verdict": "findings", "reason": "r", "findings": findings, "acceptance": MET}
    api, _, _ = client({**ANSWER, "stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "toolu_test", "name": "verdict", "input": answer}]})

    def get_client(_name: str, _payload: dict[str, Any] | None = None) -> CreditClient:
        return api

    monkeypatch.setattr(adapter, "client", get_client)
    adapter.config["review"] = {"max_tokens": 1000}
    p["reviewer"] = "claude-api"
    return adapter.invoke("review", p)


def test_a_finding_whose_named_test_passes_is_refuted_and_uses_no_round(
        repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """2026-12-23: a reviewer's FAIL said a test failed; the gate had run it green at that head. Its
    named test runs in the gate's own sandbox (`--reproduce`), and one that passes, or names no test,
    refutes the finding: no verdict (`refuted`, which the runner counts as no round), never a fail."""
    gate, log = reproducing(tmp_path, [])
    result = reviewed(repository, monkeypatch, [FAILING_TEST], gate)
    assert "verdict" not in result and result["invalid_verdict"]["code"] == "refuted"
    assert result["invalid_verdict"]["refuted"] == [FAILING_TEST]
    assert "tests/test_example.py::test_value" in result["invalid_verdict"]["detail"]
    assert [json.loads(line) for line in log.read_text().splitlines()] == [
        ["--reproduce", "tests/test_example.py::test_value"]]


def test_a_reviewer_is_told_what_the_gate_already_proved_at_the_head() -> None:
    """2026-12-24: of the thirteen items that used up their review rounds, five rounds were a reviewer
    with no tools guessing that the type checker or an older Python would refuse the draft."""
    assert issue_checks({"specification": {"checks": ["pytest -q", "ruff check src", "make lint"]}}) == [
        "ruff check src"]
    assert "passed: ruff check src; every test in tests/test_a.py." in gate_facts(
        ["tests/test_a.py"], ["ruff check src"])
    only = gate_facts(["tests/test_a.py"], [])  # a repository with neither ruff nor basedpyright
    assert "ruff" not in only and "type" not in only
    assert gate_facts([], []) == ""
    assert issue_checks({"specification": {"checks": ["ruff check src"]}, "found_done": {}}) == []


def test_a_finding_whose_named_test_fails_counts(
        repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gate, _ = reproducing(tmp_path, ["tests/test_example.py::test_value"])
    result = reviewed(repository, monkeypatch, [FAILING_TEST], gate)
    assert "invalid_verdict" not in result and result["verdict"] == "findings"
    assert result["findings"][0]["reproduce"] == "tests/test_example.py::test_value"


def test_a_verdict_with_a_refuted_finding_is_refuted_whole_even_if_another_finding_fails(
        repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A refuted finding is never dropped to leave a verdict standing on the rest: the whole verdict
    is none, with only the refuted finding recorded, and another reviewer decides."""
    other = {**FAILING_TEST, "reproduce": "tests/test_example.py::test_other"}
    gate, _ = reproducing(tmp_path, ["tests/test_example.py::test_other"])
    result = reviewed(repository, monkeypatch, [FAILING_TEST, other], gate)
    assert result["invalid_verdict"]["code"] == "refuted"
    refuted = result["invalid_verdict"]["refuted"]
    assert [finding["reproduce"] for finding in refuted] == ["tests/test_example.py::test_value"]


def test_a_named_test_the_gate_already_ran_green_is_refuted_without_a_rerun(
        repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The draft's green gate at this head ran every test in its touched modules (`gated_tests`), so a
    node in one of them passed or does not exist there: refuted from that record, with no second run.
    A node in any other module still runs in the gate's sandbox."""
    gate, log = reproducing(tmp_path, ["tests/test_elsewhere.py::test_x"])
    result = reviewed(repository, monkeypatch, [FAILING_TEST], gate, gated=["tests/test_example.py"])
    assert result["invalid_verdict"]["code"] == "refuted" and not log.exists()
    elsewhere = {**FAILING_TEST, "reproduce": "tests/test_elsewhere.py::test_x"}
    result = reviewed(repository, monkeypatch, [elsewhere], gate, gated=["tests/test_example.py"])
    assert result["verdict"] == "findings"
    assert [json.loads(line) for line in log.read_text().splitlines()] == [
        ["--reproduce", "tests/test_elsewhere.py::test_x"]]


@pytest.mark.parametrize("status", [2, None])
def test_a_reproduction_the_gate_could_not_run_is_the_runners_not_a_refutation(
        repository: Repository, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int | None) -> None:
    """A gate that could not run the named tests (exit 2), or whose red document proves nothing (exit
    1 without one), refutes nothing and confirms nothing: `reproduction_could_not_run`, which the
    runner holds as its own fault
    (`test_fallback.test_a_sandbox_fault_while_reproducing_is_a_runner_fault`)."""
    gate, _ = reproducing(tmp_path, [], status)
    if status is None:
        gate = [sys.executable, "-c", "import sys; sys.exit(1)"]
    result = reviewed(repository, monkeypatch, [FAILING_TEST], gate)
    assert result["invalid_verdict"]["code"] == "reproduction_could_not_run"
    # The gate's own reason code rides on the refusal: it decides whether the fault was the host's.
    assert result["invalid_verdict"]["gate_reason_code"] == ("gate_step_failed" if status else None)


def test_a_finding_on_a_test_file_without_a_reproduce_node_is_refused() -> None:
    """A finding located in test code claims a test's behaviour, which a test run checks: without the
    node that fails (`reproduce`) it is refused like an unlocated finding (`contract_refused`). A verdict
    names at most `MAX_REPRODUCE` nodes, each run under the gate's time limit."""
    from praxis.records import MAX_REPRODUCE, is_test_code
    from praxis.verdict import verdict_refusal
    bare = {k: v for k, v in FAILING_TEST.items() if k != "reproduce"}
    for findings in ([bare], [{**FAILING_TEST, "reproduce": f"tests/test_example.py::test_{n}"}
                              for n in range(MAX_REPRODUCE + 1)]):
        answer = {"head": HEAD, "verdict": "findings", "reason": "r", "findings": findings}
        with pytest.raises(ValidationError) as refused:
            ReviewVerdict.model_validate(answer, context={"head": HEAD})
        assert refused.value.errors()[0]["type"] == "unreproducible_findings"
        assert verdict_refusal(refused.value).code == "contract_refused"
    source = {**bare, "locations": [{"path": "src/example.py", "startLine": 1, "endLine": 1}]}
    assert ReviewVerdict.model_validate({"head": HEAD, "verdict": "findings", "reason": "r",
                                         "findings": [source]}, context={"head": HEAD}).findings
    assert [p for p in ("tests/data/x.json", "pkg/test_a.py", "pkg/a_test.py", "pkg/conftest.py",
                        "src/tests.py", "src/testing.py", "docs/tests/a.md") if is_test_code(p)] == [
        "tests/data/x.json", "pkg/test_a.py", "pkg/a_test.py", "pkg/conftest.py"]


def test_a_review_retry_checks_out_the_pushed_draft_without_a_model_call(repository: Repository) -> None:
    """A review step with no valid verdict leaves its pushed draft (`run.ReviewUnavailable.retry`): the
    next claim's draft step checks out that head again and calls no model, carrying every field
    landing reads (`records.PUSHED_DRAFT`), its rubric and stated untouched files among them. A branch
    that no longer holds the head is drafted anew, and so is a record written before the rubric
    existed (Codex on #170): resumed, its landing could only refuse after the push."""
    adapter, _, _ = repository
    first = payload()
    drafted = adapter.invoke("draft", first)
    adapter.invoke("release", {"repo": first["repo"], "claim": first["claim"]})
    adapter.models["codex"]["draft_argv"] = [sys.executable, "-c", "import sys; sys.exit(3)"]
    retry = {"head": drafted["head"], "family": drafted["family"], **pushed_draft(drafted),
             "untouched": {"keep.txt": "it already holds the value"}}
    resumed = adapter.invoke("draft", {**payload(), "claim": "retry-claim", "review_retry": retry})
    assert resumed == retry and resumed["rubric"] == drafted["rubric"]
    old = {key: retry[key] for key in ("head", "branch", "base", "target", "family", "gated_tests")}
    for claim, record in (("old-claim", old), ("moved-claim", {**retry, "head": "b" * 40})):
        with pytest.raises(CommandFailed, match="exited 3"):  # The drafter was called.
            adapter.invoke("draft", {**payload(), "claim": claim, "review_retry": record})
