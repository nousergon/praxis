"""Model tools cannot escape the declared edit surface or choose executable commands."""
import json
from pathlib import Path
from typing import Any

import pytest

from praxis.credit_tools import Messages


def test_edit_and_test_loop_changes_only_declared_files(tmp_path: Path) -> None:
    from praxis.credit_tools import GREEN, draft
    (tmp_path / "example.py").write_text("before")
    replies: list[dict[str, Any]] = [
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "edit", "name": "write_file",
          "input": {"path": "example.py", "content": "after"}}]},
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "checks", "name": "run_checks",
          "input": {}}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "complete"}]},
    ]
    checks: list[bool] = []

    class Api:
        def send(self, messages: list[dict[str, Any]], **kwargs: object) -> dict[str, Any]:
            if len(replies) == 1:
                assert messages[-1]["content"][0]["content"] == GREEN
            return replies.pop(0)

    draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
          checks=lambda: checks.append(True) or "", has_changes=lambda: True, deadline=float("inf"))
    assert (tmp_path / "example.py").read_text() == "after"
    # The tool's run, then the runner's own run when the model finished.
    assert checks == [True, True]


def test_a_writer_reads_the_issues_required_base_files_and_may_never_write_one(tmp_path: Path) -> None:
    """2026-12-23: a writer limited to its declared files could not read the modules its new code
    calls and stopped spec_blocked. It reads the issue's Required base files (`inputs`) and is
    refused when it writes one."""
    from praxis.credit_tools import draft
    (tmp_path / "base.py").write_text("def contract() -> int: ...")
    calls = [("read", "read_file", {"path": "base.py"}),
             ("write", "write_file", {"path": "base.py", "content": "changed"})]
    replies: list[dict[str, Any]] = [
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": i, "name": n, "input": a}]}
        for i, n, a in calls] + [{"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}]
    results: list[object] = []

    class Api:
        def send(self, messages: list[dict[str, Any]], **kwargs: object) -> dict[str, Any]:
            if len(messages) > 1:
                results.append(messages[-1]["content"][0]["content"])
            return replies.pop(0)

    draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["new.py"], "inputs": ["base.py"]}},
          "task", checks=lambda: "", has_changes=lambda: True, deadline=float("inf"))
    assert results[0] == "def contract() -> int: ..."
    assert str(results[1]).startswith("ToolRefused: tool path outside declared files")
    assert (tmp_path / "base.py").read_text() == "def contract() -> int: ..."


@pytest.mark.parametrize("path", ["../outside", ".git/config", "/tmp/outside", "other.py"])
def test_tool_refuses_undeclared_paths(tmp_path: Path, path: str) -> None:
    from praxis.credit_tools import execute
    with pytest.raises(ValueError):
        execute("write_file", {"path": path, "content": "bad"}, tmp_path, ["example.py"], lambda: "ok")


def test_review_finding_tests_open_test_files_to_the_write_tool_and_nothing_else(tmp_path: Path) -> None:
    """2026-12-25 (PR #254 review): an item whose review findings require regression tests, with
    only source files listed, could not create the test. Required finding tests widen the write
    surface to test modules (`review_findings.editable`), never to shared test setup (conftest, fixtures,
    data, package files) or other undeclared paths."""
    from praxis.credit_tools import execute
    with pytest.raises(ValueError):
        execute("write_file", {"path": "tests/test_example.py", "content": "x"}, tmp_path, ["example.py"],
                lambda: "ok")
    assert execute("write_file", {"path": "tests/test_example.py", "content": "def test_x(): pass\n"},
                   tmp_path, ["example.py"], lambda: "ok", tests=True) == "written"
    for path in ("other.py", "tests/conftest.py", "conftest.py", "tests/fixtures/data.json",
                 "tests/__init__.py"):
        with pytest.raises(ValueError):
            execute("write_file", {"path": path, "content": "bad"}, tmp_path, ["example.py"], lambda: "ok",
                    tests=True)


@pytest.mark.parametrize("path", ["../outside", ".git/config", "/tmp/outside"])
def test_no_declared_files_bounds_tools_by_the_worktree_only(tmp_path: Path, path: str) -> None:
    """An empty Files list declares no edit surface (the route's gate is the bound): any worktree
    path is open, and the worktree, `.git` and absolute paths stay closed."""
    from praxis.credit_tools import execute
    wrote = execute("write_file", {"path": "any/new.py", "content": "x"}, tmp_path, [], lambda: "ok")
    assert wrote == "written"
    assert execute("read_file", {"path": "any/new.py"}, tmp_path, [], lambda: "ok") == "x"
    with pytest.raises(ValueError):
        execute("write_file", {"path": path, "content": "bad"}, tmp_path, [], lambda: "ok")


def test_api_drafter_cannot_delete_an_undeclared_file(tmp_path: Path) -> None:
    """delete_file has write_file's scope: a required base file, an undeclared file, a path out of
    the worktree and a directory are refused, and each stays."""
    from praxis.credit_tools import ToolRefused, execute
    for name in ("declared.py", "base.py", "other.py"):
        (tmp_path / name).write_text(name)
    (tmp_path / "pkg").mkdir()
    for path in ("base.py", "other.py", "../outside", ".git/config", str(tmp_path / "other.py")):
        with pytest.raises(ToolRefused, match="outside declared files"):
            execute("delete_file", {"path": path}, tmp_path, ["declared.py", "pkg"], lambda: "",
                    inputs=["base.py"])
    with pytest.raises(ToolRefused, match="existing file only"):
        execute("delete_file", {"path": "pkg"}, tmp_path, ["declared.py", "pkg"], lambda: "")
    assert execute("delete_file", {"path": "declared.py"}, tmp_path, ["declared.py"], lambda: "") == "deleted"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base.py", "other.py", "pkg"]


def test_symlink_cannot_escape_tree(tmp_path: Path) -> None:
    from praxis.credit_tools import execute
    (tmp_path / "escape").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError):
        execute("write_file", {"path": "escape/payload", "content": "bad"}, tmp_path,
                ["escape/payload"], lambda: "ok")


def test_model_cannot_choose_a_shell_command(tmp_path: Path) -> None:
    from praxis.credit_tools import execute
    with pytest.raises(ValueError):
        execute("run_checks", {"command": "arbitrary shell"}, tmp_path, [], lambda: pytest.fail("ran"))


def test_declared_symlink_cannot_edit_undeclared_file_inside_tree(tmp_path: Path) -> None:
    from praxis.credit_tools import execute
    (tmp_path / ".git").write_text("worktree metadata")
    (tmp_path / "example.py").symlink_to(tmp_path / ".git")
    with pytest.raises(ValueError):
        execute("write_file", {"path": "example.py", "content": "bad"}, tmp_path,
                ["example.py"], lambda: "ok")
    assert (tmp_path / ".git").read_text() == "worktree metadata"


def test_each_turn_goes_back_to_the_router_unchanged(tmp_path: Path) -> None:
    # Field filtering and refusal of unfunded blocks are the router's (krepis credit_messages):
    # the loop hands the router each answer's content as returned.
    from praxis.credit_tools import draft
    (tmp_path / "example.py").write_text("before")
    turn: list[dict[str, Any]] = [
        {"type": "tool_use", "id": "edit", "name": "write_file", "caller": {"type": "direct"},
         "input": {"path": "example.py", "content": "after"}},
    ]
    replies: list[dict[str, Any]] = [
        {"stop_reason": "tool_use", "content": turn},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]},
    ]
    seen: list[list[dict[str, Any]]] = []

    class Api:
        def send(self, messages: list[dict[str, Any]], **kwargs: object) -> dict[str, Any]:
            seen.append(json.loads(json.dumps(messages)))
            return replies.pop(0)

    assert draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
                 checks=lambda: "", has_changes=lambda: True, deadline=float("inf")) == ""
    assert seen[1][1] == {"role": "assistant", "content": turn}
    assert (tmp_path / "example.py").read_text() == "after"


REJECTED_REPLIES: list[tuple[list[dict[str, Any]], str]] = [
    ([{"stop_reason": "pause_turn", "content": [{"type": "text", "text": "cut"}]}], "incomplete tool turn"),
    ([{"stop_reason": "end_turn", "content": []}], "invalid tool response"),
    ([{"stop_reason": "max_tokens", "content": [{"type": "tool_use", "id": "w", "name": "write_file",
       "input": {"path": "example.py"}}]}], "draft response hit the output token limit"),
]


@pytest.mark.parametrize(("replies", "why"), REJECTED_REPLIES)
def test_a_model_output_the_rules_turn_down_is_a_reason_not_a_chain_error(
    tmp_path: Path, replies: list[dict[str, Any]], why: str,
) -> None:
    # 2026-12-07: these raised, so a draft the model got wrong counted as a broken chain.
    from praxis.credit_tools import draft
    (tmp_path / "example.py").write_text("x")

    class Api:
        def send(self, messages: list[dict[str, Any]], **kwargs: object) -> dict[str, Any]:
            return replies.pop(0)

    assert draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
                 checks=lambda: "", has_changes=lambda: True, deadline=float("inf")) == why


def test_an_edit_replaces_one_exact_occurrence_and_costs_only_the_change(tmp_path: Path) -> None:
    # 2026-12-07: 5 of 25 Claude needs_fix hit the output token limit rewriting whole files.
    from praxis.credit_tools import execute
    (tmp_path / "example.py").write_text("a = 1\nb = 1\n")
    edit: dict[str, Any] = {"path": "example.py", "old": "a = 1", "new": "a = 2"}
    assert execute("edit_file", edit, tmp_path, ["example.py"], lambda: "") == "written"
    assert (tmp_path / "example.py").read_text() == "a = 2\nb = 1\n"
    for old in (" = ", "missing", ""):
        with pytest.raises(ValueError):
            execute("edit_file", {**edit, "old": old}, tmp_path, ["example.py"], lambda: "")
    with pytest.raises(ValueError):
        execute("edit_file", {**edit, "path": "README.md"}, tmp_path, ["example.py"], lambda: "")


def model(
    replies: list[dict[str, Any]],
    seen: list[list[dict[str, Any]]] | None = None,
) -> Messages:
    class Api:
        def send(self, messages: list[dict[str, Any]], **kwargs: object) -> dict[str, Any]:
            if seen is not None:
                seen.append(json.loads(json.dumps(messages)))
            return replies.pop(0)
    return Api()


FINISH: dict[str, Any] = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}
PAYLOAD: dict[str, Any] = {"run_id": "run", "specification": {"files": ["example.py"]}}
WRITE: dict[str, Any] = {
    "stop_reason": "tool_use",
    "content": [{"type": "tool_use", "id": "w", "name": "write_file",
                 "input": {"path": "example.py", "content": "after"}}],
}


def test_a_finish_while_the_landing_gate_is_red_goes_back_to_the_model(tmp_path: Path) -> None:
    """2026-12-08: four drafts finished on the model's word with red tests and every one failed at
    the landing gate. The runner runs the gate on each finish; red goes back as the next turn."""
    from praxis.credit_tools import RED, draft
    verdicts = ["tests red\nFAILED tests/test_x.py::test_y", ""]
    seen: list[list[dict[str, Any]]] = []
    assert draft(model([WRITE, FINISH, FINISH], seen), tmp_path, PAYLOAD, "task",
                 checks=lambda: verdicts.pop(0), has_changes=lambda: True, deadline=float("inf")) == ""
    assert verdicts == []
    assert seen[2][-1] == {"role": "user", "content": RED + "tests red\nFAILED tests/test_x.py::test_y"}
    assert seen[2][-2] == {"role": "assistant", "content": FINISH["content"]}


def test_draft_step_deadline_reached_before_the_landing_gate_ran_green(tmp_path: Path) -> None:
    from praxis.credit_tools import draft
    assert draft(model([]), tmp_path, PAYLOAD, "task", checks=lambda: pytest.fail("ran"),
                 has_changes=lambda: False, deadline=0.0) == (
        "draft step deadline reached before the landing gate ran green")


def test_draft_step_deadline_reached_during_a_credit_turn_leaves_edits_ungated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import praxis.credit_tools as tools
    clock = iter([0.0, 0.0, 0.0, 2.0])
    monkeypatch.setattr(tools.time, "monotonic", lambda: next(clock))
    reason = tools.draft(model([WRITE, FINISH]), tmp_path, PAYLOAD, "task",
                         checks=lambda: pytest.fail("gated after the deadline"),
                         has_changes=lambda: True, deadline=1.0)
    assert reason.startswith(tools.DEADLINE)
    assert (tmp_path / "example.py").read_text() == "after"


DEADLINE_TURNS: list[dict[str, Any]] = [
    FINISH,
    {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]},
]


@pytest.mark.parametrize("turn", DEADLINE_TURNS)
def test_draft_step_deadline_reached_with_the_landing_gate_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turn: dict[str, Any],
) -> None:
    """The step's time runs out while the gate is red, by the runner's run on a finish or by the
    model's run_checks: a needs_fix whose reason names the red checks, never a killed step."""
    import praxis.credit_tools as tools
    clock = iter([0.0, 0.0, 0.0, 0.0, 2.0])
    monkeypatch.setattr(tools.time, "monotonic", lambda: next(clock))
    why = tools.draft(model([WRITE, turn]), tmp_path, PAYLOAD, "task",
                      checks=lambda: "tests red: failing: tests/test_x.py::test_y\noutput",
                      has_changes=lambda: True, deadline=1.0)
    assert why == ("draft step deadline reached with the landing gate red: "
                   "tests red: failing: tests/test_x.py::test_y")


def test_a_finish_with_nothing_written_ends_without_a_gate_run_and_keeps_its_answer(tmp_path: Path) -> None:
    """2026-12-09: a drafter that changed nothing ended "draft made no changes" with its own words
    lost. A finish with nothing written returns at once (the gate would re-test the base only), and
    its text reaches the runner, which names the cause from it."""
    from praxis.credit_tools import draft
    said: list[str] = []
    finish: dict[str, Any] = {"stop_reason": "end_turn", "content": [
        {"type": "text", "text": "Already in place.\nNO-CHANGE: done: scripts/x.py:12 holds it"}]}
    assert draft(model([finish]), tmp_path, PAYLOAD, "task", checks=lambda: pytest.fail("ran"),
                 has_changes=lambda: False, deadline=float("inf"), answer=said) == ""
    assert said == ["Already in place.\nNO-CHANGE: done: scripts/x.py:12 holds it"]


def test_draft_conversation_outgrew_the_chat_request_cap_is_compacted_not_ended(tmp_path: Path) -> None:
    """2026-12-09: every whole-file read stayed in the conversation, so long drafts ended "draft
    conversation outgrew the chat request cap" (Gemini after 24 and 112 calls, another provider after
    31). Old tool results and large call arguments are elided once the conversation passes
    COMPACT_AT, so a long draft finishes and no request reaches the chat body cap."""
    from praxis.chat import MAX_BODY_BYTES, wire_messages
    from praxis.credit_tools import COMPACT_AT, ELIDED, TOOLS, draft
    body = 'line = "quoted\\path"\n' * 5_000  # ~120 kB that escapes larger on the wire
    (tmp_path / "example.py").write_text(body)
    read: dict[str, Any] = {
        "stop_reason": "tool_use",
        "content": [{"type": "tool_use", "id": "r", "name": "read_file",
                     "input": {"path": "example.py"}}],
    }
    write: dict[str, Any] = {
        "stop_reason": "tool_use",
        "content": [{"type": "tool_use", "id": "w", "name": "write_file",
                     "input": {"path": "example.py", "content": body + "done = True\n"}}],
    }
    replies: list[dict[str, Any]] = [json.loads(json.dumps(t)) for t in [read, write] * 20 + [FINISH]]
    seen: list[int] = []

    class Api:
        def send(self, messages: list[dict[str, Any]], **kwargs: object) -> dict[str, Any]:
            seen.append(len(json.dumps({"messages": wire_messages(messages), "tools": TOOLS})))
            assert messages[0]["content"].endswith("task")
            assert len(messages) == 1 or messages[-1]["content"][0]["content"] != ELIDED
            return replies.pop(0)

    assert draft(Api(), tmp_path, PAYLOAD, "task", checks=lambda: "", has_changes=lambda: True,
    deadline=float("inf")) == ""
    assert replies == [] and len(seen) == 41
    assert max(seen) < MAX_BODY_BYTES and max(seen) > COMPACT_AT // 2  # compacted, never over the cap
    assert (tmp_path / "example.py").read_text().endswith("done = True\n")


def test_long_thinking_conversation_stays_under_the_request_cap_after_compaction(tmp_path: Path) -> None:
    """2026-12-26: a thinking model's reasoning goes back on each turn, and compaction never elided
    it, so its drafts ended "draft conversation outgrew the chat request cap" after 40 to 180 turns.
    Old reasoning is elided first, and the latest turn's goes back whole."""
    from praxis.chat import MAX_BODY_BYTES, wire_messages
    from praxis.credit_tools import COMPACT_AT, THOUGHT_ELIDED, TOOLS, draft
    (tmp_path / "example.py").write_text("a\n")

    def turn(n: int) -> dict[str, Any]:
        return {"stop_reason": "tool_use", "content": [
            {"type": "thinking", "thinking": f"turn {n}: " + "weigh the next edit. " * 130},
            {"type": "tool_use", "id": f"w{n}", "name": "write_file",
             "input": {"path": "example.py", "content": f"{n}\n"}}]}

    replies: list[dict[str, Any]] = [turn(n) for n in range(180)] + [FINISH]
    seen: list[int] = []
    last: list[dict[str, Any]] = []

    class Api:
        def send(self, messages: list[dict[str, Any]], **kwargs: object) -> dict[str, Any]:
            wire = wire_messages(messages)
            last[:] = wire
            seen.append(len(json.dumps({"messages": wire, "tools": TOOLS})))
            if len(messages) > 1:  # The latest turn's reasoning goes back intact.
                assert wire[-2]["reasoning_content"].startswith(f"turn {len(seen) - 2}: weigh")
            return replies.pop(0)

    assert draft(Api(), tmp_path, PAYLOAD, "task", checks=lambda: "", has_changes=lambda: True,
                 deadline=float("inf")) == ""
    assert replies == [] and len(seen) == 181
    assert max(seen) < MAX_BODY_BYTES and max(seen) > COMPACT_AT // 2  # compacted, never over the cap
    # Every turn keeps its reasoning field; the old ones carry the placeholder.
    reasoning = [m.get("reasoning_content") for m in last if m["role"] == "assistant"]
    assert len(reasoning) == 180 and reasoning[0] == THOUGHT_ELIDED and all(reasoning)


def test_compaction_keeps_the_task_and_the_latest_exchange_and_every_call_id() -> None:
    from praxis.credit_tools import COMPACT_AT, COMPACT_TO, ELIDED, compact
    big = "x" * 100_000
    turns: list[dict[str, Any]] = [{"role": "user", "content": "task " + big}]
    for n in range(4):
        turns += [{"role": "assistant", "content": [{"type": "tool_use", "id": f"c{n}", "name": "write_file",
                   "input": {"path": "a.py", "content": big}}]},
                  {"role": "user", "content": [
                      {"type": "tool_result", "tool_use_id": f"c{n}", "content": big}]}]
    small = [dict(t) for t in turns[:3]]
    assert compact(small) == 0 and small == turns[:3]  # under COMPACT_AT: untouched
    assert len(json.dumps(turns)) > COMPACT_AT
    # Only the task and the latest exchange stay whole: here they alone are over COMPACT_TO.
    assert compact(turns) == 6 and COMPACT_TO < len(json.dumps(turns)) < 310_000
    assert turns[0]["content"] == "task " + big and turns[-1]["content"][0]["content"] == big
    assert turns[-2]["content"][0]["input"]["content"] == big
    assert [b["id"] for t in turns[1::2] for b in t["content"]] == ["c0", "c1", "c2", "c3"]
    assert turns[2]["content"][0] == {"type": "tool_result", "tool_use_id": "c0", "content": ELIDED}
    assert turns[1]["content"][0]["input"] == {"path": "a.py", "content": ELIDED}


REFUSAL_CASES: list[tuple[str, list[str], str]] = [
    ("big.py", [], "ToolRefused: file over the 150000 B cap for a complete read"),
    ("other.py", ["example.py"], "ToolRefused: tool path outside declared files (and any test module when "
                                 "review findings name tests; read_file also reads the required base files, "
                                 "AGENTS.md, README.md, pyproject.toml)"),
    ("missing.py", [], "FileNotFoundError"),  # a host error: its name only
]


@pytest.mark.parametrize(("path", "files", "told"), REFUSAL_CASES)
def test_a_tool_refused_by_the_loops_rules_tells_the_model_which_rule(
    tmp_path: Path, path: str, files: list[str], told: str,
) -> None:
    """2026-12-11: a drafter read only "ValueError" for a file over the cap and one outside the
    declared files, and reported itself blocked on a "reproducible ValueError". A rule's refusal now
    names the rule; any other error still gives only its type, never host diagnostics."""
    from praxis.credit_tools import FILE_CAP_BYTES, draft
    (tmp_path / "big.py").write_text("x" * (FILE_CAP_BYTES + 1))
    (tmp_path / "example.py").write_text("y")
    replies: list[dict[str, Any]] = [
        {"stop_reason": "tool_use", "content": [
            {"type": "tool_use", "id": "r", "name": "read_file", "input": {"path": path}}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]},
    ]
    seen: list[dict[str, Any]] = []

    class Api:
        def send(self, messages: list[dict[str, Any]], **kwargs: object) -> dict[str, Any]:
            if len(replies) == 1:
                seen.append(messages[-1]["content"][0])
            return replies.pop(0)

    draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": files}}, "task",
          checks=lambda: "", has_changes=lambda: True, deadline=float("inf"))
    assert seen[0]["is_error"] is True and seen[0]["content"] == told
