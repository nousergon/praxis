"""Model tools cannot escape the declared edit surface or choose executable commands."""
import json

import pytest


def test_edit_and_test_loop_changes_only_declared_files(tmp_path):
    from praxis.credit_tools import draft
    (tmp_path / "example.py").write_text("before")
    replies = [
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "edit", "name": "write_file",
          "input": {"path": "example.py", "content": "after"}}]},
        {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "checks", "name": "run_checks",
          "input": {}}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "complete"}]},
    ]
    checks = []
    class Api:
        def send(self, messages, **kwargs):
            if len(replies) == 1:
                assert messages[-1]["content"][0]["content"] == "passed"
            return replies.pop(0)
    draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
          checks=lambda: checks.append(True) or "passed", max_turns=3)
    assert (tmp_path / "example.py").read_text() == "after"
    assert checks == [True]


@pytest.mark.parametrize("path", ["../outside", ".git/config", "/tmp/outside", "other.py"])
def test_tool_refuses_undeclared_paths(tmp_path, path):
    from praxis.credit_tools import execute
    with pytest.raises(ValueError):
        execute("write_file", {"path": path, "content": "bad"}, tmp_path, ["example.py"], lambda: "ok")


def test_symlink_cannot_escape_tree(tmp_path):
    from praxis.credit_tools import execute
    (tmp_path / "escape").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError):
        execute("write_file", {"path": "escape/payload", "content": "bad"}, tmp_path,
                ["escape/payload"], lambda: "ok")


def test_model_cannot_choose_a_shell_command(tmp_path):
    from praxis.credit_tools import execute
    with pytest.raises(ValueError):
        execute("run_checks", {"command": "arbitrary shell"}, tmp_path, [], lambda: pytest.fail("ran"))


def test_declared_symlink_cannot_edit_undeclared_file_inside_tree(tmp_path):
    from praxis.credit_tools import execute
    (tmp_path / ".git").write_text("worktree metadata")
    (tmp_path / "example.py").symlink_to(tmp_path / ".git")
    with pytest.raises(ValueError):
        execute("write_file", {"path": "example.py", "content": "bad"}, tmp_path,
                ["example.py"], lambda: "ok")
    assert (tmp_path / ".git").read_text() == "worktree metadata"


def test_each_turn_goes_back_to_the_router_unchanged(tmp_path):
    # Field filtering and refusal of unfunded blocks are the router's (krepis credit_messages):
    # the loop hands the router each answer's content as returned.
    from praxis.credit_tools import draft
    (tmp_path / "example.py").write_text("before")
    turn = [{"type": "tool_use", "id": "edit", "name": "write_file", "caller": {"type": "direct"},
             "input": {"path": "example.py", "content": "after"}}]
    replies = [{"stop_reason": "tool_use", "content": turn},
               {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}]
    seen = []
    class Api:
        def send(self, messages, **kwargs):
            seen.append(json.loads(json.dumps(messages)))
            return replies.pop(0)
    assert draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
                 checks=lambda: "passed", max_turns=3) == ""
    assert seen[1][1] == {"role": "assistant", "content": turn}
    assert (tmp_path / "example.py").read_text() == "after"


@pytest.mark.parametrize("replies, why", [
    ([{"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "r", "name": "read_file",
       "input": {"path": "example.py"}}]}] * 2, "draft tool turn limit reached (2 turns)"),
    ([{"stop_reason": "pause_turn", "content": [{"type": "text", "text": "cut"}]}], "incomplete tool turn"),
    ([{"stop_reason": "end_turn", "content": []}], "invalid tool response"),
    ([{"stop_reason": "max_tokens", "content": [{"type": "tool_use", "id": "w", "name": "write_file",
       "input": {"path": "example.py"}}]}], "draft response hit the output token limit"),
])
def test_a_model_output_the_rules_turn_down_is_a_reason_not_a_chain_error(tmp_path, replies, why):
    # 2026-12-07: these raised, so a draft the model got wrong counted as a broken chain.
    from praxis.credit_tools import draft
    (tmp_path / "example.py").write_text("x")
    class Api:
        def send(self, messages, **kwargs):
            return replies.pop(0)
    assert draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
                 checks=lambda: "passed", max_turns=2) == why


def test_an_edit_replaces_one_exact_occurrence_and_costs_only_the_change(tmp_path):
    # 2026-12-07: 5 of 25 Claude needs_fix hit the output token limit rewriting whole files.
    from praxis.credit_tools import execute
    (tmp_path / "example.py").write_text("a = 1\nb = 1\n")
    edit = {"path": "example.py", "old": "a = 1", "new": "a = 2"}
    assert execute("edit_file", edit, tmp_path, ["example.py"], lambda: "") == "written"
    assert (tmp_path / "example.py").read_text() == "a = 2\nb = 1\n"
    for old in (" = ", "missing", ""):
        with pytest.raises(ValueError):
            execute("edit_file", {**edit, "old": old}, tmp_path, ["example.py"], lambda: "")
    with pytest.raises(ValueError):
        execute("edit_file", {**edit, "path": "README.md"}, tmp_path, ["example.py"], lambda: "")


def test_the_last_turns_are_announced_before_the_limit(tmp_path):
    # 2026-12-07: 10 of 25 Claude needs_fix spent every turn without stopping.
    from praxis.credit_tools import draft
    (tmp_path / "example.py").write_text("x")
    read = {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "r", "name": "read_file",
            "input": {"path": "example.py"}}]}
    seen = []
    class Api:
        def send(self, messages, **kwargs):
            seen.append([b.get("text") for b in messages[-1]["content"] if isinstance(b, dict)
                         and b.get("type") == "text"])
            return read
    draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
          checks=lambda: "", max_turns=4)
    assert seen == [[], [], ["2 model turn(s) left: run_checks and stop."],
                    ["1 model turn(s) left: run_checks and stop."]]
