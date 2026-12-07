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


def test_a_turn_is_repeated_with_only_the_fields_the_proxy_funds(tmp_path):
    from praxis.credit_tools import draft
    (tmp_path / "example.py").write_text("before")
    replies = [
        {"stop_reason": "tool_use", "content": [
            {"type": "text", "text": "editing", "citations": None},
            {"type": "tool_use", "id": "edit", "name": "write_file", "caller": {"type": "direct"},
             "input": {"path": "example.py", "content": "after"}}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]},
    ]
    seen = []
    class Api:
        def send(self, messages, **kwargs):
            seen.append(json.loads(json.dumps(messages)))
            return replies.pop(0)
    draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
          checks=lambda: "passed", max_turns=3)
    assert seen[1][1] == {"role": "assistant", "content": [
        {"type": "text", "text": "editing"},
        {"type": "tool_use", "id": "edit", "name": "write_file",
         "input": {"path": "example.py", "content": "after"}}]}


def test_an_undeclared_response_block_is_refused_by_name(tmp_path):
    from praxis.credit_tools import draft
    from praxis.process import Refusal
    class Api:
        def send(self, messages, **kwargs):
            return {"stop_reason": "tool_use", "content": [
                {"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "tool_use", "id": "c", "name": "run_checks", "input": {}}]}
    with pytest.raises(Refusal, match="^unsupported response block in a draft turn$"):
        draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
              checks=lambda: "passed", max_turns=3)


@pytest.mark.parametrize("message,expected", [
    ("LLM egress proxy could not reach upstream api.example: credit admission refused; "
     "no upstream request sent", "HTTP 502: credit proxy refused admission; no upstream request sent"),
    ("LLM egress proxy could not reach upstream api.example: TimeoutError: timed out",
     "HTTP 502: credit proxy could not reach the provider"),
])
def test_a_custodial_proxy_refusal_is_named(tmp_path, message, expected):
    import io
    import urllib.error

    from praxis.credit_tools import draft
    from praxis.process import Refusal
    class Api:
        def send(self, messages, **kwargs):
            body = json.dumps({"type": "error", "error": {"type": "api_error", "message": message}})
            raise urllib.error.HTTPError("http://127.0.0.1/v1/messages", 502, "Bad Gateway", {},
                                         io.BytesIO(body.encode()))
    with pytest.raises(Refusal) as caught:
        draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
              checks=lambda: "passed", max_turns=3)
    assert str(caught.value) == expected


def test_a_provider_error_body_is_never_forwarded(tmp_path):
    import io
    import urllib.error

    from praxis.credit_tools import draft
    class Api:
        def send(self, messages, **kwargs):
            error = {"type": "overloaded_error", "message": "secret text"}
            body = json.dumps({"type": "error", "error": error})
            raise urllib.error.HTTPError("http://127.0.0.1/v1/messages", 529, "Overloaded", {},
                                         io.BytesIO(body.encode()))
    with pytest.raises(urllib.error.HTTPError):
        draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}}, "task",
              checks=lambda: "passed", max_turns=3)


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
