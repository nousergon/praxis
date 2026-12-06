"""Model tools cannot escape the declared edit surface or choose executable commands."""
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
    draft(Api(), tmp_path, {"run_id": "run", "specification": {"files": ["example.py"]}},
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
