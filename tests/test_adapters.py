"""Real local Git repositories exercise landing, not mocked Git return values."""
import json
import subprocess
import sys

import pytest

from praxis.adapters import GitAdapters


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


@pytest.fixture
def repository(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    repo = tmp_path / "checkout"
    subprocess.run(["git", "clone", str(remote), str(repo)], check=True, capture_output=True)
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Test")
    (repo / "example.txt").write_text("before\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    git(repo, "branch", "-M", "main")
    git(repo, "push", "origin", "main")
    git(repo, "push", "origin", "main:stage")
    config = {
        "repositories": {"example/project": str(repo)}, "worktrees": str(tmp_path / "worktrees"),
        "draft_command": [sys.executable, "-c",
                          "from pathlib import Path; Path('example.txt').write_text('after\\n')"],
        "check_command": [sys.executable, "-c", "print('checks passed')"],
        "budget_command": [sys.executable, "-c", 'print(\'{"allowed": true}\')'],
        "timeout_seconds": 20,
        "policy_command": [sys.executable, "-c",
                           "import json,sys; p=json.load(sys.stdin); "
                           "print(json.dumps(dict(allowed=True,head=p[\"head\"])))"],
        "review": {"url": "https://example.invalid/v1/messages", "model": "test-model",
                   "key_env": "TEST_REVIEW_KEY", "max_tokens": 1000},
    }
    return GitAdapters(config), repo, remote


def payload():
    return {"repo": "example/project", "issue": 1, "claim": "test-claim",
            "specification": {"files": ["example.txt"], "checks": ["test"],
                              "acceptance": ["File has the new value"]}}


def test_draft_checks_and_fast_forward_stage(repository):
    adapter, repo, remote = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert git(repo, "show", p["head"] + ":example.txt") == "after"
    assert adapter.invoke("check", p)["passed"] is True
    receipt = adapter.invoke("land", p)
    assert receipt["landed"] is True
    assert git(remote, "rev-parse", "stage") == p["head"]
    assert git(remote, "rev-parse", "main") == p["base"]
    assert git(repo, "status", "--porcelain") == ""


def test_stage_movement_refuses_landing(repository):
    adapter, repo, remote = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    (repo / "another.txt").write_text("concurrent")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "concurrent")
    git(repo, "push", "origin", "HEAD:stage")
    moved = git(remote, "rev-parse", "stage")
    with pytest.raises(ValueError, match="stage moved"):
        adapter.invoke("land", p)
    assert git(remote, "rev-parse", "stage") == moved


def test_draft_outside_issue_files_is_refused(repository):
    adapter, _, _ = repository
    adapter.config["draft_command"] = [
        sys.executable, "-c", "from pathlib import Path; Path('outside.txt').write_text('bad')"]
    with pytest.raises(ValueError, match="outside"):
        adapter.invoke("draft", payload())


def test_review_uses_exact_diff_and_records_usage(repository, monkeypatch):
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    captured = {}

    def response(request, timeout):
        captured["body"] = json.loads(request.data)

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def read(self, limit):
                return json.dumps({"content": [{"type": "text", "text":
                    json.dumps({"verdict": "pass", "reason": "Meets acceptance"})}],
                    "usage": {"input_tokens": 10, "output_tokens": 5}}).encode()
        return Response()

    monkeypatch.setenv("TEST_REVIEW_KEY", "synthetic")
    class Opener:
        open = staticmethod(response)

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    result = adapter.invoke("review", p)
    assert result["head"] == p["head"]
    assert result["family"] == "anthropic"
    assert result["usage"]["input_tokens"] == 10
    prompt = captured["body"]["messages"][0]["content"]
    assert p["head"] in prompt and "+after" in prompt and "File has the new value" in prompt


def test_policy_refusal_cannot_land(repository):
    adapter, _, remote = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    before = git(remote, "rev-parse", "stage")
    adapter.config["policy_command"] = [
        sys.executable, "-c", 'print(\'{"allowed": false}\')']
    with pytest.raises(ValueError, match="authority"):
        adapter.invoke("land", p)
    assert git(remote, "rev-parse", "stage") == before


def test_main_ahead_of_stage_does_not_contaminate_draft(repository):
    adapter, repo, remote = repository
    (repo / "main-only.txt").write_text("unrelated")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "main ahead")
    git(repo, "push", "origin", "main")
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert git(repo, "diff", "--name-only", p["base"], p["head"]) == "example.txt"
    assert git(remote, "rev-parse", "stage") == p["base"]


def test_unreviewed_draft_cannot_enter_batch_lane(repository):
    adapter, _, remote = repository
    result = adapter.invoke("draft", payload())
    assert result["branch"].startswith("praxis/")
    assert git(remote, "for-each-ref", "--format=%(refname)", "refs/heads/batch/") == ""


@pytest.mark.parametrize("step", ["draft", "check", "policy"])
def test_commands_do_not_inherit_runner_secrets(repository, monkeypatch, step):
    adapter, _, _ = repository
    monkeypatch.setenv("TEST_REVIEW_KEY", "synthetic-review-secret")
    monkeypatch.setenv("PRAXIS_DSN", "synthetic-database-secret")
    probe = "import os; assert 'TEST_REVIEW_KEY' not in os.environ; assert 'PRAXIS_DSN' not in os.environ; "
    adapter.config[step + "_command"] = [sys.executable, "-c", probe + {
        "draft": "from pathlib import Path; Path('example.txt').write_text('after')",
        "check": "print('ok')",
        "policy": ("import json,sys; p=json.load(sys.stdin); "
                   "print(json.dumps(dict(allowed=True,head=p['head'])))"),
    }[step]]
    p = payload()
    p.update(adapter.invoke("draft", p))
    assert adapter.invoke("check", p)["passed"] is True
