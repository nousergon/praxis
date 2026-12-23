"""`praxis issue check`: the admission answer for an issue nobody has filed yet, on any machine."""
import json
import subprocess
from pathlib import Path

import pytest
from test_host import CONFIG, write
from test_intake import BODY, git

from praxis import github, host

HEAD = "a" * 40


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A host file whose public route is a local repository, and a GitHub with no red-line policy."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    (origin / "src").mkdir()
    (origin / "src/app.py").touch()
    git(origin, "add", "src")
    git(origin, "commit", "-qm", "base")
    clone_from(monkeypatch, origin.as_uri())

    def http_transport(token: str, api: str = "") -> github.Transport:
        assert token == "callers-own"

        def answer(_method: str, path: str, _body: object) -> object:
            if "/branches/" in path:
                return {"commit": {"sha": HEAD}}
            if "/git/commits/" in path:
                return {"sha": HEAD}
            raise github.GitHubError("absent", status=404)
        return answer
    monkeypatch.setattr(github, "http_transport", http_transport)
    monkeypatch.setenv("GH_TOKEN", "callers-own")
    return write(tmp_path, {**CONFIG, "runner": {**dict(CONFIG["runner"]), "models": {  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownArgumentType]
        name: {"transport": "cli", "meter": "pace", "visibility": ["public", "private"], "family": name,
               "draft": ["low", "mid", "high"], "draft_argv": ["m"], "review_argv": ["m"]}
        for name in ("m", "r")}}})


def clone_from(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    def checkout_url(_repo: str) -> str:
        return url
    monkeypatch.setattr(host, "checkout_url", checkout_url)


def answer(config: Path, body: str, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str]:
    path = config.with_name("body.md")
    path.write_text(body)
    status = host.main(["--config", str(config), "issue", "check", str(path), *args])
    out, err = capsys.readouterr()
    return status, out or err


def test_a_filer_without_a_host_gets_yes_no_or_no_answer_each_with_its_status(
        config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The named repository is cloned with the caller's credentials: no checkout, database or App key."""
    good = BODY.replace("Repo: project", "Repo: app")
    status, text = answer(config, good, capsys, "--label", "complexity:low")
    assert status == 0 and json.loads(text)["complexity"] == "low"
    status, text = answer(config, good.replace("src/app.py", "src/absent.py"), capsys)
    assert status == 1
    assert json.loads(text) == {"accepted": False, "code": "issue_file_missing_at_base",
                                "detail": "src/absent.py"}
    clone_from(monkeypatch, (tmp_path / "absent").as_uri())
    # An unreachable repository is no answer about the text; so is a missing token.
    assert answer(config, good, capsys)[0] == 2
    monkeypatch.delenv("GH_TOKEN")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    status, text = answer(config, good, capsys)
    assert status == 2 and "GH_TOKEN" in text


def test_clones_the_caller_already_has_are_used_and_brought_up_to_date(
        config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    clones = tmp_path / "clones"
    subprocess.run(["git", "clone", "-q", (tmp_path / "origin").as_uri(), str(clones / "app")], check=True)
    (tmp_path / "origin/src/new.py").touch()
    git(tmp_path / "origin", "add", "src/new.py")
    git(tmp_path / "origin", "commit", "-qm", "new")
    clone_from(monkeypatch, "file:///nowhere")
    body = BODY.replace("Repo: project", "Repo: app").replace("src/app.py", "src/new.py")
    assert answer(config, body, capsys, "--checkouts", str(clones))[0] == 0
