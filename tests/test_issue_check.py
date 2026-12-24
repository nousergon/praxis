"""`praxis issue check`: the admission answer for an issue nobody has filed yet, on any machine."""
import json
from pathlib import Path

import pytest
import yaml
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
    assert status == 2
    assert "the red-line policy is read from GitHub, so set GH_TOKEN or GITHUB_TOKEN" in text


def test_an_issue_written_in_the_generated_form_is_admitted_and_a_stale_form_fails(
        config: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """GitHub renders a form's answers under level-three headings: with a parser that reads only level
    two, every issue written in the form was refused. A form edited by hand no longer matches."""
    assert host.main(["--config", str(config), "issue", "form"]) == 0
    text = capsys.readouterr().out
    answers = {"Repo": "example/app", "Goal": "Handle an empty file.", "Files": "- `src/app.py`",
               "Checks": "- `pytest -q`", "Acceptance": "- An empty file returns no rows.",
               "Required base files": "_No response_"}
    fields = yaml.safe_load(text)["body"]
    assert [entry["attributes"]["label"] for entry in fields] == list(answers)
    assert fields[0]["attributes"]["options"] == sorted(CONFIG["routes"])  # pyright: ignore[reportArgumentType]
    written = "\n\n".join(f"### {label}\n\n{answers[label]}" for label in answers)
    status, said = answer(config, written, capsys)
    assert status == 0 and json.loads(said)["files"] == ["src/app.py"], said
    # An answer is free Markdown: its own headings and bold labels end no field.
    for at, more in (("- An empty", "### Expected behavior\n\n"), ("Handle an", "**Files:** the parser. ")):
        assert answer(config, written.replace(at, more + at), capsys)[0] == 0
    # A private repository's form lets a required field through empty.
    for label in ("Files", "Checks", "Acceptance"):
        status, said = answer(config, written.replace(answers[label], "_No response_"), capsys)
        assert status == 1, (label, said)

    form = tmp_path / "form.yml"
    form.write_text(text)
    assert host.main(["--config", str(config), "issue", "form", "--check", str(form)]) == 0
    form.write_text(text.replace("Goal", "Aim"))
    assert host.main(["--config", str(config), "issue", "form", "--check", str(form)]) == 1
