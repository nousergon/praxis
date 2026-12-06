from pathlib import Path

import pytest


def test_check_executor_exposes_only_runtime_and_current_worktree(tmp_path):
    from praxis.process import sandbox_command
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (tmp_path / ".git").write_text("gitdir: /trusted/metadata\n")
    argv = sandbox_command(["/usr/bin/python3", "-m", "pytest"], tmp_path, [runtime])
    assert "--unshare-all" in argv and "--die-with-parent" in argv
    assert "--clearenv" in argv
    assert argv[argv.index("--bind") + 1:argv.index("--bind") + 3] == [str(tmp_path), "/workspace"]
    assert argv[-4:] == ["--", "/usr/bin/python3", "-m", "pytest"]
    assert str(Path.home()) not in argv
    assert "/etc" not in argv
    assert ["--ro-bind", str(tmp_path / ".git"), "/workspace/.git"] in [
        argv[i:i + 3] for i in range(len(argv) - 2)]


def test_check_executor_rejects_root_or_operator_home(tmp_path):
    from praxis.process import sandbox_command
    for path in (Path("/"), Path.home(), Path("/etc")):
        with pytest.raises(ValueError):
            sandbox_command(["python"], tmp_path, [path])


@pytest.mark.parametrize("leak", [
    "fatal: unable to access 'https://x-access-token:{s}@github.com/o/r.git/'",
    "Authorization: token {s}",
    "curl: Bearer {s}",
    "api_key={s}",
    "AWS_SECRET_ACCESS_KEY: {s}",
    "password = '{s}'",
    "{s}",
])
def test_failure_tail_masks_credentials(leak):
    from praxis.process import failure_tail

    for secret in ("ghp_" + "Zz9" * 12, "github_pat_" + "Ab3_" * 10, "AKIA" + "ABCDEFGHIJKLMNOP",
                   "sk-ant-" + "Qr5" * 10, "eyJhbGciOi.eyJzdWIiOi.c2lnbmF0dXJl",
                   "aB3" * 14):
        tail = failure_tail(leak.format(s=secret))
        assert secret not in tail and "[REDACTED]" in tail, (leak, secret, tail)


def test_failure_tail_keeps_diagnostics_and_bounds():
    from praxis.process import TAIL_CHARS, TAIL_LINES, failure_tail

    sha = "0123456789abcdef" * 2 + "01234567"
    text = "\x1b[31mfatal:\x1b[0m couldn't find remote ref stage\n" + f"object {sha} missing\n"
    tail = failure_tail(text)
    assert tail == f"fatal: couldn't find remote ref stage | object {sha} missing"
    many = failure_tail("\n".join(f"line {n}" for n in range(100)))
    assert many.split(" | ")[0] == f"line {100 - TAIL_LINES}"
    assert len(failure_tail("x " * 5000)) == TAIL_CHARS
    assert failure_tail("") == ""
