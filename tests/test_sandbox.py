from pathlib import Path

import pytest


def test_check_executor_exposes_only_runtime_and_current_worktree(tmp_path):
    from praxis.process import sandbox_command
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    argv = sandbox_command(["/usr/bin/python3", "-m", "pytest"], tmp_path, [runtime])
    assert "--unshare-all" in argv and "--die-with-parent" in argv
    assert "--clearenv" in argv
    assert argv[argv.index("--bind") + 1:argv.index("--bind") + 3] == [str(tmp_path), "/workspace"]
    assert argv[-4:] == ["--", "/usr/bin/python3", "-m", "pytest"]
    assert str(Path.home()) not in argv
    assert "/etc" not in argv


def test_check_executor_rejects_root_or_operator_home(tmp_path):
    from praxis.process import sandbox_command
    for path in (Path("/"), Path.home(), Path("/etc")):
        with pytest.raises(ValueError):
            sandbox_command(["python"], tmp_path, [path])
