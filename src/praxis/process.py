"""Minimal child environments; runner credentials never pass through by default."""
import os
from pathlib import Path


def child_environment(extra: tuple[str, ...] = ()) -> dict[str, str]:
    names = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP")
    return {name: os.environ[name] for name in (*names, *extra) if name in os.environ}


def sandbox_command(argv: list[str], tree: Path, runtime_paths: list[Path]) -> list[str]:
    """Linux check executor: no network/host home, read-only runtimes, writable worktree.

    Runtime paths are operator-supplied dependency installations, never model tool arguments.
    A missing/unusable bwrap is a refusal before drafting, not an unsandboxed fallback.
    """
    pointer = tree / ".git"
    if tree.is_symlink() or pointer.is_symlink() or not pointer.is_file():
        raise ValueError("invalid worktree metadata")
    roots = [Path(p) for p in ("/usr", "/bin", "/lib", "/lib64") if Path(p).exists()]
    for path in runtime_paths:
        path = path.resolve()
        if (not path.is_dir() or path == Path("/opt").resolve()
                or path.is_relative_to(Path.home()) or Path.home().is_relative_to(path)
                or path.is_relative_to(Path("/etc").resolve())):
            raise ValueError("unsafe check runtime mount")
        roots.append(path)
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--clearenv"]
    for path in roots:
        command += ["--ro-bind", str(path), str(path)]
    return [*command, "--bind", str(tree.resolve()), "/workspace",
            "--ro-bind", str(pointer), "/workspace/.git", "--chdir", "/workspace",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--", *argv]
