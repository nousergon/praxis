"""Minimal child environments; runner credentials never pass through by default."""
import os


def child_environment(extra: tuple[str, ...] = ()) -> dict[str, str]:
    names = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP")
    return {name: os.environ[name] for name in (*names, *extra) if name in os.environ}
