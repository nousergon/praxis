"""The agent heartbeat: one record format and its one writer, whatever the model or harness.

Every agent that works (a runner's claim and its steps; an interactive session and its
sub-agents) writes the same small record, overwritten in place, one object per agent:

    <destination><UTC date>/<harness>/<session_id>/<agent_id or "main">.json

``destination`` is a URL from the operator's configuration: ``s3://bucket/prefix/`` or
``file:///dir/``. The reader takes the object's modification time as the heartbeat, never the
writer's clock. Statuses are ``working``, ``idle`` (a turn ended) and ``ended``.

Interactive harnesses call ``from_event`` with their hook events named in the common set
(``SessionStart``, ``UserPromptSubmit``, ``PreToolUse``, ``PostToolUse``, ``SubagentStart``,
``SubagentStop``, ``Stop``, ``SessionEnd``) and ``send_detached``, so a slow write never delays
the agent. This file is stdlib only and runs under Python 3.9 so that a harness hook can load it
by path without installing the package. It never raises out of ``send``; a write that keeps
failing shows to the reader as the agent's row going stale.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UTC = timezone.utc  # noqa: UP017 - datetime.UTC is 3.11+; hooks load this file under 3.9

SCHEMA_VERSION = 1
STATUSES = ("working", "idle", "ended")
DOING_MAX = 160
#: Tool events write at most this often per agent; lifecycle events always write.
THROTTLE_SECONDS = 60
TOOL_EVENTS = ("PreToolUse", "PostToolUse")
SPAWN_TOOLS = ("Task", "Agent")
#: ``some-repo-I12``, ``some-repo-PR3``, ``some-repo#12``, or an alias from config ``alias#12``.
_REF = re.compile(r"\b([a-z][a-z0-9-]*[a-z0-9])(?:-(I|PR)|#)(\d+)\b")
#: Long opaque runs (tokens, keys, hashes) never leave the machine.
_OPAQUE = re.compile(r"[A-Za-z0-9_\-+/=]{32,}")


def iso(when: datetime) -> str:
    return when.astimezone(UTC).isoformat(timespec="seconds")


def clip(text: object) -> str:
    """Pure. The first non-empty line, opaque runs redacted, at most ``DOING_MAX`` characters."""
    line = next((ln.strip() for ln in str(text or "").splitlines() if ln.strip()), "")
    line = _OPAQUE.sub("[redacted]", " ".join(line.split()))
    return line if len(line) <= DOING_MAX else line[:DOING_MAX - 1] + "…"


def issue_ref(text: object, aliases: Mapping[str, str] | None = None) -> str:
    """Pure. The first issue or pull request named in ``text`` as ``repo#N``: a hyphenated name,
    or an alias the operator configured."""
    aliases = aliases or {}
    for name, _, num in _REF.findall(str(text or "")):
        name = aliases.get(name, name)
        if "-" in name:
            return f"{name}#{num}"
    return ""


def _part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)[:80] or "unknown"


def record(*, harness: str, session_id: str, status: str, at: datetime, started_at: str = "",
           agent_id: str = "", agent_type: str = "", model: str = "", host: str = "", repo: str = "",
           doing: str = "", step: str = "", ref: str = "", url: str = "") -> dict[str, Any]:
    """Pure. The one heartbeat record."""
    if status not in STATUSES or not harness or not session_id:
        raise ValueError("a heartbeat needs a harness, a session and a known status")
    return {"schema_version": SCHEMA_VERSION, "harness": harness, "session_id": session_id,
            "agent_id": agent_id, "kind": "sub-agent" if agent_id else "session", "agent_type": agent_type,
            "model": model, "host": host, "repo": repo, "status": status, "doing": clip(doing), "step": step,
            "issue_ref": ref, "url": url, "started_at": started_at or iso(at), "at": iso(at)}


def key(rec: Mapping[str, Any]) -> str:
    """Pure. The record's path under its destination."""
    return "/".join((str(rec["at"])[:10], _part(str(rec["harness"])), _part(str(rec["session_id"])),
                     _part(str(rec["agent_id"])) if rec["agent_id"] else "main")) + ".json"


def from_event(state: dict[str, Any], event: Mapping[str, Any], now: datetime, *, harness: str,
               model: str = "", host: str = "", url: str = "",
               aliases: Mapping[str, str] | None = None) -> list[dict[str, Any]]:
    """Pure but for ``state`` (one session's, which it updates). The records one hook event
    writes: none when a tool event is inside the throttle window."""
    name, sid = str(event.get("hook_event_name") or ""), str(event.get("session_id") or "")
    if not sid or not name:
        return []
    agent = str(event.get("agent_id") or "")
    agents: dict[str, dict[str, Any]] = state.setdefault("agents", {})
    pending: list[dict[str, str]] = state.setdefault("pending", [])
    stamp, epoch = iso(now), now.timestamp()
    if name == "SubagentStart":
        atype, desc = str(event.get("agent_type") or ""), str(event.get("description") or "")
        for i, item in enumerate(pending):
            if not desc and item.get("type", "") in (atype, ""):
                desc = pending.pop(i).get("description", "")
                break
        agents[agent] = {"type": atype, "doing": clip(desc) or atype, "started": stamp}
    elif agent:
        agents.setdefault(agent, {"type": str(event.get("agent_type") or ""), "doing": "", "started": stamp})
    status = {"SubagentStop": "ended", "SessionEnd": "ended", "Stop": "idle" if not agent else "working"}.get(
        name, "working")
    me: dict[str, Any] = agents[agent] if agent else state.setdefault("main", {"started": stamp, "doing": ""})
    if name == "UserPromptSubmit" and not agent:
        prompt = event.get("prompt") or ""
        me["doing"] = clip(prompt) or me.get("doing", "")
        state["ref"] = issue_ref(prompt, aliases) or state.get("ref", "")
    if name == "PreToolUse" and str(event.get("tool_name") or "") in SPAWN_TOOLS:
        tin = event.get("tool_input")
        tin = tin if isinstance(tin, dict) else {}
        pending.append({"type": str(tin.get("subagent_type") or ""),
                        "description": str(tin.get("description") or "")})
        del pending[:-20]
    if name in TOOL_EVENTS:
        me["step"] = str(event.get("tool_name") or "")
        if me.get("status") == "working" and epoch - float(me.get("wrote", 0)) < THROTTLE_SECONDS:
            return []
    me["status"], me["wrote"] = status, epoch
    doing = me.get("doing") or state.get("main", {}).get("doing", "")
    return [record(harness=harness, session_id=sid, status=status, at=now,
                   started_at=me.get("started", stamp), agent_id=agent, agent_type=str(me.get("type") or ""),
                   model=model, host=host, repo=Path(str(event.get("cwd") or "")).name, doing=doing,
                   step=me.get("step", ""), ref=state.get("ref", ""), url=url)]


# ---- the writer ----------------------------------------------------------------------------------

def send(rec: Mapping[str, Any], destination: str) -> str:
    """Write one record to ``destination``; ``ok`` or ``refused: <why>``. Never raises."""
    body = json.dumps(rec, separators=(",", ":")).encode()
    try:
        if destination.startswith("file://"):
            path = Path(destination[len("file://"):]) / key(rec)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            return "ok"
        if not destination.startswith("s3://"):
            return "refused: unsupported destination"
        bucket, _, prefix = destination[len("s3://"):].partition("/")
        return _s3_put(bucket, prefix + key(rec), body)
    except Exception as exc:  # noqa: BLE001 - an outcome, never an exception
        return f"refused: {type(exc).__name__}: {str(exc)[:200]}"


def _s3_put(bucket: str, name: str, body: bytes) -> str:  # pragma: no cover - live
    try:
        import boto3  # type: ignore[import-not-found]
        from botocore.config import Config  # type: ignore[import-not-found]
    except ImportError:
        import subprocess
        import tempfile
        with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as f:
            f.write(body)
        try:
            done = subprocess.run(["aws", "s3api", "put-object", "--bucket", bucket, "--key", name, "--body",
                                   f.name, "--content-type", "application/json"],
                                  capture_output=True, text=True, timeout=30, check=False)
        finally:
            os.unlink(f.name)
        return "ok" if done.returncode == 0 else f"refused: {done.stderr.strip()[:200]}"
    config = Config(connect_timeout=5, read_timeout=10, retries={"max_attempts": 2})
    client = boto3.client("s3", config=config)
    client.put_object(Bucket=bucket, Key=name, Body=body, ContentType="application/json")
    return "ok"


def send_detached(records: list[dict[str, Any]], destination: str, spool: Path) -> None:
    """Hand ``records`` to a detached child of this file and return at once. The child writes one
    outcome line to ``spool/last_send.json``."""
    import subprocess
    import tempfile
    spool.mkdir(parents=True, exist_ok=True)
    fd, queued = tempfile.mkstemp(prefix="hb-", suffix=".json", dir=str(spool))
    with os.fdopen(fd, "w") as f:
        json.dump(records, f)
    subprocess.Popen([sys.executable, os.path.abspath(__file__), queued, destination],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def _child(queued: str, destination: str) -> None:  # pragma: no cover - live
    path = Path(queued)
    records = json.loads(path.read_text())
    path.unlink()
    outcomes = [send(r, destination) for r in records]
    line = {"event": "agent_heartbeat", "at": iso(datetime.now(UTC)),
            "keys": [key(r) for r in records],
            "outcome": "; ".join(o for o in outcomes if o != "ok") or "ok"}
    (path.parent / "last_send.json").write_text(json.dumps(line))


if __name__ == "__main__":  # pragma: no cover
    _child(sys.argv[1], sys.argv[2])
