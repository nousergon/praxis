"""The agent heartbeat: the one record, its key, the hook-event mapping and the writer."""
import json
from datetime import UTC, datetime, timedelta

import pytest

from praxis import heartbeat as hb

T0 = datetime(2026, 12, 8, 1, 40, tzinfo=UTC)


def ev(name, **kw):
    return {"hook_event_name": name, "session_id": "s-1", "cwd": "/work/some-repo", **kw}


def test_a_record_has_one_shape_and_its_key_nests_agents_under_sessions():
    rec = hb.record(harness="h", session_id="s 1", status="working", at=T0, agent_id="a/7", doing="x\ny")
    assert rec["kind"] == "sub-agent" and rec["doing"] == "x" and rec["at"] == "2026-12-08T01:40:00+00:00"
    assert hb.key(rec) == "2026-12-08/h/s_1/a_7.json"
    assert hb.key({**rec, "agent_id": ""}) == "2026-12-08/h/s_1/main.json"
    with pytest.raises(ValueError):
        hb.record(harness="h", session_id="s", status="busy", at=T0)


def test_prompt_starts_a_working_session_with_what_and_its_issue():
    [rec] = hb.from_event({}, ev("UserPromptSubmit", prompt="\n Fix cfg#15 now"), T0, harness="h",
                          aliases={"cfg": "some-config"})
    assert (rec["status"], rec["doing"], rec["issue_ref"], rec["repo"]) == (
        "working", "Fix cfg#15 now", "some-config#15", "some-repo")


def test_tool_events_are_throttled_to_one_write_a_minute():
    state = {}
    hb.from_event(state, ev("UserPromptSubmit", prompt="x"), T0, harness="h")
    soon = T0 + timedelta(seconds=30)
    assert hb.from_event(state, ev("PostToolUse", tool_name="Bash"), soon, harness="h") == []
    [rec] = hb.from_event(state, ev("PostToolUse", tool_name="Bash"), T0 + timedelta(seconds=61), harness="h")
    assert rec["step"] == "Bash"


def test_lifecycle_events_always_write_their_status():
    state = {}
    assert hb.from_event(state, ev("SessionStart"), T0, harness="h")[0]["status"] == "working"
    assert hb.from_event(state, ev("Stop"), T0, harness="h")[0]["status"] == "idle"
    assert hb.from_event(state, ev("SessionEnd"), T0, harness="h")[0]["status"] == "ended"


def test_a_sub_agent_takes_its_spawn_description_or_its_own():
    state = {}
    hb.from_event(state, ev("PreToolUse", tool_name="Agent",
                            tool_input={"subagent_type": "Explore", "description": "Find docs"}),
                  T0, harness="h")
    [rec] = hb.from_event(state, ev("SubagentStart", agent_id="a-7", agent_type="Explore"), T0, harness="h")
    assert (rec["kind"], rec["agent_type"], rec["doing"]) == ("sub-agent", "Explore", "Find docs")
    own_start = ev("SubagentStart", agent_id="b", agent_type="t", description="Own task")
    [own] = hb.from_event(state, own_start, T0, harness="h")
    assert own["doing"] == "Own task"
    [done] = hb.from_event(state, ev("SubagentStop", agent_id="a-7"), T0, harness="h")
    assert done["status"] == "ended"


def test_opaque_runs_are_redacted_and_text_is_clipped():
    assert "[redacted]" in hb.clip("key " + "A" * 40)
    assert len(hb.clip("w " * 400)) == hb.DOING_MAX
    assert hb.issue_ref("step#3 only") == ""


def test_the_writer_reports_and_never_raises(tmp_path):
    rec = hb.record(harness="h", session_id="s", status="working", at=T0)
    assert hb.send(rec, f"file://{tmp_path}/") == "ok"
    assert json.loads((tmp_path / hb.key(rec)).read_text())["schema_version"] == hb.SCHEMA_VERSION
    assert hb.send(rec, "ftp://x/") == "refused: unsupported destination"
