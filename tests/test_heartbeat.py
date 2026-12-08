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
    asked, rec = hb.from_event({}, ev("UserPromptSubmit", prompt="\n Fix cfg#15 now"), T0, harness="h",
                               aliases={"cfg": "some-config"})
    assert asked["record"] == "request"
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


# ---- requests: every ask is recorded on submit, whatever the agent reports later ----------------

WAKE = ('<wake reason="mention" current-time="2026-12-08T15:11:00Z">\n <project id="p" type="project">\n'
        '  <thread ts="cmsg_ROOT1234567">\n'
        '   <message trigger="true" from="human" trust="principal" author="Ann" id="cmsg_ASK1234567" '
        'sent-at="2026-12-08T15:11:00Z">Track every request &amp; never drop one. key ' + "K" * 40 +
        '</message>\n  </thread>\n </project>\n</wake>')


def test_a_request_with_no_thread_update_is_never_dropped_the_prompt_alone_records_it():
    out = hb.from_event({}, ev("UserPromptSubmit", prompt=WAKE), T0, harness="h", host="cloud", url="u")
    req, beat = out
    assert hb.key(req) == "requests/2026-12-08/h/s-1/request-cmsg_ASK1234567.json"
    assert (req["record"], req["ref"], req["thread_id"], req["author"], req["sent_at"]) == (
        "request", "cmsg_ASK1234567", "cmsg_ROOT1234567", "Ann", "2026-12-08T15:11:00Z")
    assert req["quote"].startswith("Track every request & never drop one.") and "[redacted]" in req["quote"]
    assert beat["status"] == "working" and "record" not in beat
    assert beat["doing"].startswith("Track every request")  # the ask, not the envelope


def test_a_plain_typed_prompt_is_one_request_keyed_by_session_and_text():
    [ask] = hb.asks_in("please fix the page")
    assert ask["message_id"] == "" and ask["text"] == "please fix the page"
    ref = hb.request_ref("s-1", ask)
    assert ref.startswith("prompt-") and ref == hb.request_ref("s-1", dict(ask))
    assert ref != hb.request_ref("s-2", ask)
    assert len(hb.request_record("request", harness="h", session_id="s", at=T0, ref=ref,
                                 quote="w " * 400)["quote"]) == hb.QUOTE_MAX


def test_relays_system_events_and_untriggered_messages_are_not_requests():
    relay = '<relay from="thread" session="x"><note><message trigger="true" from="human" trust="principal" ' \
            'id="cmsg_R">relayed</message></note></relay>'
    event = '<event source="github" kind="pull_request.closed" from="system" trust="relay">closed</event>'
    history = '<thread ts="t"><message from="human" trust="principal" id="cmsg_OLD">old</message></thread>'
    wake = ('<wake reason="external-event"><message trigger="true" from="system" trust="principal">x'
            '</message></wake>')
    for prompt in (relay, event, history, wake, "", "   "):
        assert hb.asks_in(prompt) == []
    sub = hb.from_event({}, ev("UserPromptSubmit", prompt="do it", agent_id="a"), T0, harness="h")
    assert all("record" not in r for r in sub)


def test_resolving_the_thread_writes_a_resolved_record_even_inside_the_throttle():
    state = {}
    hb.from_event(state, ev("UserPromptSubmit", prompt=WAKE), T0, harness="h")
    tool = "resolve_thread_tool"
    [resolved] = hb.from_event(state, ev("PostToolUse", tool_name=tool, tool_input={"resolved": True}),
                               T0 + timedelta(seconds=5), harness="h", resolve_tools=(tool,))
    assert (resolved["record"], resolved["ref"], resolved["thread_id"]) == (
        "resolved", "cmsg_ROOT1234567", "cmsg_ROOT1234567")
    assert hb.key(resolved).endswith("/resolved-cmsg_ROOT1234567.json")
    reopen = ev("PostToolUse", tool_name=tool, tool_input={"resolved": False})
    assert hb.from_event(state, reopen, T0 + timedelta(seconds=6), harness="h", resolve_tools=(tool,)) == []
    other = ev("PostToolUse", tool_name="Bash", tool_input={"resolved": True})
    assert hb.from_event(state, other, T0 + timedelta(seconds=7), harness="h", resolve_tools=(tool,)) == []


def test_an_explicit_done_record_names_its_request_and_every_record_needs_a_ref():
    rec = hb.done_record(harness="h", session_id="s", ref="cmsg_ASK1234567", at=T0, note="shipped")
    assert hb.key(rec) == "requests/2026-12-08/h/s/done-cmsg_ASK1234567.json" and rec["quote"] == "shipped"
    with pytest.raises(ValueError):
        hb.request_record("asked", harness="h", session_id="s", at=T0, ref="r")
    with pytest.raises(ValueError):
        hb.request_record("done", harness="h", session_id="s", at=T0, ref="")
