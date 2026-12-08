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
    rules = {"resolve_tools": [tool]}
    [resolved] = hb.from_event(state, ev("PostToolUse", tool_name=tool, tool_input={"resolved": True}),
                               T0 + timedelta(seconds=5), harness="h", request_rules=rules)
    assert (resolved["record"], resolved["ref"], resolved["thread_id"]) == (
        "resolved", "cmsg_ROOT1234567", "cmsg_ROOT1234567")
    assert hb.key(resolved).endswith("/resolved-cmsg_ROOT1234567.json")
    reopen = ev("PostToolUse", tool_name=tool, tool_input={"resolved": False})
    assert hb.from_event(state, reopen, T0 + timedelta(seconds=6), harness="h", request_rules=rules) == []
    other = ev("PostToolUse", tool_name="Bash", tool_input={"resolved": True})
    assert hb.from_event(state, other, T0 + timedelta(seconds=7), harness="h", request_rules=rules) == []


def test_an_explicit_done_record_names_its_request_and_every_record_needs_a_ref():
    rec = hb.done_record(harness="h", session_id="s", ref="cmsg_ASK1234567", at=T0, note="shipped")
    assert hb.key(rec) == "requests/2026-12-08/h/s/done-cmsg_ASK1234567.json" and rec["quote"] == "shipped"
    with pytest.raises(ValueError):
        hb.request_record("asked", harness="h", session_id="s", at=T0, ref="r")
    with pytest.raises(ValueError):
        hb.request_record("done", harness="h", session_id="s", at=T0, ref="")


# ---- the agent's action decides: a candidate becomes work, or is answered ----------------------

RULES = {"work_tools": ["react", "checklist", "Edit", "Write", "Agent", "SubagentStart"],
         "work_commands": {"Bash": r"\bgit(?:\s+-[Cc]\s+\S+|\s+-\S+)*\s+push\b"},
         "promise_fields": {"reply": "text"}, "resolve_tools": ["resolve"]}


def turn(state, *events, rules=RULES):
    out = []
    for i, (name, kw) in enumerate(events):
        out += [r for r in hb.from_event(state, ev(name, **kw), T0 + timedelta(seconds=i), harness="h",
                                         request_rules=rules) if "record" in r]
    return [(r["record"], r["ref"]) for r in out]


def ask(n):
    return ('<wake><thread ts="cmsg_T"><message trigger="true" from="human" trust="principal" '
            f'id="cmsg_{n}">ask {n}</message></thread></wake>')


def test_a_message_is_only_a_candidate_until_the_agent_acts_on_it():
    assert turn({}, ("UserPromptSubmit", {"prompt": ask("A")})) == [("request", "cmsg_A")]


@pytest.mark.parametrize("action", [
    ("PostToolUse", {"tool_name": "react"}), ("PostToolUse", {"tool_name": "checklist"}),
    ("PostToolUse", {"tool_name": "Edit"}), ("PostToolUse", {"tool_name": "Agent"}),
    ("SubagentStart", {"agent_id": "a1", "agent_type": "x"}),
    ("PostToolUse", {"tool_name": "Bash", "tool_input": {"command": "git -C r push origin HEAD:stage"}}),
])
def test_a_work_action_promotes_the_newest_open_candidate(action):
    state = {}
    got = turn(state, ("UserPromptSubmit", {"prompt": ask("A") + ask("B")}), action, ("Stop", {}))
    assert got == [("request", "cmsg_A"), ("request", "cmsg_B"), ("promoted", "cmsg_B"),
                   ("answered", "cmsg_A")]


def test_a_read_only_command_or_a_later_action_promotes_nothing():
    state = {}
    got = turn(state, ("UserPromptSubmit", {"prompt": ask("A")}),
               ("PostToolUse", {"tool_name": "Bash", "tool_input": {"command": "git log --oneline"}}),
               ("PostToolUse", {"tool_name": "Bash", "tool_input": {"command": "git commit -m 'push'"}}),
               ("PostToolUse", {"tool_name": "reply", "tool_input": {"text": "Here is the answer."}}),
               ("Stop", {}), ("PostToolUse", {"tool_name": "Edit"}))
    assert got == [("request", "cmsg_A"), ("answered", "cmsg_A")]


def test_a_reply_that_promises_work_is_never_closed_as_answered():
    for text in ("I'll build it now.", "I will report back by 17:00Z.", "I\u2019m checking the box.",
                 "I'm starting on the fix.", "Next I wire the page.", "Will report when green."):
        got = turn({}, ("UserPromptSubmit", {"prompt": ask("A")}),
                   ("PostToolUse", {"tool_name": "reply", "tool_input": {"text": text}}), ("Stop", {}))
        assert got == [("request", "cmsg_A"), ("promoted", "cmsg_A")], text
    laptop = turn({}, ("UserPromptSubmit", {"prompt": "fix the page"}),
                  ("Stop", {"last_assistant_message": "I'll fix it next."}))
    assert [k for k, _ in laptop] == ["request", "promoted"]


def test_the_promise_pattern_is_fixed_and_says_no_to_plain_answers():
    for text in ("Done: the page is live.", "It was merged at 15:33Z.", "No, that is not needed.",
                 "Illustrated below.", "The willow test passed."):
        assert not hb.promises(text), text


def test_a_laptop_session_promotes_on_tool_work_too():
    got = turn({}, ("UserPromptSubmit", {"prompt": "fix the page"}), ("PostToolUse", {"tool_name": "Write"}),
               ("Stop", {}))
    assert [k for k, _ in got] == ["request", "promoted"]


def test_the_writer_loads_by_path_outside_sys_modules_as_a_hook_loads_it():
    import importlib.util
    spec = importlib.util.spec_from_file_location("hook_loaded_writer", hb.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rules = {"work_tools": ["Edit"]}
    out = module.from_event({}, ev("UserPromptSubmit", prompt="fix it"), T0, harness="h", request_rules=rules)
    assert [r.get("record") for r in out] == ["request", None]


def beats(state, *events, rules=RULES):
    out = []
    for i, (name, kw) in enumerate(events):
        out += [r for r in hb.from_event(state, ev(name, **kw), T0 + timedelta(minutes=2 * i), harness="h",
                                         request_rules=rules) if "record" not in r]
    return out


def test_a_heartbeat_names_its_thread_and_the_work_item_its_agent_serves():
    state = {}
    first, spawned, after = beats(
        state, ("UserPromptSubmit", {"prompt": ask("A")}),
        ("SubagentStart", {"agent_id": "a-1", "agent_type": "t", "description": "Build the page"}),
        ("PostToolUse", {"tool_name": "Bash"}))
    assert (first["thread_id"], first["request_ref"]) == ("cmsg_T", "")
    assert (spawned["agent_id"], spawned["thread_id"], spawned["request_ref"]) == ("a-1", "cmsg_T", "cmsg_A")
    assert (after["agent_id"], after["request_ref"]) == ("", "cmsg_A")
    # A later ask taken on as work moves the session; the sub-agent keeps the item it was started for.
    _, _, main, sub = beats(state, ("UserPromptSubmit", {"prompt": ask("B")}),
                            ("PostToolUse", {"tool_name": "Edit"}), ("Stop", {}),
                            ("PostToolUse", {"tool_name": "Bash", "agent_id": "a-1"}))
    assert (main["request_ref"], main["status"]) == ("cmsg_B", "idle")
    assert (sub["agent_id"], sub["request_ref"], sub["doing"]) == ("a-1", "cmsg_A", "Build the page")


def test_a_prompt_with_no_ask_never_becomes_what_the_agent_is_doing():
    state = {}
    beats(state, ("UserPromptSubmit", {"prompt": ask("A")}))
    note = '<agent-message from="a-9">\ndone: 3 files</agent-message>'
    [rec] = beats(state, ("UserPromptSubmit", {"prompt": note}))
    assert rec["doing"] == "ask A"
    [fresh] = beats({}, ("UserPromptSubmit", {"prompt": "<relay>note</relay>"}))
    assert fresh["doing"] == ""
