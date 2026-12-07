"""The credit client is a thin caller of the router: it records the call and maps the router's answer.

Request shaping, the credit health gate, refusal naming, receipt checks and cost are the router's
(krepis credit_messages, with its own offline replay suite); here the router is a recorded fake.
"""
import json

import pytest

from praxis.credit import CreditClient
from praxis.process import CommandFailed, Refusal

ANSWER = {"id": "msg-test", "model": "claude-sonnet-4-6", "stop_reason": "end_turn",
          "content": [{"type": "text", "text": "OK"}], "cost_usd": 0.000075,
          "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0}}


def client(*answers, **bounds):
    """A credit client whose router replays `answers`: a dict is printed (exit 0), a
    `(code, stdout)` pair is a router exit."""
    calls, events, replies = [], [], list(answers)

    def router(args, text=""):
        calls.append((args, json.loads(text) if text else None))
        reply = replies.pop(0)
        if isinstance(reply, tuple):
            failed = CommandFailed("python", reply[0], "")
            failed.output = reply[1]
            raise failed
        return json.dumps(reply)
    api = CreditClient(router, {"reserve_microusd": 2000, "max_tokens": 1000, **bounds}, plan="claude-api",
                       source="praxis-claude-api", family="anthropic", timeout=10, emit=events.append)
    return api, calls, events


def test_a_call_hands_the_router_the_plan_bounds_and_attribution_and_records_the_answer():
    api, calls, events = client(ANSWER)
    tools = [{"name": "read_file", "description": "d", "input_schema": {}}]
    assert api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft", tools=tools) == ANSWER
    args, request = calls[0]
    assert args == ["messages", "claude-api", "--reserve-microusd", "2000", "--timeout", "10"]
    assert request["max_tokens"] == 1000 and request["tools"] == tools
    assert request["user_id"] == "praxis-claude-api:run:draft"
    assert request["trace_id"] == events[0]["call_id"]
    assert events[0]["status"] == "started"
    assert events[-1] | {"duration_ms": 0} == events[0] | {
        "status": "success", "usage": ANSWER["usage"], "response_id": "msg-test",
        "model": "claude-sonnet-4-6", "cost_usd": 0.000075, "duration_ms": 0}


def test_a_router_refusal_is_a_named_refusal_the_needs_fix_reason_can_carry():
    api, _, events = client((3, json.dumps({"refused": "credit is closed or at its reserve; nothing sent"})))
    with pytest.raises(Refusal, match="^credit is closed or at its reserve; nothing sent$"):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert events[-1]["status"] == "failed" and events[-1]["error_type"] == "Refusal"


@pytest.mark.parametrize("code,stdout", [(2, ""), (1, "Traceback"), (3, "not json"), (3, "{}")])
def test_any_other_router_failure_is_not_a_refusal(code, stdout):
    api, _, _ = client((code, stdout))
    with pytest.raises((CommandFailed, ValueError)):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")


def test_admission_is_the_routers_own_check_and_sends_nothing():
    api, calls, _ = client({"open": True}, (3, json.dumps({"refused": "credit is closed"})))
    assert api.admitted() is True
    assert api.admitted() is False
    check = ["messages", "claude-api", "--reserve-microusd", "2000", "--timeout", "10", "--check"]
    assert calls[0] == (check, None)


def test_a_run_cap_hands_the_router_what_is_left_of_it_on_each_call():
    unpriced = {**ANSWER, "cost_usd": None}
    api, calls, _ = client(ANSWER, unpriced, ANSWER, run_usd=0.25)
    for _ in range(3):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    # The router refuses a call whose worst case passes `--max-usd`; an unpriced answer spends it all.
    assert [args[-2:] for args, _ in calls] == [["--max-usd", "0.250000"], ["--max-usd", "0.249925"],
                                                ["--max-usd", "0.000000"]]


@pytest.mark.parametrize("config", [{"reserve_microusd": 0, "max_tokens": 1000},
                                    {"reserve_microusd": 2000, "max_tokens": "1000"},
                                    {"reserve_microusd": 2000, "max_tokens": 1000, "run_usd": 0},
                                    {"reserve_microusd": 2000, "max_tokens": 1000, "run_usd": True}])
def test_invalid_bounds_refuse_at_construction(config):
    with pytest.raises(ValueError):
        CreditClient(lambda args, text="": "", config, plan="p", source="s", family="f",
                     timeout=1, emit=lambda event: None)
