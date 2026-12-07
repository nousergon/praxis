"""Credit admission and router contracts must fail closed before any paid request."""
from datetime import UTC, datetime, timedelta

import pytest

from praxis import budget


def state(**changes):
    return {"route": "api", "ceiling_microusd": 10000, "spent_microusd": 1000,
            "reserved_microusd": 500, "available_microusd": 8500,
            "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(), **changes}


def test_credit_admits_only_funded_request_above_reserve():
    assert budget.credit_allowed(state(), reserve=2000, bound=6500)
    assert not budget.credit_allowed(state(), reserve=2000, bound=6501)
    assert not budget.credit_allowed(state(available_microusd=2000, spent_microusd=7500),
                                     reserve=2000, bound=1)


@pytest.mark.parametrize("changes", [
    {"route": "subscription"}, {"route": "hold"}, {"available_microusd": 9000},
    {"reserved_microusd": -1}, {"spent_microusd": True}, {"expires_at": "2000-01-01T00:00:00+00:00"},
    {"expires_at": "2099-01-01"}, {"ceiling_microusd": None},
])
def test_unknown_or_unfunded_credit_is_never_headroom(changes):
    assert not budget.credit_allowed(state(**changes), reserve=2000, bound=1)


def test_router_contract_rejects_paid_route_and_uses_resolved_model():
    from praxis.credit import route_config
    route = {"kind": "api", "plan": "claude-api", "provider": "anthropic",
             "route": "egress_proxy", "api_base_url": "http://localhost:12345",
             "deployment_id": "test-model", "upstream_host": "example.invalid", "wire": "anthropic"}
    assert route_config(route, "claude-api", "anthropic")["model"] == "test-model"
    assert route_config(route, "claude-api", "anthropic")["url"] == "http://localhost:12345/v1/messages"
    for changes in ({"route": "direct"}, {"plan": "paid"}, {"kind": "agent"},
                    {"api_base_url": "https://example.invalid"}, {"deployment_id": ""}):
        with pytest.raises(ValueError):
            route_config({**route, **changes}, "claude-api", "anthropic")
    with pytest.raises(ValueError):
        route_config(route, "another-plan", "anthropic")


def client(monkeypatch, tmp_path, replies, balance=None):
    import json

    from praxis.credit import CreditClient
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"max_input_tokens": 1000000, "max_output_tokens": 1000,
        "prices": {"standard": {"input": 1, "output": 2, "cache_read": 1, "cache_write": 1},
                   "long": {"input": 1, "output": 2, "cache_read": 1, "cache_write": 1}}}))
    captured, events = [], []
    route = {"kind": "api", "plan": "claude-api", "provider": "anthropic", "route": "egress_proxy",
             "api_base_url": "http://localhost:12345", "deployment_id": "test-model",
             "upstream_host": "example.invalid", "wire": "anthropic"}
    def open_request(request, timeout):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self, size):
                if isinstance(request, str):
                    return json.dumps({"credit_upstream_retry_allowed": False,
                        "credit_budget": balance or state(ceiling_microusd=1000000,
                            available_microusd=998500, reserve_microusd=2000)}).encode()
                captured.append(json.loads(request.data))
                return json.dumps(replies.pop(0)).encode()
        return Response()
    class Opener:
        open = staticmethod(open_request)
    monkeypatch.setattr("urllib.request.build_opener", lambda *a: Opener())
    api = CreditClient(route, {"policy_file": str(policy), "reserve_microusd": 2000,
                              "max_tokens": 1000}, plan="claude-api", provider="anthropic",
                       source="praxis-claude-api", family="anthropic", timeout=10, emit=events.append)
    return api, captured, events


def response(**changes):
    return {"id": "msg-test", "model": "test-model", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "OK"}],
            "usage": {"input_tokens": 10, "output_tokens": 3}, **changes}


def test_credit_call_rechecks_health_and_records_physical_call(monkeypatch, tmp_path):
    api, calls, events = client(monkeypatch, tmp_path, [response()])
    assert api.send([{"role": "user", "content": "hello"}], run_id="run", step="review")["id"] == "msg-test"
    assert calls[0]["model"] == "test-model"
    assert calls[0]["metadata"]["user_id"].startswith("praxis-claude-api:run:")
    assert events[0]["status"] == "started" and events[-1]["status"] == "success"
    assert events[-1]["usage"]["input_tokens"] == 10
    assert "hello" not in str(events)


@pytest.mark.parametrize("changes", [{"model": "other-model"}, {"stop_reason": "refusal"},
                                    {"usage": {}}, {"id": ""}])
def test_incomplete_receipt_is_not_success(monkeypatch, tmp_path, changes):
    api, calls, events = client(monkeypatch, tmp_path, [response(**changes)])
    with pytest.raises(ValueError):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert len(calls) == 1
    assert events[-1]["status"] == "failed"


def test_credit_hold_sends_no_request(monkeypatch, tmp_path):
    api, calls, events = client(monkeypatch, tmp_path, [], balance=state(route="hold"))
    with pytest.raises(ValueError, match="^credit cannot cover this call and reserve$"):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert calls == [] and events == []


def test_proxy_must_confirm_atomic_reserve(monkeypatch, tmp_path):
    api, calls, _ = client(monkeypatch, tmp_path, [response()],
                          balance=state(ceiling_microusd=1000000, available_microusd=998500))
    with pytest.raises(ValueError, match="credit"):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert calls == []


def test_truncated_billable_response_is_returned_with_its_usage_and_cost(monkeypatch, tmp_path):
    # max_tokens is a complete, billed answer cut at the bound; the caller names the outcome.
    api, _, events = client(monkeypatch, tmp_path, [response(stop_reason="max_tokens")])
    result = api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert result["stop_reason"] == "max_tokens"
    assert events[-1]["status"] == "success" and events[-1]["usage"]["input_tokens"] == 10
    assert events[-1]["cost_usd"] == 0.000016


@pytest.mark.parametrize("changes, reason", [
    ({"model": "other-model"}, "incomplete or unexpected provider receipt"),
    ({"usage": {}}, "unknown token usage"), ({"stop_reason": "refusal"}, "incomplete provider response")])
def test_a_credit_failure_is_a_named_refusal_the_needs_fix_reason_can_carry(monkeypatch, tmp_path, changes,
                                                                          reason):
    # 2026-12-07: these were bare ValueErrors, so two claude drafts read "draft: ValueError".
    from praxis.process import Refusal
    api, _, _ = client(monkeypatch, tmp_path, [response(**changes)])
    with pytest.raises(Refusal, match="^" + reason + "$"):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
