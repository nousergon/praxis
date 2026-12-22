"""A `chat` row whose target the router serves itself: called at the operator's router address with
Praxis's own router key, its spent provider credit a budget stop, and its route refused by name."""
import io
import json
import urllib.error
import urllib.request
from email.message import Message
from http import HTTPStatus
from pathlib import Path
from types import TracebackType
from typing import Any, Self, cast

import pytest
from adapter_support import Repository, git, payload
from adapter_support import repository as repository
from test_adapters_draft import Replay
from test_runner import MODELS
from test_runner_ledger import issue
from test_runner_ledger import ledger as ledger

from praxis.adapters import GitAdapters
from praxis.chat import CREDIT_EXHAUSTED, ROUTED
from praxis.ledger import Ledger
from praxis.process import Refusal
from praxis.run import Runner

#: The operator's router address and key parameter, as its configuration names them.
BASE = "http://127.0.0.1:4000"
KEY_PARAMETER, REGION, KEY = "/fixture/router-key", "fixture-region", "fixture-router-key"
ROUTE: dict[str, Any] = {
    "kind": "api", "provider": "litellm", "route": ROUTED, "wire": "openai", "api_base_url": BASE,
    "deployment_id": "routed-model",
    "cache_pricing": {"cost_per_1m_input": 2.0, "cost_per_1m_output": 8.0, "cost_per_1m_cache_read": 0.5},
}
LANE = "routed"


def routed(adapter: GitAdapters, monkeypatch: pytest.MonkeyPatch, route: dict[str, Any],
           router: dict[str, Any] | None = None) -> None:
    """The adapter configured with the operator's router, its resolver answering `route`."""
    adapter.models[LANE] = {**MODELS["gemini"], "draft": ["low", "mid"]}
    adapter.config.update(router_context="test", router_registry="/fixture/registry.yaml")
    adapter.config["router"] = router if router is not None else {
        "base_url": BASE, "key_parameter": KEY_PARAMETER, "region": REGION}
    adapter.parameter = lambda region, name: KEY if (region, name) == (REGION, KEY_PARAMETER) else ""
    original = adapter.command

    def command(argv: list[str], cwd: Path, text: str = "", **kwargs: Any) -> str:
        if "resolve-target" in argv:
            return json.dumps(route)
        return original(argv, cwd, text, **kwargs)

    monkeypatch.setattr(adapter, "command", command)


def answering(monkeypatch: pytest.MonkeyPatch, sent: list[urllib.request.Request],
              status: int | None = None, body: object = None) -> None:
    """The network: each request recorded; answered with a finished chat reply, or refused `status`."""
    class Response:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                     tb: TracebackType | None) -> None:
            del exc_type, exc, tb

        def read(self, limit: int) -> bytes:
            del limit
            choice = {"finish_reason": "stop", "message": {"content": "done"}}
            return json.dumps({"id": "r", "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
                               "choices": [choice]}).encode()

    class Opener:
        @staticmethod
        def open(request: urllib.request.Request, timeout: float) -> Response:
            del timeout
            sent.append(request)
            if status is not None:
                raise urllib.error.HTTPError(request.full_url, status, "refused", Message(),
                                             io.BytesIO(json.dumps(body).encode()))
            return Response()

    def opener(*_handlers: object) -> Opener:
        return Opener()

    monkeypatch.setattr("urllib.request.build_opener", opener)


def test_a_routed_chat_target_is_called_through_the_router_not_refused(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The router's own route is called at the configured address with Praxis's router key, and its
    cost is recorded on the call's receipt exactly as a loopback egress call's is (the spend meter
    reads `cost_usd`)."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent)
    client = adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}})
    reply = client.send([{"role": "user", "content": "x"}], run_id="r", step="review")
    assert [r.full_url for r in sent] == [BASE + "/chat/completions"]
    assert sent[0].get_header("Authorization") == f"Bearer {KEY}"
    assert sent[0].get_header("X-upstream-host") is None
    assert json.loads(cast(bytes, sent[0].data))["model"] == "routed-model"
    cost = (1000 * 2.0 + 100 * 8.0) / 1_000_000
    assert reply["cost_usd"] == pytest.approx(cost)
    (receipt,) = [json.loads(p.read_text()) for p in Path(adapter.config["trace_spool"]).glob("*.json")]
    assert receipt["status"] == "success" and receipt["cost_usd"] == pytest.approx(cost)


def test_an_exhausted_provider_credit_stops_the_lane_and_never_counts_against_the_item(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
) -> None:
    """The router's HTTP 429 `credit_balance_exhausted` is the lane out of money: the item goes back
    to ready uncounted, the lane stops at its budget, and no drafter ever sees the refusal."""
    adapter, _, remote = repository
    routed(adapter, monkeypatch, ROUTE)
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent, HTTPStatus.TOO_MANY_REQUESTS,
              {"error": {"message": "spent", "type": "billing", "code": CREDIT_EXHAUSTED}})
    p = payload()
    p.update(lane=LANE, run_id="test-run", spend_left_usd={LANE: 5.0})
    p["specification"]["complexity"] = "mid"
    result = adapter.invoke("draft", p)
    assert len(sent) == 1 and result["unclaim"] is True and result["pushed"] is False
    assert result["reason"].startswith("credit closed: HTTP 429")
    assert git(remote, "branch", "--list", "praxis/*") == ""
    ledger.admit(issue())
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS).once() == "budget_stop"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["holder"], row["chain_error"]) == ("ready", "", False)
    claim = ledger.claim(60)
    assert claim is not None and not claim.failures and not claim.runner_faults


@pytest.mark.parametrize("body", [{"error": {"code": "rate_limit_exceeded"}}, "not json", None])
def test_any_other_429_is_not_read_as_spent_credit(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, body: object,
) -> None:
    """Only the router's named credit refusal stops the lane; a rate limit keeps today's handling."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], HTTPStatus.TOO_MANY_REQUESTS, body)
    client = adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}})
    with pytest.raises(urllib.error.HTTPError) as raised:
        client.send([{"role": "user", "content": "x"}], run_id="r", step="review")
    assert raised.value.code == HTTPStatus.TOO_MANY_REQUESTS


@pytest.mark.parametrize(("route", "router", "reason"), [
    (ROUTE, {}, "no router configured for a routed chat target"),
    ({**ROUTE, "api_base_url": "http://127.0.0.1:4001"}, None,
     "router resolved an address other than the configured router"),
    ({**ROUTE, "wire": "anthropic"}, None, "router did not resolve an OpenAI-wire API target"),
    ({**ROUTE, "deployment_id": ""}, None, "router did not resolve an OpenAI-wire API target"),
    ({**ROUTE, "route": "openrouter"}, None,
     "router resolved neither a loopback egress route nor a routed target"),
    (ROUTE, {"base_url": BASE, "key_parameter": "/fixture/empty", "region": REGION},
     "no router key in the configured parameter"),
])
def test_an_unresolvable_routed_target_is_refused_with_its_reason(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, route: dict[str, Any],
    router: dict[str, Any] | None, reason: str,
) -> None:
    """Fail closed: a route Praxis cannot call is refused unsent, and the budget step records its
    reason for the model, never its class alone and never headroom."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, route, router)
    if router == {}:
        del adapter.config["router"]
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent)
    with pytest.raises(Refusal, match=reason):
        adapter.client(LANE)
    assert adapter.invoke("budget", {"models": [LANE]})["unavailable"] == {LANE: reason}
    assert sent == []
