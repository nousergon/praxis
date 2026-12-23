"""A `chat` row whose target the router serves itself: resolved with the operator's router address and
credential, called there with Praxis's own router key, its spent provider credit a budget stop, and
its route refused by name as the runner's own failure, never the item's."""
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
from test_runner_ledger import READY, issue
from test_runner_ledger import ledger as ledger

from praxis.adapters import RESOLVER_CREDENTIAL_ENV, RESOLVER_URL_ENV, GitAdapters
from praxis.chat import CREDIT_EXHAUSTED, ROUTED
from praxis.ledger import RUNNER_FAILED, Ledger
from praxis.process import CommandFailed, RouteUnavailable
from praxis.run import Runner

#: The operator's router address and credential name, as its configuration names them.
BASE = "https://router.example.test:8443"
SECRET, KEY = "FIXTURE_ROUTER_CREDENTIAL", "fixture-router-key"
REGISTRY = "/fixture/registry.yaml"
ROUTE: dict[str, Any] = {
    "kind": "api", "provider": "litellm", "route": ROUTED, "wire": "openai", "api_base_url": BASE,
    "deployment_id": "routed-model",
    "cache_pricing": {"cost_per_1m_input": 2.0, "cost_per_1m_output": 8.0, "cost_per_1m_cache_read": 0.5},
}
LANE = "routed"
#: The token use every answered call reports: 400 of its 1000 prompt tokens read from the cache.
USAGE = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 400}}


def litellm_429(provider_code: str | None = None, kind: str = "None") -> dict[str, Any]:
    """The router's 429 body: its own `error.code` is the status, the provider's code rides beside it."""
    error: dict[str, Any] = {"message": "credit_balance_exhausted: spent", "type": kind, "param": None,
                             "code": "429"}
    if provider_code is not None:
        error["provider_specific_fields"] = {"code": provider_code}
    return {"error": error}


def routed(adapter: GitAdapters, monkeypatch: pytest.MonkeyPatch, route: dict[str, Any],
           router: dict[str, Any] | None = None, resolved: list[dict[str, str]] | None = None) -> None:
    """The adapter configured with the operator's router, its resolver answering `route` (or raising
    it), each resolver environment recorded in `resolved`."""
    adapter.models[LANE] = {**MODELS["gemini"], "draft": ["low", "mid"]}
    adapter.config.update(router_context="test", router_registry=REGISTRY)
    adapter.config["router"] = (router if router is not None
                                else {"base_url": BASE, "credential_secret": SECRET})

    def key(name: str) -> str | None:
        return KEY if name == SECRET else None

    adapter.router_key = key
    original = adapter.command

    def command(argv: list[str], cwd: Path, text: str = "", **kwargs: Any) -> str:
        if "resolve-target" in argv:
            if resolved is not None:
                resolved.append(kwargs["environment"])
            if isinstance(route.get("raise"), BaseException):
                raise route["raise"]
            return json.dumps(route)
        return original(argv, cwd, text, **kwargs)

    monkeypatch.setattr(adapter, "command", command)


def answering(monkeypatch: pytest.MonkeyPatch, sent: list[urllib.request.Request],
              status: int | None = None, body: object = None) -> None:
    """The network: each request recorded; answered with a finished chat reply, or refused `status`
    with `body` (bytes as they are, anything else as JSON)."""
    class Response:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                     tb: TracebackType | None) -> None:
            del exc_type, exc, tb

        def read(self, limit: int) -> bytes:
            del limit
            choice = {"finish_reason": "stop", "message": {"content": "done"}}
            return json.dumps({"id": "r", "usage": USAGE, "choices": [choice]}).encode()

    class Opener:
        @staticmethod
        def open(request: urllib.request.Request, timeout: float) -> Response:
            del timeout
            sent.append(request)
            if status is not None:
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                raise urllib.error.HTTPError(request.full_url, status, "refused", Message(), io.BytesIO(raw))
            return Response()

    def opener(*_handlers: object) -> Opener:
        return Opener()

    monkeypatch.setattr("urllib.request.build_opener", opener)


def draft(adapter: GitAdapters) -> dict[str, Any]:
    p = payload()
    p.update(lane=LANE, run_id="test-run", spend_left_usd={LANE: 5.0})
    p["specification"]["complexity"] = "mid"
    return adapter.invoke("draft", p)


def test_a_routed_chat_target_is_called_through_the_router_not_refused(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resolver is given the operator's router address and credential name, so it admits the
    router's own route; the call goes there with Praxis's router key, and its cost (cached prompt
    tokens at the cache-read price) is recorded on the call's receipt exactly as a loopback egress
    call's is, where the spend meter reads it."""
    adapter, _, _ = repository
    resolved: list[dict[str, str]] = []
    routed(adapter, monkeypatch, ROUTE, resolved=resolved)
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent)
    client = adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}})
    reply = client.send([{"role": "user", "content": "x"}], run_id="r", step="review")
    assert resolved == [{"LLM_MODEL_REGISTRY_PATH": REGISTRY, RESOLVER_URL_ENV: BASE,
                         RESOLVER_CREDENTIAL_ENV: SECRET}]
    assert [r.full_url for r in sent] == [BASE + "/chat/completions"]
    assert sent[0].get_header("Authorization") == f"Bearer {KEY}"
    assert sent[0].get_header("X-upstream-host") is None
    request = json.loads(cast(bytes, sent[0].data))
    assert request["model"] == "routed-model" and "stream" not in request
    cost = (600 * 2.0 + 400 * 0.5 + 100 * 8.0) / 1_000_000
    assert reply["cost_usd"] == pytest.approx(cost)
    (receipt,) = [json.loads(p.read_text()) for p in Path(adapter.config["trace_spool"]).glob("*.json")]
    assert receipt["status"] == "success" and receipt["cost_usd"] == pytest.approx(cost)
    assert receipt["usage"]["cache_read_input_tokens"] == 400


@pytest.mark.parametrize("code", sorted(CREDIT_EXHAUSTED))
def test_an_exhausted_provider_credit_stops_the_lane_and_never_counts_against_the_item(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger, code: str,
) -> None:
    """The router's HTTP 429 with the provider's spent-credit code is the lane out of money: the item
    goes back to ready uncounted, the lane stops at its budget, and no drafter ever sees it."""
    adapter, _, remote = repository
    routed(adapter, monkeypatch, ROUTE)
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent, HTTPStatus.TOO_MANY_REQUESTS, litellm_429(code))
    result = draft(adapter)
    assert len(sent) == 1 and result["unclaim"] is True and result["pushed"] is False
    assert result["reason"].startswith("credit closed: HTTP 429")
    assert git(remote, "branch", "--list", "praxis/*") == ""
    ledger.admit(issue())
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "budget_stop"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["holder"], row["chain_error"]) == ("ready", "", False)
    claim = ledger.claim(60)
    assert claim is not None and not claim.failures and not claim.runner_faults


@pytest.mark.parametrize(("status", "body"), [
    (HTTPStatus.TOO_MANY_REQUESTS, litellm_429("rate_limit_exceeded")),
    (HTTPStatus.TOO_MANY_REQUESTS, litellm_429(kind="all_deployments_in_cooldown")),
    # The message names the code, but only the provider's field is read.
    (HTTPStatus.TOO_MANY_REQUESTS, litellm_429()),
    (HTTPStatus.TOO_MANY_REQUESTS, {"error": {"code": "credit_balance_exhausted"}}),
    (HTTPStatus.TOO_MANY_REQUESTS, b"<html>Too Many Requests</html>"),
    (HTTPStatus.SERVICE_UNAVAILABLE, b"<html><body>503 Service Temporarily Unavailable</body></html>"),
    (HTTPStatus.SERVICE_UNAVAILABLE, b"\xff\xfe not utf-8"),
])
def test_a_rate_limit_cooldown_or_edge_page_is_not_read_as_spent_credit(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, status: int, body: object,
) -> None:
    """Only the provider's spent-credit code on a 429 stops the lane. A rate limit, the router's
    cooldown, a message naming the code and an HTML page from the edge keep today's handling: the
    HTTP error raises, never parsed into a stop and never a parser crash."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], status, body)
    client = adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}})
    with pytest.raises(urllib.error.HTTPError) as raised:
        client.send([{"role": "user", "content": "x"}], run_id="r", step="review")
    assert raised.value.code == status


def test_a_rate_limited_draft_does_not_stop_the_lane(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `rate_limit_exceeded` 429 during a draft is no budget stop: the draft is not unclaimed."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], HTTPStatus.TOO_MANY_REQUESTS, litellm_429("rate_limit_exceeded"))
    with pytest.raises(urllib.error.HTTPError):
        draft(adapter)


def test_a_resolver_that_cannot_reach_the_router_holds_the_lane_and_never_fails_the_item(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
) -> None:
    """resolve-target raises when the router is down or its credential cannot be read: a named
    refusal, the item back to ready uncounted and the lane on a setup hold."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, {"raise": CommandFailed("python3", 1, "router down")})
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent)
    result = draft(adapter)
    assert sent == [] and result["unclaim"] is True and result["setup"] == "draft"
    assert result["reason"].startswith(
        RUNNER_FAILED + "draft: Refusal: router could not resolve the chat target")
    ledger.admit(issue())
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "setup_hold"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["holder"], row["chain_error"]) == ("ready", "", False)
    claim = ledger.claim(60)
    assert claim is not None and not claim.failures


@pytest.mark.parametrize(("route", "router", "reason"), [
    (ROUTE, {}, "no router configured for a routed chat target"),
    ({**ROUTE, "api_base_url": "https://router.example.test:9443"}, None,
     "router resolved an address other than the configured router"),
    ({**ROUTE, "wire": "anthropic"}, None, "router did not resolve an OpenAI-wire API target"),
    ({**ROUTE, "deployment_id": ""}, None, "router did not resolve an OpenAI-wire API target"),
    ({**ROUTE, "route": "openrouter"}, None,
     "router resolved neither a loopback egress route nor a routed target"),
    ({**ROUTE, "cache_pricing": {}}, None, "chat route carries no complete registry price"),
    (ROUTE, {"base_url": BASE, "credential_secret": "UNSET_CREDENTIAL"},
     "no value for the configured router credential"),
    ({"raise": CommandFailed("python3", 1, "credential unreadable")}, None,
     "router could not resolve the chat target"),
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
    with pytest.raises(RouteUnavailable, match=reason):
        adapter.client(LANE)
    assert adapter.invoke("budget", {"models": [LANE]})["unavailable"][LANE].startswith(reason)
    assert sent == []
