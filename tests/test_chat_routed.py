"""A `chat` row whose target the router serves itself: resolved with the operator's router address and
credential, called there with Praxis's own router key, its spent provider credit a budget stop, and
its route refused by name as the runner's own failure, never the item's."""
import http.client
import io
import json
import socket
import sys
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from email.message import Message
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any, ClassVar, Self, cast

import pytest
from adapter_support import Repository, git, payload
from adapter_support import repository as repository
from test_adapters_draft import Replay
from test_runner import HEAD, MODELS, Adapters, JobAdapters, met, stop_for_an_agent
from test_runner_ledger import READY, issue
from test_runner_ledger import ledger as ledger

from praxis.adapter_process import RESOLVER_CREDENTIAL_ENV, RESOLVER_URL_ENV
from praxis.adapters import GitAdapters
from praxis.chat import CREDIT_EXHAUSTED, ROUTED, ChatClient, router_key
from praxis.credit import CreditClosed, PaymentRefused
from praxis.ledger import Ledger
from praxis.models import table
from praxis.process import CommandFailed, RouteUnavailable, runner_fault
from praxis.reasons import RUNNER_FAILED
from praxis.records import Refused
from praxis.run import CREDIT_REST, REVIEW_FAULT_LIMIT, Runner
from praxis.telemetry import drain, record_call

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

    monkeypatch.setitem(sys.modules, "krepis.router", SimpleNamespace(  # The host extra.
        resolve_router_credential={SECRET: KEY}.get))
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
              status: int | None = None, body: object = None, raising: BaseException | None = None,
              refusals: int = 0) -> None:
    """The network: each request recorded; its first `refusals` connections refused, then answered
    with a finished chat reply, refused `status` with `body` (bytes as they are, anything else as
    JSON), or failing with `raising` before any response."""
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
            if len(sent) <= refusals:
                raise REFUSED
            if raising is not None:
                raise raising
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
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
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
    # The router logs the call too. The daily usage table counts a call once only when the trace row says
    # that it went through the router and the router's row names the same trace and span.
    drain(ledger, Path(adapter.config["trace_spool"]))
    named = json.loads(str(sent[0].get_header("X-litellm-spend-logs-metadata")))
    assert ledger.execute(
        "SELECT provider, callsite, run_id, trace_id, span_id FROM nousergon.llm_trace_v1") == [
        {"provider": ROUTED, "callsite": named["callsite_id"], "run_id": named["run_id"],
         "trace_id": named["trace_id"], "span_id": named["span_id"]}]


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
    cooldown, a message naming the code and an HTML page from the edge are the provider's failure
    to serve (`RouteUnavailable`, by status alone): never parsed into a credit stop and never a
    parser crash."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], status, body)
    client = adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}})
    with pytest.raises(RouteUnavailable) as raised:
        client.send([{"role": "user", "content": "x"}], run_id="r", step="review")
    assert str(raised.value) == f"model route unavailable: HTTP {status}"
    assert not isinstance(raised.value, CreditClosed)


def test_a_rate_limited_draft_does_not_stop_the_lane(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `rate_limit_exceeded` 429 during a draft is no budget stop and no finding: the runner's
    fault, the item back to ready on a setup hold (`setup`), never the lane's credit stop."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], HTTPStatus.TOO_MANY_REQUESTS, litellm_429("rate_limit_exceeded"))
    result = draft(adapter)
    assert result["unclaim"] is True and result["setup"] == "draft"
    assert result["reason"] == RUNNER_FAILED + "draft: Refusal: model route unavailable: HTTP 429"


def test_an_item_whose_router_key_was_refused_is_never_a_failed_item(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
) -> None:
    """A call between the rotation of the router's key and its new value counted against the item."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], HTTPStatus.UNAUTHORIZED, {"error": {"message": "invalid key"}})
    result = draft(adapter)
    assert result["reason"] == RUNNER_FAILED + "draft: Refusal: model route unavailable: HTTP 401"
    ledger.admit(issue())
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "setup_hold"
    claim = ledger.claim(60)
    assert claim is not None and not claim.failures


@pytest.mark.parametrize("message", [
    "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing.",
    "You have reached your specified API usage limits. You will regain access on 2027-01-01.",
])
def test_a_prepaid_row_has_no_line_and_a_spent_balance_closes_it(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, message: str,
) -> None:
    """A `prepaid` row sends with no headroom of ours. Its provider refuses a spent balance as a plain
    400, which would read as a fault of the item."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    adapter.models[LANE] = {**MODELS["gemini"], "meter": "prepaid"}
    assert "unavailable" not in adapter.invoke("budget", {"models": [LANE]})
    sent: list[urllib.request.Request] = []
    text = f'litellm.BadRequestError: AnthropicException - {{"error": {{"message": "{message}"}}}}'
    answering(monkeypatch, sent, HTTPStatus.BAD_REQUEST, {"error": {"message": text, "code": "400"}})
    with pytest.raises(CreditClosed):
        adapter.client(LANE, {}).send([{"role": "user", "content": "x"}], run_id="r", step="draft")
    assert len(sent) == 1


def test_a_prepaid_reviewer_whose_balance_is_spent_is_a_budget_stop_never_a_review_fault(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
) -> None:
    """A spent balance stopped the lane at a draft, but at a review it was counted as a review fault:
    three in a row parked the item when that reviewer was its only cross-family one, and admission
    kept offering it. At a review it is the same budget stop: the item returns to ready uncounted
    with its pushed draft, and admission passes the reviewer over until the rest after its refused
    call, which its receipt records; then the next call is the probe."""
    adapter, tree, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    adapter.models[LANE] = {**MODELS["gemini"], "meter": "prepaid"}  # reviews only
    spent = ('litellm.BadRequestError: AnthropicException - {"error": {"message": '
             '"Your credit balance is too low to access the Anthropic API."}}')
    answering(monkeypatch, [], HTTPStatus.BAD_REQUEST, {"error": {"message": spent, "code": "400"}})

    class Spent(Adapters):
        resumed: ClassVar[list[object]] = []

        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                self.resumed.append(payload.get("review_retry"))
            if step != "review":
                return super().invoke(step, payload)
            self.effects.append(step)
            refused, _, _ = adapter.ask(payload["reviewer"], tree, "review", payload, payload["head"])
            assert isinstance(refused, Refused) and refused.code == "credit_closed"
            return {"head": payload["head"], "family": "google", "invalid_verdict": refused.model_dump()}

    ledger.admit(issue(complexity="mid"))  # Reviewed before it may land.
    adapters = Spent()
    runner = Runner(ledger, adapters, lease_seconds=60, admission=READY,
                    models=table({"codex": MODELS["codex"], LANE: adapter.models[LANE]}),
                    trace_spool=Path(adapter.config["trace_spool"]))
    assert runner.once() == "budget_stop"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["holder"], row["chain_error"]) == ("ready", "", False)
    assert row["reason"].startswith(f"credit closed at review: {LANE}: credit_closed: HTTP 400")
    retry = row["history"][-1]["review_retry"]
    assert (retry["faults"], retry["host_faults"], retry["branch"]) == (0, 0, "work/example")
    for _ in range(REVIEW_FAULT_LIMIT):  # Passed over: never claimed, drafted or parked.
        assert runner.once() == "budget_stop"
    assert adapters.effects.count("draft") == 1 and adapters.effects.count("review") == 1
    assert ledger.get("example/project", 1)["stage"] == "ready"
    selection = ledger.execute(
        "SELECT budget_metrics->'selection' AS s FROM praxis.sweep_day ORDER BY day DESC LIMIT 1")[0]["s"]
    assert selection["refusals"][LANE].startswith("credit closed: its provider refused a call for payment")
    # After the rest the reviewer is asked again, of the kept draft: no new draft.
    ledger.execute("UPDATE nousergon.llm_trace_v1 SET started_at=started_at-%s", (CREDIT_REST,))
    assert runner.once() == "budget_stop"
    assert adapters.effects.count("review") == 2 and adapters.resumed == [None, retry]
    claim = ledger.claim(60)
    assert claim is not None and not claim.failures and not claim.review_failures
    assert not claim.runner_faults and claim.review_retry is not None and claim.review_retry["faults"] == 0


def refused_call(ledger: Ledger, lane: str, error: type[CreditClosed]) -> None:
    """The receipt of a call of `lane` that ended with `error`."""
    record_call(ledger, {"call_id": uuid.uuid4().hex, "run_id": "r", "source": "praxis-" + lane,
                         "started_at": datetime.now(UTC).isoformat(), "family": "x", "status": "failed",
                         "error_type": error.__name__})


def test_a_credit_proxy_that_restarted_never_rests_its_lane_for_an_hour(ledger: Ledger) -> None:
    """The credit proxy answers for its lane at every pass, so a call it refused while it restarted says
    nothing about the next: only a provider's refusal for payment rests a lane."""
    ledger.admit(issue(complexity="low"))
    runner = Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, admission=READY,
                    drafters=["claude-api"])
    now, budget = datetime.now(UTC), {"credit": {"claude-api": {"allowed": True}}}
    refused_call(ledger, "claude-api", CreditClosed)
    assert runner.refusals(budget, now, ["claude-api"]) == {"claude-api": None}
    refused_call(ledger, "claude-api", PaymentRefused)
    assert "for payment" in str(runner.refusals(budget, datetime.now(UTC), ["claude-api"])["claude-api"])


def test_an_agent_job_whose_reviewer_has_no_credit_is_not_drafted_without_end(ledger: Ledger) -> None:
    """A proposal has no pushed draft to keep, so every uncounted budget stop bought a new draft."""
    class Spent(JobAdapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step != "review":
                return super().invoke(step, payload)
            refused_call(ledger, "claude-api", PaymentRefused)
            return {"head": payload["head"], "family": "anthropic",
                    "invalid_verdict": {"code": "credit_closed", "detail": "HTTP 400"}}

    stop_for_an_agent(ledger)
    ledger.execute("UPDATE praxis.issue_ledger SET stage='withdrawn' WHERE issue=2")
    adapters = Spent()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, drafters=["codex"], agents=["codex"],
                    admission=READY)
    for _ in range(3 * REVIEW_FAULT_LIMIT):
        runner.once()
        ledger.execute("UPDATE nousergon.llm_trace_v1 SET started_at=started_at-%s", (CREDIT_REST,))
    assert adapters.effects.count("draft") == REVIEW_FAULT_LIMIT
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and row["reason"].startswith("review could not produce a verdict")


def closing(ledger: Ledger, closed: set[str], opened: set[str],
            models: dict[str, dict[str, Any]] | None = None) -> Adapters:
    """Lanes on one credit meter each, `opened` with headroom; the reviewers in `closed` are refused for
    payment, any other passes."""
    lanes = models or LANES

    class Lanes(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "review":
                self.effects.append(step + " " + payload["reviewer"])
                family = lanes[payload["reviewer"]]["family"]
                if payload["reviewer"] in closed:
                    refused_call(ledger, payload["reviewer"], PaymentRefused)
                    return {"head": HEAD, "family": family,
                            "invalid_verdict": {"code": "credit_closed", "detail": "HTTP 400"}}
                return {"head": HEAD, "family": family, "verdict": "pass", "reason": "ok", "findings": [],
                        "acceptance": met(payload)}
            result = super().invoke(step, payload)
            if step == "budget":
                result["credit"] = {name: {"allowed": name in opened} for name in lanes}
            elif step == "draft":
                kept: dict[str, Any] = payload.get("review_retry") or {}
                result["family"] = kept.get("family") or payload["draft_family"]
            return result

    return Lanes()


MARK = "needs_care"
LANES = table({name: {**MODELS["claude-api"], "family": name + "-family"}
               for name in ("one", "two", "three")})


def test_a_kept_draft_is_reviewed_by_the_lane_that_carries_it(ledger: Ledger) -> None:
    """`two` drafted; `one`, its only reviewer, was refused for payment. When `one` may run again it
    claims the item and is itself the reviewer: read as its own draft, the item had no reviewer."""
    models = table({name: LANES[name] for name in ("one", "two")})
    ledger.admit(issue(complexity="mid"))
    closed = {"one"}
    adapters = closing(ledger, closed, {"one", "two"})
    first = Runner(ledger, adapters, lease_seconds=60, models=models, drafters=["two", "one"],
                   admission=READY)
    assert first.once() == "budget_stop"
    closed.clear()
    ledger.execute("UPDATE nousergon.llm_trace_v1 SET started_at=started_at-%s", (CREDIT_REST,))
    again = Runner(ledger, adapters, lease_seconds=60, models=models, drafters=["one", "two"],
                   admission=READY)
    assert again.once() == "landed"
    assert adapters.effects.count("review one") == 2 and "review two" not in adapters.effects


def test_a_kept_draft_with_no_open_reviewer_waits_and_the_lane_takes_the_next_item(ledger: Ledger) -> None:
    """The draft of `three` waits for `two`, which rests. `one` claimed it at every pass with nobody to ask:
    three claims parked it for a person, and it held up every item behind it."""
    ledger.admit(issue(1, complexity="mid", priority=0))
    closed, opened = {"two"}, {"two", "three"}
    adapters = closing(ledger, closed, opened)
    runner = Runner(ledger, adapters, lease_seconds=60, models=LANES, drafters=["one", "three"],
                    reviewers=["two", "three"], admission=READY)
    assert runner.once() == "budget_stop"
    opened.add("one")
    ledger.admit(issue(2, complexity="mid", priority=1))
    assert runner.once() == "landed"
    assert ledger.get("example/project", 2)["stage"] == "landed"
    for _ in range(REVIEW_FAULT_LIMIT):
        assert runner.once() == "idle"
    row = ledger.get("example/project", 1)
    assert row["stage"] == "ready" and row["history"][-1]["review_retry"]["faults"] == 0
    closed.clear()
    ledger.execute("UPDATE nousergon.llm_trace_v1 SET started_at=started_at-%s", (CREDIT_REST,))
    assert runner.once() == "landed"


def test_an_open_reviewer_that_declines_the_items_marks_does_not_open_its_kept_draft(ledger: Ledger) -> None:
    """The draft of `three` waits for `two`; `four` may run but declines the item's mark. Counted as its
    reviewer, it had the item claimed with nobody to ask, and parked for a person after three."""
    models = table({**LANES, "four": {**MODELS["claude-api"], "family": "four-family", "decline": [MARK]}})
    marked = issue(1, complexity="mid", marks=(MARK,))
    ledger.admit(marked)
    closed, opened = {"two"}, {"one", "two", "three", "four"}
    adapters = closing(ledger, closed, opened, models)
    runner = Runner(ledger, adapters, lease_seconds=60, models=models, drafters=["three", "one"],
                    reviewers=["two", "three", "four"], admission=READY)
    assert runner.once() == "budget_stop"
    for _ in range(REVIEW_FAULT_LIMIT):
        assert runner.once() == "idle"
    assert ledger.get("example/project", 1)["stage"] == "ready"
    closed.clear()
    ledger.execute("UPDATE nousergon.llm_trace_v1 SET started_at=started_at-%s", (CREDIT_REST,))
    assert runner.once() == "landed"


def test_a_model_that_caches_on_request_is_asked_priced_and_answers_by_the_forced_tool(
    repository: Repository, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the request a tool loop pays the full price for its whole prompt at every turn; a cache
    write is dearer than an input token, so its price is needed before the call is counted."""
    adapter, _, _ = repository
    route = {**ROUTE, "supports_prompt_caching": True, "capabilities": {"tool_choice": True},
             "cache_pricing": {**ROUTE["cache_pricing"], "cost_per_1m_cache_write": 2.5}}
    routed(adapter, monkeypatch, route)
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent)
    client = cast(ChatClient, adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}}))
    tool = {"name": "verdict", "description": "d", "input_schema": {"type": "object"}}
    client.send([{"role": "user", "content": "x"}], run_id="r", step="review", answer_with=tool)
    request = json.loads(cast(bytes, sent[0].data))
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["tool_choice"] == {"type": "function", "function": {"name": "verdict"}}
    assert [t["function"]["name"] for t in request["tools"]] == ["verdict"]
    usage = {**USAGE, "cache_creation_input_tokens": 500}
    assert client.cost(usage) == pytest.approx((100 * 2.0 + 500 * 2.5 + 400 * 0.5 + 100 * 8.0) / 1e6)
    assert client.bound_usd(0) == pytest.approx((8192 * 2.5 + client.max_tokens * 8.0) / 1e6, abs=1e-6)
    routed(adapter, monkeypatch, {**route, "cache_pricing": ROUTE["cache_pricing"]})
    unpriced = cast(ChatClient, adapter.client(LANE))
    assert "cache_control" not in unpriced.route["fields"]  # Never asked for what cannot be priced.
    with pytest.raises(ValueError, match="no registry price"):
        unpriced.cost(usage)


def test_the_loopback_router_gets_its_own_key_and_the_edge_the_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Behind its edge the router knows a caller by a key made from the caller's credential; called on
    its own port with the bare credential it answers 401."""
    def made(token: str) -> str:
        return "made-from-" + token

    values = {SECRET: KEY, "TORN": "two words"}
    monkeypatch.setitem(sys.modules, "krepis.router", SimpleNamespace(resolve_router_credential=values.get))
    monkeypatch.setitem(sys.modules, "krepis.edge_keys", SimpleNamespace(key_of=made))
    assert router_key(SECRET, BASE) == KEY
    assert router_key(SECRET, "http://127.0.0.1:4000") == "made-from-" + KEY
    for name in ("UNSET", "TORN"):
        with pytest.raises(RouteUnavailable, match=f"^no value for the router credential {name}$"):
            router_key(name, BASE)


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
     "no value for the router credential UNSET_CREDENTIAL"),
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


#: How a stopped egress proxy or an unreachable route fails before any response: urllib wraps a
#: connect failure in URLError; a reset after the request was written surfaces bare.
REFUSED = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
UNREACHABLE: list[BaseException] = [
    REFUSED, urllib.error.URLError(socket.gaierror(-2, "Name or service not known")),
    urllib.error.URLError(OSError(113, "No route to host")),
]
RESETS: list[BaseException] = [
    urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer")),
    ConnectionResetError(104, "Connection reset by peer"),
    http.client.RemoteDisconnected("Remote end closed connection without response"),
]


def unreachable_send(adapter: GitAdapters, monkeypatch: pytest.MonkeyPatch,
                     failure: BaseException) -> RouteUnavailable:
    monkeypatch.setattr("praxis.credit.ROUTE_RETRY_WINDOW", 0.0)  # A refusal outlasting its retries.
    routed(adapter, monkeypatch, ROUTE)
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent, raising=failure)
    client = adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}})
    with pytest.raises(RouteUnavailable) as raised:
        client.send([{"role": "user", "content": "x"}], run_id="r", step="draft")
    assert len(sent) == 1 and runner_fault(raised.value)
    # Named by the socket error's class alone: never the route's address or host.
    assert str(raised.value).startswith("model route unreachable: ")
    assert "router.example.test" not in str(raised.value) and BASE not in str(raised.value)
    return raised.value


@pytest.mark.parametrize("failure", UNREACHABLE, ids=lambda e: type(e.reason).__name__)
def test_a_refused_connection_to_the_model_route_is_a_runner_fault(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, failure: urllib.error.URLError,
) -> None:
    """2026-12-23 review: the egress proxy stopped between the route's resolution and the model call,
    and the refused connection's URLError was counted against the item as a chain error. A route
    that cannot be reached at all is the runner's (`RouteUnavailable`), decided at the transport."""
    adapter, _, _ = repository
    raised = unreachable_send(adapter, monkeypatch, failure)
    assert str(raised) == f"model route unreachable: {type(failure.reason).__name__}"


def test_a_router_restart_mid_call_is_retried_and_its_retries_are_on_the_receipt(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """2026-12-25: a router restart refused the model call's connection for about 35 s, and each
    such draft ended as a setup hold. A refusal sent nothing, so the call retries it; the episode is
    one log line and the receipt's `route_retries`, carried to the trace row."""
    adapter, _, _ = repository
    monkeypatch.setattr("praxis.credit.ROUTE_RETRY_BASE", 0.0)  # No wait between attempts.
    routed(adapter, monkeypatch, ROUTE)
    sent: list[urllib.request.Request] = []
    answering(monkeypatch, sent, refusals=2)
    client = adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}})
    client.send([{"role": "user", "content": "x"}], run_id="r", step="draft")
    assert len(sent) == 3
    (receipt,) = [json.loads(p.read_text()) for p in Path(adapter.config["trace_spool"]).glob("*.json")]
    assert receipt["status"] == "success" and receipt["route_retries"] == 2
    (line,) = [json.loads(x) for x in capsys.readouterr().err.splitlines() if "route_retry" in x]
    assert line["step"] == "draft route_retry" and line["outcome"].startswith("answered after 2 retries")
    drain(ledger, Path(adapter.config["trace_spool"]))
    (row,) = ledger.execute("SELECT record FROM nousergon.llm_trace_v1")
    assert row["record"]["krepis"]["route"]["refused_retries"] == 2


@pytest.mark.parametrize("failure", RESETS, ids=lambda e: type(e).__name__)
def test_a_reset_connection_before_any_response_is_a_runner_fault(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, failure: BaseException,
) -> None:
    adapter, _, _ = repository
    unreachable_send(adapter, monkeypatch, failure)


def test_an_item_whose_model_route_was_unreachable_returns_to_ready_without_a_failure(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
) -> None:
    """End to end through the claim boundary: a draft whose route refused the connection holds the
    lane and returns the item to ready uncounted; a review whose every reviewer's route was
    unreachable does the same, never a finding nor a counted `review_unavailable`."""
    adapter, _, remote = repository
    monkeypatch.setattr("praxis.credit.ROUTE_RETRY_WINDOW", 0.0)  # A refusal outlasting its retries.
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], raising=REFUSED)
    result = draft(adapter)
    assert result["unclaim"] is True and result["setup"] == "draft"
    assert result["reason"] == (RUNNER_FAILED
                                + "draft: Refusal: model route unreachable: ConnectionRefusedError")
    assert git(remote, "branch", "--list", "praxis/*") == ""
    ledger.admit(issue(complexity="mid"))  # Reviewed before it may land.
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "setup_hold"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["holder"], row["chain_error"]) == ("ready", "", False)

    # The review: the reviewer's call through the same transport yields `route_unavailable`.
    refused, _, _ = adapter.ask(LANE, repository[1], "review", {
        "claim": "review-test", "spend_left_usd": {LANE: 1.0}}, "a" * 40)
    assert isinstance(refused, Refused) and refused.code == "route_unavailable"

    class Unreachable(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "review":
                return {"head": payload["head"], "family": "anthropic",
                        "invalid_verdict": refused.model_dump()}
            return super().invoke(step, payload)

    assert Runner(ledger, Unreachable(), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "setup_hold"
    row = ledger.get("example/project", 1)
    assert row["reason"] == RUNNER_FAILED + "review: Refusal: no reviewer gave a valid verdict"
    assert row["chain_error"] is False and row["history"][-1].get("reason_code") != "review_unavailable"
    assert row["stage"] == "ready"
    claim = ledger.claim(60)
    assert claim is not None and not claim.failures and not claim.review_failures
    assert len(claim.runner_faults) == 2


@pytest.mark.parametrize("status", [HTTPStatus.BAD_REQUEST, HTTPStatus.PAYMENT_REQUIRED,
                                    HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.INTERNAL_SERVER_ERROR,
                                    HTTPStatus.BAD_GATEWAY, HTTPStatus.SERVICE_UNAVAILABLE])
def test_an_http_error_from_the_provider_is_classified_by_its_status(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, status: int,
) -> None:
    """A route that answered is classified by its status: 402 a closed credit; a server error or a
    rate limit the provider's failure to serve, the runner's (`RouteUnavailable`); any other status
    the HTTPError itself, the model call's. A timeout stays the caller's deadline, never a runner
    fault."""
    adapter, _, _ = repository
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], status, {"error": {"message": "refused"}})
    client = adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}})
    if status == HTTPStatus.PAYMENT_REQUIRED:
        expected: type[BaseException] = CreditClosed
    elif status == HTTPStatus.BAD_REQUEST:
        expected = urllib.error.HTTPError
    else:
        expected = RouteUnavailable
    with pytest.raises(expected) as raised:
        client.send([{"role": "user", "content": "x"}], run_id="r", step="draft")
    error = raised.value
    if expected is RouteUnavailable:
        assert runner_fault(error) and str(error) == f"model route unavailable: HTTP {status}"
    else:
        assert not isinstance(error, RouteUnavailable) and not runner_fault(error)
        assert isinstance(error, CreditClosed) or (
            isinstance(error, urllib.error.HTTPError) and error.code == status)
    answering(monkeypatch, [], raising=urllib.error.URLError(TimeoutError("timed out")))
    with pytest.raises(urllib.error.URLError) as timed_out:
        adapter.client(LANE, {"spend_left_usd": {LANE: 1.0}}).send(
            [{"role": "user", "content": "x"}], run_id="r", step="draft")
    assert isinstance(timed_out.value.reason, TimeoutError) and not runner_fault(timed_out.value)


def test_a_provider_503_is_a_runner_fault_not_a_finding(
    repository: Repository, monkeypatch: pytest.MonkeyPatch, ledger: Ledger,
) -> None:
    """2026-12-24: the provider answered HTTP 503 mid-draft and the item was parked as needs_fix, a
    model finding. A provider's server error is the runner's: the draft holds the lane and the item
    returns to ready uncounted, as for an unreachable route; a reviewer's 503 asks the next one."""
    adapter, _, remote = repository
    routed(adapter, monkeypatch, ROUTE)
    answering(monkeypatch, [], HTTPStatus.SERVICE_UNAVAILABLE, {"error": {"message": "overloaded"}})
    result = draft(adapter)
    assert result["unclaim"] is True and result["setup"] == "draft"
    assert result["reason"] == RUNNER_FAILED + "draft: Refusal: model route unavailable: HTTP 503"
    assert git(remote, "branch", "--list", "praxis/*") == ""
    ledger.admit(issue(complexity="mid"))
    assert Runner(ledger, Replay(result), lease_seconds=60, models=MODELS,
                  admission=READY).once() == "setup_hold"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["holder"], row["chain_error"]) == ("ready", "", False)
    claim = ledger.claim(60)
    assert claim is not None and not claim.failures and len(claim.runner_faults) == 1
    refused, _, _ = adapter.ask(LANE, repository[1], "review", {
        "claim": "review-test", "spend_left_usd": {LANE: 1.0}}, "a" * 40)
    assert isinstance(refused, Refused) and refused.code == "route_unavailable"
