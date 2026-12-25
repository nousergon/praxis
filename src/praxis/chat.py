"""Router-resolved OpenAI-wire chat client; the model table names the provider, never this code.

It speaks the Messages shape to its callers, so the drafting tool loop and the reviewer use
one contract whichever wire a model answers on.
"""
from __future__ import annotations

import importlib
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from email.message import Message
from http import HTTPStatus
from typing import IO, Any, TypeGuard

from praxis.process import Refusal, RouteUnavailable, provider_unavailable
from praxis.telemetry import receipt


def _is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_dict_list(value: object) -> TypeGuard[list[dict[str, Any]]]:
    return _is_list(value) and all(isinstance(item, dict) for item in value)


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and type(value) in (int, float)


# Review prompts are bounded by the adapter's diff limit; anything larger is refused unsent.
MAX_BODY_BYTES = 400_000
#: A `length` finish is the output token bound: the tool loop's certain non-draft, never a chain error.
STOPS = {"stop": "end_turn", "tool_calls": "tool_use", "length": "max_tokens"}
#: A tool call's own wire fields; any other field is the provider's, returned with the call unchanged.
CALL_FIELDS = ("id", "type", "function", "index")


def thinking_fields(route: dict[str, Any], level: str | None) -> dict[str, Any]:
    """The request fields the router chose for `level`; the router holds the only mapping.

    A route that does not echo the requested level (a router that predates levels, or one that
    chose another) is refused, so a row's thinking cap is never dropped in silence.
    """
    chosen = route.get("thinking")
    params = chosen.get("params") if _is_dict(chosen) else None
    if level is None:
        return dict(params) if _is_dict(params) else {}
    if not _is_dict(chosen) or not _is_dict(params) or chosen.get("level") != level:
        raise ValueError(f"router did not apply thinking level {level!r}")
    return dict(params)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str,
                         headers: Message, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, "redirects refused", headers, fp)


def read(request: urllib.request.Request | str, timeout: float) -> dict[str, Any]:
    """One bounded JSON object, with no ambient forward proxy, redirects, retry middleware or
    endpoint fallback. `timeout` bounds the whole call, not each socket read: a socket timeout
    restarts on every byte, so a server that drips keep-alive bytes held a call past the draft
    deadline. The call runs on a daemon thread; one still running at `timeout` is abandoned, with
    its connection, and raises TimeoutError (its cost is charged at its bound by the caller)."""
    done: list[dict[str, Any] | BaseException] = []

    def call() -> None:
        try:
            done.append(_read(request, timeout))
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            done.append(exc)
    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    worker.join(timeout)
    if not done:
        raise TimeoutError(f"call not answered within {timeout:.0f}s")
    if isinstance(done[0], BaseException):
        raise done[0]
    return done[0]


def _read(request: urllib.request.Request | str, timeout: float) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        response = opener.open(request, timeout=timeout)
    except urllib.error.HTTPError:
        raise  # The route answered: the caller classifies its status.
    except (urllib.error.URLError, ConnectionError) as exc:
        # A route that could not be reached at all (refused, reset before any response, no name, no
        # route) is the runner's, never the item's (`process.runner_fault`): the router stopped
        # between the route's resolution and this call. A timeout stays the caller's deadline. Named
        # by the socket error's class alone, never the address.
        cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        if isinstance(cause, OSError) and not isinstance(cause, TimeoutError):
            raise RouteUnavailable(f"model route unreachable: {type(cause).__name__}") from None
        raise
    with response:
        data = response.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError("response too large")
    result = json.loads(data)
    if not _is_dict(result):
        raise TypeError("invalid response")
    return result


class CreditClosed(Refusal):
    """A call refused for money: unsent, as its draft's held share cannot fit it
    (`credit_tools.SpendShareClosed`), or by the provider (`PaymentRefused`). A draft returns to ready
    and the lane idles."""


class PaymentRefused(CreditClosed):
    """The provider itself refused a call for payment, which leaves billing unknown. Nothing else says
    when the balance is topped up, so admission rests the lane on its receipt
    (`Ledger.payment_refused`)."""


#: The wire every route this client calls speaks: OpenAI chat completions.
WIRE = "openai"
#: The resolved route kind of a target the router serves itself: called at the operator's router
#: address with Praxis's own router key.
ROUTED = "litellm_proxy"
#: The provider codes the router passes through on an HTTP 429 (`error.provider_specific_fields.code`;
#: the router's own `error.code` is the status) that mean the provider credit is spent: the lane is
#: out of money, never a failed draft. Any other 429 (a rate limit, `rate_limit_exceeded`; the
#: router's cooldown after another error, `all_deployments_in_cooldown`) is an ordinary limit, the
#: runner's like a server error (`process.provider_unavailable`).
CREDIT_EXHAUSTED = frozenset({"credit_balance_exhausted", "insufficient_quota"})
#: Anthropic refuses a spent balance, or a spent limit set in its console, as a plain HTTP 400 with no
#: code of its own: only its text says so, which the router passes through.
CREDIT_EXHAUSTED_TEXT = ("credit balance is too low", "reached your specified api usage limits")


@dataclass(frozen=True)
class Router:
    """The operator's router (`records.RouterSettings`): its OpenAI-compatible base address and the
    reader of Praxis's own router key, called only when a routed target is resolved."""
    base_url: str
    key: Callable[[], str]


def router_key(name: str, base_url: str) -> str:
    """The key `base_url` takes from the holder of the router credential `name`, which the router's own
    reader reads (environment, its secrets file, then SSM under its prefix), the same reader its
    resolver admitted the route with. The router's edge takes the credential itself and calls the
    router with the key made from it; on this host's loopback there is no edge, so that key is sent.
    The one place a credential becomes a key, for Praxis's own calls and for an agent command that calls
    the router itself (a model row's `router_key_env`). No value: no call, and the runner's fault."""
    router: Any = importlib.import_module("krepis.router")
    value = router.resolve_router_credential(name)
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise RouteUnavailable(f"no value for the router credential {name}")
    if base_url.startswith("http://"):  # Only ever loopback (`records.RouterUrl`).
        keys: Any = importlib.import_module("krepis.edge_keys")
        return str(keys.key_of(value))
    return value


def routed(route: dict[str, Any], router: Router | None) -> tuple[str, dict[str, str]]:
    """A routed target's base address and its authorization, only at the operator's router."""
    if router is None:
        raise RouteUnavailable("no router configured for a routed chat target")
    raw_url, deployment = route.get("api_base_url"), route.get("deployment_id")
    if route.get("kind") != "api" or route.get("wire") != WIRE or not isinstance(deployment, str) \
            or not deployment or any(c.isspace() for c in deployment):
        raise RouteUnavailable("router did not resolve an OpenAI-wire API target")
    if not isinstance(raw_url, str) or raw_url.rstrip("/") != router.base_url.rstrip("/"):
        raise RouteUnavailable("router resolved an address other than the configured router")
    return router.base_url.rstrip("/"), {"Authorization": f"Bearer {router.key()}"}


def route_config(route: dict[str, Any], router: Router | None, thinking: str | None = None) -> dict[str, Any]:
    """The target the router resolved and serves itself (`ROUTED`), at the operator's router address,
    with registry prices; any other route is refused by name."""
    if route.get("route") != ROUTED:
        raise RouteUnavailable("router did not resolve a target that it serves itself")
    base, headers = routed(route, router)
    raw_pricing = route.get("cache_pricing")
    pricing: dict[str, Any] = raw_pricing if _is_dict(raw_pricing) else {}
    rates: dict[str, Decimal] = {}
    for name, key in (("input", "cost_per_1m_input"), ("output", "cost_per_1m_output"),
                      ("cache_read", "cost_per_1m_cache_read")):
        value = pricing.get(key)
        if not _is_number(value) or value <= 0:
            raise RouteUnavailable("chat route carries no complete registry price")
        rates[name] = Decimal(str(value))
    written = pricing.get("cost_per_1m_cache_write")
    if _is_number(written) and written > 0:
        rates["cache_write"] = Decimal(str(written))
    fields = thinking_fields(route, thinking)
    if route.get("supports_prompt_caching") is True and "cache_write" in rates:
        # A model that caches only when asked: each turn of a tool loop reads the one before it. Never
        # asked without a price for the write: the call would be paid for and its answer dropped.
        fields["cache_control"] = {"type": "ephemeral"}
    raw_capabilities = route.get("capabilities")
    capabilities: dict[str, Any] = raw_capabilities if _is_dict(raw_capabilities) else {}
    return {"model": route["deployment_id"], "rates": rates, "fields": fields,
            "forces_tools": capabilities.get("tool_choice") is True,
            "url": base + "/chat/completions", "headers": headers}


def wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages-shaped turns as chat-wire turns: tool calls and their results by id."""
    out: list[dict[str, Any]] = []
    for turn in messages:
        content = turn["content"]
        if isinstance(content, str):
            out.append({"role": turn["role"], "content": content})
        elif turn["role"] == "assistant":
            text = "".join(b["text"] for b in content if b["type"] == "text")
            calls = [{**b.get("wire", {}), "id": b["id"], "type": "function", "function": {
                "name": b["name"], "arguments": json.dumps(b["input"])}}
                for b in content if b["type"] == "tool_use"]
            out.append({"role": "assistant", "content": text or None,
                        **({"tool_calls": calls} if calls else {})})
        else:
            out += [{"role": "tool", "tool_call_id": b["tool_use_id"], "content": str(b["content"])}
                    if b["type"] == "tool_result" else {"role": "user", "content": b["text"]}
                    for b in content]
    return out


def answer(choice: dict[str, Any]) -> dict[str, Any]:
    """One chat-wire choice as a Messages-shaped answer; an unfinished choice is refused.

    A call's provider fields ride on its block as `wire` and go back with the call unchanged: a
    provider may require them on the next turn (2026-12-08: one provider's thought signature, in
    `extra_content`). A call with no id gets its position, so its result still names it."""
    raw_message = choice.get("message")
    message: dict[str, Any] = raw_message if _is_dict(raw_message) else {}
    raw_reason = choice.get("finish_reason")
    stop = STOPS.get(raw_reason) if isinstance(raw_reason, str) else None
    content: list[dict[str, Any]] = [{"type": "text", "text": message["content"]}] if isinstance(
        message.get("content"), str) and message["content"] else []
    raw_calls = message.get("tool_calls")
    calls = raw_calls if _is_dict_list(raw_calls) else []
    for n, call in enumerate(calls):
        block = {"type": "tool_use", "id": call.get("id") or f"call-{n}", "name": call["function"]["name"],
                 "input": json.loads(call["function"]["arguments"] or "{}")}
        if wire := {k: v for k, v in call.items() if k not in CALL_FIELDS}:
            block["wire"] = wire
        content.append(block)
    if stop is None or (not content and stop != "max_tokens"):
        raise ValueError("incomplete chat response")
    return {"stop_reason": stop, "content": content}


def credit_spent(refused: urllib.error.HTTPError) -> bool:
    """Whether the provider refused for money: HTTP 402; the provider's own code on a 429, which the
    router passes through (`error.provider_specific_fields.code`), never the message text; or the text
    of a 400, for the one provider that has no code for it. Any other body is no: an HTML page from the
    edge, a truncated or non-JSON body, another shape."""
    if refused.code == HTTPStatus.PAYMENT_REQUIRED:
        return True
    if refused.code not in (HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.BAD_REQUEST):
        return False
    try:
        body = json.loads(refused.read(64 * 1024))
    except (OSError, ValueError):
        return False
    raw_error = body.get("error") if _is_dict(body) else None
    error: dict[str, Any] = raw_error if _is_dict(raw_error) else {}
    if refused.code == HTTPStatus.BAD_REQUEST:
        message = str(error.get("message")).lower()
        return any(text in message for text in CREDIT_EXHAUSTED_TEXT)
    fields = error.get("provider_specific_fields")
    return _is_dict(fields) and fields.get("code") in CREDIT_EXHAUSTED


class SpendLineReached(ValueError):
    """A request whose bound does not fit the step's admitted headroom: refused unsent. In a draft it
    is the tool loop's certain non-draft reason; nothing about the item says it can never fit."""


class RequestTooLarge(ValueError):
    """A request over MAX_BODY_BYTES: refused unsent. In a draft the conversation has outgrown the
    request cap (each whole-file read stays in it), the tool loop's certain non-draft reason, never an
    unnamed chain error (2026-12-09: two Gemini drafts ended "ValueError" after 24 and 112 calls)."""


class ChatClient:
    def __init__(self, route: dict[str, Any], *, source: str, family: str,
                 max_tokens: int, timeout: int, emit: Callable[[dict[str, Any]], None],
                 left_usd: float | None = None, thinking: str | None = None,
                 deadline: float = float("inf"), router: Router | None = None) -> None:
        self.route = route_config(route, router, thinking)
        # The headroom the runner held in the ledger for this step: within the daily line less today's
        # own spend and every other live hold, and the period line less every known spend and the
        # reserve. None sends nothing.
        self.left_usd, self.committed_usd = left_usd, 0.0
        # The last priced request: its body, its bytes and the provider's prompt_tokens for it.
        self.known: tuple[dict[str, Any], int, int] | None = None
        if type(max_tokens) is not int or not 1 <= max_tokens <= 65536:
            raise ValueError("invalid chat token bound")
        self.source, self.family = source, family
        self.max_tokens, self.timeout, self.emit = max_tokens, timeout, emit
        self.deadline = deadline

    def bound_usd(self, body_bytes: int, known_tokens: int = 0) -> float:
        """The most a call with this body costs: each byte a full-rate input token, framing, all output.
        `known_tokens` is the provider's own prompt count for a prefix already sent, and `body_bytes`
        then the bytes appended to it."""
        # A token is at least one byte and cache reads cost less; 8192 tokens cover role and tool
        # framing the provider adds. bound_usd(0) is the floor: any call's bound is at least it.
        rates = self.route["rates"]
        usd = (Decimal(known_tokens + body_bytes + 8192) * max(rates["input"], rates.get("cache_write", 0))
               + Decimal(self.max_tokens) * rates["output"]) / 1_000_000
        return float(usd.quantize(Decimal("0.000001"), rounding=ROUND_CEILING))

    def request_bound(self, body: dict[str, Any], body_bytes: int) -> float:
        """This request's bound. When it only appends turns to the last priced request (the tool loop),
        the prefix is bounded by the provider's own prompt_tokens for it and only the appended bytes
        count a token each: still a bound, as a token is at least one byte. Otherwise the whole body."""
        whole = self.bound_usd(body_bytes)
        if self.known is None:
            return whole
        sent, sent_bytes, tokens = self.known
        prefix = sent["messages"]
        same = {k: v for k, v in body.items() if k != "messages"} == {
            k: v for k, v in sent.items() if k != "messages"}
        if not same or body["messages"][:len(prefix)] != prefix or body_bytes < sent_bytes:
            return whole
        return min(whole, self.bound_usd(body_bytes - sent_bytes, tokens))

    def cost(self, usage: dict[str, Any]) -> float:
        prompt, out, total = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        if type(prompt) is not int or type(out) is not int or prompt < 0 or out < 0:
            raise ValueError("unknown token usage")
        if type(total) is int and total - prompt > out:
            out = total - prompt  # thinking tokens are billed as output
        raw_details = usage.get("prompt_tokens_details")
        details: dict[str, Any] = raw_details if _is_dict(raw_details) else {}
        cached = details.get("cached_tokens", 0)
        if not isinstance(cached, int) or type(cached) is not int or not 0 <= cached <= prompt:
            raise ValueError("unknown cached usage")
        written = usage.get("cache_creation_input_tokens") or 0
        if not isinstance(written, int) or not 0 <= written <= prompt - cached:
            raise ValueError("unknown cached usage")
        rates = self.route["rates"]
        if written and "cache_write" not in rates:
            raise ValueError("no registry price for cache writes")
        return float(((prompt - cached - written) * rates["input"] + cached * rates["cache_read"]
                      + written * rates.get("cache_write", 0) + out * rates["output"]) / 1_000_000)

    def send(self, messages: list[dict[str, Any]], *, run_id: str, step: str,
             tools: list[dict[str, Any]] | None = None,
             answer_with: dict[str, Any] | None = None) -> dict[str, Any]:
        """One request. `answer_with` is the tool that carries the whole answer, forced where the
        registry says the model takes a forced call; any other model answers in text."""
        forced = answer_with if self.route["forces_tools"] else None
        if forced:
            tools = [forced]
        body: dict[str, Any] = {**self.route["fields"], "model": self.route["model"],
                                "max_tokens": self.max_tokens, "messages": wire_messages(messages)}
        if tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                for t in tools]
        if forced:
            body["tool_choice"] = {"type": "function", "function": {"name": forced["name"]}}
        data = json.dumps(body).encode()
        if len(data) > MAX_BODY_BYTES:
            raise RequestTooLarge("chat request too large")
        # Admit this exact request: what this client already spent plus this request's bound must
        # fit the admitted headroom. Refused unsent and unrecorded, like an oversized request.
        bound = self.request_bound(body, len(data))
        left = self.left_usd
        if not _is_number(left) or self.committed_usd + bound > left:
            raise SpendLineReached("chat request exceeds the admitted spend line")
        # Durable before the physical request, with the request's admitted bound: a call whose answer is
        # lost or unpriced counts at its own bound wherever its line is summed (`Ledger.spend`).
        with receipt(self.emit, run_id=run_id, source=self.source, family=self.family, step=step,
                     model=self.route["model"], bound_usd=bound, provider=ROUTED) as event:
            headers = {**self.route["headers"], "Content-Type": "application/json",
                       "x-llm-trace-id": event["call_id"],
                       # The router logs the call too. This names the receipt on the router's row, and the
                       # receipt names the router as its provider: a reader of both counts the call once.
                       "x-litellm-spend-logs-metadata": json.dumps({
                           "callsite_id": self.source, "run_id": run_id,
                           "trace_id": run_id, "span_id": event["call_id"]})}
            try:
                timeout = min(self.timeout, max(1.0, self.deadline - time.monotonic()))
                try:
                    result = read(urllib.request.Request(
                        self.route["url"], method="POST", data=data, headers=headers), timeout)
                except urllib.error.HTTPError as exc:
                    if credit_spent(exc):
                        raise PaymentRefused(f"HTTP {exc.code}: the provider refused the call for payment, "
                                             "billing unknown") from None
                    if provider_unavailable(exc.code):
                        raise RouteUnavailable(f"model route unavailable: HTTP {exc.code}") from None
                    raise
                raw_usage = result.get("usage")
                usage: dict[str, Any] = raw_usage if _is_dict(raw_usage) else {}
                cost = self.cost(usage)
                self.known = (body, len(data), usage["prompt_tokens"])
                raw_details = usage.get("prompt_tokens_details")
                details_map: dict[str, Any] = raw_details if _is_dict(raw_details) else {}
                event.update(usage={"input_tokens": usage["prompt_tokens"],
                                    "output_tokens": usage["completion_tokens"],
                                    "cache_read_input_tokens": details_map.get("cached_tokens", 0)},
                             cost_usd=cost, response_id=result.get("id"))
                raw_choices = result.get("choices")
                if not _is_dict_list(raw_choices) or len(raw_choices) != 1:
                    raise ValueError("incomplete chat response")
                reply = answer(raw_choices[0])
                event["status"] = "success"
                return {**reply, "usage": event["usage"], "model": self.route["model"], "cost_usd": cost}
            finally:
                self.committed_usd += event.get("cost_usd", bound)  # Unpriced: the call cost its bound.
