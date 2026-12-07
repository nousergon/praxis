"""Router-resolved OpenAI-wire chat client; the model table names the provider, never this code.

It speaks the Messages shape to its callers, so the drafting tool loop and the reviewer use
one contract whichever wire a model answers on.
"""
from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from praxis.credit import NoRedirect

# Review prompts are bounded by the adapter's diff limit; anything larger is refused unsent.
MAX_BODY_BYTES = 400_000
STOPS = {"stop": "end_turn", "tool_calls": "tool_use"}


def route_config(route: dict[str, Any], provider: str) -> dict[str, Any]:
    """Accept only a direct loopback egress route for the configured provider, with registry prices."""
    if any(route.get(k) != v for k, v in {
        "kind": "api", "provider": provider, "route": "egress_proxy", "wire": "openai",
    }.items()):
        raise ValueError("router did not resolve a direct egress route for this provider")
    address = urlsplit(route.get("api_base_url", ""))
    if (address.scheme != "http" or address.hostname not in ("localhost", "127.0.0.1", "::1")
            or not address.port or address.username or address.password or address.query
            or address.fragment or address.path not in ("", "/")):
        raise ValueError("chat route requires a loopback egress proxy")
    for key in ("deployment_id", "upstream_host"):
        value = route.get(key)
        if not isinstance(value, str) or not value or any(c.isspace() for c in value):
            raise ValueError("incomplete chat route")
    pricing = route.get("cache_pricing") or {}
    rates = {}
    for name, key in (("input", "cost_per_1m_input"), ("output", "cost_per_1m_output"),
                      ("cache_read", "cost_per_1m_cache_read")):
        value = pricing.get(key)
        if type(value) not in (int, float) or value <= 0:
            raise ValueError("chat route carries no complete registry price")
        rates[name] = Decimal(str(value))
    return {"model": route["deployment_id"], "rates": rates,
            "url": route["api_base_url"].rstrip("/") + "/chat/completions",
            "headers": {"X-Upstream-Host": route["upstream_host"]}}


def wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Messages-shaped turns as chat-wire turns: tool calls and their results by id."""
    out: list[dict[str, Any]] = []
    for turn in messages:
        content = turn["content"]
        if isinstance(content, str):
            out.append({"role": turn["role"], "content": content})
        elif turn["role"] == "assistant":
            text = "".join(b["text"] for b in content if b["type"] == "text")
            calls = [{"id": b["id"], "type": "function", "function": {
                "name": b["name"], "arguments": json.dumps(b["input"])}}
                for b in content if b["type"] == "tool_use"]
            out.append({"role": "assistant", "content": text or None,
                        **({"tool_calls": calls} if calls else {})})
        else:
            out += [{"role": "tool", "tool_call_id": b["tool_use_id"], "content": str(b["content"])}
                    for b in content]
    return out


def answer(choice: dict[str, Any]) -> dict[str, Any]:
    """One chat-wire choice as a Messages-shaped answer; an unfinished choice is refused."""
    message = choice.get("message") or {}
    stop = STOPS.get(choice.get("finish_reason"))
    content: list[dict[str, Any]] = [{"type": "text", "text": message["content"]}] if isinstance(
        message.get("content"), str) and message["content"] else []
    for call in message.get("tool_calls") or []:
        content.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"],
                        "input": json.loads(call["function"]["arguments"] or "{}")})
    if stop is None or not content:
        raise ValueError("incomplete chat response")
    return {"stop_reason": stop, "content": content}


class ChatClient:
    def __init__(self, route: dict[str, Any], *, provider: str, source: str, family: str,
                 max_tokens: int, timeout: int, emit: Callable[[dict[str, Any]], None],
                 left_usd: float | None = None) -> None:
        self.route = route_config(route, provider)
        # The runner's admitted headroom for this model: the daily line less today's own spend,
        # and the period line less every known spend and the reserve. None sends nothing.
        self.left_usd, self.committed_usd = left_usd, 0.0
        if type(max_tokens) is not int or not 1 <= max_tokens <= 65536:
            raise ValueError("invalid chat token bound")
        self.source, self.family = source, family
        self.max_tokens, self.timeout, self.emit = max_tokens, timeout, emit

    def bound_usd(self, body_bytes: int) -> float:
        """The most a call with this body costs: each byte a full-rate input token, framing, all output."""
        # A token is at least one byte and cache reads cost less; 8192 tokens cover role and tool
        # framing the provider adds. bound_usd(0) is the floor: any call's bound is at least it.
        rates = self.route["rates"]
        usd = (Decimal(body_bytes + 8192) * rates["input"]
               + Decimal(self.max_tokens) * rates["output"]) / 1_000_000
        return float(usd.quantize(Decimal("0.000001"), rounding=ROUND_CEILING))

    def cost(self, usage: dict[str, Any]) -> float:
        prompt, out, total = (usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        if type(prompt) is not int or type(out) is not int or prompt < 0 or out < 0:
            raise ValueError("unknown token usage")
        if type(total) is int and total - prompt > out:
            out = total - prompt  # thinking tokens are billed as output
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
        if type(cached) is not int or not 0 <= cached <= prompt:
            raise ValueError("unknown cached usage")
        rates = self.route["rates"]
        return float(((prompt - cached) * rates["input"] + cached * rates["cache_read"]
                      + out * rates["output"]) / 1_000_000)

    def send(self, messages: list[dict[str, Any]], *, run_id: str, step: str,
             tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.route["model"], "max_tokens": self.max_tokens,
                                "messages": wire_messages(messages)}
        if tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                for t in tools]
        data = json.dumps(body).encode()
        if len(data) > MAX_BODY_BYTES:
            raise ValueError("chat request too large")
        # Admit this exact request: what this client already spent plus this request's bound must
        # fit the admitted headroom. Refused unsent and unrecorded, like an oversized request.
        bound = self.bound_usd(len(data))
        if type(self.left_usd) not in (int, float) or self.committed_usd + bound > self.left_usd:
            raise ValueError("chat request exceeds the admitted spend line")
        event: dict[str, Any] = {"call_id": uuid4().hex, "run_id": run_id, "source": self.source,
            "family": self.family, "step": step, "model": self.route["model"],
            "started_at": datetime.now(UTC).isoformat(), "status": "started"}
        self.emit(event.copy())  # Durable record before the physical request.
        started = time.monotonic()
        try:
            request = urllib.request.Request(self.route["url"], method="POST", data=data, headers={
                **self.route["headers"], "Content-Type": "application/json",
                "x-llm-trace-id": event["call_id"]})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
            with opener.open(request, timeout=self.timeout) as response:
                raw = response.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                raise ValueError("chat response too large")
            result = json.loads(raw)
            usage = result.get("usage") or {}
            cost = self.cost(usage)
            event.update(usage={"input_tokens": usage["prompt_tokens"],
                                "output_tokens": usage["completion_tokens"],
                                "cache_read_input_tokens": (usage.get("prompt_tokens_details") or {})
                                .get("cached_tokens", 0)},
                         cost_usd=cost, response_id=result.get("id"))
            choices = result.get("choices") or []
            if len(choices) != 1:
                raise ValueError("incomplete chat response")
            reply = answer(choices[0])
            event["status"] = "success"
            return {**reply, "usage": event["usage"], "model": self.route["model"], "cost_usd": cost}
        except BaseException as exc:
            event.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            self.committed_usd += event.get("cost_usd", bound)  # Unpriced: the call cost its bound.
            event["duration_ms"] = (time.monotonic() - started) * 1000
            self.emit(event)
