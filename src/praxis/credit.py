"""Router-owned credit endpoint; no provider address, key or paid fallback here."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from email.message import Message
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit
from uuid import uuid4

from praxis.budget import credit_allowed
from praxis.process import Refusal

#: The custodial proxy's own error messages, each with the fixed text a needs_fix may carry.
#: Matched in order: an admission refusal is wrapped inside the proxy's "could not reach" text.
PROXY_REFUSALS = (
    ("credit admission refused", "credit proxy refused admission; no upstream request sent"),
    ("BLOCKED by LLM egress proxy", "credit proxy DLP blocked the request"),
    ("LLM egress proxy could not scan", "credit proxy could not scan the request"),
    ("LLM egress proxy could not reach upstream", "credit proxy could not reach the provider"),
)


def proxy_refusal(exc: urllib.error.HTTPError) -> Refusal | None:
    """The custodial proxy's own refusal as a fixed message, or None for any other error.

    A bare `HTTPError status=502` cannot say whether the proxy refused admission before any
    upstream request or the provider failed, and those need different fixes. Only the proxy's
    own error text is matched. A provider's error body is never forwarded.
    """
    try:
        body = json.loads(exc.read(65536) or b"{}")
    except (ValueError, OSError):
        return None
    error = body.get("error") if isinstance(body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    if not isinstance(message, str):
        return None
    for marker, text in PROXY_REFUSALS:
        if marker in message:
            return Refusal(f"HTTP {exc.code}: {text}")
    return None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: BinaryIO, code: int, msg: str,
                         headers: Message, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, "credit redirects refused", headers, fp)


def route_config(route: dict[str, Any], plan: str, provider: str) -> dict[str, Any]:
    """Validate the resolver's native custodial contract for the configured plan, never an
    arbitrary API URL."""
    if any(route.get(k) != v for k, v in {
        "kind": "api", "plan": plan, "provider": provider, "route": "egress_proxy", "wire": "anthropic",
    }.items()):
        raise ValueError("router did not resolve the credit plan to native custodial egress")
    address = urlsplit(route.get("api_base_url", ""))
    if (address.scheme != "http" or address.hostname not in ("localhost", "127.0.0.1", "::1")
            or not address.port or address.username or address.password or address.query or address.fragment
            or address.path not in ("", "/")):
        raise ValueError("credit route requires a loopback custodial proxy")
    for key in ("deployment_id", "upstream_host"):
        value = route.get(key)
        if not isinstance(value, str) or not value or any(c.isspace() for c in value):
            raise ValueError("incomplete credit route")
    base = route["api_base_url"].rstrip("/")
    return {"model": route["deployment_id"], "url": base + "/v1/messages",
            "health_url": base + "/__proxy_health__",
            "headers": {"X-Upstream-Host": route["upstream_host"]}}


class CreditClient:
    def __init__(self, route: dict[str, Any], config: dict[str, Any], *, plan: str, provider: str,
                 source: str, family: str, timeout: int, emit: Callable[[dict[str, Any]], None]) -> None:
        self.route = route_config(route, plan, provider)
        self.source, self.family = source, family
        self.config, self.timeout, self.emit = config, timeout, emit
        # Read the proxy's existing pricing contract, not a second provider configuration.
        self.policy = json.loads(Path(config["policy_file"]).read_text())
        self.max_tokens = config["max_tokens"]
        if (type(self.max_tokens) is not int or not 1 <= self.max_tokens <= self.policy["max_output_tokens"]
                or type(self.policy["max_input_tokens"]) is not int or self.policy["max_input_tokens"] < 1):
            raise ValueError("invalid token bounds")
        self.rates = {tier: {k: Decimal(str(v)) for k, v in prices.items()}
                      for tier, prices in self.policy["prices"].items()}
        for tier in ("standard", "long"):
            for key in ("input", "output", "cache_read", "cache_write"):
                value = self.rates[tier][key]
                if not value.is_finite() or value <= 0:
                    raise ValueError("invalid credit price")

    def read(self, request: urllib.request.Request | str) -> dict[str, Any]:
        # No ambient forward proxy, redirects, retry middleware, or endpoint fallback.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open(request, timeout=self.timeout) as response:
            data = response.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("credit response too large")
        result = json.loads(data)
        if not isinstance(result, dict):
            raise ValueError("invalid credit response")
        return result

    def admitted(self, body: bytes) -> bool:
        if len(body) > 1_000_000:
            raise ValueError("credit request too large")
        input_bound = min(self.policy["max_input_tokens"], 2 * len(body) + 8192)
        input_rate = max(self.rates[t][k] for t in ("standard", "long")
                         for k in ("input", "cache_read", "cache_write"))
        output_rate = max(self.rates[t]["output"] for t in ("standard", "long"))
        bound = int((input_bound * input_rate + self.max_tokens * output_rate)
                    .to_integral_value(rounding=ROUND_CEILING))
        health = self.read(self.route["health_url"])
        state = health.get("credit_budget", {})
        enforced = state.get("reserve_microusd")
        return (health.get("credit_upstream_retry_allowed") is False and type(enforced) is int
                and enforced >= self.config["reserve_microusd"]
                and credit_allowed(state, reserve=self.config["reserve_microusd"], bound=bound))

    def send(self, messages: list[dict[str, Any]], *, run_id: str, step: str,
             tools: list[dict[str, Any]] | None = None,
             tool_choice: dict[str, Any] | None = None) -> dict[str, Any]:
        body = {"model": self.route["model"], "max_tokens": self.max_tokens,
                "messages": messages, "metadata": {"user_id": f"{self.source}:{run_id}:{step}"}}
        if tools:
            body["tools"] = tools
        if tool_choice:
            if not tools:
                raise ValueError("tool choice requires declared tools")
            body["tool_choice"] = tool_choice
        data = json.dumps(body).encode()
        if not self.admitted(data):
            raise Refusal("credit cannot cover this call and reserve")
        event: dict[str, Any] = {"call_id": uuid4().hex, "run_id": run_id,
            "source": self.source, "family": self.family, "step": step,
            "model": self.route["model"], "started_at": datetime.now(UTC).isoformat(), "status": "started"}
        self.emit(event.copy())  # Durable record is required before a physical request.
        started = time.monotonic()
        try:
            request = urllib.request.Request(self.route["url"], method="POST", data=data,
                headers={**self.route["headers"], "Content-Type": "application/json",
                         "anthropic-version": "2023-06-01", "x-api-key": "custodial-placeholder",
                         "x-llm-trace-id": event["call_id"]})
            result = self.read(request)
            if result.get("model") != self.route["model"] or not result.get("id"):
                raise Refusal("incomplete or unexpected provider receipt")
            usage = result.get("usage", {})
            counts = {k: usage.get(k, 0 if k.startswith("cache_") else None) for k in (
                "input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
            if any(type(v) is not int or v < 0 for v in counts.values()):
                raise Refusal("unknown token usage")
            total_input = sum(v for k, v in counts.items() if k != "output_tokens")
            tier = "long" if total_input > 200_000 else "standard"
            prices = self.rates[tier]
            cost = sum(counts[k] * prices[p] for k, p in {
                "input_tokens": "input", "output_tokens": "output", "cache_read_input_tokens": "cache_read",
                "cache_creation_input_tokens": "cache_write"}.items())
            event.update(status="success", usage=counts, response_id=result["id"],
                         cost_usd=float(cost / 1_000_000))
            # max_tokens is a complete, billed answer cut at the output bound: the caller decides.
            if result.get("stop_reason") not in ("end_turn", "tool_use", "max_tokens"):
                raise Refusal("incomplete provider response")
            return result
        except BaseException as exc:
            event.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            event["duration_ms"] = (time.monotonic() - started) * 1000
            self.emit(event)
