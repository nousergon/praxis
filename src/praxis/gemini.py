"""Router-resolved Gemini reviewer; no provider address, key or price is configured here."""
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

SOURCE = "praxis-gemini"
FAMILY = "google"
# Review prompts are bounded by the adapter's diff limit; anything larger is refused unsent.
MAX_BODY_BYTES = 400_000


def route_config(route: dict[str, Any]) -> dict[str, Any]:
    """Accept only a direct loopback egress route for a Gemini model with registry prices."""
    if any(route.get(k) != v for k, v in {
        "kind": "api", "provider": "gemini", "route": "egress_proxy", "wire": "openai",
    }.items()):
        raise ValueError("router did not resolve a direct Gemini egress route")
    address = urlsplit(route.get("api_base_url", ""))
    if (address.scheme != "http" or address.hostname not in ("localhost", "127.0.0.1", "::1")
            or not address.port or address.username or address.password or address.query
            or address.fragment or address.path not in ("", "/")):
        raise ValueError("Gemini route requires a loopback egress proxy")
    for key in ("deployment_id", "upstream_host"):
        value = route.get(key)
        if not isinstance(value, str) or not value or any(c.isspace() for c in value):
            raise ValueError("incomplete Gemini route")
    pricing = route.get("cache_pricing") or {}
    rates = {}
    for name, key in (("input", "cost_per_1m_input"), ("output", "cost_per_1m_output"),
                      ("cache_read", "cost_per_1m_cache_read")):
        value = pricing.get(key)
        if type(value) not in (int, float) or value <= 0:
            raise ValueError("Gemini route carries no complete registry price")
        rates[name] = Decimal(str(value))
    return {"model": route["deployment_id"], "rates": rates,
            "url": route["api_base_url"].rstrip("/") + "/chat/completions",
            "headers": {"X-Upstream-Host": route["upstream_host"]}}


class GeminiClient:
    def __init__(self, route: dict[str, Any], *, max_tokens: int, timeout: int,
                 emit: Callable[[dict[str, Any]], None]) -> None:
        self.route = route_config(route)
        if type(max_tokens) is not int or not 1 <= max_tokens <= 65536:
            raise ValueError("invalid Gemini token bound")
        self.max_tokens, self.timeout, self.emit = max_tokens, timeout, emit

    def bound_usd(self, body_bytes: int = MAX_BODY_BYTES) -> float:
        """The most one call can cost: every byte a token, plus the output bound."""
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

    def send(self, prompt: str, *, run_id: str, step: str) -> dict[str, Any]:
        data = json.dumps({"model": self.route["model"], "max_tokens": self.max_tokens,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        if len(data) > MAX_BODY_BYTES:
            raise ValueError("Gemini request too large")
        event: dict[str, Any] = {"call_id": uuid4().hex, "run_id": run_id, "source": SOURCE,
            "family": FAMILY, "step": step, "model": self.route["model"],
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
                raise ValueError("Gemini response too large")
            result = json.loads(raw)
            usage = result.get("usage") or {}
            cost = self.cost(usage)
            event.update(usage={"input_tokens": usage["prompt_tokens"],
                                "output_tokens": usage["completion_tokens"],
                                "cache_read_input_tokens": (usage.get("prompt_tokens_details") or {})
                                .get("cached_tokens", 0)},
                         cost_usd=cost, response_id=result.get("id"))
            choices = result.get("choices") or []
            if (len(choices) != 1 or choices[0].get("finish_reason") != "stop"
                    or not isinstance(choices[0].get("message", {}).get("content"), str)):
                raise ValueError("incomplete Gemini response")
            event["status"] = "success"
            return {"text": choices[0]["message"]["content"], "usage": event["usage"],
                    "model": self.route["model"], "cost_usd": cost}
        except BaseException as exc:
            event.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            event["duration_ms"] = (time.monotonic() - started) * 1000
            self.emit(event)
