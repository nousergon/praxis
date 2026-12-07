"""The credit drafter's client: a thin caller of the router. Loopback helpers shared with chat."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from email.message import Message
from typing import Any, BinaryIO
from urllib.parse import urlsplit

from praxis.process import CommandFailed, Refusal
from praxis.telemetry import receipt


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: BinaryIO, code: int, msg: str,
                         headers: Message, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, "credit redirects refused", headers, fp)


def loopback(route: dict[str, Any], expected: dict[str, str]) -> str:
    """A router-resolved route's base address: only a direct loopback egress route that matches
    `expected` and names its deployment and upstream host, never an arbitrary API URL."""
    address = urlsplit(route.get("api_base_url", ""))
    if (any(route.get(k) != v for k, v in {"kind": "api", "route": "egress_proxy", **expected}.items())
            or address.scheme != "http" or address.hostname not in ("localhost", "127.0.0.1", "::1")
            or not address.port or address.username or address.password or address.query
            or address.fragment or address.path not in ("", "/")
            or any(not isinstance(route.get(k), str) or not route[k] or any(c.isspace() for c in route[k])
                   for k in ("deployment_id", "upstream_host"))):
        raise ValueError("router did not resolve a direct loopback egress route")
    return route["api_base_url"].rstrip("/")


def read(request: urllib.request.Request | str, timeout: int) -> dict[str, Any]:
    """One bounded JSON object, with no ambient forward proxy, redirects, retry middleware or
    endpoint fallback."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        data = response.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError("response too large")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("invalid response")
    return result


class CreditClient:
    """A thin caller of the router's credit Messages call (`krepis.router messages`).

    The router resolves the plan, shapes the request to the custodial proxy's funded fields,
    gates it on the proxy's credit health, makes one attempt, names the proxy's refusals and
    prices the answer. This class only records the call and maps the router's answer: a
    certain refusal (router exit 3) is a `Refusal` a needs_fix can carry; anything else raises.
    An optional `run_usd` is a hard cap on this client's calls together: each is sent with what is
    left as `--max-usd`, so the router refuses any call whose worst case could pass it.
    """

    def __init__(self, call: Callable[[list[str], str], str], config: dict[str, Any], *, plan: str,
                 source: str, family: str, timeout: int, emit: Callable[[dict[str, Any]], None]) -> None:
        self.call, self.plan, self.source, self.family = call, plan, source, family
        self.timeout, self.emit = timeout, emit
        self.max_tokens, self.reserve = config["max_tokens"], config["reserve_microusd"]
        self.run_usd, self.spent = config.get("run_usd"), 0.0
        if any(type(v) is not int or v < 1 for v in (self.max_tokens, self.reserve)) or not (
                self.run_usd is None or type(self.run_usd) in (int, float) and self.run_usd > 0):
            raise ValueError("invalid credit bounds")

    def router(self, *extra: str, request: dict[str, Any] | None = None) -> dict[str, Any]:
        argv = ["messages", self.plan, "--reserve-microusd", str(self.reserve),
                "--timeout", str(self.timeout)]
        try:
            return json.loads(self.call([*argv, *extra], json.dumps(request) if request else ""))
        except CommandFailed as exc:
            refused = json.loads(exc.output or "{}").get("refused") if exc.returncode == 3 else None
            if not isinstance(refused, str):
                raise
            raise Refusal(refused) from None

    def admitted(self) -> bool:
        """The router's own answer: the credit route is open above the reserve (nothing is sent)."""
        try:
            return self.router("--check") == {"open": True}
        except Refusal:
            return False

    def send(self, messages: list[dict[str, Any]], *, run_id: str, step: str,
             tools: list[dict[str, Any]] | None = None,
             tool_choice: dict[str, Any] | None = None) -> dict[str, Any]:
        cap = () if self.run_usd is None else ("--max-usd", f"{max(self.run_usd - self.spent, 0):.6f}")
        with receipt(self.emit, run_id=run_id, source=self.source, family=self.family, step=step,
                     model=self.plan) as event:  # Durable record before a physical request.
            answer = self.router(*cap, request={
                "messages": messages, "max_tokens": self.max_tokens,
                "tools": tools, "tool_choice": tool_choice,
                "user_id": f"{self.source}:{run_id}:{step}", "trace_id": event["call_id"]})
            event.update(status="success", usage=answer["usage"], response_id=answer["id"],
                         model=answer["model"], cost_usd=answer["cost_usd"])
            # An unpriced answer spends the whole cap: nothing after it can be bounded.
            cost = answer["cost_usd"]
            self.spent = (self.run_usd or 0.0) if cost is None else self.spent + cost
            return answer
