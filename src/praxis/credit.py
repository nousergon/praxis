"""The credit drafter's client: a thin caller of the router. Loopback helpers shared with chat."""
from __future__ import annotations

import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from email.message import Message
from typing import IO, Any, TypeGuard
from urllib.parse import urlsplit

from praxis.process import CommandFailed, Refusal, RouteUnavailable, provider_unavailable
from praxis.telemetry import receipt


def _is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: urllib.request.Request, fp: IO[bytes], code: int, msg: str,
                         headers: Message, newurl: str) -> None:
        raise urllib.error.HTTPError(req.full_url, code, "credit redirects refused", headers, fp)


def loopback(route: dict[str, Any], expected: dict[str, str]) -> str:
    """A router-resolved route's base address: only a direct loopback egress route that matches
    `expected` and names its deployment and upstream host, never an arbitrary API URL."""
    raw_url = route.get("api_base_url", "")
    address = urlsplit(raw_url) if isinstance(raw_url, str) else None
    if (address is None
            or any(route.get(k) != v for k, v in {"kind": "api", "route": "egress_proxy", **expected}.items())
            or address.scheme != "http" or address.hostname not in ("localhost", "127.0.0.1", "::1")
            or not address.port or address.username or address.password or address.query
            or address.fragment or address.path not in ("", "/")
            or any(not isinstance(route.get(k), str) or not route[k] or any(c.isspace() for c in route[k])
                   for k in ("deployment_id", "upstream_host"))):
        raise RouteUnavailable("router did not resolve a direct loopback egress route")
    return str(raw_url).rstrip("/")


#: How long a refused connection to the model route is retried before the call is the runner's
#: (`RouteUnavailable`): a router restart refuses connections for about 35 s, and a refusal
#: certifies that nothing reached it. Bounded below by the caller's own timeout.
ROUTE_RETRY_WINDOW = 120.0
#: Capped exponential backoff with full jitter (AWS Architecture Blog, "Exponential Backoff and
#: Jitter"): the n-th wait is uniform in [0, min(CAP, BASE * 2**n)] seconds.
ROUTE_RETRY_BASE, ROUTE_RETRY_CAP = 0.5, 8.0


class _Refused(RouteUnavailable):
    """The route refused the connection: no byte of the request was sent, so retrying is safe."""


def read(request: urllib.request.Request | str, timeout: float, *,
         retried: Callable[[int, float, str], None] | None = None,
         sleep: Callable[[float], None] = time.sleep,
         clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """One bounded JSON object, with no ambient forward proxy, redirects or endpoint fallback.
    `timeout` bounds the whole call, retries included, not each socket read: a socket timeout
    restarts on every byte, so a server that drips keep-alive bytes held a call past the draft
    deadline. Each attempt runs on a daemon thread; one still running when `timeout` is spent is
    abandoned, with its connection, and raises TimeoutError (its cost is charged at its bound by
    the caller).

    The one retry: a connection the route refused (`ConnectionRefusedError` at connect, so nothing
    was sent), with capped, fully jittered exponential backoff, while the next attempt would start
    within `ROUTE_RETRY_WINDOW` and the caller's `timeout`. A reset, a timeout or any HTTP answer is
    never retried: the request may have reached the route. Past the window the refusal raises as
    `RouteUnavailable`. `retried(retries, seconds, outcome)` is called once for an episode that
    retried, with its outcome `answered`, `refused` or the class of the error that ended it."""
    started = clock()
    window = started + min(ROUTE_RETRY_WINDOW, timeout)
    retries, outcome = 0, "answered"
    try:
        while True:
            try:
                return _attempt(request, max(0.0, started + timeout - clock()))
            except _Refused as exc:
                wait = random.uniform(0, min(ROUTE_RETRY_CAP, ROUTE_RETRY_BASE * 2 ** retries))
                if clock() + wait >= window:
                    outcome = "refused"
                    raise RouteUnavailable(str(exc)) from None
            sleep(wait)
            retries += 1
    except BaseException as exc:
        if outcome != "refused":
            outcome = type(exc).__name__
        raise
    finally:
        if retries and retried is not None:
            retried(retries, clock() - started, outcome)


def _attempt(request: urllib.request.Request | str, timeout: float) -> dict[str, Any]:
    """One `_read`, abandoned at `timeout` (see `read`)."""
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
        # route) is the runner's, never the item's (`process.runner_fault`): the egress proxy stopped
        # between the route's resolution and this call. A timeout stays the caller's deadline. Named
        # by the socket error's class alone, never the address.
        cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        if isinstance(cause, ConnectionRefusedError):  # Refused at connect: nothing was sent.
            raise _Refused(f"model route unreachable: {type(cause).__name__}") from None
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


#: The router's refusals that certify no request reached the provider: the credit route was
#: closed, or below the reserve a call needs, when the call was asked for.
UNSENT = ("nothing sent", "no upstream request sent")


#: The router names a proxy's HTTP answer by its status first (`HTTP <status>: <reason>`); a server
#: error or rate limit there is the provider's, never the draft's (`process.provider_unavailable`),
#: except the proxy's own DLP block, which is the request's content.
PROXY_STATUS = re.compile(r"HTTP ([0-9]{3}): ")
DLP_BLOCKED = "DLP blocked"


class CreditClosed(Refusal):
    """The route refused before sending a call, or the provider answered HTTP 402 Payment Required.
    A draft returns to ready and the lane idles. A provider refusal leaves billing unknown."""


class PaymentRefused(CreditClosed):
    """The provider itself refused a call for payment. Nothing else says when the balance is topped
    up, so admission rests the lane on its receipt (`Ledger.payment_refused`). A plain `CreditClosed`
    never does: its proxy answers for the lane at every pass."""


class CreditClient:
    """A thin caller of the router's credit Messages call (`krepis.router messages`).

    The router resolves the plan, shapes the request to the custodial proxy's funded fields,
    gates it on the proxy's credit health, makes one attempt, names the proxy's refusals and
    prices the answer. This class only records the call and maps the router's answer: a
    certain refusal (router exit 3) is a `Refusal` a needs_fix can carry; anything else raises.
    """

    def __init__(self, call: Callable[[list[str], str], str], config: dict[str, Any], *, plan: str,
                 source: str, family: str, timeout: int, emit: Callable[[dict[str, Any]], None]) -> None:
        self.call, self.plan, self.source, self.family = call, plan, source, family
        self.timeout, self.emit = timeout, emit
        self.max_tokens, self.reserve = config["max_tokens"], config["reserve_microusd"]
        if any(type(v) is not int or v < 1 for v in (self.max_tokens, self.reserve)):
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
            if any(m in refused for m in UNSENT):
                raise CreditClosed(refused) from None
            status = PROXY_STATUS.match(refused)
            if status and provider_unavailable(int(status[1])) and DLP_BLOCKED not in refused:
                raise RouteUnavailable(f"model route unavailable: {refused}") from None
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
        with receipt(self.emit, run_id=run_id, source=self.source, family=self.family, step=step,
                     model=self.plan) as event:  # Durable record before a physical request.
            answer = self.router(request={
                "messages": messages, "max_tokens": self.max_tokens,
                "tools": tools, "tool_choice": tool_choice,
                "user_id": f"{self.source}:{run_id}:{step}", "trace_id": event["call_id"]})
            event.update(status="success", usage=answer["usage"], response_id=answer["id"],
                         model=answer["model"], cost_usd=answer["cost_usd"])
            return answer
