"""The credit client is a thin caller of the router: it records the call and maps the router's answer.

Request shaping, the credit health gate, refusal naming, receipt checks and cost are the router's
(krepis credit_messages, with its own offline replay suite); here the router is a recorded fake.
"""
import json
from typing import Any

import pytest

from praxis.credit import CreditClient
from praxis.process import CommandFailed, Refusal, RouteUnavailable, runner_fault

ANSWER: dict[str, Any] = {
    "id": "msg-test", "model": "claude-sonnet-4-6", "stop_reason": "end_turn",
    "content": [{"type": "text", "text": "OK"}], "cost_usd": 0.000075,
    "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 0,
              "cache_creation_input_tokens": 0},
}


def client(
    *answers: dict[str, Any] | tuple[int, str], **bounds: int
) -> tuple[CreditClient, list[tuple[list[str], dict[str, Any] | None]], list[dict[str, Any]]]:
    """A credit client whose router replays `answers`: a dict is printed (exit 0), a
    `(code, stdout)` pair is a router exit."""
    calls: list[tuple[list[str], dict[str, Any] | None]] = []
    events: list[dict[str, Any]] = []
    replies: list[dict[str, Any] | tuple[int, str]] = list(answers)

    def router(args: list[str], text: str = "") -> str:
        calls.append((args, json.loads(text) if text else None))
        reply = replies.pop(0)
        if isinstance(reply, tuple):
            failed = CommandFailed("python", reply[0], "")
            failed.output = reply[1]
            raise failed
        return json.dumps(reply)
    api = CreditClient(router, {"reserve_microusd": 2000, "max_tokens": 1000, **bounds}, plan="claude-api",
                       source="praxis-claude-api", family="anthropic", timeout=10, emit=events.append)
    return api, calls, events


def test_a_call_hands_the_router_the_plan_bounds_and_attribution_and_records_the_answer() -> None:
    api, calls, events = client(ANSWER)
    tools: list[dict[str, Any]] = [{"name": "read_file", "description": "d", "input_schema": {}}]
    assert api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft", tools=tools) == ANSWER
    args, request = calls[0]
    assert request is not None
    assert args == ["messages", "claude-api", "--reserve-microusd", "2000", "--timeout", "10"]
    assert request["max_tokens"] == 1000 and request["tools"] == tools
    assert request["user_id"] == "praxis-claude-api:run:draft"
    assert request["trace_id"] == events[0]["call_id"]
    assert events[0]["status"] == "started"
    assert events[-1] | {"duration_ms": 0} == events[0] | {
        "status": "success", "usage": ANSWER["usage"], "response_id": "msg-test",
        "model": "claude-sonnet-4-6", "cost_usd": 0.000075, "duration_ms": 0}


def test_a_router_refusal_is_a_named_refusal_the_needs_fix_reason_can_carry() -> None:
    api, _, events = client((3, json.dumps({"refused": "credit is closed or at its reserve; nothing sent"})))
    with pytest.raises(Refusal, match=r"^credit is closed or at its reserve; nothing sent$"):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert events[-1]["status"] == "failed" and events[-1]["error_type"] == "CreditClosed"


@pytest.mark.parametrize("refused", [
    "HTTP 503: credit call failed; outcome reconciled by the proxy ledger",
    "HTTP 429: credit call failed; outcome reconciled by the proxy ledger",
    "HTTP 502: credit proxy could not reach the provider"])
def test_a_provider_server_error_or_rate_limit_through_the_router_is_a_runner_fault(refused: str) -> None:
    """The credit lane's twin of a chat route's 5xx: the router names the proxy's status, and a
    provider's server error or rate limit is the runner's, never a refusal a needs_fix carries."""
    api, _, _ = client((3, json.dumps({"refused": refused})))
    with pytest.raises(RouteUnavailable, match=f"^model route unavailable: {refused}$") as raised:
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert runner_fault(raised.value)
    api, _, _ = client((3, json.dumps({"refused": "HTTP 503: credit proxy DLP blocked the request"})))
    with pytest.raises(Refusal) as blocked:
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert not runner_fault(blocked.value)


@pytest.mark.parametrize("code,stdout", [(2, ""), (1, "Traceback"), (3, "not json"), (3, "{}")])
def test_any_other_router_failure_is_not_a_refusal(code: int, stdout: str) -> None:
    api, _, _ = client((code, stdout))
    with pytest.raises((CommandFailed, ValueError)):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")


def test_admission_is_the_routers_own_check_and_sends_nothing() -> None:
    api, calls, _ = client({"open": True}, (3, json.dumps({"refused": "credit is closed"})))
    assert api.admitted() is True
    assert api.admitted() is False
    check = ["messages", "claude-api", "--reserve-microusd", "2000", "--timeout", "10", "--check"]
    assert calls[0] == (check, None)


@pytest.mark.parametrize("config", [{"reserve_microusd": 0, "max_tokens": 1000},
                                    {"reserve_microusd": 2000, "max_tokens": "1000"}])
def test_invalid_bounds_refuse_at_construction(config: dict[str, int | str]) -> None:
    with pytest.raises(ValueError):
        CreditClient(lambda args, text="": "", config, plan="p", source="s", family="f",
                     timeout=1, emit=lambda event: None)


@pytest.mark.parametrize("refused", ["credit is closed or at its reserve; nothing sent",
                                     "HTTP 502: credit proxy refused admission; no upstream request sent"])
def test_a_refusal_before_anything_was_sent_is_credit_closed(refused: str) -> None:
    from praxis.credit import CreditClosed
    api, _, _ = client((3, json.dumps({"refused": refused})))
    with pytest.raises(CreditClosed, match=refused):
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    # A refusal after the provider answered (billed) is a plain refusal, never a budget stop.
    api, _, _ = client((3, json.dumps({"refused": "incomplete or unexpected provider receipt"})))
    with pytest.raises(Refusal) as raised:
        api.send([{"role": "user", "content": "hello"}], run_id="run", step="draft")
    assert not isinstance(raised.value, CreditClosed)


def test_read_rejects_non_object_json_with_type_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import urllib.request

    from praxis.credit import read

    class Opener:
        def open(self, request: urllib.request.Request | str, timeout: int) -> io.BytesIO:
            return io.BytesIO(b"[]")

    def build_opener(*handlers: object) -> Opener:
        return Opener()

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    with pytest.raises(TypeError, match="invalid response"):
        read("http://127.0.0.1:1/test", timeout=1)



def test_a_model_call_that_drips_keep_alive_bytes_is_cut_at_its_deadline() -> None:
    """2026-12-21: a socket timeout restarts on every byte, so a provider sending keep-alive bytes
    held a draft's model call past the step deadline. The whole call is now bounded."""
    import socket
    import threading
    import time

    from praxis.credit import read

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    stop = threading.Event()

    def drip() -> None:
        conn, _ = server.accept()
        conn.recv(65536)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n")
        with conn:
            # Ten seconds at most, so an unbounded read fails this test instead of hanging it.
            for _ in range(100):
                if stop.wait(0.1):
                    return
                conn.sendall(b"\n")
            conn.sendall(b"{}")

    threading.Thread(target=drip, daemon=True).start()
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        read(f"http://127.0.0.1:{server.getsockname()[1]}/", timeout=1.0)
    stop.set()
    server.close()
    assert time.monotonic() - started < 2


class FakeTime:
    """An injected clock that only the injected sleep advances."""

    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_a_router_restart_mid_draft_is_retried_not_a_setup_hold() -> None:
    """2026-12-25: a router restart refused connections for about 35 s, and a draft whose model call
    met one ended as a setup hold. A refused connection sent nothing, so the read retries it with
    backoff until the route listens again."""
    import http.server
    import socket
    import threading

    from praxis.credit import read

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()  # Nothing listens: connections are refused, as during the restart.

    class Answer(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    servers: list[http.server.HTTPServer] = []
    fake = FakeTime()

    def sleep(seconds: float) -> None:
        fake.sleep(seconds)
        if len(fake.slept) == 3:  # The router is back after the third wait.
            server = http.server.HTTPServer(("127.0.0.1", port), Answer)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            servers.append(server)

    episodes: list[tuple[int, float, str]] = []
    try:
        result = read(f"http://127.0.0.1:{port}/", timeout=600, sleep=sleep, clock=fake.clock,
                      retried=lambda n, s, o: episodes.append((n, s, o)))
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    assert result == {"ok": True}
    assert [(n, o) for n, _, o in episodes] == [(3, "answered")]
    assert all(0 <= s <= 8.0 for s in fake.slept)


@pytest.mark.parametrize("timeout", [600.0, 10.0])
def test_a_refusal_outlasting_the_retry_window_is_still_route_unavailable(
    monkeypatch: pytest.MonkeyPatch, timeout: float,
) -> None:
    """Retries stop within `ROUTE_RETRY_WINDOW` and never past the caller's timeout; the refusal
    then raises exactly as an unretried one did."""
    import urllib.error
    import urllib.request

    from praxis.credit import ROUTE_RETRY_WINDOW, read
    from praxis.process import RouteUnavailable

    attempts: list[object] = []

    class Opener:
        def open(self, request: urllib.request.Request | str, timeout: float) -> None:
            attempts.append(request)
            raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    def build_opener(*handlers: object) -> Opener:
        return Opener()

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    fake = FakeTime()
    episodes: list[tuple[int, float, str]] = []
    with pytest.raises(RouteUnavailable) as raised:
        read("http://127.0.0.1:1/", timeout=timeout, sleep=fake.sleep, clock=fake.clock,
             retried=lambda n, s, o: episodes.append((n, s, o)))
    assert type(raised.value) is RouteUnavailable
    assert str(raised.value) == "model route unreachable: ConnectionRefusedError"
    assert len(attempts) > 2 and fake.now < min(ROUTE_RETRY_WINDOW, timeout)
    assert [(n, o) for n, _, o in episodes] == [(len(attempts) - 1, "refused")]


@pytest.mark.parametrize("failure", ["reset", "timeout", "http"])
def test_a_reset_a_timeout_or_an_http_answer_is_never_retried(
    monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Only a refusal certifies nothing was sent: any other failure may have reached the route."""
    import io
    import urllib.error
    import urllib.request
    from email.message import Message

    from praxis.credit import read
    from praxis.process import RouteUnavailable

    errors: dict[str, BaseException] = {
        "reset": urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer")),
        "timeout": urllib.error.URLError(TimeoutError("timed out")),
        "http": urllib.error.HTTPError("http://127.0.0.1:1/", 503, "down", Message(), io.BytesIO(b"")),
    }
    attempts: list[object] = []

    class Opener:
        def open(self, request: urllib.request.Request | str, timeout: float) -> None:
            attempts.append(request)
            raise errors[failure]

    def build_opener(*handlers: object) -> Opener:
        return Opener()

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    fake = FakeTime()
    with pytest.raises((urllib.error.URLError, OSError, RouteUnavailable)):
        read("http://127.0.0.1:1/", timeout=600, sleep=fake.sleep, clock=fake.clock)
    assert len(attempts) == 1 and fake.slept == []
