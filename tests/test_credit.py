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
