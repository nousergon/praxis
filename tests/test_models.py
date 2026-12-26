"""The model table drives every per-model decision; adding a model is a config row, not code."""
import io
import json
import sys
import urllib.error
import urllib.request
from argparse import Namespace
from email.message import Message
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any, NoReturn, Self

import pytest
from adapter_support import MET, Repository, payload
from adapter_support import repository as repository
from test_runner import MODELS, Adapters
from test_runner_ledger import READY, issue
from test_runner_ledger import ledger as ledger

from praxis.chat import MAX_BODY_BYTES, ChatClient, RequestTooLarge, answer, wire_messages
from praxis.credit_tools import draft
from praxis.ledger import Ledger
from praxis.models import canary, check, probe, table
from praxis.process import Refusal, RouteUnavailable
from praxis.run import Runner, roles, waiver

ROUTE: dict[str, Any] = {
    "kind": "api", "provider": "chat-provider", "route": "egress_proxy", "wire": "openai",
    "api_base_url": "http://127.0.0.1:8990", "deployment_id": "served-model",
    "upstream_host": "provider.invalid",
    "cache_pricing": {"cost_per_1m_input": 1.0, "cost_per_1m_output": 2.0,
                      "cost_per_1m_cache_read": 0.1},
}


def agent(reply: dict[str, Any]) -> list[str]:
    """A stand-in agent command printing one JSON result object, its prompt the last argument."""
    return [sys.executable, "-c", "import json,sys; assert sys.argv[1]; print(json.dumps("
            + repr(reply) + "))"]


@pytest.mark.parametrize("change", [
    {"family": ""}, {"transport": "carrier-pigeon"}, {"meter": None}, {"draft": ["huge"]},
    {"visibility": []}, {"prompt": "file"}, {"output": "xml"}, {"review_argv": []},
    {"decline": ["Red Line"]}, {"decline": ["red_line", "red_line"]}, {"decline": "red_line"},
    {"thinking": "low"},  # a cli row has no chat body to carry it
    {"router_key_env": {"ROUTER_KEY": "/a/path"}}, {"router_key_env": {}},
    {"meter": "prepaid"},  # only a chat call reads a refusal for payment
    {"reasoning_effort": "low"},  # replaced by `thinking`; never dropped in silence
])
def test_an_incomplete_or_unknown_model_row_refuses_the_whole_table(change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="invalid or incomplete row"):
        table({**MODELS, "codex": {**MODELS["codex"], **change}})
    with pytest.raises(ValueError, match="no model table"):
        table({})
    with pytest.raises(TypeError, match="not an object"):
        table({"codex": "not-a-dict"})


HIDDEN = ["-c", "shell_environment_policy.inherit=core"]


@pytest.mark.parametrize(("policy", "refused"), [
    ([], True),  # Codex's default policy inherits everything
    (["-c", "shell_environment_policy.inherit=all"], True),
    (["-c", "shell_environment_policy.ignore_default_excludes=false"], False),  # *KEY* is a default
    (["--config=shell_environment_policy.inherit=none"], False),
    (["-cshell_environment_policy.exclude=['router_*']"], False),  # Codex ignores case
    (["-c", 'shell_environment_policy.filters={ROUTER_KEY="exclude"}'], False),
    (["-c", "shell_environment_policy.include_only=['PATH']"], False),
    (["-c", "shell_environment_policy.exclude=['ROUTER']"], True),  # a name, not a substring
    (["-c", "shell_environment_policy.exclude=['ROUTER[_]KEY']"], True),  # `[` is a literal
    ([*HIDDEN, "-c", "shell_environment_policy.inherit=all"], True),  # the later override wins
    ([*HIDDEN, "-c=shell_environment_policy.inherit=all"], True),  # Codex reads `-c=V` as `-c V`
    ([*HIDDEN, "-c", "shell_environment_policy.set.ROUTER_KEY=x"], True),  # applied after excludes
    (["-c", "shell_environment_policy={inherit='core'}"], False),
])
def test_a_router_key_the_commands_its_model_runs_would_inherit_refuses_the_table(
        policy: list[str], refused: bool) -> None:
    for step in ("draft_argv", "review_argv"):
        row = {**MODELS["codex"], "router_key_env": {"ROUTER_KEY": "MY_CREDENTIAL"},
               "draft_argv": ["codex", "exec", *HIDDEN, "-"], "review_argv": ["codex", "exec", *HIDDEN, "-"],
               step: ["codex", "exec", *policy, "-"]}
        if refused:
            with pytest.raises(ValueError, match=rf"^model codex: router key ROUTER_KEY reaches the commands "
                                                 rf"its model runs; {step} sets no shell_environment_policy"):
                table({**MODELS, "codex": row})
        else:
            assert table({**MODELS, "codex": row})["codex"]["router_key_env"] == row["router_key_env"]


@pytest.mark.parametrize("window", ["2026-12-17T16:00:00", "next week", 1765987200])
def test_an_uncapped_window_without_an_aware_time_is_refused(window: str | int) -> None:
    with pytest.raises(ValueError, match="invalid or incomplete row"):
        table({"gemini": {**MODELS["gemini"], "uncapped_until": window}})


def test_an_uncapped_window_on_a_row_with_no_dollar_line_is_refused() -> None:
    with pytest.raises(ValueError, match="invalid or incomplete row"):
        table({"codex": {**MODELS["codex"], "uncapped_until": "2026-12-17T16:00:00+00:00"}})
    row = table({"gemini": {**MODELS["gemini"], "uncapped_until": "2026-12-17T16:00:00+00:00"}})["gemini"]
    assert row["daily_usd"] == MODELS["gemini"]["daily_usd"]  # the line that returns at the window's end


def test_a_spend_model_without_its_own_daily_line_reads_the_period_line() -> None:
    row = {key: value for key, value in MODELS["gemini"].items() if key != "daily_usd"}
    assert "daily_usd" not in table({"gemini": row})["gemini"]
    for bad in (0, -1.0, "5", None, True):
        with pytest.raises(ValueError, match="invalid or incomplete row"):
            table({"gemini": {**row, "daily_usd": bad}})


def test_a_new_agent_model_is_one_config_row(repository: Repository) -> None:
    """A result-object agent that takes its prompt as an argument reviews without new code."""
    adapter, _, _ = repository
    p = payload()
    p.update(adapter.invoke("draft", p))
    verdict = json.dumps({"head": p["head"], "verdict": "pass", "reason": "checked", "findings": [],
                          "acceptance": MET})
    adapter.models["newcomer"] = table({"newcomer": {
        "family": "another-family", "transport": "cli", "visibility": ["public"], "meter": "pace",
        "prompt": "arg", "output": "result", "review_argv": agent({
            "type": "result", "is_error": False, "result": verdict,
            "usage": {"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 2}})}})["newcomer"]
    # A public-only reviewer reads an item only when its target is listed public (publication.decide).
    adapter.config["public_repos"] = ["example/project"]
    p["specification"] = {**p["specification"], "target_repo": "example/project"}
    result = adapter.invoke("review", {**p, "reviewer": "newcomer", "draft_family": "openai"})
    assert result["family"] == "another-family" and result["verdict"] == "pass"
    assert result["usage"] == {"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 2}


def test_drafter_is_not_configured_for_this_complexity(repository: Repository) -> None:
    adapter, _, _ = repository
    p = payload()
    p["specification"]["complexity"] = "high"
    p["lane"] = "claude-api"
    with pytest.raises(Refusal, match=r"^drafter is not configured for this complexity$"):
        adapter.invoke("draft", p)


def test_chat_wire_speaks_the_messages_shape_both_ways() -> None:
    turns: list[dict[str, Any]] = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "reading"},
            {"type": "tool_use", "id": "c1", "name": "read_file", "input": {"path": "a.py"}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "x"}]},
    ]
    wire = wire_messages(turns)
    assert wire[1]["tool_calls"][0]["function"] == {"name": "read_file", "arguments": '{"path": "a.py"}'}
    assert wire[2] == {"role": "tool", "tool_call_id": "c1", "content": "x"}
    reply = answer({"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"id": "c2", "function": {"name": "run_checks", "arguments": "{}"}}]}})
    assert reply == {"stop_reason": "tool_use",
                     "content": [{"type": "tool_use", "id": "c2", "name": "run_checks", "input": {}}]}
    with pytest.raises(ValueError, match="incomplete chat response"):
        answer({"finish_reason": "content_filter", "message": {"content": "cut"}})
    with pytest.raises(ValueError, match="incomplete chat response"):
        answer({"finish_reason": "stop", "message": {"content": None}})


def test_a_chat_call_returns_the_providers_own_call_fields_on_the_next_turn() -> None:
    """2026-12-08: a provider that signs each call (a thought signature, in `extra_content`)
    refuses the next turn when the signature is not sent back with the call."""
    signed = {"id": "c3", "type": "function", "extra_content": {"google": {"thought_signature": "sig"}},
              "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}}
    reply = answer({"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [signed]}})
    assert reply["content"][0]["wire"] == {"extra_content": {"google": {"thought_signature": "sig"}}}
    wire = wire_messages([{"role": "assistant", "content": reply["content"]}])
    assert wire[0]["tool_calls"] == [signed]


def test_a_chat_call_without_an_id_is_named_by_its_position() -> None:
    reply = answer({"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"function": {"name": "run_checks", "arguments": "{}"}}]}})
    assert reply["content"][0]["id"] == "call-0"


@pytest.mark.parametrize("content", ["cut", None])
def test_draft_response_hit_the_output_token_limit_on_the_chat_wire(
    tmp_path: Path, content: str | None,
) -> None:
    """A `length` finish, with or without text, is the token bound: a certain non-draft reason,
    not an incomplete response that fails the step as a chain error."""
    reply = answer({"finish_reason": "length", "message": {"content": content}})
    assert reply["stop_reason"] == "max_tokens"

    class Api:
        def send(
            self,
            messages: list[dict[str, Any]],
            *,
            run_id: str,
            step: str,
            tools: list[dict[str, Any]] | None = None,
        ) -> dict[str, Any]:
            del messages, run_id, step, tools
            return reply

    assert draft(Api(), tmp_path, {"run_id": "r", "specification": {"files": []}}, "task",
                 checks=lambda: "", has_changes=lambda: True,
                 deadline=float("inf")) == "draft response hit the output token limit"


#: A chat reply: its choice and its usage.
Reply = tuple[dict[str, Any], dict[str, Any]]


def serve(monkeypatch: pytest.MonkeyPatch, replies: list[Reply]) -> list[dict[str, Any]]:
    """Answer each chat request with the next of `replies` (a choice and its usage); returns the
    request bodies sent."""
    sent: list[dict[str, Any]] = []

    class Response:
        def __init__(self, body: bytes) -> None:
            self.body = body

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> None:
            del exc_type, exc, tb

        def read(self, limit: int) -> bytes:
            del limit
            return self.body

    class Opener:
        @staticmethod
        def open(request: urllib.request.Request, timeout: float) -> Response:
            del timeout
            assert isinstance(request.data, bytes)
            sent.append(json.loads(request.data))
            choice, usage = replies.pop(0)
            return Response(json.dumps({"id": "r", "choices": [choice], "usage": usage}).encode())

    def build_opener(*_args: object) -> Opener:
        return Opener()

    monkeypatch.setattr("urllib.request.build_opener", build_opener)
    return sent


def write_call(call_id: str, content: str) -> dict[str, Any]:
    return {"id": call_id, "function": {
        "name": "write_file", "arguments": json.dumps({"path": "a.txt", "content": content})}}


def test_a_chat_model_drafts_through_the_shared_tool_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage: dict[str, Any] = {"prompt_tokens": 10, "completion_tokens": 5}
    replies: list[Reply] = [
        ({"finish_reason": "tool_calls",
          "message": {"content": None, "tool_calls": [write_call("w", "new")]}}, usage),
        ({"finish_reason": "stop", "message": {"content": "done"}}, usage),
    ]
    sent = serve(monkeypatch, replies)
    events: list[dict[str, Any]] = []
    client = ChatClient(ROUTE, provider="chat-provider", source="praxis-newcomer", family="another-family",
                        max_tokens=100, timeout=5, emit=events.append, left_usd=1.0)
    (tmp_path / "a.txt").write_text("old")
    assert draft(client, tmp_path, {"run_id": "r1", "specification": {"files": ["a.txt"]}}, "task",
                 checks=lambda: "", has_changes=lambda: True, deadline=float("inf")) == ""
    assert (tmp_path / "a.txt").read_text() == "new"
    tools = ["read_file", "write_file", "edit_file", "delete_file", "run_checks"]
    assert [t["function"]["name"] for t in sent[0]["tools"]] == tools
    assert sent[1]["messages"][-1] == {"role": "tool", "tool_call_id": "w", "content": "written"}
    # A model that does not think: its turn goes back with no reasoning field.
    assert "reasoning_content" not in sent[1]["messages"][1]
    finals = [e for e in events if e["status"] != "started"]
    assert {e["source"] for e in finals} == {"praxis-newcomer"}
    assert finals[0]["cost_usd"] == pytest.approx(2e-5)
    assert "reasoning_output_tokens" not in finals[0]["usage"]


def test_a_thinking_models_reasoning_is_sent_back_on_its_tool_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-26: a thinking model's `reasoning_content` was dropped, so each tool turn went back
    without it; the provider requires every earlier turn's reasoning in a tool loop, and the model
    thought from zero each turn (output tokens per turn rose about tenfold). Its thinking tokens are
    recorded on each call's receipt."""
    def thinking(reasoning: str, call: dict[str, Any]) -> Reply:
        return ({"finish_reason": "tool_calls", "message": {
            "content": None, "reasoning_content": reasoning, "tool_calls": [call]}},
            {"prompt_tokens": 10, "completion_tokens": 50,
             "completion_tokens_details": {"reasoning_tokens": 40}})
    replies: list[Reply] = [thinking("plan one", write_call("w1", "mid")),
                            thinking("plan two", write_call("w2", "new")),
                            ({"finish_reason": "stop", "message": {"content": "done"}},
                             {"prompt_tokens": 10, "completion_tokens": 5})]
    sent = serve(monkeypatch, replies)
    events: list[dict[str, Any]] = []
    client = ChatClient(ROUTE, provider="chat-provider", source="praxis-newcomer", family="another-family",
                        max_tokens=100, timeout=5, emit=events.append, left_usd=1.0)
    (tmp_path / "a.txt").write_text("old")
    assert draft(client, tmp_path, {"run_id": "r1", "specification": {"files": ["a.txt"]}}, "task",
                 checks=lambda: "", has_changes=lambda: True, deadline=float("inf")) == ""
    turns = [[m.get("reasoning_content") for m in body["messages"] if m["role"] == "assistant"]
             for body in sent]
    assert turns == [[], ["plan one"], ["plan one", "plan two"]]
    assert sent[2]["messages"][3] == {"role": "assistant", "content": None, "reasoning_content": "plan two",
                                      "tool_calls": [{**write_call("w2", "new"), "type": "function"}]}
    finals = [e for e in events if e["status"] != "started"]
    assert [e["usage"].get("reasoning_output_tokens") for e in finals] == [40, 40, None]


def test_probe_refuses_an_agent_command_not_installed(repository: Repository) -> None:
    adapter, _, _ = repository
    adapter.models["codex"]["review_argv"] = ["no-such-agent-command"]
    with pytest.raises(Refusal, match=r"^agent command not installed$"):
        adapter.invoke("probe", {"model": "codex", "run_id": "probe-1", "claim": "probe-1"})


def test_an_agent_command_gets_the_router_key_and_does_not_start_without_it(
        repository: Repository, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    values = {"ANOTHER": "invented"}
    monkeypatch.setitem(sys.modules, "krepis.router", SimpleNamespace(resolve_router_credential=values.get))
    monkeypatch.setitem(sys.modules, "krepis.edge_keys", SimpleNamespace(key_of="sk-{}".format))  # host extra
    adapter, _, _ = repository
    started = tmp_path / "started"
    adapter.models["codex"] = check("codex", {**adapter.models["codex"], "router_key_env": {
        "ROUTER_KEY": "MY_CREDENTIAL"}, "review_argv": ["codex", *HIDDEN], "draft_argv": [
        sys.executable, "-c", f"import os; open({str(started)!r}, 'w').write(os.environ['ROUTER_KEY'])",
        *HIDDEN]})
    adapter.config["router"] = {"base_url": "http://127.0.0.1:4000", "credential_secret": "ANOTHER"}
    with pytest.raises(RouteUnavailable, match=r"^no value for the router credential MY_CREDENTIAL$"):
        adapter.native_call("codex", tmp_path, "task", payload(), "draft")
    assert not started.exists()
    values["MY_CREDENTIAL"] = "invented"
    adapter.native_call("codex", tmp_path, "task", payload(), "draft")
    assert started.read_text() == "sk-invented"


def test_probe_makes_one_verdict_round_trip_only_when_asked(repository: Repository) -> None:
    adapter, _, _ = repository
    good = json.dumps({"head": "0" * 40, "verdict": "pass", "reason": "probe", "findings": []})
    adapter.models["codex"].update(prompt="arg", output="result",
                                   review_argv=agent({"type": "result", "result": good}))
    base = {"model": "codex", "run_id": "probe-1", "claim": "probe-1"}
    assert adapter.invoke("probe", base)["sent"] is False
    assert adapter.invoke("probe", {**base, "send": True})["sent"] is True
    wrong = good.replace("0" * 40, "1" * 40)
    adapter.models["codex"]["review_argv"] = agent({"type": "result", "result": wrong})
    with pytest.raises(Refusal, match=r"^probe answer was not the requested verdict$"):
        adapter.invoke("probe", {**base, "send": True})


def test_probe_reports_the_stop_and_sends_nothing_while_stopped(ledger: Ledger) -> None:
    class Probed(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "probe":
                self.effects.append(("probe", payload["send"]))
                return {"model": payload["model"], "route": "resolved", "sent": payload["send"]}
            return super().invoke(step, payload)

    adapters = Probed()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY)
    assert probe(runner, "codex", True) == {
        "model": "codex", "route": "resolved", "sent": True, "stop": "allowed", "ok": True}
    report = probe(runner, "gemini", True)
    assert report["stop"] == "no spend meter" and report["ok"] is False
    assert ("probe", False) in adapters.effects
    assert ledger.preview() == [] and "draft" not in adapters.effects


# ── each chat call admitted at its own request's bound ──
GEMINI_ROUTE: dict[str, Any] = {
    **ROUTE, "provider": "gemini",
    "cache_pricing": {"cost_per_1m_input": 1.5, "cost_per_1m_output": 9.0,
                      "cost_per_1m_cache_read": 0.15},
}


def chat_opener(
    monkeypatch: pytest.MonkeyPatch,
    sent: list[int],
    usage: dict[str, Any],
    reply: dict[str, Any] | None = None,
) -> None:
    class Response:
        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> None:
            del exc_type, exc, tb

        def read(self, limit: int) -> bytes:
            del limit
            return json.dumps({"id": "r", "usage": usage, "choices": [
                reply or {"finish_reason": "stop", "message": {"content": "{}"}}]}).encode()

    class Opener:
        @staticmethod
        def open(request: urllib.request.Request, timeout: float) -> Response:
            del timeout
            assert isinstance(request.data, bytes)
            sent.append(len(request.data))
            return Response()

    def build_opener(*_args: object) -> Opener:
        return Opener()

    monkeypatch.setattr("urllib.request.build_opener", build_opener)


def gemini(left: float | None, events: list[dict[str, Any]]) -> ChatClient:
    return ChatClient(GEMINI_ROUTE, provider="gemini", source="praxis-gemini", family="google",
                      max_tokens=8192, timeout=5, emit=events.append, left_usd=left)


def test_a_gemini_review_fits_a_32_cent_daily_line(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {"prompt_tokens": 30000, "completion_tokens": 500})
    client = gemini(0.32, events)
    prompt = "x" * 100_000  # a 100 kB review prompt
    assert client.bound_usd(100_200) < 0.32 < client.bound_usd(400_000)
    client.send([{"role": "user", "content": prompt}], run_id="r", step="review")
    assert len(sent) == 1 and client.committed_usd == pytest.approx(0.0495)


def test_an_oversized_call_is_refused_unsent_and_unrecorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """SpendLineReached: the bound does not fit the headroom, so nothing is sent or recorded."""
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {"prompt_tokens": 1, "completion_tokens": 1})
    client = gemini(0.32, events)
    with pytest.raises(ValueError, match="exceeds the admitted spend line"):
        client.send([{"role": "user", "content": "x" * 200_000}], run_id="r", step="review")
    assert sent == [] and events == [] and client.committed_usd == 0


def _refuse_chat_request(monkeypatch: pytest.MonkeyPatch, status: HTTPStatus) -> list[int]:
    sent: list[int] = []

    class Opener:
        def open(self, request: urllib.request.Request, timeout: float) -> object:
            assert isinstance(request.data, bytes)
            sent.append(len(request.data))
            raise urllib.error.HTTPError(request.full_url, status, "refused", Message(),
                                         io.BytesIO(b"provider body"))

    def build_opener(*_args: object) -> Opener:
        return Opener()

    monkeypatch.setattr("urllib.request.build_opener", build_opener)
    return sent


def test_payment_refusal_records_unknown_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    from praxis.credit import CreditClosed

    sent = _refuse_chat_request(monkeypatch, HTTPStatus.PAYMENT_REQUIRED)
    events: list[dict[str, Any]] = []
    client = gemini(0.32, events)
    with pytest.raises(CreditClosed, match="billing unknown"):
        client.send([{"role": "user", "content": "x"}], run_id="r", step="draft")
    assert events[-1]["status"] == "failed"
    assert "cost_usd" not in events[-1]
    assert len(sent) == 1 and client.committed_usd == client.bound_usd(sent[0])


def test_a_nonpayment_http_error_still_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _refuse_chat_request(monkeypatch, HTTPStatus.BAD_REQUEST)
    events: list[dict[str, Any]] = []
    client = gemini(0.32, events)
    with pytest.raises(urllib.error.HTTPError) as raised:
        client.send([{"role": "user", "content": "x"}], run_id="r", step="draft")
    assert raised.value.code == HTTPStatus.BAD_REQUEST
    assert events[-1]["status"] == "failed"


def test_calls_in_one_step_draw_down_one_headroom(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {"prompt_tokens": 60000, "completion_tokens": 8192})
    client = gemini(0.32, events)
    message: list[dict[str, Any]] = [{"role": "user", "content": "x" * 60_000}]
    client.send(message, run_id="r", step="draft")  # bound 0.177 fits; actual 0.164
    with pytest.raises(ValueError, match="exceeds the admitted spend line"):
        client.send(message, run_id="r", step="draft")  # 0.164 spent + 0.177 > 0.32
    assert len(sent) == 1


def test_draft_stopped_at_the_admitted_spend_line_is_a_reason_not_a_chain_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool loop whose next turn does not fit the step's headroom ends with a certain reason; the
    call is never sent and the step never fails as an adapter error."""
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {"prompt_tokens": 60000, "completion_tokens": 8192},
                reply={"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
                    {"id": "r", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}]}})
    (tmp_path / "a.txt").write_text("x" * 60_000)
    why = draft(gemini(0.32, events), tmp_path, {"run_id": "r", "specification": {"files": ["a.txt"]}},
                "task", checks=lambda: "", has_changes=lambda: True, deadline=float("inf"))
    assert why == "draft stopped at the admitted spend line" and len(sent) == 1


def test_draft_conversation_over_the_request_cap_is_a_reason_not_a_chain_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-09: two Gemini drafts ended as chain errors reading only "ValueError" after 24 and 112
    calls. Compaction now elides old turns; a latest exchange alone over the body cap (three whole
    reads in one turn) is refused unsent, and the draft ends with that certain reason instead."""
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    read = {"function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}
    chat_opener(monkeypatch, sent, {"prompt_tokens": 40000, "completion_tokens": 100},
                reply={"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
                    {"id": f"r{n}", **read} for n in range(3)]}})
    (tmp_path / "a.txt").write_text("x" * 140_000)
    why = draft(gemini(1000.0, events), tmp_path, {"run_id": "r", "specification": {"files": ["a.txt"]}},
                "task", checks=lambda: "", has_changes=lambda: True, deadline=float("inf"))
    assert why == "draft conversation outgrew the chat request cap" and len(sent) == 1
    with pytest.raises(RequestTooLarge):
        gemini(1000.0, events).send([{"role": "user", "content": "x" * MAX_BODY_BYTES}],
                                    run_id="r", step="draft")
    assert len(sent) == 1


def test_declared_file_over_the_tool_loops_file_cap_is_refused_before_any_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An item naming a file the tool loop can never read or write whole (2026-12-08: a 166 kB
    declared file) ends with that reason before the first call: no turn could finish it, so it
    spends nothing."""
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {"prompt_tokens": 1, "completion_tokens": 1})
    (tmp_path / "small.py").write_text("x")
    (tmp_path / "big.py").write_text("x" * 150_001)
    spec = {"files": ["small.py", "big.py"]}
    why = draft(gemini(0.32, events), tmp_path, {"run_id": "r", "specification": spec}, "task",
                checks=lambda: "", has_changes=lambda: True, deadline=float("inf"))
    assert why == "declared file over the tool loop's 150000 B file cap: big.py (150001 B)"
    assert sent == [] and events == []


def test_a_turn_that_appends_to_a_priced_request_is_bounded_by_its_prompt_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-08: a draft turn after a 140 kB file read was refused at a 32-cent line because every
    byte of the whole conversation counted a token. The prefix the provider already counted is
    bounded by its own prompt_tokens; only appended bytes count a token each."""
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {"prompt_tokens": 35000, "completion_tokens": 100})
    client = gemini(0.32, events)
    turns: list[dict[str, Any]] = [{"role": "user", "content": "x" * 140_000}]
    client.send(turns, run_id="r", step="draft")
    turns += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "y" * 1000}]
    assert client.committed_usd + client.bound_usd(sent[0] + 1000) > 0.32  # the whole-body bound refused it
    client.send(turns, run_id="r", step="draft")
    assert len(sent) == 2


def test_a_request_that_does_not_extend_the_priced_one_is_bounded_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {"prompt_tokens": 35000, "completion_tokens": 100})
    client = gemini(0.32, events)
    client.send([{"role": "user", "content": "x" * 140_000}], run_id="r", step="draft")
    with pytest.raises(ValueError, match="exceeds the admitted spend line"):
        client.send([{"role": "user", "content": "z" * 140_000}, {"role": "user", "content": "y"}],
                    run_id="r", step="draft")
    assert len(sent) == 1


def test_draft_response_hit_the_output_token_limit_on_thinking_is_capped_by_the_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-12-08: a chat draft turn ended `draft response hit the output token limit` with 327 visible
    output tokens: the provider bills thinking as output and counts it against max_tokens. A chat row's
    `thinking` level goes to the router, and the fields it returns go on every request of that row."""
    row = {**MODELS["gemini"], "thinking": "low"}
    assert table({"gemini": row})["gemini"]["thinking"] == "low"
    for bad in ("", "Low", 3):
        with pytest.raises(ValueError, match="invalid or incomplete row"):
            table({"gemini": {**row, "thinking": bad}})
    low: dict[str, Any] = {"extra_body": {"google": {"thinking_config": {"thinking_level": "low"}}}}
    routes: dict[str | None, dict[str, Any]] = {
        "low": {**GEMINI_ROUTE, "thinking": {"level": "low", "params": low}},
        None: {**GEMINI_ROUTE, "thinking": {"level": "medium", "params": {}}},
    }
    bodies: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    class Opener:
        @staticmethod
        def open(request: urllib.request.Request, timeout: float) -> NoReturn:
            del timeout
            assert isinstance(request.data, bytes)
            bodies.append(json.loads(request.data))
            raise OSError("not sent")

    def build_opener(*_args: object) -> Opener:
        return Opener()

    monkeypatch.setattr("urllib.request.build_opener", build_opener)
    for level in ("low", None):
        client = ChatClient(routes[level], provider="gemini", source="praxis-gemini", family="google",
                            max_tokens=8192, timeout=5, emit=events.append, left_usd=1.0, thinking=level)
        with pytest.raises(OSError):
            client.send([{"role": "user", "content": "hi"}], run_id="r", step="draft")
    assert bodies[0]["extra_body"] == low["extra_body"]
    assert bodies[0]["model"] == GEMINI_ROUTE["deployment_id"]
    assert "extra_body" not in bodies[1]


@pytest.mark.parametrize("route", [
    GEMINI_ROUTE,  # a router that predates thinking levels
    {**GEMINI_ROUTE, "thinking": {"level": "medium", "params": {}}},  # chose another level
    {**GEMINI_ROUTE, "thinking": {"level": "low"}},  # no fields
])
def test_router_did_not_apply_thinking_level_refuses_the_client(route: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="router did not apply thinking level 'low'"):
        ChatClient(route, provider="gemini", source="praxis-gemini", family="google",
                   max_tokens=8192, timeout=5, emit=lambda _e: None, left_usd=1.0, thinking="low")


def test_an_unpriced_call_counts_at_its_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {})
    client = gemini(1.0, events)
    with pytest.raises(ValueError, match="unknown token usage"):
        client.send([{"role": "user", "content": "hi"}], run_id="r", step="review")
    assert len(sent) == 1 and client.committed_usd == client.bound_usd(sent[0])


@pytest.mark.parametrize("left", [None, 0.0])
def test_no_admitted_headroom_sends_nothing(monkeypatch: pytest.MonkeyPatch, left: float | None) -> None:
    sent: list[int] = []
    events: list[dict[str, Any]] = []
    chat_opener(monkeypatch, sent, {"prompt_tokens": 1, "completion_tokens": 1})
    with pytest.raises(ValueError, match="exceeds the admitted spend line"):
        gemini(left, events).send([{"role": "user", "content": "hi"}], run_id="r", step="review")
    assert sent == []


def test_every_step_carries_the_admitted_headroom(ledger: Ledger) -> None:
    seen: list[tuple[str, object]] = []

    class Seen(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            seen.append((step, payload.get("spend_left_usd")))
            return super().invoke(step, payload)

    runner = Runner(ledger, Seen(), lease_seconds=60, models=MODELS, admission=READY)
    runner.spend_left = {"gemini": 0.2}
    runner.invoke("budget", {"lane": "codex", "models": ["codex"]})
    assert seen == [("budget", {"gemini": 0.2})]


# ── the canary: a family's first switch-on ──
class Canaried(Adapters):
    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if step == "probe":
            self.effects.append(("probe", payload["send"]))
            return {"model": payload["model"], "route": "resolved", "sent": payload["send"]}
        return super().invoke(step, payload)


def test_a_runner_with_an_item_claims_only_that_item(ledger: Ledger) -> None:
    ledger.admit(issue(1))
    ledger.admit(issue(2))
    runner = Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, item="example/project#2",
                    admission=READY)
    assert runner.once() == "landed"
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert ledger.get("example/project", 2)["stage"] == "landed"


def test_a_canary_sends_a_probe_then_lands_its_one_item(ledger: Ledger) -> None:
    ledger.admit(issue(1))
    ledger.admit(issue(2))
    adapters = Canaried()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, item="example/project#2",
                    admission=READY)
    report = canary(runner, "codex")
    assert (report["canary"], report["ok"], report["sent"]) == ("landed", True, True)
    assert ("probe", True) in adapters.effects and ledger.get("example/project", 1)["stage"] == "ready"


def test_a_canary_whose_probe_is_stopped_claims_nothing(ledger: Ledger) -> None:
    ledger.admit(issue(1))
    adapters = Canaried()
    runner = Runner(ledger, adapters, lease_seconds=60, models=MODELS, reviewers=["gemini"],
                    item="example/project#1", admission=READY)
    report = canary(runner, "gemini")
    assert report["canary"] == "not run: probe --send failed" and report["ok"] is False
    assert ("probe", False) in adapters.effects and "draft" not in adapters.effects
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_a_canary_takes_one_role_and_changes_no_order() -> None:
    config: dict[str, Any] = {"review": ["codex", "claude-api"]}
    args = Namespace(canary="gemini", item="example/project#1", lane=None)
    assert roles(config, MODELS, args, ["codex"]) == (["codex"], ["gemini"])
    args.canary = "claude-api"
    assert roles(config, MODELS, args, ["codex"]) == (["claude-api"], ["codex", "claude-api"])
    assert roles(config, MODELS, Namespace(canary=None, item=None, lane=None), ["codex"]) == (
        ["codex"], ["codex", "claude-api"])
    for bad in (Namespace(canary="gemini", item=None, lane=None),
                Namespace(canary="nobody", item="x#1", lane=None),
                Namespace(canary="gemini", item="x#1", lane="codex")):
        with pytest.raises(ValueError, match="a canary needs"):
            roles(config, MODELS, bad, ["codex"])


def test_a_drafting_canary_reads_the_workers_review_waiver_and_a_reviewing_one_none() -> None:
    granted: dict[str, Any] = {"active": True, "until": "2026-12-14T23:59:00+00:00"}
    config: dict[str, Any] = {"review_waiver": granted}
    assert waiver(config, MODELS, Namespace(canary=None, item=None, lane=None)) == granted
    assert waiver(config, MODELS, Namespace(canary="claude-api", item="o/r#1", lane=None)) == granted
    assert waiver(config, MODELS, Namespace(canary="gemini", item="o/r#1", lane=None)) is None
    assert waiver({}, MODELS, Namespace(canary="claude-api", item="o/r#1", lane=None)) is None
