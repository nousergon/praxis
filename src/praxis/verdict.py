"""Reviewer answers: the forced verdict tool, each transport's envelope, and the verdict contract
every answer must be whole."""
from __future__ import annotations

import json
from typing import Any, Literal, assert_never

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from praxis.models import Transport
from praxis.process import failure_tail
from praxis.records import (
    OWN_CODE_REFUSALS,
    REVIEW_VERDICT_SCHEMA,
    Refused,
    VerdictRefusal,
    json_lines,
    refusal,
)

OutputForm = Literal["events", "result"]
#: A Messages-wire reviewer answers through this forced tool, so its verdict arrives as
#: schema-shaped JSON rather than free text. Its input schema is the findings contract's answer
#: schema itself (`records.REVIEW_VERDICT_SCHEMA`): one home for the shape.
VERDICT_TOOL: dict[str, Any] = {
    "name": "verdict",
    "description": "Record the review verdict for the exact head under review.",
    "input_schema": REVIEW_VERDICT_SCHEMA,
}


#: Transport envelopes are read through these typed shapes, never by key lookups on loose JSON, so a
#: malformed envelope is always a ValidationError (a ValueError) and never a KeyError or TypeError.
_ENVELOPE = ConfigDict(strict=True)


class _Item(BaseModel):
    model_config = _ENVELOPE
    type: str = ""
    text: str | None = None


class _Denial(BaseModel):
    model_config = _ENVELOPE
    tool_name: str | None = None


class CliRow(BaseModel):
    """One JSON document an agent CLI writes: a whole `result` object (`--output-format json`), or
    one line of an `events` stream (codex exec `--json`, JSON Lines). Only the fields Praxis reads
    are declared; each is typed, so a row of the wrong shape is a ValidationError."""
    model_config = _ENVELOPE
    type: str = ""
    item: _Item | None = None
    usage: dict[str, object] | None = None
    subtype: str | None = None
    is_error: bool | None = None
    num_turns: int | None = None
    result: str | None = None
    permission_denials: list[_Denial] | None = None


CLI_ROW: TypeAdapter[CliRow] = TypeAdapter(CliRow)


def cli_rows(output: str, form: OutputForm) -> list[CliRow]:
    """The one reader of an agent CLI's stdout, by its declared form: `result` is one JSON document
    (the whole output); `events` is JSON Lines, where every line is a whole document
    (`records.json_lines`). Any row outside the `CliRow` contract makes the output malformed."""
    match form:
        case "result":
            return [CliRow.model_validate_json(output)]
        case "events":
            return json_lines(CLI_ROW, output)
        case _:
            assert_never(form)


class _Block(BaseModel):
    model_config = _ENVELOPE
    type: str
    text: str | None = None
    name: str | None = None
    input: dict[str, object] | None = None


class _Reply(BaseModel):
    """A chat or credit client's reply: its content blocks."""
    model_config = _ENVELOPE
    content: list[_Block]



def verdict_refusal(error: ValidationError) -> Refused:
    """Report the model's validation error by code, with masked detail."""
    kind = error.errors(include_input=False)[0]["type"]
    own: list[VerdictRefusal] = [code for code in OWN_CODE_REFUSALS if code == kind]
    code: VerdictRefusal = own[0] if own else "contract_refused"
    return Refused(code=code, detail=failure_tail("review verdict refused: " + refusal(error)))


def cli_text(output: str, form: OutputForm) -> str:
    """An agent command's final answer (`cli_rows`): the last agent message of a completed event
    stream, or the `result` of a result object. Anything incomplete or malformed is a ValueError."""
    rows = cli_rows(output, form)
    match form:
        case "result":
            answer = rows[0].result
            if rows[0].is_error or answer is None:
                raise ValueError("incomplete agent result")
            return answer
        case "events":
            messages = [r.item.text for r in rows if r.type == "item.completed"
                        and r.item is not None and r.item.type == "agent_message"]
            if not messages or not any(r.type == "turn.completed" for r in rows):
                raise ValueError("incomplete agent review")
            if messages[-1] is None:
                raise ValueError("agent message without text")
            return messages[-1]
        case _:
            assert_never(form)


def verdict_call(calls: list[_Block]) -> str:
    """The input of the one verdict call. The client hands it decoded; it is read back as the JSON it
    came as."""
    inputs = [call.input for call in calls if call.name == VERDICT_TOOL["name"]]
    if len(inputs) != 1 or inputs[0] is None:
        raise ValueError("review returned no single verdict call")
    return json.dumps(inputs[0])


def envelope(transport: Transport, reply: object, form: OutputForm) -> str:
    """A reviewer reply's answer text, read from its transport's envelope: a CLI's final message, a
    chat reply's forced verdict call or else its text, or the one forced verdict call's input as JSON.
    A malformed envelope is a ValueError."""
    match transport:
        case "cli":
            if not isinstance(reply, str):
                raise TypeError("a CLI reply is its output text")
            return cli_text(reply, form)
        case "chat":
            blocks = _Reply.model_validate(reply).content
            if calls := [b for b in blocks if b.type == "tool_use"]:
                return verdict_call(calls)
            texts = [b.text for b in blocks if b.type == "text"]
            if None in texts:
                raise ValueError("text block without text")
            return "".join(t for t in texts if t is not None)
        case "credit":
            return verdict_call([b for b in _Reply.model_validate(reply).content if b.type == "tool_use"])
        case _:
            assert_never(transport)
