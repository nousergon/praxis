"""Reviewer answers: the forced verdict tool, each transport's envelope, and the verdict contract
every answer must be whole."""
from __future__ import annotations

import json
from typing import Any, Literal, assert_never

from pydantic import BaseModel, ConfigDict, ValidationError

from praxis.models import Transport
from praxis.records import REVIEW_VERDICT_SCHEMA, ReviewVerdict, refusal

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


class _Event(BaseModel):
    """One line of an `events` (codex exec `--json`) stream."""
    model_config = _ENVELOPE
    type: str
    item: _Item | None = None


class _Result(BaseModel):
    """A `result` (single JSON result object) CLI's output."""
    model_config = _ENVELOPE
    result: str
    is_error: bool = False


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



def review_verdict(text: str) -> ReviewVerdict:
    """A reviewer's whole answer as the findings contract, parsed only by `model_validate_json`.
    An answer that is anything else, a verdict wrapped in a fence or prose among them, is a
    ValueError naming each failed field: nothing is searched for inside it."""
    try:
        return ReviewVerdict.model_validate_json(text)
    except ValidationError as error:
        raise ValueError("review verdict refused: " + refusal(error)) from None


def cli_text(output: str, form: OutputForm) -> str:
    """An agent command's final answer: the last agent message of a completed event stream,
    or the `result` of a single JSON result object. Anything incomplete or malformed is a ValueError."""
    match form:
        case "result":
            result = _Result.model_validate_json(output)
            if result.is_error:
                raise ValueError("incomplete agent result")
            return result.result
        case "events":
            events = [_Event.model_validate_json(line) for line in output.splitlines()]
            messages = [e.item.text for e in events if e.type == "item.completed"
                        and e.item is not None and e.item.type == "agent_message"]
            if not messages or not any(e.type == "turn.completed" for e in events):
                raise ValueError("incomplete agent review")
            if messages[-1] is None:
                raise ValueError("agent message without text")
            return messages[-1]
        case _:
            assert_never(form)


def envelope(transport: Transport, reply: object, form: OutputForm) -> str:
    """A reviewer reply's answer text, read from its transport's envelope: a CLI's final message, a
    chat reply's text, or the one forced verdict call's input as JSON. A malformed envelope is a
    ValueError."""
    match transport:
        case "cli":
            if not isinstance(reply, str):
                raise TypeError("a CLI reply is its output text")
            return cli_text(reply, form)
        case "chat":
            blocks = _Reply.model_validate(reply).content
            texts = [b.text for b in blocks if b.type == "text"]
            if None in texts:
                raise ValueError("text block without text")
            return "".join(t for t in texts if t is not None)
        case "credit":
            calls = [b.input for b in _Reply.model_validate(reply).content
                     if b.type == "tool_use" and b.name == VERDICT_TOOL["name"]]
            if len(calls) != 1 or calls[0] is None:
                raise ValueError("review returned no single verdict call")
            # The client hands the tool input decoded; it is read back as the JSON it came as.
            return json.dumps(calls[0])
        case _:
            assert_never(transport)
