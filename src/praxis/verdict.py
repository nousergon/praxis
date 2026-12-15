"""Reviewer answers: the forced verdict tool, and the one verdict object in a text answer."""
from __future__ import annotations

import json
from typing import Any, Literal, TypeGuard, assert_never, get_args

from pydantic import ValidationError

from praxis.records import ReviewVerdict, VerdictKind, refusal

OutputForm = Literal["events", "result"]

VERDICTS: tuple[VerdictKind, ...] = get_args(VerdictKind)
#: A Messages-wire reviewer answers through this forced tool, so its verdict arrives as
#: schema-shaped JSON rather than free text that may carry a fence or a preamble. Its input schema
#: is the findings contract itself (`records.ReviewVerdict`): one home for the shape.
VERDICT_TOOL: dict[str, Any] = {
    "name": "verdict",
    "description": "Record the review verdict for the exact head under review.",
    "input_schema": ReviewVerdict.model_json_schema(),
}


def _is_json_object(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def review_verdict(text: str) -> ReviewVerdict:
    """A reviewer's answer as the findings contract, parsed only by `model_validate_json` from the
    one JSON object carrying a verdict in its text; anything else is a ValueError naming each failed
    field, never a fallback to reading the text."""
    try:
        return ReviewVerdict.model_validate_json(object_text(text, "verdict"))
    except ValidationError as error:
        raise ValueError("review verdict refused: " + refusal(error)) from None


def one_object(text: str, key: str) -> dict[str, Any]:
    """The one JSON object carrying `key` in a text answer, decoded (`object_text`)."""
    value: dict[str, Any] = json.loads(object_text(text, key))
    return value


def object_text(text: str, key: str) -> str:
    """The exact text of the one JSON object carrying `key` in a text answer.

    A fence, a preamble or a trailing note around the object is tolerated; more than one
    distinct such object is ambiguous and refused rather than resolved by position.
    """
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    spans: list[str] = []
    position = text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
        except ValueError:
            position = text.find("{", position + 1)
            continue
        if _is_json_object(value) and key in value and value not in found:
            found.append(value)
            spans.append(text[position:end])
        position = text.find("{", end)
    if len(found) != 1:
        raise ValueError(f"the answer holds no single {key} object")
    return spans[0]


def cli_text(output: str, form: OutputForm) -> str:
    """An agent command's final answer: the last agent message of a completed event stream,
    or the `result` of a single JSON result object. Anything incomplete is refused."""
    match form:
        case "result":
            result = json.loads(output)
            if (not _is_json_object(result) or result.get("is_error")
                    or not isinstance(result.get("result"), str)):
                raise ValueError("incomplete agent result")
            return str(result["result"])
        case "events":
            events: list[dict[str, Any]] = [json.loads(line) for line in output.splitlines()]
            messages = [str(e["item"]["text"]) for e in events if e.get("type") == "item.completed"
                        and e.get("item", {}).get("type") == "agent_message"]
            if not messages or not any(e.get("type") == "turn.completed" for e in events):
                raise ValueError("incomplete agent review")
            return messages[-1]
        case _:
            assert_never(form)
