"""Reviewer answers: the forced verdict tool, and the verdict contract every answer must be whole."""
from __future__ import annotations

import json
from typing import Any, Literal, TypeGuard, assert_never

from pydantic import ValidationError

from praxis.records import ReviewVerdict, refusal

OutputForm = Literal["events", "result"]

#: A Messages-wire reviewer answers through this forced tool, so its verdict arrives as
#: schema-shaped JSON rather than free text. Its input schema is the findings contract itself
#: (`records.ReviewVerdict`): one home for the shape.
VERDICT_TOOL: dict[str, Any] = {
    "name": "verdict",
    "description": "Record the review verdict for the exact head under review.",
    "input_schema": ReviewVerdict.model_json_schema(),
}


def _is_json_object(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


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
