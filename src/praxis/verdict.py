"""Reviewer answers: the forced verdict tool, and the one verdict object in a text answer."""
from __future__ import annotations

import json
from typing import Any, Literal, TypeGuard, assert_never

VerdictKind = Literal["pass", "findings", "unclear"]
OutputForm = Literal["events", "result"]

#: A reviewer's verdicts: `unclear` says the issue does not say what to change, so no draft can meet
#: it, and stops the item for an agent (`ledger.REASONS`).
VERDICTS: tuple[VerdictKind, ...] = ("pass", "findings", "unclear")
#: A Messages-wire reviewer answers through this forced tool, so its verdict arrives as
#: schema-shaped JSON rather than free text that may carry a fence or a preamble.
VERDICT_TOOL: dict[str, Any] = {
    "name": "verdict",
    "description": "Record the review verdict for the exact head under review.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "reason": {"type": "string", "description": "Concise justification."},
            "findings": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["verdict", "reason"],
    },
}


def _is_json_object(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def verdict_object(text: str) -> dict[str, Any]:
    """The one JSON object carrying a verdict in a reviewer's text answer."""
    return one_object(text, "verdict")


def one_object(text: str, key: str) -> dict[str, Any]:
    """The one JSON object carrying `key` in a text answer.

    A fence, a preamble or a trailing note around the object is tolerated; more than one
    distinct such object is ambiguous and refused rather than resolved by position.
    """
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    position = text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
        except ValueError:
            position = text.find("{", position + 1)
            continue
        if _is_json_object(value) and key in value and value not in found:
            found.append(value)
        position = text.find("{", end)
    if len(found) != 1:
        raise ValueError(f"the answer holds no single {key} object")
    return found[0]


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
