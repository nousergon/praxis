"""Minimal read/edit/test loop; model output never selects an executable command."""
from __future__ import annotations

import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from praxis.credit import proxy_refusal
from praxis.process import Refusal


class Messages(Protocol):
    def send(self, messages: list[dict[str, Any]], *, run_id: str, step: str,
             tools: list[dict[str, Any]] | None = None) -> dict[str, Any]: ...


TOOLS = [
    {"name": "read_file", "description": "Read a declared file or repository instructions.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                      "required": ["path"], "additionalProperties": False}},
    {"name": "write_file", "description": "Replace one declared issue file with complete text.",
     "input_schema": {"type": "object", "properties": {
         "path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"], "additionalProperties": False}},
    {"name": "run_checks", "description": "Run the operator-configured checks in the worktree.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
]


def execute(name: str, args: dict[str, Any], tree: Path, files: list[str], checks: Callable[[], str]) -> str:
    if name == "run_checks" and args == {}:
        return checks()[:30000]
    if name not in ("read_file", "write_file") or set(args) != (
            {"path"} if name == "read_file" else {"path", "content"}):
        raise ValueError("unsupported tool or arguments")
    path = args["path"]
    readable = set(files) | {"AGENTS.md", "README.md", "pyproject.toml"}
    if (not isinstance(path, str) or path not in (readable if name == "read_file" else set(files))
            or Path(path).is_absolute() or any(p in ("..", ".git") for p in Path(path).parts)):
        raise ValueError("tool path outside declared files")
    root = tree.resolve()
    candidate = root / path
    if any(p.is_symlink() for p in (candidate, *candidate.parents) if p != root and p.is_relative_to(root)):
        raise ValueError("symlink tool path refused")
    target = (root / path).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError("tool path escapes worktree")
    if name == "read_file":
        if target.stat().st_size > 150000:
            raise ValueError("file too large for complete read")
        return target.read_text()
    text = args["content"]
    if not isinstance(text, str) or len(text.encode()) > 150000:
        raise ValueError("invalid file content")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return "written"


#: The fields of each block type an assistant turn may repeat: exactly what the custodial proxy
#: funds. It refuses any other field or block type before sending anything upstream.
ECHO_FIELDS = {"text": ("type", "text"), "tool_use": ("type", "id", "name", "input")}


def echo(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An assistant turn as the next request repeats it, each block cut to its declared fields.

    A response block can carry fields a request block may not (a provider-added field such as
    a null citation list). Repeating the response verbatim lets one such field fail every later
    turn at the proxy. A block type outside the declared vocabulary is refused here, by name.
    """
    blocks = []
    for block in content:
        fields = ECHO_FIELDS.get(block.get("type")) if isinstance(block, dict) else None
        if fields is None or any(name not in block for name in fields):
            raise Refusal("unsupported response block in a draft turn")
        blocks.append({name: block[name] for name in fields})
    return blocks


def send(api: Messages, messages: list[dict[str, Any]], run_id: str) -> dict[str, Any]:
    """One drafting call. A custodial proxy refusal becomes a named Refusal, not a bare status."""
    try:
        return api.send(messages, tools=TOOLS, run_id=run_id, step="draft")
    except urllib.error.HTTPError as exc:
        refusal = proxy_refusal(exc)
        if refusal is None:
            raise
        raise refusal from None


def draft(api: Messages, tree: Path, payload: dict[str, Any], task: str, *,
          checks: Callable[[], str], max_turns: int) -> str:
    """Run the tool loop on ``task``, the same prompt every drafter gets (edit surface, landing
    gate, specification). Returns "" when the model finished, or why the drafting rules turned
    its output down: a certain non-draft, not a chain error. Endpoint failures still raise."""
    if type(max_turns) is not int or not 1 <= max_turns <= 100:
        raise Refusal("invalid tool turn limit")
    messages: list[dict[str, Any]] = [{"role": "user", "content":
        "Work only through read_file, write_file and run_checks. Read repository instructions, run "
        "checks after edits, and finish with a short result.\n" + task}]
    for _ in range(max_turns):
        result = send(api, messages, payload["run_id"])
        content = result.get("content")
        if not isinstance(content, list) or not 1 <= len(content) <= 100:
            return "invalid tool response"
        calls = [b for b in content if b.get("type") == "tool_use"]
        if result["stop_reason"] == "end_turn" and not calls:
            return ""
        if result["stop_reason"] == "max_tokens":
            return "draft response hit the output token limit"
        if result["stop_reason"] != "tool_use" or not calls:
            return "incomplete tool turn"
        messages.append({"role": "assistant", "content": echo(content)})
        outputs = []
        for call in calls:
            try:
                output = execute(call["name"], call["input"], tree, payload["specification"]["files"], checks)
                failed = False
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # Unknown tool/path errors are useful for repair; never echo host diagnostics.
                output, failed = type(exc).__name__, True
            outputs.append({"type": "tool_result", "tool_use_id": call["id"],
                            "content": output, "is_error": failed})
        messages.append({"role": "user", "content": outputs})
    return f"draft tool turn limit reached ({max_turns} turns)"
