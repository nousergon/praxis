"""Minimal read/edit/test loop; model output never selects an executable command."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter  # A request's seconds, apart from the deadline clock tests replace.
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, cast

from praxis.chat import RequestTooLarge, SpendLineReached
from praxis.credit import CreditClosed
from praxis.reasons import SPEND_LINE_STOP, SPEND_SHARE_WAIT
from praxis.records import GATE_PHASES
from praxis.review_findings import editable, finding_tests

if TYPE_CHECKING:
    from praxis.records import GatePhases

#: Leads the reason of a draft whose drafter ran out of the draft step's time, whatever its
#: transport: the tool loop stops itself here, and a CLI session is killed at it (`send_back`). It
#: says the item did not fit one step for this drafter, so it is a counted `draft_failed` with a
#: retry by another model, never a chain error retried without bound.
DEADLINE = "draft step deadline reached"
#: The most model calls one draft step makes (the adapters' `draft_call_backstop` replaces it): a
#: runaway backstop, set from measured runs (2026-12-24: landed chat drafts used at most 103; one
#: that never finished made 572 in 34 minutes at about 25 output tokens a call). Its reason leads
#: with CALL_BACKSTOP_REASON, a counted draft failure retried by another model.
CALL_BACKSTOP = 250
CALL_BACKSTOP_REASON = "draft call backstop reached"
#: The same tool call with the same arguments this many times in a row, none of them with any effect
#: (a read, a gate run, a refused call, or a write that left its file's bytes as they were), ends the
#: draft: it is repeating itself, never converging. Identical arguments alone prove nothing: an edit
#: that inserts text changes its file each time.
REPEAT_BACKSTOP = 5
REPEATING = "draft repeating itself"
#: The tools that change the worktree: a call of one is progress when its file's bytes changed.
MUTATIONS = frozenset({"write_file", "edit_file", "delete_file"})


@dataclass
class StepTimes:
    """Where every second of a draft step went, from its start to its end: setup before the drafter
    starts, the model's requests (`model`, `calls`), the landing gate on each `run_checks` or finish
    (`checks`, its host permit wait and its run), every other tool call and loop check by name
    (`tools`), compaction, and the closing work after the drafter stops; `unaccounted` is the wall
    time none of them holds. The gate's run is split again by the phases each run reports
    (`gate_phases`: install, ruff, basedpyright, pytest), which are parts of it, never added to it.
    Its `fields` lead the deadline reason and make the step's one log line
    (`adapters.GitAdapters.draft`), so a draft that ran out of time says whose time it was
    (2026-12-24: four drafts ran the whole 2100 s step, the reason and journal said nothing more)."""

    setup: float = 0.0
    model: float = 0.0
    calls: int = 0
    checks: int = 0
    checks_reused: int = 0
    gate_wait: float = 0.0
    gate_run: float = 0.0
    #: The gate runs' own phases (`records.GatePhases`), parts of `gate_run`: by phase, its seconds
    #: summed over the step's runs.
    gate_phases: dict[str, float] = field(default_factory=dict[str, float])
    tools: dict[str, float] = field(default_factory=dict[str, float])
    compaction: float = 0.0
    close: float = 0.0
    wall: float = 0.0
    #: Final answers refused by their contract and asked again (`draft`'s ``answer_refusal``, the
    #: CLI send back): at most one a step.
    answer_reasks: int = 0
    #: The backstop that stopped the draft (`CALL_BACKSTOP`, `REPEAT_BACKSTOP`), if one did.
    backstop: str = "none"

    def phased(self, phases: GatePhases) -> None:
        """Add one gate run's phases (`records.GatePhases`)."""
        for name in GATE_PHASES:
            seconds = getattr(phases, f"{name}_s")
            if seconds is not None:
                self.gate_phases[name] = self.gate_phases.get(name, 0.0) + seconds

    def tool(self, name: str, seconds: float) -> None:
        self.tools[name] = self.tools.get(name, 0.0) + seconds

    def unaccounted(self) -> float:
        return self.wall - (self.setup + self.model + self.gate_wait + self.gate_run
                            + sum(self.tools.values()) + self.compaction + self.close)

    def fields(self) -> str:
        """`key=value` figures, whole seconds: the reason's and the log line's one format."""
        parts = [f"setup_s={self.setup:.0f}", f"model_s={self.model:.0f}", f"n_calls={self.calls}",
                 f"checks_n={self.checks}", f"checks_reused={self.checks_reused}",
                 f"checks_wait_s={self.gate_wait:.0f}", f"checks_run_s={self.gate_run:.0f}",
                 *(f"checks_{name}_s={self.gate_phases.get(name, 0.0):.0f}"
                   for name in GATE_PHASES),
                 f"tools_other_s={sum(self.tools.values()):.0f}",
                 *(f"{name}_s={seconds:.0f}" for name, seconds in sorted(self.tools.items())),
                 f"compact_s={self.compaction:.0f}", f"close_s={self.close:.0f}",
                 f"unaccounted_s={self.unaccounted():.0f}", f"wall_s={self.wall:.0f}",
                 f"answer_reasks={self.answer_reasks}", f"backstop={self.backstop}"]
        return " ".join(parts)


class GateBusy(RuntimeError):
    """The landing gate never started for the draft (its host's permits stayed taken): `checks`
    raises it, and the draft stops at once, since another run_checks would only queue again
    (2026-12-24: a draft's gate waited out its 600 s permit wait, then the model asked again). Not
    the drafter's failure: the item goes back to ready uncounted, its work kept for the next claim."""

    def __init__(self, waited: float) -> None:
        super().__init__(f"gate busy: permit wait expired after {waited:.0f}s")
        self.waited = waited


class SpendShareClosed(CreditClosed):
    """A draft's held share of its spend line cannot fit its first request: refused before any call,
    like a closed credit, but its reason (`SPEND_SHARE_WAIT`) never says the provider refused."""


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_block_list(value: object) -> TypeGuard[list[dict[str, Any]]]:
    return _is_list(value) and all(isinstance(b, dict) for b in value)


class Messages(Protocol):
    def send(self, messages: list[dict[str, Any]], *, run_id: str, step: str,
             tools: list[dict[str, Any]] | None = None) -> dict[str, Any]: ...


TOOLS: list[dict[str, Any]] = [
    {"name": "read_file", "description": "Read a declared file or repository instructions.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                      "required": ["path"], "additionalProperties": False}},
    {"name": "write_file", "description": "Replace one declared issue file with complete text.",
     "input_schema": {"type": "object", "properties": {
         "path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"], "additionalProperties": False}},
    {"name": "edit_file", "description": "Replace the one occurrence of old with new in a declared issue "
     "file; prefer it to write_file for any change smaller than the file.",
     "input_schema": {"type": "object", "properties": {
         "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                      "required": ["path", "old", "new"], "additionalProperties": False}},
    {"name": "delete_file", "description": "Delete one declared issue file from the worktree; the draft "
     "commit records the deletion.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                      "required": ["path"], "additionalProperties": False}},
    {"name": "run_checks", "description": "Run the repository's landing gate on your current changes, "
     "exactly as it will run on your commit; it returns what is red.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
]

TOOL_NAMES = frozenset(str(tool["name"]) for tool in TOOLS)

#: The largest file the tool loop reads whole or writes: a turn carries a file complete or not at all.
FILE_CAP_BYTES = 150_000
#: What run_checks answers when the landing gate passes.
GREEN = "The landing gate passes on your current changes."
#: The user turn that answers a finish while the landing gate is red.
RED = "You finished, but the runner ran the landing gate on your changes and it is red. Fix it:\n"
#: Past this many bytes of conversation the loop compacts it before the next request: under the chat
#: client's 400 kB body cap with room for the wire's tool framing and re-escaped call arguments.
COMPACT_AT = 300_000
#: Compaction elides down to this, so it runs seldom and the provider's prompt cache warms again.
COMPACT_TO = 150_000
#: What stands in for an elided tool result or call argument.
ELIDED = "[elided to fit the request cap; read_file gives the current text]"
#: What stands in for an old turn's elided reasoning: the block stays, so the turn keeps its shape and
#: still goes back with a `reasoning_content`.
THOUGHT_ELIDED = "[earlier reasoning elided to fit the request cap]"


class ToolRefused(ValueError):
    """A tool call the loop's own rules turned down. Its text is fixed here and names no host
    detail, so the model is told why (2026-12-11: drafts read only "ValueError" for an undeclared
    path or a file over the cap, and reported themselves blocked on a "reproducible ValueError")."""


def compact(messages: list[dict[str, Any]]) -> int:
    """Elide old bulk from the conversation, in place, once it is over COMPACT_AT bytes: a thinking
    model's old reasoning first, then tool results, then the large arguments of old tool calls, each
    oldest first, until it is at most COMPACT_TO. The task turn and the latest exchange are kept
    whole, so the latest turn's reasoning goes back intact, and every call keeps its id, name and
    result and every thinking block stays, so the turns stay well formed. Returns the number of
    values elided.

    Every whole-file read stayed in the conversation, so long drafts passed the request cap
    (2026-12-09: two Gemini drafts after 24 and 112 calls, another provider's after 31). A file read
    earlier can be read again, current, so its old text is cheap to drop. Old reasoning is cheaper
    still: its conclusions are already in the calls and text of its turn, nothing reads it again, and
    losing it costs no tool call, where a dropped result may cost a re-read. It was never elided, so
    a thinking model's drafts still passed the cap (2026-12-26: drafts after 40 to 180 turns)."""
    size = len(json.dumps(messages))
    if size <= COMPACT_AT:
        return 0
    elided = 0
    old: list[dict[str, Any]] = []
    for turn in messages[1:-2]:
        turn_content = turn["content"]
        if _is_block_list(turn_content):
            old.extend(turn_content)
    bulk: list[tuple[dict[str, Any], tuple[str, ...], str]] = [
        (b, ("thinking",), THOUGHT_ELIDED) for b in old if b.get("type") == "thinking"
    ]
    bulk.extend((b, ("content",), ELIDED) for b in old if b.get("type") == "tool_result")
    bulk.extend((b["input"], ("content", "old", "new"), ELIDED) for b in old if b.get("type") == "tool_use")
    for holder, keys, placeholder in bulk:
        for key in keys:
            value = holder.get(key)
            if size <= COMPACT_TO:
                return elided
            if isinstance(value, str) and len(value) > len(placeholder):
                size -= len(json.dumps(value)) - len(json.dumps(placeholder))
                holder[key] = placeholder
                elided += 1
    return elided


def execute(name: str, args: dict[str, Any], tree: Path, files: list[str], checks: Callable[[], str],
            inputs: Sequence[str] = (), tests: bool = False) -> str:
    if name == "run_checks" and args == {}:
        return checks() or GREEN
    shapes = {"read_file": {"path"}, "write_file": {"path", "content"}, "edit_file": {"path", "old", "new"},
              "delete_file": {"path"}}
    if set(args) != shapes.get(name):
        raise ToolRefused("unsupported tool or arguments")
    path = args["path"]
    # The issue's required base files are read, never written (`records.Issue.inputs`).
    readable = set(files) | set(inputs) | {"AGENTS.md", "README.md", "pyproject.toml"}
    # The draft's edit surface (`review_findings.editable`): no declared files, any worktree path.
    if (not isinstance(path, str)
            or not (editable(path, files, tests) or (name == "read_file" and path in readable))
            or Path(path).is_absolute() or any(p in ("..", ".git") for p in Path(path).parts)):
        raise ToolRefused("tool path outside declared files (and any test module when review findings name "
                          "tests; read_file also reads the required base files, AGENTS.md, README.md, "
                          "pyproject.toml)")
    root = tree.resolve()
    candidate = root / path
    if any(p.is_symlink() for p in (candidate, *candidate.parents) if p != root and p.is_relative_to(root)):
        raise ToolRefused("symlink tool path refused")
    target = (root / path).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ToolRefused("tool path escapes worktree")
    if name == "read_file":
        if target.stat().st_size > FILE_CAP_BYTES:
            raise ToolRefused(f"file over the {FILE_CAP_BYTES} B cap for a complete read")
        return target.read_text()
    if name == "delete_file":
        # A declared file only, under the same path rules as write_file (2026-12-24: an issue whose
        # acceptance was deleting six declared files ended spec_blocked, twice, for want of this tool).
        if not target.is_file():
            raise ToolRefused("delete_file deletes an existing file only")
        target.unlink()
        return "deleted"
    text = args.get("content")
    if name == "edit_file":
        old, new, current = args["old"], args["new"], target.read_text()
        if not isinstance(old, str) or not isinstance(new, str) or not old or current.count(old) != 1:
            raise ToolRefused("old must occur exactly once in the file")
        text = current.replace(old, new)
    if not isinstance(text, str) or len(text.encode()) > FILE_CAP_BYTES:
        raise ToolRefused("invalid file content")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return "written"


def file_digest(tree: Path, args: object) -> str | None:
    """The sha256 of the worktree file a tool call names ("" when absent), or None when its path is
    not a plain relative one: what a mutation's effect is judged by (`REPEAT_BACKSTOP`)."""
    path: object = cast(dict[str, object], args).get("path") if isinstance(args, dict) else None
    if not isinstance(path, str) or not path or Path(path).is_absolute() or ".." in Path(path).parts:
        return None
    target = tree / path
    try:
        return hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else ""
    except OSError:
        return None


def over_cap(tree: Path, files: list[str]) -> str:
    """The first declared file the tool loop could never read or write whole, as "<path> (<n> B)",
    or "". Checked before the first call, so an item no turn can finish spends nothing."""
    for path in files or []:
        target = tree / path
        if target.is_file() and not target.is_symlink() and target.stat().st_size > FILE_CAP_BYTES:
            return f"{path} ({target.stat().st_size} B)"
    return ""


def draft(api: Messages, tree: Path, payload: dict[str, Any], task: str, *,
          checks: Callable[[], str], has_changes: Callable[[], bool],
          deadline: float | Callable[[], float],
          answer: list[str] | None = None,
          missing_reason: Callable[[str], str] | None = None,
          answer_refusal: Callable[[str], str] | None = None,
          times: StepTimes | None = None, call_backstop: int = CALL_BACKSTOP) -> str:
    """Run the tool loop on ``task``, the same prompt every drafter gets (edit surface, landing
    gate, specification). Returns "" when the model finished with the landing gate green, or why
    the drafting rules turned its output down: a certain non-draft, not a chain error. Endpoint
    failures still raise.

    ``checks`` runs the repository's landing gate on the current changes: "" when green, else what
    is red, its first line naming the red checks. A finish is never taken on the model's word:
    the runner runs ``checks`` itself, and a red answer goes back to the model as its next turn.
    No turn or token line: the only spend ceiling is the family's monthly budget (the credit
    tranche), which fails closed at the router. ``deadline`` (a monotonic time, or a callable that
    answers it as it stands, since the step grants a gate's permit wait back) is the step's own
    timeout less the runner's closing work; past it, the draft stops with the red checks named.
    ``call_backstop`` caps the model calls (`CALL_BACKSTOP`), and the same tool call with the same
    arguments REPEAT_BACKSTOP times in a row, none with any effect, ends the draft (`REPEATING`); each
    names itself in
    ``times.backstop``. ``times`` gains each request's seconds and count, each other tool call's
    and loop check's by name, and compaction's; the gate's run and wait are the caller's, who owns ``checks``.
    ``has_changes`` checks the worktree against the base. ``answer`` collects each finish's text.
    When the worktree matches the base, ``missing_reason`` returns "" for a finish that gives a
    reason, or the follow-up prompt to send once. When it differs and the landing gate is green,
    ``answer_refusal`` returns "" for a finish whose text is the answer its contract requires, or
    the follow-up prompt naming the refusal, sent once (`StepTimes.answer_reasks`): the standard
    validate-then-re-ask, so finished work is not lost to its answer's format (2026-12-26: two drafts
    on two families, one after 21 turns, ended `rubric_incomplete` on an answer led by prose or a
    fence). A second refused answer ends the loop like any finish; its caller refuses it."""
    if big := over_cap(tree, payload["specification"].get("files") or []):
        return f"declared file over the tool loop's {FILE_CAP_BYTES} B file cap: {big}"
    # Review findings that require tests widen the write surface to test files (`review_findings.editable`).
    tests = bool(finding_tests(payload.get("review_failures"), payload.get("issue"))[0])
    messages: list[dict[str, Any]] = [{"role": "user", "content":
        "Work only through read_file, edit_file, write_file, delete_file and run_checks. "
        "Read repository instructions, run checks after edits, and finish with a short result.\n" + task}]
    red, asked, reasked = "", False, False
    last, repeats = "", 0
    ends = deadline if callable(deadline) else lambda: deadline
    spent = times if times is not None else StepTimes()
    while time.monotonic() < ends():
        if spent.calls >= call_backstop:
            spent.backstop = "calls"
            return f"{CALL_BACKSTOP_REASON}: {spent.calls} model calls without a finish"
        began = perf_counter()
        compact(messages)
        spent.compaction += perf_counter() - began
        sent = perf_counter()
        spent.calls += 1
        try:
            result = api.send(messages, tools=TOOLS, run_id=payload["run_id"], step="draft")
        except SpendLineReached as exc:
            if len(messages) == 1:
                # No call was sent and nothing written: the step's held share cannot fit its first
                # request. Refused before a call like a closed credit (`CreditClosed`), so the
                # adapter returns the item to ready and the slot rests until the next tick.
                raise SpendShareClosed(SPEND_SHARE_WAIT) from exc
            # The next turn's bound does not fit the rest of the held share: a certain non-draft
            # that says nothing about the item (`reasons.REASONS`, uncounted), never a chain error.
            return SPEND_LINE_STOP
        except RequestTooLarge:
            # Compaction keeps only the task and the latest exchange whole: those alone are over the cap.
            return "draft conversation outgrew the chat request cap"
        finally:
            spent.model += perf_counter() - sent
        if time.monotonic() >= ends():
            break
        if result["stop_reason"] == "max_tokens":
            return "draft response hit the output token limit"
        content = result.get("content")
        if not _is_block_list(content) or not 1 <= len(content) <= 100:
            return "invalid tool response"
        calls = [b for b in content if b.get("type") == "tool_use"]
        if result["stop_reason"] == "end_turn" and not calls:
            said = "\n".join(str(b.get("text", "")) for b in content if b.get("type") == "text")
            if answer is not None:  # The finish's own words: why it changed nothing, when it did not.
                answer.append(said)
            began = perf_counter()
            changed = has_changes()
            spent.tool("has_changes", perf_counter() - began)
            if not changed:
                ask = "" if asked or missing_reason is None else missing_reason(said)
                if not ask:
                    return ""  # The gate would only re-test the base.
                asked = True
                messages += [{"role": "assistant", "content": content}, {"role": "user", "content": ask}]
                continue
            red = checks()
            if not red:
                refused = "" if reasked or answer_refusal is None else answer_refusal(said)
                if not refused:
                    return ""
                reasked = True
                spent.answer_reasks += 1
                messages += [{"role": "assistant", "content": content}, {"role": "user", "content": refused}]
                continue
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": RED + red}]
            continue
        if result["stop_reason"] != "tool_use" or not calls:
            return "incomplete tool turn"
        # The router repeats the turn in the proxy's funded vocabulary, or refuses it by name.
        messages.append({"role": "assistant", "content": content})
        outputs: list[dict[str, Any]] = []
        for call in calls:
            mutation = call.get("name") in MUTATIONS
            before = file_digest(tree, call.get("input")) if mutation else None
            began = perf_counter()
            try:
                output = execute(call["name"], call["input"], tree, payload["specification"]["files"], checks,
                                 payload["specification"].get("inputs") or (), tests)
                failed = False
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # A rule's refusal says which rule; any other error is its name only, never host diagnostics.
                output, failed = (f"ToolRefused: {exc}" if isinstance(exc, ToolRefused)
                                  else type(exc).__name__), True
            if call["name"] != "run_checks":  # A gate's wait and run are timed where `checks` runs.
                # By the tool's name; a name no tool has is the model's text, never logged.
                spent.tool(call["name"] if call["name"] in TOOL_NAMES else "unknown_tool",
                           perf_counter() - began)
            if call["name"] == "run_checks" and not failed:
                red = "" if output == GREEN else output
            same = json.dumps([call.get("name"), call.get("input")], sort_keys=True, default=str)
            changed = mutation and not failed and before is not None
            if changed and file_digest(tree, call.get("input")) != before:
                last, repeats = "", 0  # Its file changed: progress, whatever the arguments.
            else:
                repeats, last = (repeats + 1 if same == last else 1), same
            if repeats >= REPEAT_BACKSTOP:
                spent.backstop = "repeat"
                name = call["name"] if call["name"] in TOOL_NAMES else "unknown_tool"
                return (f"{REPEATING}: {name} called {repeats} times in a row with the same arguments "
                        "and no effect")
            outputs.append({"type": "tool_result", "tool_use_id": call["id"],
                            "content": output, "is_error": failed})
        messages.append({"role": "user", "content": outputs})
    return (DEADLINE + " with the landing gate red: " + red.splitlines()[0] if red
            else DEADLINE + " before the landing gate ran green")
