"""The operator's model table (each model's family, transport, scope and stop) and its turn-on probe."""
from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from praxis.process import CommandFailed

if TYPE_CHECKING:
    from praxis.run import Runner

#: How a model is reached. `cli` runs a configured agent command; `credit` and `chat` call a
#: router-resolved loopback egress route (the Anthropic Messages wire and the OpenAI chat wire).
TRANSPORTS = ("cli", "credit", "chat")
#: How a model is stopped. `pace` reads a usage meter with a daily allowance; `credit` asks the
#: custodial proxy to admit the next call; `spend` is a dollar line per period plus a daily line.
METERS = ("pace", "credit", "spend")
COMPLEXITIES = ("low", "mid", "high")
#: A chat row's optional `thinking`: a level its model declares in the router's registry. The router
#: checks it and returns the request fields that level sends, so Praxis holds no per-provider mapping.
#: A provider bills thinking as output and counts it against `max_tokens` (2026-12-08: a draft turn
#: ended at the token bound with 327 visible tokens), so a row lowers thinking to leave the bound for
#: the turn's own output.
THINKING_LEVEL = re.compile(r"[a-z][a-z0-9_-]{0,31}")
VISIBILITIES = ("public", "private")
#: A mark the operator's intake puts on an item (e.g. `red_line`), which a row's `decline` names.
MARK = re.compile(r"[a-z][a-z0-9_-]{0,31}")
#: Fields each transport needs before it may be listed in an order.
NEEDS = {"cli": ("review_argv",), "credit": ("target", "provider"),
         "chat": ("target", "provider", "max_tokens")}


def words(value: object, allowed: tuple[str, ...]) -> bool:
    return isinstance(value, list) and len(value) == len(set(value)) and set(value) <= set(allowed)


def marks(value: object) -> bool:
    """Distinct item marks: a row's `decline` list, or an item's `marks`."""
    return (isinstance(value, (list, tuple)) and len(value) == len(set(value))
            and all(isinstance(m, str) and MARK.fullmatch(m) for m in value))


def argv(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(a, str) and a for a in value)


def check(name: str, spec: object) -> dict[str, Any]:
    """One validated model row. Anything missing or unknown refuses the whole table."""
    if not isinstance(spec, dict):
        raise TypeError(f"model {name}: not an object")
    transport, meter = spec.get("transport"), spec.get("meter")
    problems = [
        not isinstance(spec.get("family"), str) or not spec["family"],
        transport not in TRANSPORTS, meter not in METERS,
        not words(spec.get("draft", []), COMPLEXITIES),
        not words(spec.get("visibility"), VISIBILITIES) or not spec.get("visibility"),
        not marks(spec.get("decline", [])),
        spec.get("prompt", "stdin") not in ("stdin", "arg"),
        spec.get("output", "events") not in ("events", "result"),
        any(spec.get(key) in (None, "", []) for key in NEEDS.get(transport, ())),
        any(key in spec and not argv(spec[key]) for key in ("draft_argv", "review_argv")),
        transport == "cli" and bool(spec.get("draft")) and not argv(spec.get("draft_argv")),
        "thinking" in spec and (transport != "chat" or not isinstance(spec["thinking"], str)
                                or not THINKING_LEVEL.fullmatch(spec["thinking"])),
        # Replaced by `thinking`; a row still naming it would otherwise run with its cap dropped.
        "reasoning_effort" in spec,
        meter == "spend" and (type(spec.get("daily_usd")) not in (int, float) or spec["daily_usd"] <= 0),
        "uncapped_until" in spec and (meter != "spend" or not aware(spec["uncapped_until"])),
    ]
    if any(problems):
        raise ValueError(f"model {name}: invalid or incomplete row")
    return {"draft": [], "decline": [], "prompt": "stdin", "output": "events", "meter_key": name, **spec}


def aware(value: object) -> bool:
    """An ISO time with a zone: the only form a dated window may take."""
    try:
        return isinstance(value, str) and datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


def uncapped_until(spec: dict[str, Any]) -> datetime | None:
    """A validated `spend` row's dated uncapped window: before it, the row's dollar lines do not
    stop it (budget.spend_allowed); at it, they apply again with no edit. None means capped."""
    value = spec.get("uncapped_until")
    return None if value is None else datetime.fromisoformat(value)


def table(config: object) -> dict[str, dict[str, Any]]:
    """The validated model table; an empty or malformed table means no model may run."""
    if not isinstance(config, dict) or not config:
        raise ValueError("no model table configured")
    return {str(name): check(str(name), spec) for name, spec in config.items()}


def probe(runner: Runner, name: str, send: bool) -> dict[str, Any]:
    """Turn-on evidence for one model, with no claim: its stop as the runner reads it, its route,
    and with `send` (only while the stop allows) one tiny verdict round trip with its receipts."""
    if name not in runner.models:
        raise ValueError("model is not in the model table")
    budget = runner.adapters.invoke("budget", {"lane": name, "models": [name]})
    refusal = runner.refusals(budget if isinstance(budget, dict) else {}, datetime.now(UTC), [name])[name]
    run_id = "probe-" + uuid4().hex
    try:
        report = runner.invoke("probe", {"model": name, "lane": name, "run_id": run_id, "claim": run_id,
                                         "send": send and refusal is None})
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        report = {"model": name, "route": "refused: " + (str(exc) if isinstance(exc, CommandFailed)
                                                          else type(exc).__name__)}
    ok = refusal is None and report.get("route") == "resolved" and report.get("sent") is send
    return {**report, "stop": refusal or "allowed", "ok": ok}



def canary(runner: Runner, name: str) -> dict[str, Any]:
    """A family's first switch-on: `probe --send`, then the runner's one item end to end; ok only landed."""
    report = probe(runner, name, True)
    outcome = runner.once() if report["ok"] else "not run: probe --send failed"
    return {**report, "canary": outcome, "ok": outcome == "landed"}


def dated(config: dict, key: str, keys: set[str], now: datetime | None = None) -> dict:
    """`config[key]` with `config[key + "_until"]`'s `keys` applied while its aware `until` has not
    passed, so a one-day setting reverts with no edit. A malformed window is a configuration error."""
    standing, window = config.get(key, {}), config.get(key + "_until")
    if window is None:
        return standing
    until = datetime.fromisoformat(window["until"])
    if until.tzinfo is None or not set(window) - {"until"} <= keys:
        raise ValueError(f"a dated window needs an aware until and may change only {sorted(keys)}")
    return ({**standing, **{k: v for k, v in window.items() if k != "until"}}
            if (now or datetime.now(UTC)) < until else standing)
