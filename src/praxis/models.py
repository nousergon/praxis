"""The operator's model table (each model's family, transport, scope and stop) and its turn-on probe."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, get_args
from uuid import uuid4

from pydantic import ValidationError

from praxis.process import CommandFailed, refusal_name
from praxis.records import LANE_SCOPE, MARK, LaneScope, aware

if TYPE_CHECKING:
    from praxis.run import Runner

Transport = Literal["cli", "credit", "chat"]
Meter = Literal["pace", "credit", "spend"]

#: How a model is reached. `cli` runs a configured agent command; `credit` and `chat` call a
#: router-resolved loopback egress route (the Anthropic Messages wire and the OpenAI chat wire).
TRANSPORTS: tuple[Transport, ...] = get_args(Transport)
#: How a model is stopped. `pace` reads a usage meter with a daily allowance; `credit` asks the
#: custodial proxy to admit the next call; `spend` is a dollar line per period plus a daily line.
METERS: tuple[Meter, ...] = get_args(Meter)
#: A chat row's optional `thinking`: a level its model declares in the router's registry. The router
#: checks it and returns the request fields that level sends, so Praxis holds no per-provider mapping.
#: A provider bills thinking as output and counts it against `max_tokens` (2026-12-08: a draft turn
#: ended at the token bound with 327 visible tokens), so a row lowers thinking to leave the bound for
#: the turn's own output.
THINKING_LEVEL = re.compile(r"[a-z][a-z0-9_-]{0,31}")
#: Fields each transport needs before it may be listed in an order.
NEEDS: dict[Transport, tuple[str, ...]] = {"cli": ("review_argv",), "credit": ("target", "provider"),
                                           "chat": ("target", "provider", "max_tokens")}


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_seq(value: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return isinstance(value, (list, tuple))


def _is_dict(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, dict)


def _is_transport(value: object) -> TypeGuard[Transport]:
    return isinstance(value, str) and value in TRANSPORTS


def words(value: object, allowed: tuple[str, ...]) -> bool:
    return (_is_list(value) and all(isinstance(item, str) for item in value)
            and len(value) == len(set(value)) and set(value) <= set(allowed))


def marks(value: object) -> bool:
    """Distinct item marks: a row's `decline` list, or an item's `marks`."""
    return (_is_seq(value) and all(isinstance(m, str) and MARK.fullmatch(m) for m in value)
            and len(value) == len(set(value)))


def takes(row: Mapping[str, Any], complexity: str | None, visibility: str, marks: Sequence[str]) -> bool:
    """Pure. Whether a lane `row` may take an item of this complexity (None: any, as a reviewer),
    visibility and marks: `ledger.lane_takes`, the claim's SQL rule, for a caller holding one item's
    facts rather than a ledger row (`run.chains`, `run.review_chain`). `tests/test_drafting_chain.py`
    holds the two to the same answers over every complexity, visibility and mark set."""
    return ((complexity is None or complexity in row["draft"]) and visibility in row["visibility"]
            and set(row.get("decline", ())).isdisjoint(marks))


def _scope(spec: Mapping[object, object]) -> LaneScope | None:
    """The row's lane scope as the record a work policy lane is validated by, or None."""
    try:
        return LANE_SCOPE.validate_python({"draft": spec.get("draft", []),
                                           "visibility": spec.get("visibility"),
                                           "decline": spec.get("decline", []),
                                           "review_first": spec.get("review_first", [])})
    except ValidationError:
        return None


def argv(value: object) -> bool:
    return _is_list(value) and bool(value) and all(isinstance(a, str) and a for a in value)


def _key_names(value: object) -> bool:
    """Environment variable to router credential name. The variable says KEY: Codex hides such a
    variable from the commands its model runs."""
    return _is_dict(value) and bool(value) and all(
        isinstance(v, str) and re.fullmatch(r"[A-Z0-9_]*KEY[A-Z0-9_]*", v)
        and isinstance(c, str) and re.fullmatch(r"[A-Za-z0-9_]{1,128}", c) for v, c in value.items())


def check(name: str, spec: object, scope: LaneScope | None = None) -> dict[str, Any]:
    """One validated model row. Anything missing or unknown refuses the whole table. A `scope` the
    caller already validated (a work policy lane) replaces the row's own and is not validated again."""
    if not _is_dict(spec):
        raise TypeError(f"model {name}: not an object")
    scope = _scope(spec) if scope is None else scope
    spec = {**spec, **(scope or {})}
    transport, meter = spec.get("transport"), spec.get("meter")
    needs = NEEDS[transport] if _is_transport(transport) else ()
    daily = spec.get("daily_usd")
    thinking = spec.get("thinking")
    family = spec.get("family")
    problems = [
        not isinstance(family, str) or not family,
        not _is_transport(transport), meter not in METERS,
        scope is None,
        spec.get("prompt", "stdin") not in ("stdin", "arg"),
        spec.get("output", "events") not in ("events", "result"),
        any(spec.get(key) in (None, "", []) for key in needs),
        any(key in spec and not argv(spec[key]) for key in ("draft_argv", "review_argv")),
        transport == "cli" and bool(spec.get("draft")) and not argv(spec.get("draft_argv")),
        "thinking" in spec and (transport != "chat" or not isinstance(thinking, str)
                                or not THINKING_LEVEL.fullmatch(thinking)),
        "router_key_env" in spec and (transport != "cli" or not _key_names(spec["router_key_env"])),
        # Replaced by `thinking`; a row still naming it would otherwise run with its cap dropped.
        "reasoning_effort" in spec,
        meter == "spend" and "daily_usd" in spec and (not isinstance(daily, (int, float))
                                                      or type(daily) not in (int, float) or daily <= 0),
        "uncapped_until" in spec and (meter != "spend" or not aware(spec["uncapped_until"])),
    ]
    if any(problems):
        raise ValueError(f"model {name}: invalid or incomplete row")
    return {"draft": [], "decline": [], "review_first": [], "prompt": "stdin", "output": "events",
            "meter_key": name,
            **{str(k): v for k, v in spec.items()}}


def uncapped_until(spec: dict[str, Any]) -> datetime | None:
    """A validated `spend` row's dated uncapped window: before it, the row's dollar lines do not
    stop it (budget.spend_allowed); at it, they apply again with no edit. None means capped."""
    value = spec.get("uncapped_until")
    return None if value is None else datetime.fromisoformat(value)


class ModelTable(dict[str, dict[str, Any]]):
    """A model table `table` has validated. It travels with the config (a work policy's `load`, the
    runner, the native adapter) and is never validated again."""


def table(config: object, scopes: Mapping[str, LaneScope] | None = None) -> ModelTable:
    """The validated model table; an empty or malformed table means no model may run. `scopes` are
    lane scopes already validated (a work policy's), which replace those rows' own. A table this
    function returned is returned as it is."""
    if isinstance(config, ModelTable):
        return config
    if not _is_dict(config) or not config:
        raise ValueError("no model table configured")
    return ModelTable({str(name): check(str(name), spec, (scopes or {}).get(str(name)))
                       for name, spec in config.items()})


def probe(runner: Runner, name: str, send: bool) -> dict[str, Any]:
    """Turn-on evidence for one model, with no claim: its stop as the runner reads it, its route,
    and with `send` (only while the stop allows) one tiny verdict round trip with its receipts."""
    if name not in runner.models:
        raise ValueError("model is not in the model table")
    budget = runner.adapters.invoke("budget", {"lane": name, "models": [name]})
    refusal = runner.refusals(budget, datetime.now(UTC), [name])[name]
    run_id = "probe-" + uuid4().hex
    try:
        report = runner.invoke("probe", {"model": name, "lane": name, "run_id": run_id, "claim": run_id,
                                         "send": send and refusal is None})
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        report = {"model": name, "route": "refused: " + (str(exc) if isinstance(exc, CommandFailed)
                                                          else refusal_name(exc))}
    ok = refusal is None and report.get("route") == "resolved" and report.get("sent") is send
    return {**report, "stop": refusal or "allowed", "ok": ok}


def canary(runner: Runner, name: str) -> dict[str, Any]:
    """A family's first switch-on: `probe --send`, then the runner's one item end to end; ok only landed."""
    report = probe(runner, name, True)
    outcome = runner.once() if report["ok"] else "not run: probe --send failed"
    return {**report, "canary": outcome, "ok": outcome == "landed"}


def dated(config: dict[str, Any], key: str, keys: set[str], now: datetime | None = None) -> dict[str, Any]:
    """`config[key]` with `config[key + "_until"]`'s `keys` applied while its aware `until` has not
    passed, so a one-day setting reverts with no edit. A malformed window is a configuration error."""
    standing: dict[str, Any] = config.get(key, {})
    window = config.get(key + "_until")
    if window is None:
        return standing
    until = datetime.fromisoformat(window["until"])
    if until.tzinfo is None or not set(window) - {"until"} <= keys:
        raise ValueError(f"a dated window needs an aware until and may change only {sorted(keys)}")
    return ({**standing, **{k: v for k, v in window.items() if k != "until"}}
            if (now or datetime.now(UTC)) < until else standing)
