"""One alert intake pass: every fix-needing alert as one tracker issue per (component, condition).

The pass reads the operator's durable alert log (`nousergon.alert.v1` records, JSON objects
concatenated and not always newline-separated, in `dt=YYYY-MM-DD/` partitions) and the published
observability registry (one YAML row per component), both named by the host configuration
(`records.AlertIntakeSpec`). No model call.

IDENTITY COMES FROM TYPED FIELDS, NEVER FROM THE MESSAGE. An issue's key is the PagerDuty Events v2
`dedup_key` shape, component + class (Alertmanager groups the same way, by job and alert name):

- component: the registry row whose `origin` declares the runtime resource that sent the record
  (`runtime`, the OpenTelemetry resource model: a Lambda function, a workflow ref, a launchd label
  or a systemd unit). A record that resolves to no row, or to several, is refused with a reason
  code (`REFUSALS`) and counted; it is never filed under a guessed component.
- condition: the record's `alert_class`, else its `source`. A record with neither is refused.
- severity: the record's `severity`, only when the sender stated one (`severity_raw`). Below
  `FILE_SEVERITIES` nothing is filed; a record of no known severity that is not a clear is refused
  (`severity:unknown`), so it holds closure like any other refusal.

Each fix-needing condition of the last 24 hours gets one issue whose body is rendered from the
typed record and its registry row, and whose evidence comment is edited in place. A condition with
no record at all for QUIET_HOURS is closed, but only over a window the log covered throughout
(`window_completeness`); one that fires again is reopened unless a person closed it as not planned.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from typing import Protocol, TypedDict, TypeVar, cast

import yaml

from praxis.process import failure_summary
from praxis.records import ALERT_RECORD, AlertIntakeSpec, json_sequence
from praxis.store import Store

_Window = TypeVar("_Window")


class ReconcileResult(TypedDict):
    """The reconciler's outcome before issue lists are reduced to report counts."""

    window: Mapping[str, object]
    window_rows: int
    conditions: int
    filed: list[int]
    updated: list[int]
    reopened: list[int]
    closed: list[int]
    unrouted: list[str]
    capped: int
    counted: int
    refused: Mapping[str, int]
    refused_senders: list[str]
    open_per_key_max: int
    legacy_open: int
    close_capped: int
    errors: list[str]


class Emit(Protocol):
    def __call__(self, run_id: str, step: str, outcome: str, /, **fields: object) -> None: ...


def run_alert_intake(
    *,
    read_window: Callable[[datetime], _Window],
    reconcile: Callable[[_Window, datetime, bool], ReconcileResult],
    failure_fields: Callable[[Exception], Mapping[str, object]],
    emit: Emit,
    apply: bool = False,
    now: datetime | None = None,
) -> dict[str, object]:
    """Read the alert window, reconcile it, and emit one run record.

    The reconciler receives the observation time and apply flag. It owns the rules for
    issue changes, including dry-run behavior and whether coverage is sufficient to close
    issues. Exceptions from reading or reconciling are recorded through the failure formatter.
    """
    now = now or datetime.now(UTC)
    observed_at = now.isoformat()
    run_id = f"praxis-alert-intake:{observed_at}"
    report: dict[str, object] = {
        "run_id": run_id, "observed_at": observed_at, "apply": apply, "status": "error",
    }
    try:
        rows = read_window(now)
        out = reconcile(rows, now, apply)
        errors = out["errors"]
        window = out["window"]
        report.update(
            status="error" if errors else "ok" if window["complete"] else "incomplete",
            window=window,
            window_rows=out["window_rows"],
            conditions=out["conditions"],
            filed=len(out["filed"]),
            updated=len(out["updated"]),
            reopened=len(out["reopened"]),
            closed=len(out["closed"]),
            unrouted=len(out["unrouted"]),
            capped=out["capped"],
            counted=out["counted"],
            refused=out["refused"],
            refused_senders=out["refused_senders"],
            open_per_key_max=out["open_per_key_max"],
            legacy_open=out["legacy_open"],
            close_capped=out["close_capped"],
            issues={"filed": out["filed"], "reopened": out["reopened"], "closed": out["closed"]},
            unrouted_keys=sorted(set(out["unrouted"])),
            errors=errors[:10],
        )
    except Exception as exc:  # noqa: BLE001 - the run record turns red and the caller can retry.
        report.update(failure_fields(exc))
    emit(run_id, "alert_intake", str(report["status"]),
         **{k: v for k, v in report.items() if k not in ("run_id", "issues", "status")})
    return report


JsonObj = dict[str, object]
Key = tuple[str, str]  # (component, condition)

#: Orders conditions, most severe first. An unknown or info severity ranks 0.
SEVERITY_RANK = {"info": 0, "warning": 1, "error": 2, "critical": 3}
#: Severities that need a fix; below them nothing is filed, whatever the message says.
FILE_SEVERITIES = frozenset({"warning", "error", "critical"})
#: A condition that fired this often in the window stays open even when it cleared.
FLAP_FIRES = 5
#: A condition is done when its source sends nothing for this long.
QUIET_HOURS = 48
#: Backstops on issue writes per pass, set wide above the measured distinct keys per window.
NEW_ISSUE_CAP = 100
CLOSE_ISSUE_CAP = 125
#: Characters of an alert body quoted in an issue or its evidence comment.
QUOTE_CHARS = 1500
#: The alert log's coverage markers are the transport liveness probe's own records. The longest
#: stretch without one that still counts as covered: the slowest probe cadence (6 h) plus an hour.
COVERAGE_ORIGIN = "alert-transport-liveness"
COVERAGE_MAX_GAP_HOURS = 7.0

#: Why a fix-needing record could not be keyed. Each is a producer or registry defect with one action.
REFUSALS = {
    "no_runtime": "the record names no runtime resource",
    "unregistered": "no observability registry row declares the runtime resource as its origin",
    "ambiguous": "several observability registry rows declare the runtime resource",
    "no_condition": "the record carries neither an alert_class nor a source",
}
KEY_MARKER = "<!-- alert-key: {key} -->"
_KEY_PREFIX = "<!-- alert-key: "
#: Ends the part of the body the intake owns; preparation appends its sections after it.
END_MARKER = "<!-- alert-intake:end -->"
EVIDENCE_MARKER = "<!-- alert-evidence -->"
DUPLICATE_MARKER = "<!-- alert-intake:duplicate -->"


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _stamp(when: datetime) -> str:
    return when.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")


def _parse_iso(value: object) -> datetime | None:
    try:
        return datetime.fromisoformat(_text(value).replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass(frozen=True)
class Alert:
    """One alert record and where it is: the evidence a drafter reads."""
    when: datetime
    detail: JsonObj
    location: str  # the log object's URL
    event_id: str

    def field(self, name: str) -> str:
        return _text(self.detail.get(name))

    @property
    def pointer(self) -> str:
        return f"`{self.location}` event `{self.event_id or 'unknown'}` ({_stamp(self.when)})"


@dataclass(frozen=True)
class LogWindow:
    """The alert records of a window, oldest first, and how many stored records were rejected
    (`dropped`: undecodable, or refused by `records.AlertRecord`): a window that dropped any is
    incomplete evidence, so it closes nothing."""
    rows: list[Alert]
    dropped: int


def read_window(store: Store, log: str, now: datetime, hours: int = 24) -> LogWindow:
    """Every alert record in the log prefix whose own time is within the last `hours`, oldest first,
    with the count of stored records rejected (not UTF-8, not JSON, or not a `records.AlertRecord`)."""
    cutoff = now - timedelta(hours=hours)
    first, last = cutoff.astimezone(UTC).date(), now.astimezone(UTC).date()
    rows: list[Alert] = []
    dropped = 0
    for n in range((last - first).days + 1):
        for url in store.keys(f"{log}dt={(first + timedelta(days=n)).isoformat()}/"):
            try:
                records, lost = json_sequence(store.read(url).decode("utf-8"), ALERT_RECORD)
            except UnicodeDecodeError:
                dropped += 1
                continue
            dropped += lost
            rows += [Alert(record.when, record.detail.model_dump(mode="json"), url, record.id)
                     for record in records if cutoff <= record.when <= now]
    rows.sort(key=lambda a: a.when)
    return LogWindow(rows, dropped)


# ── The service catalog: runtime resource -> registry component ────────────────────────────────

@dataclass(frozen=True)
class Component:
    component_id: str
    owning_repo: str
    row: str  # the published registry row's URL
    log_location: str
    runbook: str


def _origin_keys(component_id: str, data: JsonObj) -> list[tuple[str, str]]:
    """(runtime field, value) pairs a row's own declaration answers to. Pure."""
    origin = _text(data.get("origin")).split("#", 1)[0].strip()
    keys: list[tuple[str, str]] = []
    if origin.startswith("systemd:"):
        base, dot, kind = origin.removeprefix("systemd:").rpartition(".")
        if dot and kind in ("service", "timer"):
            keys.append(("systemd_unit", f"{base}.service"))  # a timer's job runs as its service
    elif origin.startswith("aws:lambda:"):
        keys.append(("lambda_function_name", origin.removeprefix("aws:lambda:")))
    elif "/Library/LaunchAgents/" in origin and origin.endswith(".plist"):
        keys.append(("launchd_label", origin.rsplit("/", 1)[1].removesuffix(".plist")))
    elif "/.github/workflows/" in origin:
        keys.append(("github_workflow_ref", origin))
    if "lambda" in origin or _text(data.get("substrate")) == "lambda":
        aliases = cast(list[object], data.get("alias_ids") or [])
        keys += [("lambda_function_name", name) for name in (component_id, *map(str, aliases))]
    return list(dict.fromkeys(keys))


def _runtime_key(runtime: JsonObj) -> tuple[str, str] | None:
    """The record's runtime resource as a catalog key: the most specific scheduler that is set."""
    for name in ("lambda_function_name", "github_workflow_ref", "launchd_label", "systemd_unit"):
        value = _text(runtime.get(name))
        if value:
            if name == "github_workflow_ref":  # owner/repo/.github/workflows/x.yml@ref -> repo/.github/...
                value = value.split("@", 1)[0].split("/", 1)[-1]
            return name, value
    return None


def runtime_name(detail: JsonObj) -> str:
    runtime = detail.get("runtime")
    key = _runtime_key(cast(JsonObj, runtime) if isinstance(runtime, dict) else {})
    return f"{key[0]}={key[1]}" if key else "none"


class Catalog:
    """The observability registry, indexed by the runtime resources its rows declare. Pure."""

    def __init__(self, rows: Mapping[str, tuple[JsonObj, str]]) -> None:
        self.components: dict[str, Component] = {}
        self.index: dict[tuple[str, str], list[str]] = {}
        parents: dict[str, str] = {}
        for cid, (data, row) in sorted(rows.items()):
            if _text(data.get("lifecycle")) == "retired":
                continue  # a retired component runs nothing
            self.components[cid] = Component(cid, _text(data.get("owning_repo")), row,
                                             _text(data.get("log_location")), _text(data.get("runbook")))
            parents[cid] = _text(data.get("parent_component"))
            for key in _origin_keys(cid, data):
                self.index.setdefault(key, []).append(cid)
        # A child check declared on its parent's runtime is part of the parent, which answers for it.
        for key, found in self.index.items():
            self.index[key] = [cid for cid in found if parents[cid] not in found]

    def resolve(self, detail: JsonObj) -> tuple[str, str]:
        """(component_id, '') or ('', refusal reason)."""
        runtime = detail.get("runtime")
        key = _runtime_key(cast(JsonObj, runtime) if isinstance(runtime, dict) else {})
        if key is None:
            return "", "no_runtime"
        found = self.index.get(key, [])
        return (found[0], "") if len(found) == 1 else ("", "ambiguous" if found else "unregistered")


def published_catalog(store: Store, registry: str) -> Catalog:
    """The published registry as a Catalog: each YAML object under the prefix that declares a
    `component_id`. An unreadable row, or two rows of one component, fails the pass: a partial
    catalog would refuse its components' alerts as unregistered."""
    rows: dict[str, tuple[JsonObj, str]] = {}
    for url in store.keys(registry):
        if not url.endswith((".yaml", ".yml")):
            continue
        data: object = yaml.safe_load(store.read(url))
        cid = _text(cast(JsonObj, data).get("component_id")) if isinstance(data, dict) else ""
        if not cid:
            continue  # another descriptor kind published beside the rows (a console descriptor)
        if cid in rows:
            raise ValueError(f"observability registry declares {cid} twice")
        rows[cid] = (cast(JsonObj, data), url)
    if not rows:
        raise ValueError("observability registry is empty")
    return Catalog(rows)


# ── Conditions ─────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Keyed:
    """An alert with its typed identity, or the reason it has none."""
    alert: Alert
    component: str
    condition: str
    severity: str  # '' when the sender stated none
    refusal: str

    @property
    def key(self) -> Key:
        return self.component, self.condition

    @property
    def cleared(self) -> bool:
        return self.alert.field("state") == "cleared"

    @property
    def fix_needing(self) -> bool:
        return not self.cleared and self.severity in FILE_SEVERITIES

    @property
    def stage(self) -> str:
        """The refusal stage that keeps this record from being accounted, or ''. Only affirmative
        evidence that it needs no fix (a clear, or a stated `info`) bypasses accounting; anything
        else resolves to a condition with a known severity or is refused."""
        if self.cleared or self.severity == "info":
            return ""
        if self.refusal:
            kind = "condition" if self.refusal == "no_condition" else "identity"
            return f"{kind}:{self.refusal}"
        return "" if self.severity in FILE_SEVERITIES else "severity:unknown"


def key_alerts(rows: Iterable[Alert], catalog: Catalog) -> list[Keyed]:
    out: list[Keyed] = []
    for a in rows:
        component, refusal = catalog.resolve(a.detail)
        condition = a.field("alert_class") or a.field("source")
        if not refusal and not condition:
            refusal = "no_condition"
        severity = a.field("severity").lower() if a.detail.get("severity_raw") is not None else ""
        if refusal:
            component = condition = ""
        out.append(Keyed(a, component, condition, severity, refusal))
    return out


def key_text(key: Key) -> str:
    return f"{key[0]}/{key[1]}"


@dataclass
class Condition:
    component: str
    condition: str
    alerts: list[Alert] = field(default_factory=list[Alert])  # fix-needing occurrences, oldest first
    severity: str = ""

    @property
    def key(self) -> Key:
        return self.component, self.condition

    @property
    def first(self) -> Alert:
        return self.alerts[0]

    @property
    def latest(self) -> Alert:
        return self.alerts[-1]


def conditions(keyed: list[Keyed], exceptions: frozenset[Key] = frozenset()) -> list[Condition]:
    """One Condition per fix-needing key, minus those a later cleared record of the same key covers;
    a flapping condition (fired again after a clear, or FLAP_FIRES+ times) is kept. Keys in
    `exceptions` are left out. Most severe first, then most recent."""
    groups: dict[Key, Condition] = {}
    for k in keyed:
        if k.refusal or not k.fix_needing or k.key in exceptions:
            continue
        g = groups.setdefault(k.key, Condition(*k.key))
        g.alerts.append(k.alert)
        if SEVERITY_RANK.get(k.severity, 0) > SEVERITY_RANK.get(g.severity, 0):
            g.severity = k.severity
    clears: dict[Key, list[datetime]] = {}
    for k in keyed:
        if not k.refusal and k.cleared:
            clears.setdefault(k.key, []).append(k.alert.when)
    live: list[Condition] = []
    for g in groups.values():
        covering = clears.get(g.key, [])
        cleared = any(c > g.latest.when for c in covering)
        flapped = any(g.first.when < c < g.latest.when for c in covering)
        if not cleared or flapped or len(g.alerts) >= FLAP_FIRES:
            live.append(g)
    live.sort(key=lambda g: (-SEVERITY_RANK.get(g.severity, 0), -g.latest.when.timestamp(), g.key))
    return live


@dataclass(frozen=True)
class WindowCompleteness:
    """The one verdict on whether a window is evidence enough to close a quiet condition: the
    coverage probes span it, and no stored record of it was refused at any stage. A refusal is
    counted by stage: `decode` (not UTF-8, JSON or a `records.AlertRecord`), `identity:<reason>`
    (a fix-needing record resolving to no registry row or to several, or with no runtime) and
    `condition:no_condition` (a fix-needing record naming no condition). Each may be the condition
    that fired, so any refusal closes nothing, and all page through one count (`refused`)."""
    coverage: JsonObj
    refused: dict[str, int]
    senders: list[str]

    @property
    def complete(self) -> bool:
        return bool(self.coverage["covered"]) and not self.refused

    def report(self) -> JsonObj:
        return {**self.coverage, "complete": self.complete, "refused": dict(self.refused)}


def window_completeness(rows: list[Alert], keyed: list[Keyed], now: datetime, *, dropped: int = 0,
                        hours: int = QUIET_HOURS) -> WindowCompleteness:
    """Pure. The window `[now - hours, now]`'s completeness. Coverage: no stretch longer than
    COVERAGE_MAX_GAP_HOURS between the window's edges and the probe rows; `current` is true when the
    open gap runs up to `now` (the log is not delivering today). Refusals: `dropped` decode
    refusals, and each record without affirmative evidence that it needs no fix (`Keyed.stage`)
    that could not be keyed or states no known severity, with each distinct (stage, runtime,
    source) once for the action. Only cleared and `info` records never count."""
    start = now - timedelta(hours=hours)
    probes = sorted(a.when for a in rows if a.field("origin") == COVERAGE_ORIGIN and start <= a.when <= now)
    edges = [start, *probes, now]
    gap, frm, to = max(((b - a).total_seconds() / 3600, a, b) for a, b in pairwise(edges))
    tail = (now - edges[-2]).total_seconds() / 3600
    refused: dict[str, int] = {"decode": dropped} if dropped else {}
    senders: dict[str, None] = {}
    for k in keyed:
        if k.stage and start <= k.alert.when <= now:
            refused[k.stage] = refused.get(k.stage, 0) + 1
            source = k.alert.field("source") or "none"
            senders[f"{k.stage}: {runtime_name(k.alert.detail)} source={source}"] = None
    covered: JsonObj = {
        "covered": gap <= COVERAGE_MAX_GAP_HOURS, "probes": len(probes), "max_gap_hours": round(gap, 2),
        "gap_from": _stamp(frm), "gap_to": _stamp(to), "current": tail > COVERAGE_MAX_GAP_HOURS,
        "from": _stamp(start), "to": _stamp(now)}
    return WindowCompleteness(covered, refused, list(senders))


# ── The tracker ────────────────────────────────────────────────────────────────────────────────

class Tracker(Protocol):
    """The alert issues on the tracker (`github.IssueTracker`)."""
    def marked(self) -> list[JsonObj]: ...
    def create(self, payload: JsonObj) -> int: ...
    def update(self, number: int, payload: JsonObj) -> None: ...
    def comments(self, number: int) -> list[JsonObj]: ...
    def comment(self, number: int, body: str) -> None: ...
    def edit_comment(self, comment_id: int, body: str) -> None: ...


def issue_key(body: str) -> str:
    """The key an intake-filed issue carries in its marker, or ''."""
    start = body.find(_KEY_PREFIX)
    end = body.find(" -->", start)
    return body[start + len(_KEY_PREFIX):end] if start >= 0 and end > 0 else ""


def _number(row: JsonObj) -> int:
    return cast(int, row["number"])


def _quote(body: str) -> str:
    text = body.strip().replace("~~~", "~ ~ ~")
    return "~~~\n" + text[:QUOTE_CHARS] + ("\n..." if len(text) > QUOTE_CHARS else "") + "\n~~~"


def render_condition_body(g: Condition, c: Component, routed: bool, log: str) -> str:
    """The condition issue's body, from the typed record and the component's registry row. It is
    written once; preparation may append after END_MARKER."""
    key = key_text(g.key)
    lines = ["Alert condition filed by the Praxis alert intake from the typed alert record.", ""]
    lines += ([f"**Repo:** `{c.owning_repo}`", ""] if routed else
              [(f"Owning repository: `{c.owning_repo or 'none declared'}` (registry row), which Praxis "
                "does not serve; a person routes it with a Repo line and its ready label."), ""])
    lines += [f"**Component:** `{c.component_id}`: registry row `{c.row}`",
              (f"**Condition:** `{g.condition}` · severity `{g.severity}` · "
               f"sent by `{runtime_name(g.latest.detail)}`"),
              f"**Logs:** {c.log_location or 'none declared on the registry row'}",
              f"**Runbook:** {c.runbook or 'none declared on the registry row (`runbook:`)'}",
              (f"**Evidence:** first record {g.first.pointer}; latest record {g.latest.pointer}. "
               f"Every record of this condition is in `{log}` with `detail.runtime` resolving to "
               f"`{c.component_id}` and class or source `{g.condition}`."), "",
              f"**First message ({_stamp(g.first.when)}):**", _quote(g.first.field("body")), "",
              "## Acceptance", "",
              ("Fix the cause so this condition stops firing. Muting, silencing, lowering the severity "
               "of or excepting the alert is not a fix: that is a change to an alarm, which the operator "
               "decides."), "",
              (f"Done when: no alert record of `{key}` for {QUIET_HOURS}h (record: `{log}`). The alert "
               "intake closes this issue then, and reopens it if the condition fires again."),
              "", KEY_MARKER.format(key=key), END_MARKER]
    return "\n".join(lines) + "\n"


_SEEN = "Seen **"


def _recorded(old: str) -> tuple[int, datetime | None, datetime | None]:
    """(count, first, last) from an evidence comment this module wrote, else (0, None, None)."""
    start = old.find(_SEEN)
    if start < 0:
        return 0, None, None
    count, _, rest = old[start + len(_SEEN):].partition("** times (first ")
    first, _, rest = rest.partition(", last ")

    def parse(text: str) -> datetime | None:
        try:
            return datetime.strptime(text, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)
        except ValueError:
            return None
    return (int(count) if count.isdigit() else 0), parse(first), parse(rest.split(")", 1)[0])


def render_evidence(g: Condition, old: str, log: str) -> tuple[str, int]:
    """(the evidence comment, how many occurrences are new since it was last written). The count
    grows only by occurrences after the recorded `last`, so re-reading a window never counts twice."""
    count, first, last = _recorded(old)
    # Stamps are minute-truncated: an occurrence inside the recorded minute is not new.
    fresh = [a.when for a in g.alerts if last is None or a.when >= last + timedelta(minutes=1)]
    first = min(x for x in (first, g.first.when) if x is not None)
    last = max(x for x in (last, *fresh) if x is not None)
    text = "\n".join([EVIDENCE_MARKER,
                      (f"{_SEEN}{count + len(fresh)}** times (first {_stamp(first)}, last {_stamp(last)}), "
                       f"recorded by the alert intake from `{log}`."), "",
                      f"Latest record: {g.latest.pointer}, severity `{g.severity}`:",
                      _quote(g.latest.field("body"))]) + "\n"
    return text, len(fresh)


def file_conditions(rows: list[Alert], tracker: Tracker, catalog: Catalog, routable: frozenset[str],
                    spec: AlertIntakeSpec, *, now: datetime, apply: bool,
                    dropped: int = 0) -> ReconcileResult:
    """One pass over the last QUIET_HOURS of the alert log (`rows`, oldest first).

    - Each fix-needing condition seen in the last 24 hours gets its issue: filed when it has none
      (the label, the priority label and the ready labels when the component's owning repository
      is in `routable`, else the person label), its evidence comment updated when it fired again,
      and reopened when it fired after a close that was not "not planned".
    - Each open condition issue with no record of its key in `rows` (cleared included) and older
      than QUIET_HOURS is closed as completed, citing the record, only when the window's one
      completeness verdict (`window_completeness`) holds: the probes covered it and no record was
      refused at decode, identity, condition or severity. An incomplete window closes nothing.
    - A covered pass consolidates open duplicates into the oldest keyed issue and retires issues
      without a key marker.
    - A record that cannot be keyed, or states no known severity, and is not a clear or `info`, is
      refused (`refused`, by stage and reason), never filed.
    - An unreadable listing files nothing; one condition's failure never stops the others."""
    log, day = spec["log"], now - timedelta(hours=24)
    keyed = key_alerts(rows, catalog)
    completeness = window_completeness(rows, keyed, now, dropped=dropped)
    window = completeness.report()
    out: ReconcileResult = {
        "window": window, "window_rows": len(rows), "conditions": 0, "filed": [], "updated": [],
        "reopened": [], "closed": [], "unrouted": [], "capped": 0, "counted": 0,
        "refused": completeness.refused, "refused_senders": completeness.senders[:20],
        "open_per_key_max": 0, "legacy_open": 0, "close_capped": 0,
        "errors": []}
    errors = out["errors"]
    exceptions = frozenset((e["component"], e["condition"]) for e in spec["exceptions"])
    work = conditions([k for k in keyed if k.alert.when >= day], exceptions)
    try:
        listing = tracker.marked()
    except Exception as exc:  # noqa: BLE001 - an unreadable listing files nothing (never a duplicate)
        errors.append(f"listing: {failure_summary(exc)}")
        return out
    opened: dict[str, list[JsonObj]] = {}
    history: dict[str, list[JsonObj]] = {}
    legacy: list[int] = []
    for row in sorted(listing, key=_number):
        user = row.get("user")
        if not (isinstance(user, dict) and cast(JsonObj, user).get("login") == spec["author"]):
            continue
        key = issue_key(_text(row.get("body")))
        if key:
            (opened if row.get("state") == "open" else history).setdefault(key, []).append(row)
        elif row.get("state") == "open":
            legacy.append(_number(row))

    out["conditions"] = len(work)
    for g in work:
        key = key_text(g.key)
        try:
            row = next(iter(opened.get(key, [])), None)
            if row is None:
                for candidate in reversed(history.get(key, [])):
                    if (candidate.get("state_reason") == "not_planned"
                            and any(_text(c.get("body")).startswith(DUPLICATE_MARKER)
                                    for c in tracker.comments(_number(candidate)))):
                        continue
                    row = candidate
                    break
            if row is None:
                if len(out["filed"]) >= NEW_ISSUE_CAP:
                    out["capped"] += 1
                    continue
                c = catalog.components[g.component]
                routed = c.owning_repo in routable
                labels = [spec["label"], spec["priority_label"],
                          *(spec["ready_labels"] if routed else [spec["person_label"]])]
                if not routed:
                    out["unrouted"].append(key)
                if not apply:
                    out["filed"].append(0)
                    continue
                number = tracker.create({"title": f"Alert: {g.component}: {g.condition}"[:200],
                                         "labels": labels, "body": render_condition_body(g, c, routed, log)})
                out["filed"].append(number)
                opened[key] = [{"number": number}]
                text, fresh = render_evidence(g, "", log)
                tracker.comment(number, text)
                out["counted"] += fresh
                continue
            number = _number(row)
            closed = _parse_iso(row.get("closed_at"))
            if row.get("state") != "open" and (row.get("state_reason") == "not_planned"
                                               or closed is None or g.latest.when <= closed):
                continue  # closed, and either a person ruled it out or it has not fired since
            notes = tracker.comments(number)
            note = next((c for c in notes if EVIDENCE_MARKER in _text(c.get("body"))), None)
            text, fresh = render_evidence(g, _text(note.get("body")) if note else "", log)
            if not fresh:
                continue
            if not apply:
                out["updated"].append(number)
                continue
            if row.get("state") != "open":
                tracker.update(number, {"state": "open"})
                opened[key] = [row]
                tracker.comment(number, "This condition fired again after the issue was closed, so the alert "
                                        "intake reopened it: the fix did not stop it at the source.")
                out["reopened"].append(number)
            else:
                out["updated"].append(number)
            if note is None:
                tracker.comment(number, text)
            else:
                tracker.edit_comment(cast(int, note["id"]), text)
            out["counted"] += fresh
        except Exception as exc:  # noqa: BLE001 - recorded; the next pass retries
            errors.append(f"{key}: {failure_summary(exc)}")
    attempts = 0

    def close(number: int, comment: str, *, state_reason: str = "completed") -> bool:
        nonlocal attempts
        if attempts >= CLOSE_ISSUE_CAP:
            out["close_capped"] += 1
            return False
        attempts += 1
        try:
            if apply:
                if not any(c.get("body") == comment for c in tracker.comments(number)):
                    tracker.comment(number, comment)
                tracker.update(number, {"state": "closed", "state_reason": state_reason})
            out["closed"].append(number)
        except Exception as exc:  # noqa: BLE001 - recorded; the next pass retries
            errors.append(f"close {number}: {failure_summary(exc)}")
            return False
        return True

    legacy_open = len(legacy)
    if completeness.complete:
        for issues in opened.values():
            canonical = _number(issues[0])
            for duplicate in issues[1:]:
                duplicate_note = f"{DUPLICATE_MARKER} Duplicate of #{canonical}."
                if close(_number(duplicate), duplicate_note, state_reason="not_planned") and apply:
                    issues.remove(duplicate)
        for number in legacy:
            retired = ("Retired: filed without an `alert-key` marker. The alert intake keeps one issue "
                       "per (component, alert class) under that marker; any condition still firing is "
                       "filed there.")
            if close(number, retired, state_reason="not_planned") and apply:
                legacy_open -= 1
        seen = {key_text(k.key) for k in keyed if not k.refusal}
        for key, issues in opened.items():
            created = _parse_iso(issues[0].get("created_at")) if issues else None
            if (any(_number(row) not in out["closed"] for row in issues[1:])
                    or key in seen or created is None or created > now - timedelta(hours=QUIET_HOURS)):
                continue
            if close(_number(issues[0]),
                     f"Done: no alert record of `{key}` for {QUIET_HOURS}h (record: `{log}`, {len(rows)} "
                     f"records read from {window['from']} to {window['to']}, covered throughout: "
                     f"{window['probes']} coverage probes, largest gap {window['max_gap_hours']} h). The "
                     "alert intake closes it and reopens it if the condition fires again.") and apply:
                issues.clear()
    out["open_per_key_max"] = max(map(len, opened.values()), default=0)
    out["legacy_open"] = legacy_open
    return out


def intake(spec: AlertIntakeSpec, *, store: Store, tracker: Tracker, routable: frozenset[str],
           emit: Emit, now: datetime | None = None) -> dict[str, object]:
    """The host's alert intake pass over the configured log and published registry."""
    def reconcile(window: LogWindow, at: datetime, apply: bool) -> ReconcileResult:
        return file_conditions(window.rows, tracker, published_catalog(store, spec["registry"]), routable,
                               spec, now=at, apply=apply, dropped=window.dropped)

    return run_alert_intake(
        read_window=lambda at: read_window(store, spec["log"], at, QUIET_HOURS), reconcile=reconcile,
        failure_fields=lambda exc: {"error": failure_summary(exc)}, emit=emit, apply=spec["apply"], now=now)
