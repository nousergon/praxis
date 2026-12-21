"""The alert intake: one issue per (component, condition) from the typed alert record, closed after
48 quiet hours, over the configured alert log and the published registry. Each failure class the
prose-keyed intake had is a test named for it."""

from __future__ import annotations

import json
import secrets
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest

from praxis import alerts as ap
from praxis import issue_spec
from praxis.records import ALERT_RECORD, AlertIntakeSpec, json_sequence

NOW = datetime(2026, 12, 15, 3, 0, tzinfo=UTC)
#: Deployment-shaped values are generated per run, so no fixture reads as a real bucket.
BUCKET = secrets.token_hex(4)
LOG = f"s3://{BUCKET}/alerts/"
REGISTRY = f"s3://{BUCKET}/registry/"
SPEC: AlertIntakeSpec = {
    "log": LOG,
    "registry": REGISTRY,
    "label": "area:alerts",
    "author": "example[bot]",
    "ready_labels": ["ready", "complexity:mid"],
    "person_label": "triage",
    "priority_label": "P0",
    "exceptions": [],
    "apply": True,
}
BOX_UNIT = {"systemd_unit": "box-health.service", "hostname": "box"}
ROWS: dict[str, dict[str, object]] = {
    "box-health": {
        "origin": "systemd:box-health.service",
        "owning_repo": "dashboard",
        "log_location": "journald:box-health.service",
        "runbook": "runbooks/box.md",
    },
    "box-child": {"origin": "systemd:box-health.service", "parent_component": "box-health"},
    "probe-a": {"origin": "systemd:shared.timer", "owning_repo": "ops"},
    "probe-b": {"origin": "systemd:shared.timer", "owning_repo": "ops"},
    "watchdog": {
        "origin": "repo/infrastructure/lambdas/watchdog/deploy.sh",
        "substrate": "lambda",
        "owning_repo": "data",
    },
    "canary": {"origin": "~/Library/LaunchAgents/ai.example.canary.plist", "owning_repo": "config"},
}
CATALOG = ap.Catalog({cid: (data, f"{REGISTRY}{cid}.yaml") for cid, data in ROWS.items()})
ROUTABLE = frozenset({"dashboard", "data"})


def row(
    ago_h: float,
    body: str,
    severity: str = "critical",
    *,
    runtime: dict[str, object] | None = None,
    n: int = 0,
    **kw: object,
) -> ap.Alert:
    when = NOW - timedelta(hours=ago_h) + timedelta(seconds=n)
    detail = {
        "occurred_at": when.isoformat(),
        "source": "box-health",
        "severity": severity,
        "severity_raw": severity,
        "body": body,
        "state": "opened",
        "alert_class": "box_health",
        "runtime": BOX_UNIT if runtime is None else runtime,
        **kw,
    }
    return ap.Alert(when, detail, f"{LOG}dt={when.date()}/log-{ago_h}-{n}", f"ev-{ago_h}-{n}")


def probes(*spans: tuple[float, float], every: float = 1.0) -> list[ap.Alert]:
    """Transport liveness probe rows (the log's coverage markers), by default over the whole 48 h."""
    out: list[ap.Alert] = []
    for frm, to in spans or ((48.0, 0.0),):
        h = frm
        while h >= to:
            out.append(
                row(
                    h,
                    "probe",
                    "info",
                    runtime={},
                    origin=ap.COVERAGE_ORIGIN,
                    source="probe",
                    alert_class=None,
                )
            )
            h -= every
    return sorted(out, key=lambda a: a.when)


class Tracker:
    """The tracker as the REST API shows it: issues by number, comments by id."""

    def __init__(self) -> None:
        self.issues: dict[int, dict[str, object]] = {}
        self.notes: dict[int, list[dict[str, object]]] = {}
        self.writes: list[str] = []
        self.next = 900

    def marked(self) -> list[dict[str, object]]:
        return [dict(i) for i in self.issues.values()]

    def create(self, payload: dict[str, object]) -> int:
        self.next += 1
        self.issues[self.next] = {
            "number": self.next,
            "state": "open",
            "state_reason": None,
            "closed_at": None,
            "created_at": NOW.isoformat(),
            "user": {"login": SPEC["author"]},
            **payload,
        }
        self.writes.append(f"create {self.next}")
        return self.next

    def update(self, number: int, payload: dict[str, object]) -> None:
        self.issues[number].update(payload)
        self.writes.append(f"update {number} {payload.get('state')}")

    def comments(self, number: int) -> list[dict[str, object]]:
        return list(self.notes.get(number, []))

    def comment(self, number: int, body: str) -> None:
        self.notes.setdefault(number, []).append(
            {"id": 5000 + sum(map(len, self.notes.values())), "body": body}
        )
        self.writes.append(f"comment {number}")

    def edit_comment(self, comment_id: int, body: str) -> None:
        for notes in self.notes.values():
            for note in notes:
                if note["id"] == comment_id:
                    note["body"] = body
        self.writes.append(f"edit {comment_id}")


def file(rows: list[ap.Alert], t: Tracker, *, apply: bool = True) -> ap.ReconcileResult:
    return ap.file_conditions(rows, t, CATALOG, ROUTABLE, SPEC, now=NOW, apply=apply)


def quiet(_run: str, _step: str, _outcome: str, /, **_fields: object) -> None:
    pass


def evidence(t: Tracker, number: int) -> str:
    return next(str(n["body"]) for n in t.notes[number] if ap.EVIDENCE_MARKER in str(n["body"]))


def age(t: Tracker, number: int, hours: float) -> None:
    t.issues[number]["created_at"] = (NOW - timedelta(hours=hours)).isoformat()


def test_prose_variation_of_one_condition_files_one_issue() -> None:
    """One failure became many issues while the key came from the message."""
    bodies = [
        "health alert:\n - timer job failing: emit.timer",
        "health alert:\n - memory pressure",
        "positions stale for 4 account(s), run 7f3a",
        "positions stale for 5 account(s), run 0b4e",
    ]
    rows = [row(4 - i, body, n=i) for i, body in enumerate(bodies)]
    t = Tracker()
    out = file(rows, t)
    assert out["filed"] == [901] and out["conditions"] == 1 and out["errors"] == []
    issue = t.issues[901]
    assert issue["title"] == "Alert: box-health: box_health"
    assert ap.issue_key(str(issue["body"])) == "box-health/box_health"
    assert "Seen **4** times" in evidence(t, 901)
    t.writes.clear()
    assert file(rows, t)["filed"] == [] and t.writes == []  # same window: nothing new, nothing written
    out = file([*rows, row(0.5, "yet another wording")], t)
    assert out["filed"] == [] and out["updated"] == [901] and out["counted"] == 1
    assert "Seen **5** times" in evidence(t, 901) and len(t.notes[901]) == 1  # one comment, edited


def test_info_and_unstated_severity_are_never_filed_as_p0() -> None:
    """A send with no stated severity was read as a warning and filed."""
    fills = [
        row(1, "[INFO] BUY 279 @ 52.78", "warning", severity_raw=None, n=1),
        row(1, "[INFO] SELL", "info", n=2),
    ]
    t = Tracker()
    out = file(fills, t)
    assert out["filed"] == [] and t.writes == [] and out["refused"] == {"severity:unknown": 1}
    out = file([*fills, row(0.5, "disk 94%", "error")], t)
    assert out["filed"] == [901] and "P0" in cast(list[str], t.issues[901]["labels"])
    assert "severity `error`" in str(t.issues[901]["body"])


def test_issue_body_carries_the_evidence_pointer_and_registry_row() -> None:
    """Drafters could not reach the alert evidence: the body names the log objects, the registry
    row, the logs and the runbook, and the owning repository on a Repo line."""
    rows = [row(3, "first wording"), row(1, "latest wording")]
    t = Tracker()
    file(rows, t)
    issue = t.issues[901]
    body = str(issue["body"])
    assert issue["labels"] == ["area:alerts", "P0", "ready", "complexity:mid"]
    assert issue_spec.repo_lines(body, repo_org="example") == {"dashboard"}
    assert f"registry row `{REGISTRY}box-health.yaml`" in body
    assert f"`{rows[0].location}` event `{rows[0].event_id}`" in body
    assert f"`{rows[1].location}` event `{rows[1].event_id}`" in body
    assert "journald:box-health.service" in body and "runbooks/box.md" in body
    assert "sent by `systemd_unit=box-health.service`" in body
    assert rows[1].location in evidence(t, 901)


def test_unresolvable_component_is_refused_with_a_reason_never_guessed() -> None:
    rows = [
        row(1, "x", runtime={"hostname": "box"}, n=1),  # an old producer: no runtime resource
        row(1, "x", runtime={"systemd_unit": "nobody.service"}, n=2),
        row(1, "x", runtime={"systemd_unit": "shared.service"}, n=3),  # two rows claim it
        row(1, "x", source=None, alert_class=None, n=4),
        row(1, "x", "info", runtime={"hostname": "box"}, n=5),  # info never counts
        row(1, "x", runtime={"hostname": "box"}, state="cleared", n=6),
    ]  # nor a clear
    t = Tracker()
    out = file(rows, t)
    assert out["filed"] == [] and t.writes == []
    assert out["refused"] == {"identity:no_runtime": 1, "identity:unregistered": 1, "identity:ambiguous": 1,
                              "condition:no_condition": 1}
    assert "identity:unregistered: systemd_unit=nobody.service source=box-health" in out["refused_senders"]
    assert {stage.split(":")[1] for stage in out["refused"]} == set(ap.REFUSALS)


def test_runtime_resolves_through_each_scheduler_and_a_child_answers_to_its_parent() -> None:
    assert CATALOG.resolve({"runtime": {"systemd_unit": "box-health.service"}}) == ("box-health", "")
    assert CATALOG.resolve({"runtime": {"lambda_function_name": "watchdog"}}) == ("watchdog", "")
    assert CATALOG.resolve({"runtime": {"launchd_label": "ai.example.canary"}}) == ("canary", "")
    workflow = ap.Catalog({"w": ({"origin": "repo/.github/workflows/x.yml"}, "p")})
    ref = "org/repo/.github/workflows/x.yml@refs/heads/main"
    assert workflow.resolve({"runtime": {"github_workflow_ref": ref}}) == ("w", "")
    retired = ap.Catalog({"old": ({"origin": "systemd:a.service", "lifecycle": "retired"}, "p")})
    assert retired.resolve({"runtime": {"systemd_unit": "a.service"}}) == ("", "unregistered")


def test_a_condition_routed_outside_praxis_waits_for_a_person() -> None:
    t = Tracker()
    out = file(
        [
            row(
                1,
                "canary FAILED",
                "error",
                runtime={"launchd_label": "ai.example.canary"},
                source="router-canary",
                alert_class=None,
            )
        ],
        t,
    )
    labels = cast(list[str], t.issues[901]["labels"])
    assert out["unrouted"] == ["canary/router-canary"] and "triage" in labels and "ready" not in labels
    assert (
        issue_spec.repo_lines(str(t.issues[901]["body"]), repo_org="example") == set()
    )  # no Repo is guessed


def test_an_excepted_condition_is_never_filed() -> None:
    t = Tracker()
    spec: AlertIntakeSpec = {**SPEC, "exceptions": [{"component": "box-health", "condition": "box_health"}]}
    out = ap.file_conditions([row(1, "disk")], t, CATALOG, ROUTABLE, spec, now=NOW, apply=True)
    assert out["conditions"] == 0 and t.writes == []


def test_a_condition_quiet_for_48h_is_closed_and_one_that_fires_again_is_reopened() -> None:
    t = Tracker()
    file([row(1, "disk")], t)
    noise = [
        row(
            0.2,
            "canary FAILED",
            "error",
            runtime={"lambda_function_name": "watchdog"},
            source="watchdog",
            alert_class=None,
        )
    ]
    age(t, 901, 30)
    assert file([row(30, "disk"), *noise], t)["closed"] == []  # fired 30h ago: not quiet yet
    age(t, 901, 60)
    assert file([], t)["closed"] == []  # empty window: unknown
    cleared = row(10, "resolved", "info", state="cleared")
    assert file([cleared, *probes()], t)["closed"] == []  # a clear is still the condition sending
    for rows, current in ((noise, True), (noise + probes((48, 30), (19, 0)), False)):
        out = file(rows, t)
        assert (
            out["closed"] == [] and out["window"]["complete"] is False and out["window"]["current"] is current
        )
    out = file(noise + probes(), t)
    assert out["closed"] == [901] and t.issues[901]["state_reason"] == "completed"
    assert "no alert record of `box-health/box_health` for 48h" in str(t.notes[901][-1]["body"])
    t.issues[901]["closed_at"] = (NOW - timedelta(hours=2)).isoformat()
    out = file([row(0.5, "disk"), *noise], t)
    assert out["reopened"] == [901] and t.issues[901]["state"] == "open"
    t.issues[901].update(
        state="closed", state_reason="not_planned", closed_at=(NOW - timedelta(minutes=10)).isoformat()
    )
    assert file([row(0.1, "disk")], t)["reopened"] == [] and t.issues[901]["state"] == "closed"


def test_unmarked_alert_issues_retire_on_a_covered_pass() -> None:
    t = Tracker()
    old = t.create({"body": "<!-- alert-condition: f68101bdbb0899e5 -->"})
    unmarked = t.create({"body": "Old alert issue"})
    unrelated = t.create({"body": "Another author's issue", "user": {"login": "someone-else"}})
    stale = row(30, "disk")
    t.writes.clear()
    incomplete = file([stale], t)
    assert incomplete["legacy_open"] == 2 and incomplete["closed"] == [] and t.writes == []
    rows = [stale, row(1, "current alert", alert_class="heartbeat"), *probes()]
    dry = file(rows, t, apply=False)
    assert dry["legacy_open"] == 2 and dry["closed"] == [old, unmarked] and t.writes == []
    out = file(rows, t)
    (canonical,) = out["filed"]
    assert ap.issue_key(str(t.issues[canonical]["body"])) == "box-health/heartbeat"
    assert out["legacy_open"] == 0 and out["open_per_key_max"] == 1 and out["closed"] == [old, unmarked]
    for number in (old, unmarked):
        assert t.issues[number]["state"] == "closed" and t.issues[number]["state_reason"] == "not_planned"
        assert len(t.notes[number]) == 1
    assert t.writes.index(f"comment {old}") < t.writes.index(f"update {old} closed")
    assert t.issues[unrelated]["state"] == "open"


def test_duplicate_keyed_issues_close_into_the_oldest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ap, "CLOSE_ISSUE_CAP", 1)
    t = Tracker()
    body: dict[str, object] = {"body": "<!-- alert-key: box-health/box_health -->"}
    old, newer, newest = [t.create(body) for _ in range(3)]
    t.writes.clear()
    assert file([], t)["closed"] == [] and t.writes == []
    rows = [row(1, "disk"), *probes()]
    dry = file(rows, t, apply=False)
    assert dry["open_per_key_max"] == 3 and dry["closed"] == [newer] and t.writes == []
    out = file(rows, t)
    assert out["closed"] == [newer] and out["close_capped"] == 1 and out["open_per_key_max"] == 2
    assert t.issues[newer]["state_reason"] == "not_planned"
    assert f"#{old}" in str(t.notes[newer][-1]["body"])
    assert "Seen **1** times" in evidence(t, old)
    out = file(rows, t)
    assert out["closed"] == [newest] and out["open_per_key_max"] == 1
    t.issues[old].update(
        state="closed", state_reason="completed", closed_at=(NOW - timedelta(hours=2)).isoformat()
    )
    assert file([*rows, row(0.5, "fired again")], t)["reopened"] == [old]


def test_new_issues_per_pass_are_capped_and_an_unreadable_listing_files_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ap, "NEW_ISSUE_CAP", 1)
    t = Tracker()
    out = file([row(1, "a", alert_class="one"), row(1, "b", alert_class="two", n=1)], t)
    assert len(out["filed"]) == 1 and out["capped"] == 1

    class Down(Tracker):
        def marked(self) -> list[dict[str, object]]:
            raise OSError("tracker unavailable")

    down = Down()
    out = file([row(1, "x")], down)
    assert out["filed"] == [] and down.writes == [] and out["errors"] == ["listing: OSError"]


class Store:
    """The configured log and published registry as object URLs."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def read(self, url: str) -> bytes:
        return self.objects[url]

    def keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self.objects if k.startswith(prefix))


def published(rows: list[ap.Alert]) -> Store:
    log = "".join(
        json.dumps({"id": a.event_id, "time": a.when.isoformat(), "detail": a.detail}) for a in rows
    )
    registry = {
        f"{REGISTRY}{cid}.yaml": json.dumps({"component_id": cid, **data}).encode()
        for cid, data in ROWS.items()
    }
    return Store(
        {
            f"{LOG}dt={NOW.date()}/part-1": log.encode(),
            **registry,
            f"{REGISTRY}example__console.descriptor.yaml": b"title: not a registry row\n",
        }
    )


def test_the_pass_reads_the_configured_log_and_published_registry_and_is_report_only_until_applied() -> None:
    events: list[str] = []

    def emit(_run: str, _step: str, outcome: str, **_fields: object) -> None:
        events.append(outcome)

    t = Tracker()
    rows = [row(1, "disk"), *probes((2.5, 0))]
    report = ap.intake(
        {**SPEC, "apply": False}, store=published(rows), tracker=t, routable=ROUTABLE, emit=emit, now=NOW
    )
    assert report["status"] == "incomplete" and report["filed"] == 1 and t.writes == []
    report = ap.intake(SPEC, store=published(rows), tracker=t, routable=ROUTABLE, emit=emit, now=NOW)
    assert report["filed"] == 1 and f"{LOG}dt={NOW.date()}/part-1" in str(t.issues[901]["body"])
    assert events == ["incomplete", "incomplete"]


@pytest.mark.parametrize(
    "broken",
    [
        {f"{REGISTRY}watchdog.yaml": b"component_id: [unclosed"},
        {f"{REGISTRY}again.yaml": json.dumps({"component_id": "watchdog"}).encode()},
    ],
)
def test_an_unreadable_or_duplicated_registry_row_makes_the_pass_an_error(broken: dict[str, bytes]) -> None:
    """A partial catalog would refuse its components' alerts as unregistered."""
    store = published([row(1, "disk")])
    store.objects.update(broken)
    t = Tracker()
    report = ap.intake(SPEC, store=store, tracker=t, routable=ROUTABLE, emit=quiet, now=NOW)
    assert report["status"] == "error" and t.writes == []


def test_an_unreadable_log_is_a_red_run_record_never_a_quiet_one() -> None:
    class Unreadable(Store):
        def keys(self, prefix: str) -> list[str]:
            raise OSError("AccessDenied")

    report = ap.intake(SPEC, store=Unreadable({}), tracker=Tracker(), routable=ROUTABLE, emit=quiet, now=NOW)
    assert report["status"] == "error" and report["error"] == "OSError"


def test_a_damaged_log_record_never_hides_the_records_after_it() -> None:
    timed = '"time": "2026-12-15T01:00:00Z", "detail": {}'
    text = f'{{"id": "a", {timed}}}{{"id": "b", {timed}}}\n{{"id": broken\n{{"id": "c", {timed}}}\n[1]'
    records, dropped = json_sequence(text, ALERT_RECORD)
    assert [r.id for r in records] == ["a", "b", "c"] and dropped == 2


@pytest.mark.parametrize("invalid", [
    b'{"id": "no-time", "detail": {"body": "disk"}}',
    b'{"id": "naive", "time": "2026-12-15T01:00:00", "detail": {"body": "disk"}}',
    b'{"id": "no-detail", "time": "2026-12-15T01:00:00Z"}',
    b'{"id": broken',
])
def test_a_rejected_record_between_healthy_probes_closes_nothing_and_reports_the_loss(invalid: bytes) -> None:
    """A quiet window is evidence only when every stored record was read: a record that did not
    decode, or decoded without a zoned time or a detail, may be the condition firing, so its issue
    stays open and the run reports the loss instead of a quiet log."""
    t = Tracker()
    file([row(1, "disk")], t)
    age(t, 901, 60)
    healthy = probes()
    store = published(healthy)
    part = f"{LOG}dt={NOW.date()}/part-1"
    lines = store.objects[part].replace(b"}{", b"}\n{").split(b"\n")
    middle = len(lines) // 2
    store.objects[part] = b"\n".join([*lines[:middle], invalid, *lines[middle:]])
    report = ap.intake(SPEC, store=store, tracker=t, routable=ROUTABLE, emit=quiet, now=NOW)
    window = cast(dict[str, object], report["window"])
    assert report["closed"] == 0 and report["status"] == "incomplete"
    assert window["refused"] == {"decode": 1}
    assert t.issues[901]["state"] == "open"
    clean = ap.intake(SPEC, store=published(healthy), tracker=t, routable=ROUTABLE, emit=quiet, now=NOW)
    assert clean["closed"] == 1 and t.issues[901]["state"] == "closed"


@pytest.mark.parametrize(("runtime", "kw", "stage"), [
    ({"systemd_unit": "shared.service", "hostname": "box"}, {}, "identity:ambiguous"),
    ({"systemd_unit": "unknown.service", "hostname": "box"}, {}, "identity:unregistered"),
    ({}, {}, "identity:no_runtime"),
    (None, {"alert_class": None, "source": None}, "condition:no_condition"),
    (None, {"severity_raw": None}, "severity:unknown"),
])
def test_an_event_neither_keyed_nor_proven_quiet_in_a_covered_window_closes_nothing_and_pages(
        runtime: dict[str, object] | None, kw: dict[str, object], stage: str) -> None:
    """Coverage once counted only decode refusals: an event that decoded but could not be keyed to
    one component and condition was invisible to it, so a quiet key closed while it may have been
    that event. An event of unknown severity was likewise read as quiet. Only a clear or a stated
    info bypasses accounting; every other stage feeds the one completeness verdict and refused count."""
    t = Tracker()
    file([row(1, "disk")], t)
    age(t, 901, 60)
    unkeyable = row(10, "disk", "critical", runtime=runtime, n=0, **kw)
    report = ap.intake(SPEC, store=published([*probes(), unkeyable]), tracker=t, routable=ROUTABLE,
                       emit=quiet, now=NOW)
    window = cast(dict[str, object], report["window"])
    assert window["covered"] is True and window["complete"] is False
    assert report["refused"] == {stage: 1} and window["refused"] == {stage: 1}
    assert report["closed"] == 0 and report["status"] == "incomplete" and t.issues[901]["state"] == "open"

