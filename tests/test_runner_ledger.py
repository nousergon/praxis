"""Integration tests require an explicitly supplied disposable Postgres database."""
from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import psycopg2
import psycopg2.extras
import pytest

from praxis import issue_spec
from praxis.ledger import (
    CLAIM_LOCK,
    CLAIM_LOCK_KEY,
    ENGINE,
    MERGE_CONFLICTED,
    THROTTLED_DEADLINE,
    Claim,
    Issue,
    Ledger,
    LostLease,
    ReasonCode,
    action,
    code,
    repeat_code,
    retry_spent,
    throttle_uncounted,
)
from praxis.records import (
    COMPLEXITIES,
    Acceptance,
    Complexity,
    ProposedIssue,
    Replacement,
    ReplacementRefused,
)
from praxis.run import Admission as run_admission

if TYPE_CHECKING:
    from praxis.run import Runner

DSN: str | None = os.environ.get("PRAXIS_TEST_DSN")


def _ready_issue(number: int) -> dict[str, Any]:
    """A fixture tracker issue: open, labelled ready, and replacement-shaped, so its target is the
    row's own (`issue_spec.claim_refusal`)."""
    return {"number": number, "state": "open", "labels": [{"name": "ready"}],
            "body": issue_spec.REFILE_PREFIX + " -->"}


#: The admission of a runner whose rows are fixtures: every issue reads open and ready, and the
#: operator's commands land (`run.Admission`, which every `Runner` requires).
READY = run_admission(tracker="example/tracker", ready_label="ready", routable=None, read_issue=_ready_issue)


@pytest.fixture
def ledger() -> Ledger:
    assert DSN, "Set PRAXIS_TEST_DSN to a disposable database; SQL tests must not skip"
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS praxis CASCADE")
        cur.execute("DROP SCHEMA IF EXISTS nousergon CASCADE")
        cur.execute("DROP TABLE IF EXISTS test_gate_runs")
    store = Ledger(DSN)
    store.install()
    return store


def test_gate_run_table_does_not_leak_across_ledger_fixtures(request: pytest.FixtureRequest) -> None:
    assert DSN
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS test_gate_runs (run_id text PRIMARY KEY)")
        cur.execute("INSERT INTO test_gate_runs (run_id) VALUES ('previous-fixture') ON CONFLICT DO NOTHING")

    store = cast(Ledger, request.getfixturevalue("ledger"))
    assert store.execute("SELECT to_regclass('test_gate_runs') AS table_name") == [{"table_name": None}]


def issue(
    number: int = 1,
    *,
    priority: int = 99,
    complexity: Complexity = "low",
    target_repo: str = "",
    defaults: Sequence[str] = (),
    marks: tuple[str, ...] = (),
    files: Sequence[str] | None = None,
) -> Issue:
    """One admissible issue. Each number declares its own file unless `files` says otherwise, so
    items in flight together never overlap (`IN_FLIGHT_OVER`) unless a test means them to."""
    declared = list(files) if files is not None else [
        "src/example.py" if number == 1 else f"src/example_{number}.py"]
    return Issue(repo="example/project", issue=number, files=declared,
                 checks=["python -m pytest"], acceptance=["Returns the expected result"],
                 visibility="public", complexity=complexity, priority=priority,
                 target_repo=target_repo, defaults=tuple(defaults), marks=marks)


def _must_claim(
    ledger: Ledger,
    lease_seconds: int = 60,
    *,
    complexities: tuple[str, ...] = ("low", "mid", "high"),
    lane: str = "codex",
    visibilities: tuple[str, ...] = ("public", "private"),
    item: str | None = None,
    declined: tuple[str, ...] = (),
    jobs: tuple[str, ...] = (),
) -> Claim:
    claim = ledger.claim(
        lease_seconds,
        complexities=complexities,
        lane=lane,
        visibilities=visibilities,
        item=item,
        declined=declined,
        jobs=jobs,
    )
    assert claim is not None
    return claim


def policy_runner(ledger: Ledger, *, policy: bool = True) -> Runner:
    from test_runner import MODELS, Adapters

    from praxis.run import Runner
    from praxis.work_policy import load

    work_policy: dict[str, Any] = {
        "lanes": [{"lane": name, "draft": row["draft"], "visibility": row["visibility"]}
                  for name, row in MODELS.items()],
        "draft": ["codex"],
        "review": ["claude-api"],
    }
    config = load({"models": MODELS, "work_policy": work_policy})
    return Runner(ledger, Adapters(), lease_seconds=60, models=config["models"],
                  reviewers=config["review"], work_policy=work_policy if policy else None, admission=READY)


def test_install_adds_policy_columns_without_replacing_existing_runs(ledger: Ledger) -> None:
    ledger.admit(issue())
    claim = _must_claim(ledger)
    ledger.execute("ALTER TABLE praxis.runs DROP COLUMN policy_rule, DROP COLUMN policy_sha")
    ledger.install()
    ledger.install()
    row = ledger.execute("SELECT * FROM praxis.runs WHERE run_id=%s", (claim.token,))[0]
    assert row["policy_rule"] is None and row["policy_sha"] is None
    assert row["issue"] == 1


@pytest.mark.parametrize(("policy", "waived"), [(False, False), (False, True), (True, False), (True, True)])
def test_every_review_records_policy_provenance_and_terminal_updates_preserve_it(
    ledger: Ledger, policy: bool, waived: bool,
) -> None:
    run = policy_runner(ledger, policy=policy)
    ledger.admit(issue(complexity="low" if waived else "mid"))
    assert run.once() == "landed"
    row = ledger.execute("SELECT * FROM praxis.runs")[0]
    assert row["policy_sha"] == run.policy_sha
    assert row["policy_rule"] == (("tests_alone" if waived else "required") if policy else None)
    assert bool(ledger.execute("SELECT * FROM praxis.model_policy")) == policy


def test_worker_archives_changed_policy_once_without_rewriting_old_copy(ledger: Ledger) -> None:
    run = policy_runner(ledger)
    assert run.once() == "idle"
    first = ledger.execute("SELECT * FROM praxis.model_policy ORDER BY model,complexity,visibility")
    assert len(first) == 18
    row = next(r for r in first if (r["model"], r["complexity"], r["visibility"]) ==
               ("codex", "mid", "public"))
    assert (row["may_draft"], row["review"], row["reviewers"]) == (True, "required", ["claude-api"])
    assert row["ruling"] is None and row["ruled_at"] is None and row["validator_flag"] is None
    assert all(not r["may_draft"] for r in first if r["model"] != "codex")
    assert policy_runner(ledger).once() == "idle"  # a new process reads the same policy
    assert ledger.execute("SELECT * FROM praxis.model_policy ORDER BY model,complexity,visibility") == first
    old_sha = run.policy_sha
    run.review_waiver = {"active": True, "drafters": ["codex"], "until": "2999-01-01T00:00:00Z"}
    assert run.once() == "idle"
    assert run.policy_sha != old_sha
    assert ledger.execute("SELECT * FROM praxis.model_policy WHERE policy_sha=%s "
                          "ORDER BY model,complexity,visibility", (old_sha,)) == first
    assert ledger.execute("SELECT review FROM praxis.model_policy "
                          "WHERE policy_sha=%s AND model='codex' AND complexity='mid' "
                          "AND visibility='public'",
                          (run.policy_sha,)) == [{"review": "tests_alone"}]


def test_no_reviewer_waits_count_each_selection_per_lane_and_sweep_day(ledger: Ledger) -> None:
    run = policy_runner(ledger)
    run.reviewers = ["codex"]  # no opposite-family reviewer
    assert run.once() == "budget_stop"
    assert run.once() == "budget_stop"
    now = datetime.now(UTC)
    day = ledger.calendar.day(now)
    ledger.record_selection(now, {"result": "idle", "drafters": ["codex"]})
    ledger.record_selection(now, {"result": "wait: no allowed drafter with an allowed reviewer",
                                  "drafters": ["other", "other"], "refusals": {"other": None}})
    ledger.record_selection(now - timedelta(days=1), {
        "result": "wait: no allowed drafter with an allowed reviewer",
        "drafters": ["codex"], "refusals": {"codex": None}})
    report = ledger.publish_daily(day, package_lines=0, agent_lanes=(), tracker_key=None)
    assert report["no_reviewer_waits"] == {"codex": 2, "other": 1}
    assert ledger.daily(day - timedelta(days=1))["no_reviewer_waits"] == {"codex": 1}


def test_no_reviewer_waits_are_not_lost_between_concurrent_workers(ledger: Ledger) -> None:
    now = datetime.now(UTC)
    selection = {"result": "wait: no allowed drafter with an allowed reviewer", "drafters": ["lane"],
                 "refusals": {"lane": None}}

    def _record(_: int) -> None:
        ledger.record_selection(now, selection)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(_record, range(6)))
    assert ledger.daily(ledger.calendar.day(now))["no_reviewer_waits"] == {"lane": 6}


def test_missing_spec_cannot_enter_ready(ledger: Ledger) -> None:
    with pytest.raises(ValueError, match="checks"):
        ledger.admit(Issue("example/project", 1, ["a.py"], [], ["Works"], "public", "low"))
    with pytest.raises(ValueError, match="files"):
        ledger.admit(Issue("example/project", 1, [""], ["pytest"], ["Works"], "public", "low"))
    assert ledger.preview() == []


def test_an_issue_with_no_declared_files_enters_ready(ledger: Ledger) -> None:
    """No Files paths: no edit surface is declared and the route's gate is the bound."""
    assert ledger.admit(Issue("example/project", 1, [], ["pytest"], ["Works"], "public", "low"))
    assert [row["issue"] for row in ledger.preview()] == [1]


def test_claim_is_atomic_and_fenced(ledger: Ledger) -> None:
    ledger.admit(issue())

    def _claim(_: int) -> Claim | None:
        return Ledger(ledger.dsn).claim(60)

    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(_claim, range(2)))
    assert sum(c is not None for c in claims) == 1
    claim = next(c for c in claims if c is not None)
    assert ledger.get("example/project", 1)["stage"] == "claimed"
    with pytest.raises(LostLease):
        ledger.advance(replace(claim, token="wrong"), "drafted", head="a" * 40)
    assert ledger.get("example/project", 1)["stage"] == "claimed"


def test_expired_claim_ends_needs_fix_and_cannot_land(ledger: Ledger) -> None:
    ledger.admit(issue())
    claim = _must_claim(ledger)
    assert ledger.execute("SELECT run_id FROM praxis.runs")[0]["run_id"] == claim.token
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    assert ledger.recover() == 1
    with pytest.raises(LostLease):
        ledger.advance(claim, "drafted", head="a" * 40)
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix"
    assert row["reason"] == "lease expired; inspect external effects before retry"
    assert ledger.claim(60) is None
    run = ledger.execute("SELECT * FROM praxis.runs")[0]
    assert run["outcome"] == "needs_fix" and run["ended_at"] is not None


def test_admit_never_overwrites_an_existing_claim(ledger: Ledger) -> None:
    ledger.admit(issue())
    claim = _must_claim(ledger)
    assert ledger.admit(issue()) == ""
    assert ledger.get(claim.repo, claim.issue)["claim_token"] == claim.token


def test_order_fit_and_preview_do_not_claim(ledger: Ledger) -> None:
    ledger.admit(issue(2, priority=5))
    ledger.admit(issue(1, priority=1))
    assert [r["issue"] for r in ledger.preview()] == [1, 2]
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert _must_claim(ledger).issue == 1


def test_canary_reads_ordered_lane_candidates_and_recorded_outcome(ledger: Ledger) -> None:
    repo = "example/project"
    ledger.admit(issue(1, priority=1, marks=("red_line",)))
    ledger.admit(issue(2, priority=2))
    ledger.admit(issue(3, priority=3))
    ledger.admit(replace(issue(4, priority=0), repo="example/other"))

    def candidates() -> list[dict[str, object]]:
        return ledger.canary_candidates(
            repo, complexities=["low"], visibilities=["public"], declined=["red_line"], limit=1,
        )

    assert candidates() == [{"repo": repo, "issue": 2}]
    claim = _must_claim(ledger, item=f"{repo}#2")
    assert candidates() == [{"repo": repo, "issue": 3}]
    ledger.advance(claim, "needs_fix", reason="checks did not pass")
    assert ledger.recorded_reason(repo, 2) == "checks did not pass"
    assert ledger.recorded_reason(repo, 99) is None


def test_qualification_evidence_is_appended_to_praxis_rows_only(ledger: Ledger) -> None:
    ledger.admit(issue(1))
    before = len(ledger.get("example/project", 1)["history"])
    ledger.record_evidence("example/project", 1, {"run_id": "r1", "issues": []})
    history = ledger.get("example/project", 1)["history"]
    assert len(history) == before + 1
    assert history[-1]["event"] == "host_qualification"
    assert history[-1]["evidence"] == {"run_id": "r1", "issues": []}
    ledger.record_evidence("example/project", 99, {"run_id": "r1"})  # unknown item: no row, no error
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO praxis.issue_ledger
            (repo,issue,stage,engine,lane,owner,reason,since,updated_at)
            VALUES ('example/project',2,'ready','other-engine','','sweep','held',now(),now())""")
    other = ledger.get("example/project", 2)["history"]
    ledger.record_evidence("example/project", 2, {"run_id": "r1"})
    assert ledger.get("example/project", 2)["history"] == other


def test_reuse_schema_preserves_legacy_rows(ledger: Ledger) -> None:
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO praxis.issue_ledger
            (repo,issue,stage,lane,owner,reason,since,updated_at)
            VALUES ('example/legacy',99,'building','old','sweep','held',now(),now())""")
    ledger.install()
    assert ledger.claim(60) is None
    assert ledger.get("example/legacy", 99)["stage"] == "building"


def test_explicit_adoption_only_takes_free_legacy_ready_row(ledger: Ledger) -> None:
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO praxis.issue_ledger
            (repo,issue,stage,lane,owner,reason,since,updated_at)
            VALUES ('tracker',77,'ready','','sweep','prepared',now(),now())""")
    row = Issue("tracker", 77, ["src/example.py"], ["pytest"], ["Works"], "private", "mid",
                target_repo="example/code")
    assert ledger.admit(row) == ""
    assert ledger.admit(row, adopt_ready=True) == "adopted"
    assert ledger.get("tracker", 77)["history"][-1]["reason"] == "adopted legacy ready issue"
    assert _must_claim(ledger).repo == "tracker"
    assert ledger.admit(row, adopt_ready=True) == ""


def test_complexity_filter_preserves_high_issue_for_other_lane(ledger: Ledger) -> None:
    ledger.admit(replace(issue(1), complexity="high", priority=0))
    ledger.admit(replace(issue(2), complexity="mid", priority=1))
    assert _must_claim(ledger, complexities=("low", "mid")).issue == 2
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert _must_claim(ledger).issue == 1


def later() -> datetime:
    return datetime.now(UTC) + timedelta(seconds=5)


def requeue(ledger: Ledger, keys: list[tuple[str, int]], **kwargs: Any) -> int:
    """`requeue_outcomes` as an intake pass calls it, cut off at its own instant (by default the
    test's current one), counting the rows moved to ready."""
    now = kwargs.pop("now", datetime.now(UTC))
    return ledger.requeue_outcomes(keys, now=now, before=kwargs.pop("before", now),
                                   environment=kwargs.pop("environment", ""), **kwargs).ready


def test_spec_blocked_and_issue_unclear_with_restored_context_return_to_ready(ledger: Ledger) -> None:
    context = "Issue context: "
    restored = ["Returns the expected result", context + "A minimal input reproduces the failure"]
    scenarios: tuple[tuple[str, dict[str, Any], dict[str, Any], bool, bool], ...] = (
        ("to_agent: fix (spec_blocked): missing context", {}, {}, True, True),
        ("the drafter says unclear", {}, {}, True, True),
        ("to_agent: fix (draft_failed): the drafter says unclear", {}, {}, True, False),
        ("draft: ValueError", {}, {}, True, False),
        ("spec_blocked: missing context", {}, {"acceptance": ["An updated criterion"]}, True, False),
        ("spec_blocked: missing context", {}, {"holder": "worker"}, False, False),
        ("spec_blocked: missing context", {"acceptance": [context + "Prior evidence"]}, {}, True, False),
        ("spec_blocked: missing context", {},
         {"lease_until": datetime.now(UTC) + timedelta(hours=1)}, False, False),
        ("spec_blocked: missing context", {}, {"engine": "other"}, False, False),
        ("spec_blocked: missing context", {"adopt": {}}, {}, False, False),
        ("spec_blocked: missing context", {}, {"stage": "ready"}, False, False),
    )
    repo = issue().repo
    fresh: dict[tuple[str, int], dict[str, Any]] = {}
    for number, (reason, previous, fields, _, _) in enumerate(scenarios, 1):
        current = issue(number)
        ledger.admit(current)
        ledger.execute("""
            UPDATE praxis.issue_ledger SET stage=%s,reason=%s,specification=%s,engine=%s,lease_until=%s,
              holder=%s,claim_token='previous',chain_error=true,hold='{"old":true}'::jsonb,done_at=now(),
              history=jsonb_build_array(jsonb_build_object('stage','needs_fix','at',now(),'reason',%s::text))
            WHERE repo=%s AND issue=%s""",
            (fields.get("stage", "needs_fix"), reason,
             psycopg2.extras.Json(current.specification() | previous),
             fields.get("engine", ENGINE), fields.get("lease_until"), fields.get("holder", ""),
             reason, repo, number))
        fresh[repo, number] = current.specification() | {"acceptance": fields.get("acceptance", restored)}

    for refused in ("reconcile", "gate_could_not_run", cast(ReasonCode, "unknown")):
        with pytest.raises(ValueError, match=f"not issue rewrite reasons: {refused}"):
            ledger.refresh_specifications(fresh, retry_reasons=(refused,), context_prefix=context)

    def refresh() -> tuple[int, int]:
        return ledger.refresh_specifications(fresh, retry_reasons=("spec_blocked", "issue_unclear"),
                                             context_prefix=context)

    with ThreadPoolExecutor(2) as workers:
        attempts = [workers.submit(refresh) for _ in range(2)]
        assert sorted(attempt.result() for attempt in attempts) == [(0, 0), (6, 2)]
    assert refresh() == (0, 0)

    for number, (reason, _, fields, refreshed, released) in enumerate(scenarios, 1):
        row = ledger.get(repo, number)
        assert (row["specification"] == fresh[repo, number]) == refreshed
        assert row["history"][0]["reason"] == reason
        if released:
            assert (row["stage"], row["reason"], row["claim_token"], row["hold"], row["chain_error"],
                    row["done_at"]) == ("ready", "specification refreshed", "", {}, False, None)
            assert len(row["history"]) == 2 and row["history"][-1]["stage"] == "ready"
            assert row["history"][-1]["held_reason"] == reason
        else:
            assert row["stage"] == fields.get("stage", "needs_fix")
            assert row["reason"] == reason and len(row["history"]) == 1


def test_spec_blocked_refresh_rolls_back_if_the_ready_transition_fails(ledger: Ledger) -> None:
    current = issue()
    ledger.admit(current)
    ledger.execute("UPDATE praxis.issue_ledger SET stage='needs_fix',reason='spec_blocked: missing context'")
    ledger.execute("ALTER TABLE praxis.issue_ledger ADD CHECK (stage <> 'ready')")
    fresh = current.specification() | {"acceptance": ["Context: Reproduce with an empty request"]}
    with pytest.raises(psycopg2.errors.CheckViolation):
        ledger.refresh_specifications({(current.repo, current.issue): fresh},
                                      retry_reasons=("spec_blocked",), context_prefix="Context: ")
    row = ledger.get(current.repo, current.issue)
    assert row["stage"] == "needs_fix" and row["specification"] == current.specification()


def test_a_retry_failure_is_requeued_by_the_next_pass_not_held_to_the_next_sweep_day(ledger: Ledger) -> None:
    """2026-12-22: a draft refused at 19:01Z was re-claimed at 19:30Z. A retry is requeued by the
    first pass after it was written, whatever the sweep day; one written during the pass (after its
    cutoff) waits for the next pass."""
    ledger.admit(issue())
    cutoff = datetime.now(UTC)
    ledger.advance(_must_claim(ledger), "needs_fix", reason="draft: ValueError")
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=cutoff) == 0
    assert ledger.get("example/project", 1)["stage"] == "needs_fix"
    assert requeue(ledger, [("example/project", 1)], reason="retry") == 1
    assert ledger.get("example/project", 1)["stage"] == "ready"


CHECKS_FAILURE = "draft refused before push: draft checks red: tests red | failing: test_total"
DRAFT_FAILURE = "draft: ValueError"
GATE = ('draft: adapter command failed: python exited 1: GateCouldNotRun: python '
        'exited 2: {"error": "TimeoutExpired"}')
CLOSED_PULL = "pull request closed unmerged: https://github.example/pull/7"
FAILED_PROPOSAL = "agent job failed: proposal refused by review: the split leaves out refunds"


def test_a_fixable_failure_gets_one_more_draft_by_another_model_then_stops_for_an_agent(
    ledger: Ledger,
) -> None:
    """At most two drafts: a fixable failure goes back to the shared queue for a model other than
    its last drafter; the second counted failure stays needs_fix with its action and code leading
    its reason, once."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    first = CHECKS_FAILURE
    ledger.advance(_must_claim(ledger, lane="codex"), "needs_fix", reason=first)
    assert requeue(ledger, keys, reason="requeued after one failure", before=later()) == 1
    assert ledger.claim(60, lane="codex") is None
    claim = _must_claim(ledger, lane="deepseek")
    assert claim.failures == (first,)
    second = DRAFT_FAILURE
    ledger.advance(claim, "needs_fix", reason=second)
    assert requeue(ledger, keys, reason="again", before=later()) == 0
    assert requeue(ledger, keys, reason="again", before=later()) == 0
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("needs_fix", "to_agent: fix (draft_failed): " + second)


def test_an_item_only_its_last_drafter_may_draft_is_retried_there_once_not_stranded(
    ledger: Ledger,
) -> None:
    """A counted failure waits for another model only while one can claim: when its last drafter is
    the only lane that may draft it, the runner retries it there, and the second counted failure
    still stops it for an agent (2026-12-15: three high items sat ready for 3 days)."""
    run = policy_runner(ledger)  # codex alone drafts
    ledger.admit(issue())
    keys = [("example/project", 1)]
    first = CHECKS_FAILURE
    ledger.advance(_must_claim(ledger, lane="codex"), "needs_fix", reason=first)
    assert requeue(ledger, keys, reason="requeued after one failure", before=later()) == 1
    assert ledger.claim(60, lane="codex") is None
    picked = run.pick()
    assert not isinstance(picked, str)
    claim = picked[0]
    assert (claim.issue, claim.failures) == (1, (first,))
    ledger.advance(claim, "needs_fix", reason=first)
    assert requeue(ledger, keys, reason="again", before=later()) == 0
    assert ledger.get("example/project", 1)["reason"].startswith("to_agent: fix (checks_red): ")


def two_drafter_runner(ledger: Ledger, *, gated: bool, decline: tuple[str, ...] = (),
                       configured: list[str] | None = None) -> Runner:
    """A codex worker while claude-api, also configured to draft low and mid, is gated (its credit
    refused; codex then lands low items on checks alone) or busy (it runs in its own lane worker)."""
    from test_runner import MODELS, Adapters

    from praxis.run import Runner

    class Gated(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().invoke(step, payload)
            return {**result, "credit": {"claude-api": {"allowed": False}}} if step == "budget" else result

    models = {**MODELS, "claude-api": {**MODELS["claude-api"], "decline": list(decline)}}
    return Runner(ledger, Gated() if gated else Adapters(), lease_seconds=60, models=models,
                  drafters=["codex", "claude-api"] if gated else ["codex"], reviewers=["claude-api"],
                  configured=configured or ["codex", "claude-api"], admission=READY)


def _fail_once_on_codex(ledger: Ledger, item: Issue) -> None:
    ledger.admit(item)
    ledger.advance(_must_claim(ledger, lane="codex"), "needs_fix", reason=CHECKS_FAILURE)
    assert requeue(ledger, [("example/project", 1)], reason="requeued", before=later()) == 1


@pytest.mark.parametrize("gated", [True, False], ids=["other_drafter_gated", "other_drafter_busy"])
def test_a_drafter_does_not_retry_its_own_failure_while_another_configured_drafter_may_draft_it(
    ledger: Ledger, gated: bool,
) -> None:
    """The same-drafter retry is for an item no other configured drafter may ever draft; one that is
    only gated or busy now still may, so the item waits for it (praxis#90 review)."""
    _fail_once_on_codex(ledger, issue())  # low: claude-api is configured to draft it
    assert two_drafter_runner(ledger, gated=gated).pick() == ("budget_stop" if gated else "idle")
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_an_alternate_omitted_only_by_an_unexpired_draft_until_still_blocks_the_same_lane_retry(
    ledger: Ledger,
) -> None:
    """A dated override narrows tonight's order, not who may draft: claude-api, in the standing list
    but omitted until tomorrow, drafts the item when the override expires, so codex does not spend
    the item's last attempt on its own failure meanwhile (praxis#90 second review)."""
    from test_runner import MODELS

    from praxis.run import draft_order, eligible_drafters

    now = datetime.now(UTC)
    config = {"draft": ["codex", "claude-api"],
              "draft_until": {"order": ["codex"], "until": (now + timedelta(days=1)).isoformat()}}
    assert draft_order(config, now, MODELS) == ["codex"]
    assert eligible_drafters(config, now, MODELS) == ["codex", "claude-api"]
    _fail_once_on_codex(ledger, issue())  # low: claude-api's row drafts it
    run = two_drafter_runner(ledger, gated=False, configured=eligible_drafters(config, now, MODELS))
    assert run.pick() == "idle"
    assert ledger.get("example/project", 1)["stage"] == "ready"
    expired = {**config, "draft_until": {"order": ["codex"], "until": (now - timedelta(days=1)).isoformat()}}
    assert draft_order(expired, now, MODELS) == eligible_drafters(expired, now, MODELS)


@pytest.mark.parametrize(("complexity", "marks", "decline"), [
    ("high", (), ()),  # claude-api's row never drafts high
    ("low", ("secrets",), ("secrets",)),  # claude-api's row declines the item's mark
], ids=["complexity", "declined_mark"])
def test_a_drafter_retries_its_own_failure_when_no_other_configured_drafter_may_draft_it(
    ledger: Ledger, complexity: str, marks: tuple[str, ...], decline: tuple[str, ...],
) -> None:
    _fail_once_on_codex(ledger, replace(issue(marks=marks), complexity=complexity))
    picked = two_drafter_runner(ledger, gated=False, decline=decline).pick()
    assert not isinstance(picked, str)
    assert (picked[0].issue, picked[0].failures) == (1, (CHECKS_FAILURE,))


@pytest.mark.parametrize(("reason_code", "reason", "then"), [
    pytest.param("token_limit", "draft refused before push: draft response hit the output token limit",
                 "to_agent: split", marks=pytest.mark.reason("token_limit")),
    ("issue_unclear", "review did not pass at the exact head: the reviewer says unclear: which page?",
     "to_agent: rewrite"),
    ("found_done_refused", "found done refused by review: the total is still wrong", "to_agent: close"),
    ("spec_blocked", "spec_blocked: the drafter says blocked: needs .github/workflows/ci.yml",
     "to_agent: rewrite"),
    ("out_of_scope_files", "out_of_scope_files: draft changed 1 file(s) outside the issue files: outside.txt",
     "to_agent: rewrite"),
])
def test_an_item_level_failure_stops_for_an_agent_with_no_retry(
    ledger: Ledger, reason_code: ReasonCode, reason: str, then: str,
) -> None:
    """A failure that says the item itself must change gets no second draft."""
    ledger.admit(issue())
    ledger.advance(_must_claim(ledger), "needs_fix", reason=reason)
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == reason_code
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    evidence = reason.removeprefix(f"{reason_code}: ")
    assert ledger.get("example/project", 1)["reason"] == f"{then} ({reason_code}): {evidence}"


@pytest.mark.parametrize(("reason_code", "reason"), [
    ("claimed_done_gate_red", "claimed_done_gate_red: the landing gate exited 1"),
    ("no_cross_family_reviewer", "no_cross_family_reviewer: no reviewer of another family is configured"),
])
def test_a_reason_that_waits_for_a_person_is_never_requeued(
    ledger: Ledger, reason_code: ReasonCode, reason: str,
) -> None:
    """A red gate at an unchanged base, or an item with no opposite-family reviewer, is fixed by a
    person or the base, never by another draft."""
    ledger.admit(issue())
    ledger.advance(_must_claim(ledger), "needs_fix", reason=reason)
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == reason_code
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    assert ledger.get("example/project", 1)["reason"] == reason


def stopped(
    ledger: Ledger,
    number: int = 1,
    *,
    priority: int = 99,
    target_repo: str = "",
    defaults: Sequence[str] = (),
    marks: tuple[str, ...] = (),
) -> str:
    """An admitted item stopped for an agent at the output token limit; its to_agent reason."""
    ledger.admit(issue(number, priority=priority, target_repo=target_repo, defaults=defaults, marks=marks))
    ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix",
                   reason="draft refused before push: draft response hit the output token limit")
    requeue(ledger, [("example/project", number)], reason="retry", before=later())
    return str(ledger.get("example/project", number)["reason"])


def test_an_agent_lane_takes_an_item_stopped_for_an_agent_before_any_ready_item(ledger: Ledger) -> None:
    """Brian 12-11 16:21Z: the next agent addresses the specific flagged issue. Only an agent lane
    claims a to_agent row, ahead of ready work, and its job brief is the stop itself."""
    job = stopped(ledger, 1)
    ledger.admit(issue(2, priority=0))
    assert ledger.claim(60, lane="deepseek", item="example/project#1") is None
    claim = _must_claim(ledger, lane="codex", jobs=COMPLEXITIES)
    assert (claim.issue, claim.job) == (1, job)
    assert job.startswith("to_agent: split (token_limit): ")
    ready = _must_claim(ledger, lane="codex", jobs=COMPLEXITIES)
    assert (ready.issue, ready.job) == (2, "")


def test_a_refreshed_agent_job_needs_a_new_verdict_before_a_public_lane_can_claim_it(ledger: Ledger) -> None:
    current = issue()
    ledger.admit(current)
    assert ledger.publish(lambda _: ("private", "private: initial verdict")) == 1
    stopped(ledger)
    key = (current.repo, current.issue)
    fresh = current.specification() | {"visibility": "public", "acceptance": ["Context: check a small input"]}

    assert ledger.refresh_specifications({key: fresh}, retry_reasons=("spec_blocked",),
                                         context_prefix="Context: ") == (1, 0)
    assert ledger.claim(60, lane="public-lane", jobs=COMPLEXITIES, visibilities=("public",)) is None

    def recheck(specification: dict[str, Any]) -> tuple[str, str]:
        assert specification == fresh
        return "public", "public: refreshed text checked"

    assert ledger.publish(recheck) == 1
    claim = _must_claim(ledger, lane="public-lane", jobs=COMPLEXITIES, visibilities=("public",))
    assert claim.job.startswith("to_agent: split") and claim.visibility == "public"


def test_agent_jobs_no_configured_agent_lane_may_claim_are_counted_in_the_run_metrics(
    ledger: Ledger,
) -> None:
    """praxis#93 review: agent lanes take agent jobs at every complexity, so what can strand one is a
    visibility or mark no agent lane takes. The run metrics count such jobs next to `ready`, so a
    stranded job shows as a number, not as silence."""
    stopped(ledger, 1)
    stopped(ledger, 2, marks=("secrets",))
    stopped(ledger, 3)
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("""UPDATE praxis.issue_ledger SET specification=specification
            || '{"complexity": "high"}' WHERE issue=1""")
        cur.execute("""UPDATE praxis.issue_ledger SET specification=specification
            || '{"visibility": "private"}' WHERE issue=3""")
    every: list[str] = list(COMPLEXITIES)
    public = {"jobs": every, "visibility": ["public"], "decline": ["secrets"]}
    assert ledger.unclaimable_agent_jobs((), tracker_key=None) == 3
    # the declined mark and the private item
    assert ledger.unclaimable_agent_jobs((public,), tracker_key=None) == 2
    private = {"jobs": every, "visibility": ["private"], "decline": []}
    assert ledger.unclaimable_agent_jobs((public, private), tracker_key=None) == 1
    # A filter that takes only some complexities (a waiver's) strands the others, as claim does.
    assert ledger.unclaimable_agent_jobs(({**public, "jobs": ["low", "mid"]},), tracker_key=None) == 3
    assert _must_claim(ledger, lane="codex", visibilities=("public",), declined=("secrets",),
                       jobs=COMPLEXITIES).issue == 1  # the high job is claimable, so not counted
    day = ledger.calendar.day(datetime.now(UTC))
    report = ledger.publish_daily(day, package_lines=0, agent_lanes=(public,), tracker_key=None)
    assert (report["unclaimable_agent_jobs"], report["ready"]) == (2, 0)
    with pytest.raises(ValueError, match="agent lanes"):
        ledger.unclaimable_agent_jobs(({"jobs": every, "visibility": ["everyone"], "decline": []},),
                                      tracker_key=None)
    with pytest.raises(ValueError, match="agent lanes"):
        ledger.unclaimable_agent_jobs(({"visibility": ["public"], "decline": []},), tracker_key=None)


def test_unclaimable_agent_jobs_ignores_rows_no_one_can_claim(ledger: Ledger) -> None:
    """2026-12-23: the stranded agent-job count read about 92 and never cleared, because it counted
    rows the claim never takes whatever the lanes: a former tracker's agent jobs and adopted pull
    requests. Only the configured tracker's agent jobs count, as `claim` filters them."""
    stopped(ledger, 1)
    stopped(ledger, 2)
    stopped(ledger, 3)
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("UPDATE praxis.issue_ledger SET repo='former/tracker' WHERE issue=2")
        cur.execute("""UPDATE praxis.issue_ledger SET specification=specification
            || '{"adopt": {"author_family": "f"}}' WHERE issue=3""")
    assert ledger.unclaimable_agent_jobs((), tracker_key="example/project") == 1
    assert ledger.unclaimable_agent_jobs((), tracker_key=None) == 2  # no tracker: every agent job


def test_legacy_proposal_review_refusal_receives_one_repair(ledger: Ledger) -> None:
    stopped(ledger, 1)
    claim = _must_claim(ledger, lane="codex", jobs=COMPLEXITIES)
    reason = "proposal refused by review: the split leaves out refunds"
    ledger.advance(claim, "needs_fix", reason=reason, evidence={"verdict": "findings"})
    keys = [("example/project", 1)]

    result = ledger.requeue_outcomes(keys, reason="intake", before=later(), now=datetime.now(UTC),
                                     environment="")
    assert (result.ready, result.agent_jobs) == (0, 1)
    assert ledger.claim(60, lane="codex", jobs=()) is None
    retry = _must_claim(ledger, lane="claude-api", jobs=COMPLEXITIES)
    assert retry.job == "to_agent: fix (agent_job_failed): " + FAILED_PROPOSAL
    ledger.advance(retry, "needs_fix", reason=reason, evidence={"proposal_checked": True})

    assert requeue(ledger, keys, reason="intake", before=later()) == 0
    assert ledger.claim(60, lane="codex", jobs=COMPLEXITIES) is None
    assert ledger.get(*keys[0])["reason"] == FAILED_PROPOSAL


def test_an_agent_job_that_fails_waits_for_a_person_never_another_agent(ledger: Ledger) -> None:
    """agent_job_failed: a job that ends without its action done is parked, so it never loops."""
    stopped(ledger, 1)
    claim = _must_claim(ledger, lane="codex", jobs=COMPLEXITIES)
    ledger.advance(claim, "needs_fix", reason="proposal refused by review: the split leaves out refunds",
                   evidence={"proposal_checked": True})
    row = ledger.get("example/project", 1)
    assert row["reason"] == FAILED_PROPOSAL
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    assert ledger.claim(60, lane="claude-api", jobs=COMPLEXITIES) is None
    assert ledger.get("example/project", 1)["stage"] == "needs_fix"


def test_an_agent_job_unclaimed_before_a_call_stays_stopped_for_the_next_agent(ledger: Ledger) -> None:
    job = stopped(ledger, 1)
    ledger.unclaim(_must_claim(ledger, lane="codex", jobs=COMPLEXITIES),
                   reason="credit closed before a call was sent")
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"], row["holder"]) == ("needs_fix", job, "")
    assert _must_claim(ledger, lane="claude-api", jobs=COMPLEXITIES).job == job


def test_a_refiled_agent_job_is_terminal_with_its_receipt(ledger: Ledger) -> None:
    stopped(ledger, 1)
    claim = _must_claim(ledger, lane="codex", jobs=COMPLEXITIES)
    ledger.advance(claim, "refiled", head="c" * 40, receipt={"filed": True, "issues": [7, 8]})
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reviewed_sha"], row["receipt"]["issues"]) == ("refiled", "c" * 40, [7, 8])
    assert ledger.daily(ledger.calendar.day(datetime.now(UTC)))["refiled"] == 1


def released(ledger: Ledger, keys: list[tuple[str, int]]) -> int:
    """Requeue a gate_could_not_run row held under one environment once the environment changes."""
    requeue(ledger, keys, reason="retry", before=later(), environment="pin-a")
    return requeue(ledger, keys, reason="gate retry", before=later(), environment="pin-b")


def test_the_next_claim_carries_the_earlier_counted_failures_oldest_first(ledger: Ledger) -> None:
    """The brief: the next drafter is told what failed before. A failure that says nothing about the
    draft (NO_RETRY_SPENT) is not part of it, and spends no draft."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    claim = _must_claim(ledger)
    assert claim.failures == ()
    first = CHECKS_FAILURE
    ledger.advance(claim, "needs_fix", reason=first)
    requeue(ledger, keys, reason="retry", before=later())
    gate = GATE
    ledger.advance(_must_claim(ledger, lane="deepseek"), "needs_fix", reason=gate)
    assert released(ledger, keys) == 1
    assert _must_claim(ledger, lane="gemini").failures == (first,)


def test_a_second_throttled_deadline_on_one_item_is_counted(ledger: Ledger) -> None:
    """The throttle is read for the whole service cgroup, which a draft's own gate runs share, so a
    draft that burns CPU itself could reach every deadline throttled and loop through uncounted setup
    holds, each spending model calls. The first throttled deadline on an item is uncounted; once the
    item's history holds one, the next is an ordinary counted deadline that spends an attempt."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    first = _must_claim(ledger)
    assert throttle_uncounted(first.runner_faults)
    ledger.unclaim(first, reason=THROTTLED_DEADLINE)
    second = _must_claim(ledger)
    assert second.runner_faults == (THROTTLED_DEADLINE,) and second.failures == ()
    assert not throttle_uncounted(second.runner_faults)
    deadline = "draft refused before push: draft step deadline reached (setup_s=1 model_s=900)"
    ledger.advance(second, "needs_fix", reason=deadline)
    history = ledger.get("example/project", 1)["history"]
    outcomes = [(h["stage"], h.get("reason")) for h in history if h["stage"] in ("ready", "needs_fix")]
    assert outcomes[-2:] == [("ready", THROTTLED_DEADLINE), ("needs_fix", deadline)]
    assert history[-1]["reason_code"] == "draft_failed"
    assert requeue(ledger, keys, reason="retry", before=later()) == 1
    assert _must_claim(ledger, lane="deepseek").failures == (deadline,)


@pytest.mark.reason("setup_failed")
def test_a_recorded_runner_failure_is_never_fed_to_a_drafter_nor_counted(ledger: Ledger) -> None:
    """2026-12-22: a push the runner's Git could not authenticate was recorded as a counted
    `draft_failed` with Git's tail, and fed to the next drafter as the item's failure. Whatever
    code it was recorded under, a runner failure is neither in the brief nor an attempt; a push the
    remote rejected for its content is still both."""
    runner = ("draft: adapter command failed: python exited 1: CommandFailed: git exited 128: "
              "fatal: could not read Username for 'https://example.invalid': No such device")
    content = ("draft: adapter command failed: python exited 1: CommandFailed: git exited 1: "
               "! [remote rejected] HEAD -> praxis/x (pre-receive hook declined)")
    assert code(runner) == "setup_failed" and code(content) == "draft_failed"
    assert code("draft: adapter command failed: python exited 1: FileNotFoundError") == "setup_failed"
    ledger.admit(issue())
    keys = [("example/project", 1)]
    for _ in range(3):  # three runner failures under a counted code: none spends an attempt
        ledger.advance(_must_claim(ledger), "needs_fix", reason=runner, reason_code="draft_failed")
        assert requeue(ledger, keys, reason="retry", before=later()) == 1
    claim = _must_claim(ledger)
    assert claim.failures == () and claim.runner_faults == (runner,) * 3
    ledger.advance(claim, "needs_fix", reason=content)
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == "draft_failed"
    assert requeue(ledger, keys, reason="retry", before=later()) == 1
    assert _must_claim(ledger, lane="deepseek").failures == (content,)


@pytest.mark.parametrize("setup", [
    "setup failed before a model call: fetch: adapter command failed: git exited 128: fatal: x",
    "draft: adapter command failed: python exited 1: CommandFailed: git exited 128",
    "draft: adapter command failed: python exited 1: OSError",
])
@pytest.mark.reason("setup_failed")
def test_a_setup_failed_before_a_model_call_never_spends_one_of_the_items_attempts(
    ledger: Ledger, setup: str,
) -> None:
    """2026-12-08: a full disk failed Praxis's own Git setup on every claim, and 176 items that had
    already used their one requeue stayed needs_fix. A setup failure says nothing about the item:
    it never counts, so the item keeps its retry, and a real failure still counts."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    ledger.advance(_must_claim(ledger), "needs_fix", reason="draft: ValueError")
    assert requeue(ledger, keys, reason="first retry", before=later()) == 1
    ledger.advance(_must_claim(ledger, lane="deepseek"), "needs_fix", reason=setup)
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == "setup_failed"
    assert requeue(ledger, keys, reason="setup retry", before=later()) == 1
    assert ledger.get("example/project", 1)["stage"] == "ready"
    ledger.advance(_must_claim(ledger, lane="deepseek"), "needs_fix", reason="draft: ValueError")
    assert requeue(ledger, keys, reason="again", before=later()) == 0


@pytest.mark.parametrize("never_judged", [
    'draft: adapter command failed: python exited 1: GateCouldNotRun: python exited 2: '
    '{"error": "TimeoutExpired"}',
    "draft: adapter command failed: python exited 1: GateCouldNotRun: python exited 2: "
    "...bin/node] | 4: 0xee18b5",
    "draft refused before push: draft checks red: the landing gate did not finish before the "
    "draft step deadline",
    "checks did not pass at the exact head: the landing gate did not start before the step deadline",
])
def test_a_gate_that_never_judged_the_draft_never_spends_one_of_the_items_attempts(
    ledger: Ledger, never_judged: str,
) -> None:
    """2026-12-11: gates sharing one memory-capped service timed out, waited out their host permit
    or crashed, and 14 ready items that had already used their one requeue on such a failure stayed
    needs_fix while the ready queue sat at zero. A gate that never judged the draft says nothing
    about the item: it never counts, so the item keeps its retry; a real failure still counts."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    ledger.advance(_must_claim(ledger), "needs_fix", reason="draft: ValueError")
    assert requeue(ledger, keys, reason="first retry", before=later()) == 1
    ledger.advance(_must_claim(ledger, lane="deepseek"), "needs_fix", reason=never_judged)
    assert released(ledger, keys) == 1
    red = "draft refused before push: draft checks red: tests red"
    ledger.advance(_must_claim(ledger, lane="deepseek"), "needs_fix", reason=red)
    assert requeue(ledger, keys, reason="again", before=later()) == 0


def test_uncertain_landing_and_expired_lease_are_never_requeued(ledger: Ledger) -> None:
    for number, why in ((1, "land: ValueError; landing uncertain; reconcile remote before retry"),
                        (2, "lease expired; inspect external effects before retry")):
        ledger.admit(issue(number))
        claim = _must_claim(ledger)
        ledger.advance(claim, "needs_fix", reason=why)
    assert requeue(ledger, [("example/project", 1), ("example/project", 2)], reason="x", before=later()) == 0
    assert requeue(ledger, [], reason="x") == 0


def test_a_pull_request_waiting_on_merge_is_never_requeued_or_readmitted(ledger: Ledger) -> None:
    """A red line's pull request held open for a person's merge carries the issue: requeueing it
    would open a second pull request for the same issue."""
    from praxis.ledger import WAITING_ON_MERGE
    ledger.admit(issue())
    why = ("land refused before push: red line (held path .github/x.yml): "
           f"{WAITING_ON_MERGE} by Brian; https://github.com/example/project/pull/3")
    ledger.advance(_must_claim(ledger), "needs_fix", reason=why)
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    assert ledger.admit(issue(), adopt_ready=True) == ""
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and row["reason"] == why


def waiting(ledger: Ledger, number: int = 1, pull: int = 7, *, key: str = "example/project",
            **receipt: object) -> Claim:
    """Carry one item of tracker `key` to `pending_merge` with a pull request recorded, its receipt
    carrying any `receipt` fields."""
    ledger.admit(replace(issue(number), repo=key, target_repo="example/project"))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=pull,
                         receipt={"repo": "example/project", "url": f"https://github.example/pull/{pull}",
                                  **receipt})
    return claim


def uncertain_landing(ledger: Ledger, number: int = 1) -> Claim:
    """Carry one item through a landing that recorded its intent and then lost its answer."""
    ledger.admit(issue(number))
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.intend_landing(claim, head=head, intent={
        "repo": "example/project", "branch": "praxis/branch", "target": "main", "auto_merge": True})
    ledger.advance(claim, "needs_fix", chain_error=True, reason=(
        "land: GitHubError; landing uncertain; reconcile remote before retry"))
    return claim


def test_a_landing_whose_answer_was_lost_is_found_by_branch_and_waits_at_pending_merge(
    ledger: Ledger,
) -> None:
    """GitHub opened the pull request but the landing's answer was lost (2026-12-19 review): the
    intent recorded before opening finds it again by branch, so it waits at pending_merge, where
    the merge handoff and the pending-merge age alarm see it, never as an open pull request with
    no receipt."""
    claim = uncertain_landing(ledger)
    asked: list[dict[str, Any]] = []

    def find(intent: dict[str, Any]) -> dict[str, Any]:
        asked.append(intent)
        return {"state": "opened", "pull": 9, "url": "https://github.example/pull/9"}

    assert ledger.resolve_landings(find) == {"opened": 1, "unresolved": 0}
    assert asked[0]["branch"] == "praxis/branch" and asked[0]["run"] == claim.token
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["pull"], row["reason"]) == ("pending_merge", 9, "")
    assert row["receipt"]["auto_merge"] is True and row["receipt"]["head"] == "a" * 40
    assert row["history"][-1]["reason"] == "landing reconciled: its pull request was found by branch"
    assert ledger.pending()[0]["pull"] == 9
    assert ledger.execute("SELECT outcome FROM praxis.runs WHERE run_id=%s",
                          (claim.token,))[0]["outcome"] == "pending_merge"


def test_an_empty_lookup_is_never_proof_nothing_was_opened(ledger: Ledger) -> None:
    """A create call that timed out after GitHub accepted it was looked up before the pull request
    existed, read as unopened and requeued; GitHub then opened a pull request no record named
    (2026-12-19 review). An empty lookup leaves the landing parked, and a later pass finds it."""
    uncertain_landing(ledger)
    assert ledger.resolve_landings(lambda _: {"state": "unopened"}) == {"opened": 0, "unresolved": 1}
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and code(row["reason"]) == "reconcile"
    assert ledger.resolve_landings(lambda _: {"state": "opened", "pull": 9}) == {
        "opened": 1, "unresolved": 0}
    assert ledger.get("example/project", 1)["stage"] == "pending_merge"


@pytest.mark.parametrize("answer", ["ambiguous", "raise"])
def test_an_unanswered_or_ambiguous_landing_lookup_stays_parked_for_a_person(
    ledger: Ledger, answer: str,
) -> None:
    uncertain_landing(ledger)

    def find(_intent: dict[str, Any]) -> dict[str, Any]:
        if answer == "raise":
            raise OSError("lookup timed out")
        return {"state": answer}

    assert ledger.resolve_landings(find) == {"opened": 0, "unresolved": 1}
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and code(row["reason"]) == "reconcile"


def test_unresolvable_landings_never_starve_a_newer_one_of_its_lookup(ledger: Ledger) -> None:
    """A full page of lookups that stay unresolved kept its place and every newer landing went
    unasked (2026-12-19 review): each unresolved lookup is stamped, and the least recently asked
    go first."""
    uncertain_landing(ledger, 1)
    uncertain_landing(ledger, 2)
    asked: list[str] = []

    def find(intent: dict[str, Any]) -> dict[str, Any]:
        asked.append(intent["run"])
        return {"state": "ambiguous"}

    ledger.resolve_landings(find, limit=1)
    ledger.resolve_landings(find, limit=1)
    assert len(set(asked)) == 2


def test_a_lease_that_expired_mid_landing_is_never_resolved_by_branch(ledger: Ledger) -> None:
    """A lease that expired while the land step still ran was looked up before its pull request
    existed, read as unopened and requeued; the request then opened a pull request no record named
    (2026-12-19 review). Only a land step's own failure is resolved; an expiry stays parked."""
    ledger.admit(issue())
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.intend_landing(claim, head=head, intent={
        "repo": "example/project", "branch": "praxis/branch", "target": "main", "auto_merge": True})
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    assert ledger.recover() == 1
    assert ledger.resolve_landings(lambda _: {"state": "opened", "pull": 9}) == {
        "opened": 0, "unresolved": 0}
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and row["reason"].startswith("lease expired")


def test_an_intent_left_by_an_earlier_attempt_is_never_resolved(ledger: Ledger) -> None:
    """A requeued item keeps its old receipt until its next landing; only the attempt that wrote
    an intent may resolve it."""
    uncertain_landing(ledger)
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:  # a person sends it back to ready
        cur.execute("UPDATE praxis.issue_ledger SET stage='ready',claim_token='',reason='retry'")
    claim = _must_claim(ledger, lane="deepseek")  # the failed lane never retries its own draft
    ledger.advance(claim, "needs_fix", chain_error=True, reason=(
        "land: GitHubError; landing uncertain; reconcile remote before retry"))
    assert ledger.resolve_landings(lambda _: {"state": "opened", "pull": 9}) == {
        "opened": 0, "unresolved": 0}


def test_pending_merge_records_the_pull_request_and_leaves_no_lease(ledger: Ledger) -> None:
    waiting(ledger)
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["pull"], row["holder"], row["lease_until"], row["done_at"]) == (
        "pending_merge", 7, "", None, None)
    assert ledger.recover() == 0  # an expired-claim sweep never touches a waiting merge
    assert ledger.get("example/project", 1)["stage"] == "pending_merge"


def test_a_merged_pull_request_lands_the_item_only_after_github_reports_it(ledger: Ledger) -> None:
    waiting(ledger)
    counts = ledger.settle_merges(lambda _receipt: {"state": "open"})
    assert counts["open"] == 1 and ledger.get("example/project", 1)["stage"] == "pending_merge"
    counts = ledger.settle_merges(lambda _receipt: {"state": "merged"})
    row = ledger.get("example/project", 1)
    assert counts["merged"] == 1 and row["stage"] == "landed" and row["done_at"] is not None
    assert row["receipt"]["url"] == "https://github.example/pull/7"
    assert ledger.execute("SELECT outcome FROM praxis.runs WHERE run_id=%s",
                          (row["claim_token"],))[0]["outcome"] == "landed"


def test_a_head_githubs_update_branch_made_is_recorded_and_the_item_keeps_waiting(ledger: Ledger) -> None:
    """2026-12-22: an own pull request updated from its base gets a new head (GitHub's merge
    commit), and a ledger pinned to the old one read it unknown on every pass. A followed head the
    state step returns becomes the receipt's head; the wait, its age and its history are kept, and
    the next pass is given the new head. An unknown answer's head is never recorded."""
    old, new = "a" * 40, "c" * 40
    ledger.admit(issue(1))
    claim = _must_claim(ledger)
    ledger.advance(claim, "drafted", head=old)
    ledger.advance(claim, "reviewed", head=old)
    ledger.pending_merge(claim, head=old, pull=7, receipt={"repo": "example/project", "head": old})
    before = ledger.get("example/project", 1)
    assert ledger.settle_merges(lambda _receipt: {"state": "unknown", "head": "d" * 40})["unknown"] == 1
    ledger.execute("UPDATE praxis.issue_ledger SET stage='pending_merge' WHERE issue=1 RETURNING issue")
    seen: list[str] = []

    def inspect(receipt: dict[str, Any]) -> dict[str, Any]:
        seen.append(receipt["head"])
        return {"state": "open", "head": new}

    assert ledger.settle_merges(inspect)["open"] == 1
    ledger.settle_merges(inspect)
    row = ledger.get("example/project", 1)
    assert seen == [old, new] and row["stage"] == "pending_merge" and row["receipt"]["head"] == new
    assert [(move["from"], move["to"]) for move in row["receipt"]["followed"]] == [(old, new)]
    assert row["history"][: len(before["history"])] == before["history"]


def test_long_waiting_merges_never_starve_a_newer_one_of_its_handoff(ledger: Ledger) -> None:
    """The merge handoff runs only on the rows a pass reads, oldest wait first, so a full page of
    long waits kept every newer landing unread (2026-12-19 review): the least recently read go
    first."""
    waiting(ledger, 1, pull=1)
    waiting(ledger, 2, pull=2)
    read: list[int] = []

    def inspect(receipt: dict[str, Any]) -> dict[str, Any]:
        read.append(receipt["pull"])
        return {"state": "open"}

    ledger.settle_merges(inspect, limit=1)
    ledger.settle_merges(inspect, limit=1)
    assert sorted(read) == [1, 2]


def test_the_state_step_gets_the_row_it_settles_with_its_tracker_item(ledger: Ledger) -> None:
    """An operator's state step had to re-read the ledger for the row being settled, and
    settle_merges' own read order could page it out, so a merged pull request landed without its
    tracker close. Runner.reconcile hands the state adapter the row whole: the pull request's own
    repository and receipt, and the tracker item, which lives in another repository."""
    from test_runner import MODELS, Adapters

    from praxis.run import Runner

    ledger.admit(issue())
    claim = _must_claim(ledger)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7,
                         receipt={"repo": "example/code", "url": "https://github.example/pull/7"})

    class Recording(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "state":
                self.effects.append((step, dict(payload)))
                return {"state": "open"}
            return super().invoke(step, payload)

    adapters = Recording()
    assert Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY).reconcile()["open"] == 1
    asked = [payload for effect in adapters.effects
             if isinstance(effect, tuple) and effect[0] == "state"
             for payload in [cast(dict[str, Any], effect[1])]]
    assert len(asked) == 1
    assert asked[0]["item"] == {"repo": "example/project", "issue": 1}
    assert (asked[0]["repo"], asked[0]["pull"]) == ("example/code", 7)
    assert asked[0]["url"] == "https://github.example/pull/7"


def test_a_state_steps_refusal_reason_is_kept_on_the_row(ledger: Ledger) -> None:
    """An unknown state's reason from the state step was dropped, so the row said only "unknown":
    the refusal carries the step's reason."""
    waiting(ledger)
    ledger.settle_merges(lambda _p: {"state": "unknown", "reason": "recovered without its classification"})
    row = ledger.get("example/project", 1)
    assert row["reason"] == "pull request state unknown: recovered without its classification"


def test_claim_skips_an_item_whose_files_overlap_one_in_flight_until_it_lands(ledger: Ledger) -> None:
    """2026-12-22: three items that each created tests/test_store.py were claimed at once; one
    merged and the other two pull requests could never merge. An item whose Files overlap an item in
    flight in its repository waits ready, spending no attempt, until that item settles."""
    ledger.admit(issue(1, files=["tests/test_store.py"], priority=1))
    ledger.admit(issue(2, files=["src/b.py", "tests/test_store.py"], priority=2))
    ledger.admit(issue(3, priority=3))
    claim = _must_claim(ledger)
    assert claim.issue == 1
    assert _must_claim(ledger).issue == 3
    assert ledger.claim(60) is None
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7, receipt={"repo": "example/project", "url": "u"})
    assert ledger.claim(60) is None
    assert ledger.settle_merges(lambda _receipt: {"state": "merged"})["merged"] == 1
    assert _must_claim(ledger).issue == 2
    assert [h["stage"] for h in ledger.get("example/project", 2)["history"]] == ["ready", "claimed"]


class FakeGitHub:
    """A GitHub transport answering fixed reads by path, recording every call; a POST or PATCH is
    answered `{}` unless `fail` names its path, which raises once."""

    def __init__(self, reads: dict[str, object], fail: Sequence[str] = ()) -> None:
        self.reads = reads
        self.fail = list(fail)
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def __call__(self, method: str, path: str, body: dict[str, Any] | None = None) -> object:
        from praxis.github import GitHubError
        self.calls.append((method, path, body))
        if path in self.fail:
            self.fail.remove(path)
            raise GitHubError("HTTP 502", 502)
        if method == "GET":
            return self.reads.get(path.split("?", 1)[0], [])
        return {}

    def writes(self) -> list[tuple[str, str, dict[str, Any] | None]]:
        return [call for call in self.calls if call[0] != "GET"]


def landing_runner(ledger: Ledger, state: str | dict[str, Any], tracker: FakeGitHub,
                   repo: FakeGitHub) -> Runner:
    """A runner whose state step is a queue route answering `state` (a state, or a whole answer),
    over fake GitHub transports."""
    import sys

    from test_runner import MODELS

    from praxis.run import CommandAdapters, LandingCallbacks, LandingRoute, Runner

    answer = state if isinstance(state, dict) else {"state": state}
    route = LandingRoute(lambda _: {"allowed": True}, lambda _: {}, lambda _: dict(answer))
    callbacks = LandingCallbacks(lambda _step, _payload: "", "example/project", tracker,
                                 {"example/project": route}, repo_transport=lambda _repo: repo)
    steps = ("budget", "draft", "review", "check", "land", "state")
    adapters = CommandAdapters({step: [sys.executable, "-c", "print('{}')"] for step in steps}, 5,
                               landing=callbacks)
    return Runner(ledger, adapters, lease_seconds=60, models=MODELS, admission=READY)


@pytest.mark.reason("tracker_closed")
def test_a_pending_pull_request_whose_tracker_issue_closed_is_withdrawn_and_frees_its_files(
        ledger: Ledger) -> None:
    """system-ops#464: an open draft of a tracker issue a reviewed rewrite had closed stayed at
    pending_merge and held the replacement, which shares its files, as files_busy for hours. The
    row is withdrawn `tracker_closed`, its pull request left open for a person with one comment
    naming the closed issue and its replacement; a failed comment is retried and never moves the row."""
    waiting(ledger)
    ledger.admit(issue(2, files=["src/example.py"]))
    assert ledger.claim(60) is None
    tracker = FakeGitHub({
        "/repos/example/project/issues/1": {"number": 1, "state": "closed", "comments": 1},
        "/repos/example/project/issues/1/comments": [
            {"body": "Reviewed rewrite: replaced by https://github.com/example/project/issues/9."}],
    })
    repo = FakeGitHub({"/repos/example/project/pulls/7": UNARMED_PULL},
                      fail=["/repos/example/project/issues/7/comments"])
    runner = landing_runner(ledger, "open", tracker, repo)
    assert runner.reconcile()["tracker_closed"] == 1
    row = ledger.get("example/project", 1)
    assert row["stage"] == "withdrawn" and row["pull"] == 7 and row["receipt"]["repo"] == "example/project"
    assert row["history"][-1]["reason_code"] == "tracker_closed"
    assert "example/project#1 is closed; replaced by example/project#9" in row["reason"]
    assert [call[0] for call in repo.writes()] == ["POST"]
    runner.reconcile()
    runner.reconcile()
    posts = repo.writes()
    assert len(posts) == 2 and all(call[0] == "POST" for call in posts)
    assert posts[-1][2] is not None and "example/project#9" in posts[-1][2]["body"]
    assert "A person decides whether to close" in posts[-1][2]["body"]
    assert not any(call[0] == "PATCH" for call in repo.calls)
    assert _must_claim(ledger).issue == 2


#: An open pull request as GitHub reports it: unmerged, auto-merge off.
UNARMED_PULL: dict[str, object] = {"number": 7, "state": "open", "merged": False, "merged_at": None,
                                   "auto_merge": None}
#: A closed tracker issue whose last comment names its replacement.
CLOSED_TRACKER: dict[str, object] = {
    "/repos/example/project/issues/1": {"number": 1, "state": "closed", "comments": 1},
    "/repos/example/project/issues/1/comments": [{"body": "Replaced by #9."}],
}


@pytest.mark.parametrize("case", ["praxis_armed", "queued", "person_handed_off"])
def test_an_armed_or_queued_pull_request_whose_tracker_closed_is_never_withdrawn(
        ledger: Ledger, case: str) -> None:
    """A pull request armed for auto-merge or in a merge queue, by Praxis or by a person, still
    lands after its tracker issue closes, so its row is never withdrawn `tracker_closed`: it stays
    pending_merge, its landing to be settled and recorded, and nothing is commented or closed."""
    armed = {"enabled_by": {"login": "praxis-bot"}}
    cases: dict[str, dict[str, object]] = {
        "praxis_armed": {"/repos/example/project/pulls/7": {**UNARMED_PULL, "auto_merge": armed}},
        "queued": {"/repos/example/project/pulls/7": UNARMED_PULL,
                   "/repos/example/project/issues/7/timeline": [
                       {"event": "added_to_merge_queue", "created_at": "2026-12-01T00:00:00Z",
                        "actor": {"login": "praxis-bot"}}]},
        "person_handed_off": {"/repos/example/project/pulls/7": {
            **UNARMED_PULL, "auto_merge": {"enabled_by": {"login": "a-person"}}}},
    }
    reads = cases[case]
    answer: dict[str, Any] = ({"state": "open", "handoff": "a-person",
                               "reason": "handed off: a-person handed it to GitHub's merge"}
                              if case == "person_handed_off" else {"state": "open"})
    waiting(ledger)
    repo = FakeGitHub(reads)
    runner = landing_runner(ledger, answer, FakeGitHub(CLOSED_TRACKER), repo)
    assert runner.reconcile().get("tracker_closed", 0) == 0
    row = ledger.get("example/project", 1)
    assert row["stage"] == "pending_merge"
    assert all(entry.get("reason_code") != "tracker_closed" for entry in row["history"])
    assert repo.writes() == []


def test_a_pull_request_with_a_pending_async_merge_is_not_withdrawn_when_its_tracker_closes(
        ledger: Ledger) -> None:
    """A clean pull request Praxis handed to GitHub's merge by `merge-async` (answered `pending`, a
    repeat answered 409, or `enqueued` before the queue shows it) reads on GitHub as auto-merge off
    and out of the merge queue, yet still lands. Its row was withdrawn `tracker_closed` and its
    files freed while the merge ran. The receipt the ledger recorded says Praxis hands it
    (`policy.hands_merge`), whatever the handoff answered, so the row keeps waiting and GitHub is
    not even asked."""
    from praxis.policy import hands_merge

    assert hands_merge({"auto_merge": True, "red_lines": []})
    waiting(ledger, auto_merge=True, red_lines=[])
    repo = FakeGitHub({"/repos/example/project/pulls/7": UNARMED_PULL})
    runner = landing_runner(ledger, "open", FakeGitHub(CLOSED_TRACKER), repo)
    assert runner.reconcile().get("tracker_closed", 0) == 0
    row = ledger.get("example/project", 1)
    assert row["stage"] == "pending_merge"
    assert all(entry.get("reason_code") != "tracker_closed" for entry in row["history"])
    assert repo.calls == []


def test_a_red_line_pull_request_left_unarmed_is_withdrawn_when_its_tracker_closes(
        ledger: Ledger) -> None:
    """A receipt that asked to merge but records a red line is held, never handed, so the receipt
    alone never keeps its row: GitHub's unarmed answer decides, and it is withdrawn."""
    waiting(ledger, auto_merge=True, red_lines=[2])
    repo = FakeGitHub({"/repos/example/project/pulls/7": UNARMED_PULL})
    runner = landing_runner(ledger, "open", FakeGitHub(CLOSED_TRACKER), repo)
    assert runner.reconcile()["tracker_closed"] == 1
    assert ledger.get("example/project", 1)["stage"] == "withdrawn"


def test_a_pull_request_whose_state_cannot_be_read_is_never_withdrawn_when_its_tracker_closed(
        ledger: Ledger) -> None:
    """A failed read of the pull request, or an answer that does not report auto-merge, cannot show
    it unarmed, so its row keeps waiting rather than being withdrawn on a guess."""
    waiting(ledger)
    repo = FakeGitHub({"/repos/example/project/pulls/7": {"number": 7, "state": "open", "merged": False}})
    runner = landing_runner(ledger, "open", FakeGitHub(CLOSED_TRACKER), repo)
    assert runner.reconcile().get("tracker_closed", 0) == 0
    assert ledger.get("example/project", 1)["stage"] == "pending_merge"


def test_a_follow_up_whose_transport_fails_leaves_it_due_and_the_other_rows_run(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    """A token or transport error on one settled row's follow-up aborted every other due row of the
    pass. It is logged and left due; the rest still run."""
    from praxis import run
    rows: list[dict[str, Any]] = [
        {"repo": "example/project", "issue": 1, "stage": "landed", "reason": "", "pull": 7,
         "receipt": {}, "marker": "a"},
        {"repo": "example/project", "issue": 2, "stage": "landed", "reason": "", "pull": 8,
             "receipt": {}, "marker": "b"}]
    monkeypatch.setattr(ledger, "follow_ups", lambda: rows)
    done: list[int] = []

    def follow(_callbacks: object, row: dict[str, Any]) -> bool:
        if row["issue"] == 1:
            raise RuntimeError("token mint failed")
        done.append(int(row["issue"]))
        return True

    noticed: list[tuple[str, int, str]] = []
    monkeypatch.setattr(run, "follow_up", follow)
    def notice(repo: str, issue: int, marker: str) -> None:
        noticed.append((repo, issue, marker))

    monkeypatch.setattr(ledger, "noticed", notice)
    landing_runner(ledger, "open", FakeGitHub({}), FakeGitHub({})).reconcile()
    assert done == [2] and noticed == [("example/project", 2, "b")]


def test_a_replacement_named_as_repo_hash_or_tracker_key_is_quoted_in_the_withdrawal() -> None:
    """A replacement named `owner/repo#N` or in the tracker's `key-IN` form went unquoted in the
    withdrawal comment. Every form of the tracker's own issue is named; another repository's is not."""
    from praxis.github import issue_references
    text = ("See example/project#9, project-I10, https://github.com/example/project/issues/11, #12; "
            "not other/project#13, other/repo/issues/14 or subproject-I15.")
    assert issue_references("example/project", text) == {9, 10, 11, 12}


def test_a_landed_item_closes_its_earlier_open_pull_requests(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    """An item drafted more than once left its earlier pull requests open after a later one merged.
    Once one merges, every other open pull request Praxis opened for the same item is closed with
    one comment naming the merged one; another item's, or a person's branch, is left. A failed close
    is retried on the next pass and never moves the landed row."""
    from praxis import run
    def closed(*_args: object, **_kwargs: object) -> bool:
        return True

    monkeypatch.setattr(run, "close_landed", closed)
    waiting(ledger)
    pulls = [
        {"number": 5, "title": "Implement project-I1", "head": {"ref": "praxis/earlier"}},
        {"number": 6, "title": "Implement project-I2", "head": {"ref": "praxis/other"}},
        {"number": 7, "title": "Implement project-I1", "head": {"ref": "praxis/merged"}},
        {"number": 8, "title": "Implement project-I1", "head": {"ref": "person/branch"}},
    ]
    repo = FakeGitHub({"/repos/example/project/pulls": pulls}, fail=["/repos/example/project/pulls/5"])
    runner = landing_runner(ledger, "merged", FakeGitHub({}), repo)
    assert runner.reconcile()["merged"] == 1
    assert ledger.get("example/project", 1)["stage"] == "landed"
    runner.reconcile()
    runner.reconcile()
    assert ledger.get("example/project", 1)["stage"] == "landed"
    closes = [call for call in repo.writes() if call[0] == "PATCH"]
    assert closes == [("PATCH", "/repos/example/project/pulls/5", {"state": "closed"})] * 2
    comments = [call for call in repo.writes() if call[0] == "POST"]
    assert {call[1] for call in comments} == {"/repos/example/project/issues/5/comments"}
    body = comments[0][2]
    assert body is not None and "https://github.com/example/project/pull/7" in body["body"]


def test_an_item_declaring_no_files_overlaps_every_item_of_its_repository(ledger: Ledger) -> None:
    """An item with no Files bounds no edit surface, so it is never in flight beside another item
    of its target repository, in either direction; another repository's item is unaffected."""
    ledger.admit(issue(1, files=[], priority=1))
    ledger.admit(issue(2, priority=2))
    ledger.admit(issue(3, priority=3, target_repo="example/other"))
    assert _must_claim(ledger).issue == 1
    assert _must_claim(ledger).issue == 3
    assert ledger.claim(60) is None


def test_a_claim_waiting_on_the_claim_lock_sees_the_first_claims_files_in_flight(ledger: Ledger) -> None:
    """Two lanes claiming at once each saw the other's overlapping item still ready. The claim lock
    is its own statement before the claim, so the claim's snapshot is taken after the claim it
    waited on committed (inside the claim statement, the snapshot would predate the wait)."""
    assert DSN
    ledger.admit(issue(1, files=["tests/test_store.py"], priority=1))
    ledger.admit(issue(2, files=["tests/test_store.py"], priority=2))
    first = psycopg2.connect(DSN)
    try:
        with first.cursor() as cur:
            cur.execute(CLAIM_LOCK, (CLAIM_LOCK_KEY,))
            cur.execute("""UPDATE praxis.issue_ledger SET stage='claimed',holder='first',claim_token='first',
                lease_until=now()+interval '1 minute' WHERE issue=1""")
        with ThreadPoolExecutor(1) as pool:
            second = pool.submit(ledger.claim, 60, lane="second")
            deadline = datetime.now(UTC) + timedelta(seconds=10)
            while not ledger.execute("SELECT 1 FROM pg_locks WHERE locktype='advisory' AND NOT granted"):
                assert datetime.now(UTC) < deadline, "the second claim never waited on the claim lock"
            first.commit()
            assert second.result(timeout=30) is None
    finally:
        first.close()


def conflict_once(ledger: Ledger, lane: str) -> dict[str, Any]:
    """Claim item 1 on `lane`, carry it to `pending_merge`, and settle it as GitHub's conflict."""
    claim = _must_claim(ledger, lane=lane)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7,
                         receipt={"repo": "example/project", "url": "https://github.example/pull/7"})
    assert ledger.settle_merges(lambda _receipt: {"state": "conflicted"})["conflicted"] == 1
    return ledger.get("example/project", 1)


@pytest.mark.reason("merge_conflicted")
def test_merge_conflicted_a_pull_request_marked_superseded_is_redrafted_without_spending_an_attempt(
        ledger: Ledger) -> None:
    """2026-12-22: green pull requests that conflicted with main sat at pending_merge for a person.
    The state step marks such a pull request superseded; the item settles needs_fix, and the
    requeue sends it back to be drafted on the current base. Main moved under a sound draft,
    so the first conflict spends no attempt and the same lane may draft it again."""
    ledger.admit(issue())
    row = conflict_once(ledger, "codex")
    assert row["stage"] == "needs_fix" and row["reason"].startswith("merge_conflicted: ")
    entry = row["history"][-1]
    assert (entry["reason_code"], entry["pull"]) == ("merge_conflicted", 7)
    assert not retry_spent(row["history"])
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1
    assert _must_claim(ledger, lane="codex").issue == 1


def test_a_merge_conflict_before_a_relabel_does_not_count_the_first_one_after_it() -> None:
    history = [
        {"stage": "needs_fix", "reason": "merge_conflicted: #7", "reason_code": MERGE_CONFLICTED},
        {"stage": "ready", "relabelled": True},
    ]
    assert repeat_code(MERGE_CONFLICTED, history) == MERGE_CONFLICTED
    assert not retry_spent(history)


def test_a_merge_conflict_after_a_relabel_still_counts_its_own_repeat() -> None:
    history = [
        {"stage": "needs_fix", "reason": "merge_conflicted: #7", "reason_code": MERGE_CONFLICTED},
        {"stage": "ready", "relabelled": True},
        {"stage": "needs_fix", "reason": "merge_conflicted: #7", "reason_code": MERGE_CONFLICTED},
    ]
    assert repeat_code(MERGE_CONFLICTED, history) == "draft_failed"
    assert not retry_spent(history)


def test_a_repeated_merge_conflict_is_counted_so_the_attempt_cap_stops_it(ledger: Ledger) -> None:
    """An item whose pull request keeps conflicting must not be redrafted forever: the second
    conflict is counted, and the attempt cap stops the item for an agent."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    conflict_once(ledger, "a")
    assert requeue(ledger, keys, reason="retry", before=later()) == 1
    assert conflict_once(ledger, "b")["history"][-1]["reason_code"] == "draft_failed"
    assert requeue(ledger, keys, reason="retry", before=later()) == 1
    conflict_once(ledger, "c")
    assert requeue(ledger, keys, reason="retry", before=later()) == 0
    reason = ledger.get("example/project", 1)["reason"]
    assert reason.startswith("to_agent: fix (draft_failed): merge_conflicted")


@pytest.mark.reason("merge_closed")
def test_merge_closed_a_pull_request_closed_unmerged_is_needs_fix_for_a_person(ledger: Ledger) -> None:
    waiting(ledger)
    assert ledger.settle_merges(lambda _receipt: {"state": "closed"})["closed"] == 1
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix"
    assert row["reason"].startswith("pull request closed unmerged: https://github.example/pull/7")
    assert row["history"][-1]["reason_code"] == "merge_closed"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0


@pytest.mark.reason("merge_ejected")
def test_merge_ejected_a_merge_queue_ejection_is_needs_fix_and_retried(ledger: Ledger) -> None:
    waiting(ledger)
    assert ledger.settle_merges(lambda _receipt: {"state": "ejected"})["ejected"] == 1
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix"
    assert row["reason"].startswith("merge queue ejected the pull request: https://github.example/pull/7")
    assert row["history"][-1]["reason_code"] == "merge_ejected"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1


@pytest.mark.reason("checks_red")
def test_checks_red_a_required_check_failed_on_the_open_pull_request_is_needs_fix_and_retried(
        ledger: Ledger) -> None:
    """A pull request whose base branch's required check failed never merges: it settles now with
    the failed checks named, instead of waiting for the stuck-merge alarm."""
    waiting(ledger)
    answer = {"state": "checks_red", "reason": "required checks red: checks"}
    assert ledger.settle_merges(lambda _receipt: answer)["checks_red"] == 1
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and "required checks red: checks" in row["reason"]
    assert row["history"][-1]["reason_code"] == "checks_red"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1


def base_red_once(ledger: Ledger, lane: str) -> dict[str, Any]:
    """Claim item 1 on `lane`, carry it to `pending_merge`, and settle it as checks red on the base."""
    claim = _must_claim(ledger, lane=lane)
    head = "a" * 40
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=7,
                         receipt={"repo": "example/project", "url": "https://github.example/pull/7"})
    answer = {"state": "base_red", "reason": "required checks red outside the change: checks"}
    assert ledger.settle_merges(lambda _receipt: answer)["base_red"] == 1
    return ledger.get("example/project", 1)


@pytest.mark.reason("base_checks_red")
def test_a_required_check_already_red_on_the_base_is_not_counted_against_the_item(ledger: Ledger) -> None:
    """2026-12-23 on: six items stopped because a required check was red for a cause outside their
    files (an error or a failing test already on the base, a CI image that would not pull). Such a
    pull request settles `base_checks_red`: needs_fix, no attempt spent, no review round, and the
    same lane may draft it again on the current base."""
    ledger.admit(issue())
    row = base_red_once(ledger, "codex")
    assert row["stage"] == "needs_fix" and row["reason"].startswith("base_checks_red: ")
    assert row["history"][-1]["reason_code"] == "base_checks_red"
    assert not retry_spent(row["history"])
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1
    claim = _must_claim(ledger, lane="codex")
    assert (claim.issue, claim.failures, claim.review_failures) == (1, (), ())


def test_a_base_that_stays_red_counts_its_repeat_so_the_attempt_cap_stops_the_item(ledger: Ledger) -> None:
    """Only the first per relabel epoch is uncounted (`COUNTED_ON_REPEAT`): an item whose pull
    request keeps meeting a red base is not redrafted forever."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    base_red_once(ledger, "a")
    assert requeue(ledger, keys, reason="retry", before=later()) == 1
    assert base_red_once(ledger, "b")["history"][-1]["reason_code"] == "draft_failed"
    assert requeue(ledger, keys, reason="retry", before=later()) == 1
    base_red_once(ledger, "c")
    assert requeue(ledger, keys, reason="retry", before=later()) == 0


@pytest.mark.reason("found_done_refused")
def test_found_done_refused_a_recorded_row_stops_for_an_agent_to_close(ledger: Ledger) -> None:
    """No runner path records this code since found-done closes on a green current-base gate
    without a review; rows that carry it still stop for an agent to close the issue, never a
    second draft."""
    ledger.admit(issue())
    reason = "found done refused by review: the total is still wrong"
    ledger.advance(_must_claim(ledger), "needs_fix", reason=reason)
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == "found_done_refused"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("needs_fix", "to_agent: close (found_done_refused): " + reason)


@pytest.mark.reason("no_cross_family_reviewer")
def test_no_cross_family_reviewer_a_recorded_row_waits_for_a_person(ledger: Ledger) -> None:
    """No runner path records this code since an agent job no reviewer of another family may see
    is never claimed; rows that carry it stay parked for a person to configure the reviewer."""
    ledger.admit(issue())
    reason = "no_cross_family_reviewer: no reviewer of another family is configured for this item"
    ledger.advance(_must_claim(ledger), "needs_fix", reason=reason)
    assert ledger.get("example/project", 1)["history"][-1]["reason_code"] == "no_cross_family_reviewer"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 0
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("needs_fix", reason)
    assert ledger.claim(60, lane="claude-api", item="example/project#1", jobs=COMPLEXITIES) is None


@pytest.mark.reason("merge_unknown")
def test_an_unknown_pull_request_state_is_a_refusal(ledger: Ledger) -> None:
    waiting(ledger)
    assert ledger.settle_merges(lambda _receipt: {"state": ""})["unknown"] == 1
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix"
    assert row["reason"].startswith("pull request state unknown: ")
    assert row["history"][-1]["reason_code"] == "merge_unknown"


@pytest.mark.parametrize("error", [
    "GitHubError", "CalledProcessError", "TimeoutExpired", "HTTP 503"])
def test_merge_unknown_never_recorded_for_a_state_read_that_raised(ledger: Ledger, error: str) -> None:
    """2026-12-15: a merged pull request was parked merge_unknown ("CalledProcessError") because the
    operator's state read raised after GitHub had answered merged. A read that raised answered
    nothing: the item keeps waiting with the error class, and the next answer settles it."""
    import subprocess

    from praxis.github import GitHubError
    waiting(ledger)
    raised: Exception = {"GitHubError": GitHubError("HTTP 502"),
                         "CalledProcessError": subprocess.CalledProcessError(1, ["gh"], stderr="body"),
                         "TimeoutExpired": subprocess.TimeoutExpired(["gh"], 60),
                         "HTTP 503": GitHubError("HTTP 503", 503)}[error]

    def failing(_receipt: dict[str, Any]) -> dict[str, Any]:
        raise raised

    assert ledger.settle_merges(failing) == {"merged": 0, "closed": 0, "ejected": 0, "checks_red": 0,
                                             "unknown": 0, "open": 1}
    row = ledger.get("example/project", 1)
    assert row["stage"] == "pending_merge" and row["done_at"] is None
    assert row["reason"] == "reconcile retry: " + ("HTTP 502" if error == "GitHubError" else error)
    assert ledger.settle_merges(lambda _receipt: {"state": "merged"})["merged"] == 1
    assert ledger.get("example/project", 1)["stage"] == "landed"


def test_a_closed_or_unknown_pull_request_is_never_requeued(ledger: Ledger) -> None:
    """Each already has a pull request; requeueing one would open a second for the same issue."""
    for number, state in ((1, "closed"), (3, "unknown")):
        waiting(ledger, number)
        ledger.settle_merges(lambda _receipt, state=state: {"state": state})
    keys = [("example/project", number) for number in (1, 3)]
    assert requeue(ledger, keys, reason="retry", before=later()) == 0


def test_a_merge_queue_ejection_retries_the_same_as_a_red_check(ledger: Ledger) -> None:
    """An ejected PR failed its checks in the queue or conflicted with what merged ahead: the item
    goes back for another draft, exactly as a red check does."""
    from praxis.ledger import REASONS, action, requeue_bucket

    waiting(ledger)
    ledger.settle_merges(lambda _receipt: {"state": "ejected"})
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix"
    assert REASONS["merge_ejected"][1] == REASONS["checks_red"][1]
    assert requeue_bucket(action(row["reason"], 0)[0]) == "requeue"
    assert requeue(ledger, [("example/project", 1)], reason="retry", before=later()) == 1
    assert ledger.get("example/project", 1)["stage"] == "ready"


def legacy(number: int, stage: str, *, holder: str = "", lease: str = "NULL", engine: str = "") -> None:
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute(f"""INSERT INTO praxis.issue_ledger
            (repo,issue,stage,lane,owner,reason,since,updated_at,holder,lease_until,engine,head_sha)
            VALUES ('tracker',%s,%s,'old','sweep','frozen',now(),now(),%s,{lease},%s,'abc')""",
            (number, stage, holder, engine))


def tracked(number: int) -> Issue:
    return Issue("tracker", number, [f"src/example_{number}.py"], ["pytest"], ["Works"], "private", "mid",
                 priority=2, target_repo="example/code")


@pytest.mark.parametrize("stage", ["needs_fix", "intake", "reviewing", "landing", "building", "unknown"])
def test_frozen_old_row_is_adopted_to_ready_with_its_previous_stage(ledger: Ledger, stage: str) -> None:
    legacy(5, stage, holder="old-lane", lease="now()-interval '1 hour'")
    assert ledger.adopt_frozen(tracked(5), note="adopted from frozen old sweep") == stage
    row = ledger.get("tracker", 5)
    assert (row["stage"], row["engine"], row["holder"], row["lease_until"], row["head_sha"]) == (
        "ready", "praxis-run", "", None, "")
    assert row["priority"] == 2
    assert row["history"][-1]["reason"] == "adopted from frozen old sweep"
    assert row["history"][-1]["previous_stage"] == stage
    assert _must_claim(ledger).issue == 5
    assert ledger.adopt_frozen(tracked(5), note="again") is None


def test_frozen_adoption_refuses_live_lease_done_ready_and_own_rows(ledger: Ledger) -> None:
    legacy(1, "reviewing", holder="old-lane", lease="now()+interval '1 hour'")
    legacy(2, "done")
    legacy(3, "ready")
    legacy(4, "needs_fix", engine="praxis-run")
    legacy(6, "reviewing", holder="praxis-run")
    for number in (1, 2, 3, 4, 6, 7):
        assert ledger.adopt_frozen(tracked(number), note="adopt") is None
    assert [ledger.get("tracker", n)["stage"] for n in (1, 2, 3, 4, 6)] == [
        "reviewing", "done", "ready", "needs_fix", "reviewing"]
    with pytest.raises(KeyError):
        ledger.get("tracker", 7)
    with pytest.raises(ValueError):
        ledger.adopt_frozen(tracked(1), note=" ")


def test_intake_defaults_are_recorded_with_the_specification_and_must_be_text(ledger: Ledger) -> None:
    assert ledger.admit(issue(defaults=["complexity defaulted to mid", "repo derived from Files"]))
    spec = ledger.get("example/project", 1)["specification"]
    assert spec["defaults"] == ["complexity defaulted to mid", "repo derived from Files"]
    bad = issue(2)
    object.__setattr__(bad, "defaults", [3])
    with pytest.raises(ValueError, match=r"defaults\[0\]: Input should be a valid string"):
        bad.validate()


def test_each_history_entry_names_its_run_so_check_evidence_joins_the_run_row(ledger: Ledger) -> None:
    ledger.admit(issue())
    claim = _must_claim(ledger)
    ledger.advance(claim, "needs_fix", reason="checks did not pass", evidence={"measures": {"lint": 1}})
    entry = ledger.get("example/project", 1)["history"][-1]
    assert entry["run"] == claim.token and entry["evidence"]["measures"] == {"lint": 1}


def test_a_lane_that_declines_a_mark_never_claims_a_marked_or_unmarked_item(ledger: Ledger) -> None:
    """A row's `decline` (e.g. red_line) is enforced at the claim: a marked item is left for other
    lanes, and an item admitted before marking says nothing about itself, so it is not claimed."""
    ledger.execute("INSERT INTO praxis.issue_ledger (repo,issue,stage,engine,specification,priority) "
                   "VALUES ('example/project',3,'ready','praxis-run',%s,0)",
                   (psycopg2.extras.Json({"complexity": "low", "visibility": "public",
                                          "files": ["src/unmarked.py"]}),))
    ledger.admit(issue(1, marks=("red_line",), priority=1))
    ledger.admit(issue(2, priority=2))
    claim = ledger.claim(60, lane="declining", declined=("red_line",))
    assert claim is not None and claim.issue == 2
    assert ledger.claim(60, lane="declining", declined=("red_line",)) is None
    assert _must_claim(ledger, lane="other").issue == 3
    assert _must_claim(ledger, lane="other").issue == 1
    with pytest.raises(ValueError, match="invalid declined marks"):
        ledger.claim(60, declined=("Red Line",))


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("files", {"src/example.py"}, r"^files: Input should be a valid list"),
    ("checks", (b"true",), r"^checks: Input should be a valid list"),
    ("checks", [b"true"], r"^checks\[0\]: Input should be a valid string"),
    ("marks", {"red_line"}, r"^marks: Input should be an instance of Sequence"),
])
def test_a_value_validation_would_coerce_is_refused_at_the_ledger_boundary(
    ledger: Ledger, field: str, value: object, reason: str,
) -> None:
    """The value validated is the value written: a set for `files` or bytes for `checks` once
    passed a coercing validation and then failed JSON serialization of the original. Admission
    refuses it before any write, by name, as the hand check did."""
    bad = issue()
    object.__setattr__(bad, field, value)
    with pytest.raises(ValueError, match=reason):
        ledger.admit(bad)
    with pytest.raises(ValueError, match=reason):
        ledger.adopt_frozen(bad, note="adopt")
    with pytest.raises(KeyError):
        ledger.get("example/project", 1)


def test_the_ledger_stores_the_validated_record(ledger: Ledger) -> None:
    item = issue(defaults=("repo derived from Files",), marks=("red_line",))
    assert ledger.admit(item) == "admitted"
    assert ledger.get("example/project", 1)["specification"] == item.specification() == {
        "repo": "example/project", "issue": 1, "files": ["src/example.py"],
        "checks": ["python -m pytest"], "acceptance": ["Returns the expected result"],
        "visibility": "public", "complexity": "low", "priority": 99, "target_repo": "",
        "defaults": ["repo derived from Files"], "marks": ["red_line"]}


def test_marks_must_be_distinct_lowercase_names(ledger: Ledger) -> None:
    with pytest.raises(ValueError, match="marks: items must be distinct"):
        ledger.admit(issue(marks=("red_line", "red_line")))


def test_specification_refreshed_on_an_unleased_ready_row_only(ledger: Ledger) -> None:
    """Intake's new reading of an issue (Files, Checks, marks) replaces the specification of this
    engine's own ready row while no claim holds it; a claimed row is never rewritten."""
    assert ledger.admit(issue()) == "admitted"
    assert ledger.admit(issue()) == ""
    assert ledger.admit(issue(marks=("red_line",))) == "refreshed"
    row = ledger.get("example/project", 1)
    assert row["specification"]["marks"] == ["red_line"]
    assert row["history"][-1]["reason"] == "specification refreshed"
    ledger.claim(60)
    assert ledger.admit(issue()) == ""
    assert ledger.get("example/project", 1)["specification"]["marks"] == ["red_line"]


def test_a_ready_item_intake_no_longer_admits_is_withdrawn_and_readmitted_when_it_does(
    ledger: Ledger,
) -> None:
    """2026-12-09: three issues declaring workflow files were admitted before intake refused such
    files; their rows stayed ready, were claimed, and each paid draft ended in a rejected push.
    Intake now withdraws a ready row it refuses, with its reason; withdrawn is not a failure, no
    lane claims it, and admit returns it to ready once intake admits the issue again."""
    ledger.admit(issue(1))
    ledger.admit(issue(2))
    refused = {("example/project", 1): "workflow files: the runner cannot push them"}
    assert ledger.withdraw(refused, environment="pin-a", now=datetime.now(UTC)) == 1
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == (
        "withdrawn", "withdrawn: workflow files: the runner cannot push them")
    assert _must_claim(ledger).issue == 2 and ledger.claim(60) is None
    assert ledger.withdraw(refused, environment="pin-a", now=datetime.now(UTC)) == 0  # only a ready row moves
    assert ledger.admit(issue(1)) == "readmitted"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("ready", "admitted again")
    assert [h["stage"] for h in row["history"]] == ["ready", "withdrawn", "ready"]
    assert _must_claim(ledger).issue == 1


def test_a_retryable_needs_fix_intake_refuses_is_withdrawn_and_readmitted_to_needs_fix(
    ledger: Ledger,
) -> None:
    """2026-12-15: 31 needs_fix rows whose issues intake refused never reached requeue, which only
    acts on admitted issues, so they sat as if requeue had stalled. A retryable row from before the
    sweep day is withdrawn with intake's reason; readmission returns it to needs_fix with its own
    failure reason, so requeue applies the retry rules as before. A parked row, and a failure from
    the current sweep day, stay needs_fix."""
    first = CHECKS_FAILURE
    for number, why in ((1, first), (2, CLOSED_PULL), (3, first)):
        ledger.admit(issue(number))
        ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix", reason=why)
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("UPDATE praxis.issue_ledger SET updated_at=now()-interval '2 days' WHERE issue IN (1,2)")
    refused = {("example/project", n): "no Repo line" for n in (1, 2, 3)}
    assert ledger.withdraw(refused, environment="pin-a", now=datetime.now(UTC)) == 1
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("withdrawn", "withdrawn: no Repo line")
    assert (row["history"][-1]["from"], row["history"][-1]["held_reason"]) == ("needs_fix", first)
    assert [ledger.get("example/project", n)["stage"] for n in (2, 3)] == ["needs_fix", "needs_fix"]
    keys = [("example/project", 1)]
    assert requeue(ledger, keys, reason="requeued", before=later()) == 0  # withdrawn is not requeued
    assert ledger.admit(issue(1)) == "readmitted"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("needs_fix", first)
    assert requeue(ledger, keys, reason="requeued", before=later()) == 1
    assert _must_claim(ledger, lane="deepseek").failures == (first,)


def test_a_refused_needs_fix_row_neither_requeued_nor_withdrawn_is_counted_stale(ledger: Ledger) -> None:
    """praxis#91 review: stale_needs_fix counts needs_fix rows older than `before` that requeue
    would send back, so a refused row that withdraw never moved (a host still calling the old
    signature, 2026-12-15: 31 rows) is visible. A parked row and a newer failure are not."""
    first = CHECKS_FAILURE
    for number, why in ((1, first), (2, CLOSED_PULL), (3, first)):
        ledger.admit(issue(number))
        ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix", reason=why)
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("UPDATE praxis.issue_ledger SET updated_at=now()-interval '2 days' WHERE issue IN (1,2)")
    day_start = ledger.calendar.bounds(ledger.calendar.day(datetime.now(UTC)))[0]
    assert ledger.stale_needs_fix(before=day_start, environment="pin-a", now=datetime.now(UTC)) == 1
    refused = {("example/project", 1): "no Repo line"}
    assert ledger.withdraw(refused, environment="pin-a", now=datetime.now(UTC)) == 1
    assert ledger.stale_needs_fix(before=day_start, environment="pin-a", now=datetime.now(UTC)) == 0
    assert "stale_needs_fix" not in ledger.daily(ledger.calendar.day(datetime.now(UTC)))


@pytest.mark.parametrize("before", ["sweep_day", "later"])
def test_withdraw_never_moves_a_newer_failure_written_after_it_read_the_row(
    ledger: Ledger, before: str,
) -> None:
    """praxis#91 review: between withdraw's read and its update, a worker requeues, claims and fails
    the item again with the same reason. The update is guarded by the claim token (and the age
    cutoff) it read, so the newer failure stays needs_fix for the day's report."""
    first = CHECKS_FAILURE
    ledger.admit(issue(1))
    ledger.advance(_must_claim(ledger), "needs_fix", reason=first)
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        cur.execute("UPDATE praxis.issue_ledger SET updated_at=now()-interval '2 days'")
    seam = "_classified"  # private seam: the race sits between its read and the update
    read = getattr(ledger, seam)
    keys = [("example/project", 1)]

    def then_fail_again(*args: Any) -> Any:
        rows = read(*args)
        setattr(ledger, seam, read)
        assert requeue(ledger, keys, reason="requeued", before=later()) == 1
        ledger.advance(_must_claim(ledger, lane="deepseek"), "needs_fix", reason=first)
        return rows

    setattr(ledger, seam, then_fail_again)
    assert ledger.withdraw({keys[0]: "no Repo line"}, environment="pin-a", now=datetime.now(UTC),
                           before=later() if before == "later" else None) == 0
    row = ledger.get(*keys[0])
    assert (row["stage"], row["reason"]) == ("needs_fix", first)
    assert [h["stage"] for h in row["history"]][-1] == "needs_fix"


def test_withdraw_leaves_what_requeue_would_not_send_to_ready_backoff_and_legacy_refusal(
    ledger: Ledger,
) -> None:
    """Withdrawal reuses requeue's one eligibility decision: a row in its backoff and a legacy
    proposal refusal (requeue makes it an agent job) stay needs_fix; a row past its backoff moves."""
    gate = GATE
    for number in (1, 2):
        ledger.admit(issue(number))
        ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix", reason=gate)
    stopped(ledger, 3)
    ledger.advance(_must_claim(ledger, lane="codex", jobs=COMPLEXITIES), "needs_fix",
                   reason="proposal refused by review: the split leaves out refunds",
                   evidence={"verdict": "findings"})
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        # Issue 2's backoff has passed: its failure is a day old in the row and in its history.
        cur.execute("""UPDATE praxis.issue_ledger SET updated_at=now()-interval '1 day',
            history=jsonb_set(history, ARRAY[(jsonb_array_length(history)-1)::text,'at'],
                              to_jsonb((now()-interval '1 day')::text)) WHERE issue=2""")
    refused = {("example/project", n): "no Repo line" for n in (1, 2, 3)}
    assert ledger.withdraw(refused, environment="pin-a", now=datetime.now(UTC), before=later()) == 1
    assert [ledger.get("example/project", n)["stage"] for n in (1, 2, 3)] == [
        "needs_fix", "withdrawn", "needs_fix"]
    assert ledger.get("example/project", 1)["hold"] == {}  # withdrawal records no hold


def test_withdraw_never_moves_a_held_row_and_needs_a_reason(ledger: Ledger) -> None:
    ledger.admit(issue(1))
    assert _must_claim(ledger).issue == 1
    assert ledger.withdraw({("example/project", 1): "gated"}, environment="pin-a", now=datetime.now(UTC)) == 0
    assert ledger.get("example/project", 1)["stage"] == "claimed"
    with pytest.raises(ValueError, match="reason"):
        ledger.withdraw({("example/project", 1): " "}, environment="pin-a", now=datetime.now(UTC))


def fail_gate(ledger: Ledger, number: int = 1, lane: str = "deepinfra") -> None:
    ledger.advance(_must_claim(ledger, lane=lane, item=f"example/project#{number}"), "needs_fix", reason=GATE)


@pytest.mark.reason("gate_could_not_run")
def test_gate_could_not_run_backs_off_doubling_and_is_recorded_on_the_row(ledger: Ledger) -> None:
    """2026-12-11: items whose box gate exited 2 in its image build were re-claimed every 3.5 minutes
    with no bound. gate_could_not_run spends no attempt, but waits 15 minutes doubling to 4 hours."""
    from praxis.ledger import backoff
    ledger.admit(issue())
    keys = [("example/project", 1)]
    fail_gate(ledger)
    assert requeue(ledger, keys, reason="retry", before=later()) == 0
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["hold"]["code"], row["hold"]["streak"]) == (
        "needs_fix", "gate_could_not_run", 1)
    assert row["history"][-1]["reason_code"] == "gate_could_not_run"
    held = datetime.fromisoformat(row["hold"]["until"]) - datetime.fromisoformat(row["history"][-1]["at"])
    assert held == timedelta(minutes=15)
    now = datetime.now(UTC)
    history = [{"stage": "needs_fix", "reason": GATE, "at": now.isoformat()}] * 6
    hold_three = backoff(history[:3], now, "", {})
    assert hold_three is not None and hold_three["until"] == (now + timedelta(hours=1)).isoformat()
    hold_six = backoff(history, now, "", {})
    assert hold_six is not None and hold_six["until"] == (now + timedelta(hours=4)).isoformat()
    assert backoff(history[:1], now + timedelta(minutes=15), "", {}) is None
    other = [{"stage": "needs_fix", "reason": "draft: ValueError", "at": now.isoformat()}]
    assert backoff(other, now, "", {}) is None


def test_gate_could_not_run_is_released_when_the_environment_changes(ledger: Ledger) -> None:
    """The release follows the cause: a new pin or route configuration ends the hold at once."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    fail_gate(ledger)
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-a") == 0
    assert ledger.get("example/project", 1)["hold"]["environment"] == "pin-a"
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-a") == 0
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-b") == 1
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["hold"]) == ("ready", {})


def test_withdraw_releases_a_gate_failure_held_under_an_old_environment(ledger: Ledger) -> None:
    """praxis#91 second review: withdraw classifies with the same gate environment as requeue, so a
    refused gate_could_not_run row held under one environment stays needs_fix while that
    environment holds and is withdrawn once it changes, as requeue would release it."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    fail_gate(ledger)
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-a") == 0
    refused = {keys[0]: "no Repo line"}
    assert ledger.withdraw(refused, environment="pin-a", now=datetime.now(UTC), before=later()) == 0
    assert ledger.get(*keys[0])["stage"] == "needs_fix"
    assert ledger.withdraw(refused, environment="pin-b", now=datetime.now(UTC), before=later()) == 1
    row = ledger.get(*keys[0])
    assert (row["stage"], row["reason"]) == ("withdrawn", "withdrawn: no Repo line")



def test_stale_needs_fix_counts_a_held_gate_failure_once_the_environment_changes(ledger: Ledger) -> None:
    """praxis#91 third review: stale_needs_fix classifies with the caller's gate environment, by the
    one decision requeue and withdraw use, so a gate failure held under an older environment is
    counted as the requeue it now is, and not while its environment still holds it."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    fail_gate(ledger)
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-a") == 0
    assert ledger.stale_needs_fix(before=later(), environment="pin-a", now=datetime.now(UTC)) == 0
    assert ledger.stale_needs_fix(before=later(), environment="pin-b", now=datetime.now(UTC)) == 1
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-b") == 1
    assert ledger.stale_needs_fix(before=later(), environment="pin-b", now=datetime.now(UTC)) == 0

def test_stale_needs_fix_judges_eligibility_at_the_instant_requeue_used(ledger: Ledger) -> None:
    """PR 3057 review: the stale scan took a fresh clock, so a gate failure whose backoff expired
    between requeue (held) and the scan counted as skipped, and the alarm paged though no pass had
    seen the row eligible. Requeue, withdraw and the scan take one `now` from the intake pass: a row
    held at that instant is not stale at that instant, and only a later pass that still skips it
    counts it."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    fail_gate(ledger)
    with psycopg2.connect(DSN) as conn, conn.cursor() as cur:
        # The first gate failure (15-minute backoff) is 14 minutes old: one minute of hold left.
        cur.execute("""UPDATE praxis.issue_ledger SET updated_at=now()-interval '14 minutes',
            history=jsonb_set(history, ARRAY[(jsonb_array_length(history)-1)::text,'at'],
                              to_jsonb((now()-interval '14 minutes')::text)) WHERE issue=1""")
    now = datetime.now(UTC)
    expired = now + timedelta(minutes=2)  # the backoff ends between requeue and a fresh-clock scan
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-a", now=now) == 0
    assert ledger.get(*keys[0])["hold"]["code"] == "gate_could_not_run"
    assert ledger.withdraw({("example/project", 1): "no Repo line"}, environment="pin-a", now=now) == 0
    assert ledger.stale_needs_fix(before=later(), environment="pin-a", now=now) == 0
    # The same row, judged at an instant after its backoff, is what a pass that skipped it sees.
    assert ledger.stale_needs_fix(before=later(), environment="pin-a", now=expired) == 1
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-a", now=expired) == 1
    assert ledger.stale_needs_fix(before=later(), environment="pin-a", now=expired) == 0


def test_a_route_whose_gate_could_not_run_is_not_drafted_while_its_items_are_held(ledger: Ledger) -> None:
    """gate_could_not_run on two items of one target: its other ready items are not claimed, so no
    draft is spent on a gate that cannot run; another target's items still are."""
    for number in (1, 2, 3):
        ledger.admit(issue(number))
    ledger.admit(replace(issue(4), target_repo="example/other"))
    for number in (1, 2):
        fail_gate(ledger, number)
    keys = [("example/project", n) for n in (1, 2)]
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-a") == 0
    assert _must_claim(ledger).issue == 4
    assert ledger.claim(60) is None
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-a") == 0
    assert requeue(ledger, keys, reason="retry", before=later(), environment="pin-b") == 2
    assert ledger.claim(60) is not None


def policy_cells(ledger: Ledger, policy_sha: str) -> list[dict[str, Any]]:
    """Inspect persisted provenance through the database, without the ledger's private API."""
    with psycopg2.connect(ledger.dsn) as conn, conn.cursor(
        cursor_factory=psycopg2.extras.RealDictCursor,
    ) as cur:
        cur.execute("SELECT * FROM praxis.model_policy WHERE policy_sha=%s "
                    "AND model='codex' AND complexity='low' AND visibility='public'", (policy_sha,))
        return [dict(row) for row in cur.fetchall()]


def test_policy_metadata_is_archived_and_changes_digest_without_rewriting_history(ledger: Ledger) -> None:
    run = policy_runner(ledger)
    metadata = {"model": "codex", "complexity": "low", "visibility": "public",
                "ruling": "example approval", "ruled_at": "2026-01-02T00:00:00Z",
                "validator_flag": "example warning"}
    assert run.work_policy is not None
    run.work_policy["metadata"] = [metadata]
    assert run.once() == "idle"
    first_sha = run.policy_sha
    assert first_sha is not None
    first = policy_cells(ledger, first_sha)[0]
    assert first["ruling"] == metadata["ruling"]
    assert first["ruled_at"].astimezone(UTC).isoformat() == "2026-01-02T00:00:00+00:00"
    assert first["validator_flag"] == metadata["validator_flag"]
    run.work_policy["metadata"][0] = {**metadata, "ruling": "updated approval"}
    assert run.once() == "idle"
    assert run.policy_sha != first_sha
    assert policy_cells(ledger, first_sha) == [first]


def test_no_reviewer_waits_exclude_own_budget_refused_and_missing_draft_adapter(ledger: Ledger) -> None:
    now = datetime.now(UTC)
    ledger.record_selection(now, {"result": "wait: no allowed drafter with an allowed reviewer",
                                  "drafters": ["allowed", "budget", "adapter", "unknown"],
                                  "no_draft_adapter": ["adapter"],
                                  "refusals": {"allowed": None, "budget": "budget closed", "adapter": None}})
    assert ledger.daily(ledger.calendar.day(now))["no_reviewer_waits"] == {"allowed": 1}


@pytest.mark.reason("adopt_refreshed")
def test_adopt_refreshed_requires_a_new_review_at_the_new_head(ledger: Ledger) -> None:
    from test_runner import HEAD, MODELS, Adapters

    from praxis.run import Runner

    second = "b" * 40 if HEAD != "b" * 40 else "c" * 40
    item = replace(issue(complexity="mid"), adopt={"pull": 1, "branch": "work/existing",
                                  "head": HEAD, "author_family": "openai"})
    ledger.admit(item)

    class Adopted(Adapters):
        def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
            if step == "draft":
                adoption = payload["specification"]["adopt"]
                return {"head": adoption["head"], "base": "c" * 40, "branch": adoption["branch"],
                        "family": adoption["author_family"], "target": "main",
                        "drafted": True, "pushed": False}
            if step == "review":
                assert payload["draft_family"] == "openai"
                assert payload["reviewer"] == "claude-api"
                return {**super().invoke(step, payload), "head": payload["head"]}
            if step == "check":
                return {"head": payload["head"], "passed": True, "red_lines": []}
            if step == "land":
                return {"head": payload["head"], "pull": 1, "repo": item.repo, "target": "main",
                        "pending_merge": True, "url": "https://example.com/pull/1", "red_lines": []}
            if step == "state":
                return {"state": "open"}
            return super().invoke(step, payload)

    runner = Runner(ledger, Adopted(), lease_seconds=60, models=MODELS,
                    drafters=["claude-api"], reviewers=["codex", "claude-api"], admission=READY)
    assert runner.once() == "pending_merge"
    assert runner.reconcile(lambda _: {"state": "adopt_refreshed", "head": second})["adopt_refreshed"] == 1
    row = ledger.get(item.repo, item.issue)
    assert row["stage"] == "ready"
    assert row["history"][-1]["reason_code"] == "adopt_refreshed"
    assert code(row["reason"]) == "adopt_refreshed"
    assert row["reviewed_sha"] == "" and row["receipt"] == {}
    assert runner.once() == "pending_merge"
    assert ledger.get(item.repo, item.issue)["reviewed_sha"] == second
    assert ledger.daily(ledger.calendar.day(datetime.now(UTC)))["adopted"] == 1


@pytest.mark.parametrize("family", ["openai", "OpenAI"])
def test_adopt_waits_without_a_known_opposite_author_family(ledger: Ledger, family: str) -> None:
    ledger.admit(replace(issue(complexity="mid"), adopt={"pull": 1, "branch": "manual/change",
                                         "head": "a" * 40, "author_family": family}))
    assert ledger.claim(60, adopt_reviewers={"public": ["openai"]},
                        author_families=("openai", "anthropic")) is None
    assert ledger.get("example/project", 1)["stage"] == "ready"


@pytest.mark.reason("adopt_conflicted")
def test_adopt_conflicted_is_parked_and_reconcile_failures_stay_visible(ledger: Ledger) -> None:
    head, new_head = "a" * 40, "b" * 40
    specification = {"pull": 1, "branch": "manual/existing", "head": head, "author_family": "openai"}
    ledger.admit(replace(issue(complexity="mid"), adopt=specification))
    claim = ledger.claim(60, adopt_reviewers={"public": ["anthropic"]}, author_families=("openai",))
    assert claim
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=1, receipt={"repo": claim.repo})

    def failed(_receipt: dict[str, Any]) -> dict[str, Any]:
        raise OSError("response body must stay out of the ledger")

    assert ledger.settle_merges(failed)["open"] == 1
    waiting = ledger.get(claim.repo, 1)
    assert waiting["reason"] == "reconcile retry: OSError"
    result = ledger.settle_merges(lambda _: {"state": "retry", "reason": "HTTP 502"})
    assert result["open"] == 1
    assert ledger.get(claim.repo, 1)["reason"] == "reconcile retry: HTTP 502"
    result = ledger.settle_merges(lambda _: {"state": "adopt_refreshed"})
    assert result["open"] == 1
    row = ledger.get(claim.repo, 1)
    assert row["since"] == waiting["since"]
    assert row["reason"] == "reconcile retry: invalid refreshed head"
    assert ledger.settle_merges(lambda _: {"state": "open"})["open"] == 1
    assert ledger.get(claim.repo, 1)["reason"] == "waiting on merge"
    assert ledger.settle_merges(lambda _: {"state": "adopt_conflicted"})["adopt_conflicted"] == 1
    assert ledger.get(claim.repo, 1)["history"][-1]["reason_code"] == "adopt_conflicted"
    assert ledger.refresh_adopted(claim.repo, 1, head, new_head) == 1
    assert ledger.get(claim.repo, 1)["stage"] == "ready"


def test_merge_unknown_when_an_adopted_merge_carries_another_head(ledger: Ledger) -> None:
    head = "a" * 40
    ledger.admit(replace(issue(complexity="mid"), adopt={"pull": 1, "branch": "manual/existing", "head": head,
                                         "author_family": "openai"}))
    claim = ledger.claim(60, adopt_reviewers={"public": ["anthropic"]}, author_families=("openai",))
    assert claim
    ledger.advance(claim, "drafted", head=head)
    ledger.advance(claim, "reviewed", head=head)
    ledger.pending_merge(claim, head=head, pull=1, receipt={"repo": claim.repo})
    result = ledger.settle_merges(lambda _: {"state": "merged", "head": "b" * 40})
    assert result["unknown"] == 1 and result["merged"] == 0
    row = ledger.get(claim.repo, 1)
    assert row["stage"] == "needs_fix" and row["done_at"] is None
    assert code(row["reason"]) == "merge_unknown"
    assert action(row["reason"], 0)[0] == "park"


@pytest.mark.parametrize("method", ["requeue_outcomes", "withdraw", "stale_needs_fix"])
@pytest.mark.parametrize("argument", ["now", "environment"])
def test_eligibility_inputs_have_no_default_so_requeue_and_the_stale_count_cannot_disagree(
    method: str, argument: str,
) -> None:
    """A default `now` let requeue read its own clock, and a default `environment` let it judge a
    held gate failure under the empty digest, while the stale count used the caller's: the alarm
    counted a row requeue held. The one intake caller passes both to all three."""
    parameter = inspect.signature(getattr(Ledger, method)).parameters[argument]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def stored_replacement() -> Replacement:
    return Replacement(repo="example/project", issue=ProposedIssue(
        title="Add the service", changes={"service.conf": "Declare the service"}, inputs=[],
        acceptance=Acceptance(kind="file", target="service.conf", expected="names the schema")))


def test_ordinary_intake_counts_missing_invalid_mismatched_or_dropped_keys(ledger: Ledger) -> None:
    """Admission never falls back to the body: each way the typed record cannot be read is a reason.
    A stored key is written once."""
    record = stored_replacement()
    (key,) = ledger.record_replacements([record])
    assert ledger.record_replacements([record]) == [key]
    other = Replacement(repo="example/other", issue=record.issue)
    ledger.execute("INSERT INTO praxis.replacement (key,record) VALUES (%s,%s),(%s,%s)",
                   ("a" * 64, '{"repo": "example/project"}', "b" * 64, other.model_dump_json()))
    assert ledger.replacements(["c" * 64, "a" * 64, "b" * 64, key]) == {
        "c" * 64: "record_missing", "a" * 64: "record_invalid", "b" * 64: "record_mismatch",
        key: record}
    for body, why in [
        (issue_spec.refile_marker(1, "c" * 64), "record_missing"),
        (issue_spec.refile_marker(1, "a" * 64), "record_invalid"),
        (issue_spec.refile_marker(1, "b" * 64), "record_mismatch"),
        ("<!-- praxis-replacement:1: -->", "key_dropped"),
    ]:
        parsed = issue_spec.specification(body, 7, tracker_key="example/project", target="example/other")
        with pytest.raises(ReplacementRefused, match=why):
            ledger.admit(parsed)
    assert not ledger.execute("SELECT issue FROM praxis.issue_ledger WHERE issue=7")
    assert ledger.daily(datetime.now(UTC).date())["refused_drafts"]["replacement_refusals"] == {
        "record_missing": 1, "record_invalid": 1, "record_mismatch": 1, "key_dropped": 1}


def test_refresh_never_rewrites_a_keyed_row(ledger: Ledger) -> None:
    record = stored_replacement()
    (key,) = ledger.record_replacements([record])
    assert ledger.admit(Issue.from_refile("example/project", 1, key)) == "admitted"
    specification = ledger.get("example/project", 1)["specification"]
    assert ledger.admit(issue(complexity="mid")) == ""
    assert ledger.get("example/project", 1)["specification"] == specification
    claim = ledger.claim(60)
    assert claim is not None
    ledger.advance(claim, "needs_fix", reason="spec_blocked: needs context")
    updated = issue(complexity="mid").specification()
    updated["acceptance"] = ["Issue context:\nFresh body"]
    assert ledger.refresh_specifications({("example/project", 1): updated},
                                         retry_reasons=("spec_blocked",),
                                         context_prefix="Issue context:\n") == (0, 0)
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["replacement"], row["specification"]) == ("needs_fix", key, specification)


def test_intake_cannot_rebind_a_keyed_row_to_another_record(ledger: Ledger) -> None:
    record = stored_replacement()
    different = Replacement(repo="example/other", issue=record.issue)
    first, second = ledger.record_replacements([record, different])
    assert ledger.admit(Issue.from_refile("example/project", 1, first)) == "admitted"
    with pytest.raises(ReplacementRefused, match="record_mismatch"):
        ledger.admit(Issue.from_refile("example/project", 1, second))
    assert ledger.get("example/project", 1)["replacement"] == first


def test_verdict_missing_verdict_invalid_and_verdict_exit_mismatch_are_counted_by_the_daily_record(
    ledger: Ledger,
) -> None:
    """A landing gate whose stdout proved no outcome stays a gate that could not run (its action and
    backoff unchanged), or red at exit 1, and the day's record counts each by the typed reason code
    its entry carries (`evidence.gate_refusal`), so a gate emitter that stops writing its document is
    seen the day it starts. A reason whose text merely names a code, with no such field, is not
    counted: nothing is read out of prose."""
    could_not_run = "draft: adapter command failed: python exited 1: GateCouldNotRun: gate exited 0: "
    refused: dict[int, tuple[str, str]] = {
        1: (could_not_run + "verdict_missing: exit 0 with no document on stdout", "verdict_missing"),
        2: (could_not_run + "verdict_invalid: green.steps: List should have at least", "verdict_invalid"),
        3: (could_not_run + "verdict_exit_mismatch: exit 3 with a green document", "verdict_exit_mismatch"),
        4: (could_not_run + "verdict_missing: exit 0 with no document on stdout", "verdict_missing"),
        6: ("checks did not pass at the exact head: gate exited 1 | gate verdict refused: "
            "verdict_invalid: Invalid JSON", "verdict_invalid")}
    for number, (said, given) in refused.items():
        ledger.admit(issue(number))
        ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix",
                       reason=said, evidence={"gate_refusal": given},
                       reason_code="checks_red" if number == 6 else None)
        assert ledger.get("example/project", number)["history"][-1]["reason_code"] == (
            "gate_could_not_run" if number < 6 else "checks_red")
    for number, said in ((5, GATE), (7, "verdict_missing: exit 0 with no document on stdout"),
                         (8, could_not_run + "verdict_invalid: Invalid JSON")):
        ledger.admit(issue(number))  # The code in the text, never in a field: not a refusal.
        ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix", reason=said)
    assert ledger.daily(ledger.calendar.day(datetime.now(UTC)))["gate_refusals"] == {
        "verdict_missing": 2, "verdict_invalid": 2, "verdict_exit_mismatch": 1}
    ledger.admit(issue(9, complexity="mid"))
    with pytest.raises(ValueError, match="Input should be 'verdict_missing'"):  # Typed at the write.
        ledger.advance(_must_claim(ledger, item="example/project#9"), "needs_fix",
                       reason=could_not_run + "verdict_unknown", evidence={"gate_refusal": "verdict_unknown"})



# ── A claim re-checks its item: open, ready, routed, the configured tracker's ──────────────────────

TRACKER = "example/tracker"
ROUTED = "example/app"


def keyed(number: int = 1, *, key: str = "tracker", target: str = ROUTED) -> Issue:
    """One admissible item of tracker `key` (intake's `issue_spec.tracker_key`) that targets `target`."""
    return replace(issue(number), repo=key, target_repo=target)


def tracker_issue(*, state: str = "open", labels: Sequence[str] = ("ready",),
                  repo: str = "app") -> dict[str, Any]:
    return {"number": 1, "state": state, "labels": [{"name": name} for name in labels],
            "body": f"Repo: {repo}\n"}


def admitting_runner(ledger: Ledger, read: Callable[[int], dict[str, Any]], *,
                     routable: Sequence[str] = (ROUTED,),
                     agents: list[str] | None = None) -> tuple[Runner, Any]:
    """A runner whose claims re-read the tracker through `read` (`run.Admission`), and its fake steps."""
    from test_runner import MODELS, Adapters

    from praxis.run import Admission, Runner

    adapters = Adapters()
    admission = Admission(tracker=TRACKER, ready_label="ready", routable=frozenset(routable), read_issue=read)
    return Runner(ledger, adapters, lease_seconds=60, models=MODELS, reviewers=["claude-api"], agents=agents,
                  tracker_key="tracker", admission=admission), adapters


@pytest.mark.parametrize(("answer", "why"), [
    (tracker_issue(state="closed"), "closed"),
    (tracker_issue(labels=()), "unlabelled"),
], ids=["closed", "unlabelled"])
@pytest.mark.reason("issue_not_ready")
def test_a_closed_or_unlabelled_issues_ready_row_is_retired_never_claimed(
    ledger: Ledger, answer: dict[str, Any], why: str,
) -> None:
    """2026-12-22: a lane drafted long-closed issues, and an open one without the ready label, from
    ready rows intake no longer listed. The claim re-reads the issue by intake's own rule
    (`issue_spec.readiness`): such a row is retired with its reason code, never drafted nor counted,
    and intake admitting the issue again returns it to ready."""
    ledger.admit(keyed())
    run, adapters = admitting_runner(ledger, lambda _number: answer)
    assert run.pick() == "idle"
    assert "draft" not in adapters.effects
    row = ledger.get("tracker", 1)
    assert row["stage"] == "withdrawn" and row["reason"] == f"withdrawn: issue_not_ready: {why}"
    assert row["history"][-1]["reason_code"] == "issue_not_ready" and row["history"][-1]["from"] == "ready"
    assert ledger.execute("SELECT outcome FROM praxis.runs") == [{"outcome": "withdrawn"}]
    assert ledger.admit(keyed()) == "readmitted" and ledger.get("tracker", 1)["stage"] == "ready"


@pytest.mark.reason("no_landing_route")
def test_an_item_whose_target_has_no_landing_route_is_retired_never_claimed(ledger: Ledger) -> None:
    """2026-12-22: seven drafts failed with "no landing route configured for the repository". The
    claim checks the route first, by the draft step's own rule (`issue_spec.landing_route`), and
    reads nothing from GitHub for it."""
    ledger.admit(keyed(target="example/unrouted"))

    def unread(_number: int) -> dict[str, Any]:
        raise AssertionError("an unrouted item needs no tracker read")

    run, adapters = admitting_runner(ledger, unread)
    assert run.pick() == "idle" and "draft" not in adapters.effects
    row = ledger.get("tracker", 1)
    assert row["stage"] == "withdrawn" and row["history"][-1]["reason_code"] == "no_landing_route"


@pytest.mark.reason("no_landing_route")
def test_an_adopted_pull_request_lands_only_where_an_item_may_be_drafted(ledger: Ledger) -> None:
    """An adopted pull request skips the tracker re-read, not the route: one whose repository no item
    may be drafted for (`issue_spec.draft_route`: unrouted, or `review_only`) is retired unclaimed."""
    ledger.admit(replace(issue(complexity="mid"), adopt={"pull": 1, "branch": "manual/change",
                                                         "head": "a" * 40, "author_family": "openai"}))

    def unread(_number: int) -> dict[str, Any]:
        raise AssertionError("an adopted pull request is never re-read")

    run, adapters = admitting_runner(ledger, unread)
    assert run.pick() == "idle" and "draft" not in adapters.effects
    row = ledger.get("example/project", 1)
    assert row["stage"] == "withdrawn" and row["history"][-1]["reason_code"] == "no_landing_route"


@pytest.mark.reason("target_changed")
def test_a_row_whose_issue_now_names_another_repository_is_retired_never_drafted(ledger: Ledger) -> None:
    """2026-12-22: a stale row was drafted against the repository its issue named when admitted, not
    the one it names now. The claim derives the target again by intake's rule (`repo_lines`)."""
    ledger.admit(keyed())
    run, _ = admitting_runner(ledger, lambda _number: tracker_issue(repo="other"),
                              routable=(ROUTED, "example/other"))
    assert run.pick() == "idle"
    row = ledger.get("tracker", 1)
    assert row["stage"] == "withdrawn" and row["history"][-1]["reason_code"] == "target_changed"


def test_an_open_routed_ready_item_is_still_claimed(ledger: Ledger) -> None:
    ledger.admit(keyed(1))
    ledger.admit(replace(keyed(2), priority=0))  # claimed first, and closed: retired, then the next
    states = {1: "open", 2: "closed"}
    run, _ = admitting_runner(ledger,
                              lambda number: {**tracker_issue(state=states[number]), "number": number})
    picked = run.pick()
    assert not isinstance(picked, str) and (picked[0].repo, picked[0].issue) == ("tracker", 1)
    assert ledger.get("tracker", 2)["stage"] == "withdrawn"


def test_an_unreadable_tracker_at_claim_holds_the_item_uncounted(ledger: Ledger) -> None:
    """Unknown is never claimable: GitHub's own failure puts the item back uncounted and holds the
    lane until GitHub's retry time, the path every step's GitHub outage takes."""
    from praxis.github import GitHubError

    ledger.admit(keyed())

    def outage(_number: int) -> dict[str, Any]:
        raise GitHubError("HTTP 503", 503)

    run, adapters = admitting_runner(ledger, outage)
    assert run.once() == "setup_hold" and "draft" not in adapters.effects
    row = ledger.get("tracker", 1)
    assert row["stage"] == "ready" and code(run.reason) == "setup_failed"
    assert _must_claim(ledger).failures == ()


def test_a_row_from_another_tracker_is_never_claimed(ledger: Ledger) -> None:
    """Switching the configured tracker starts from an empty list: a row admitted under another
    tracker key stays as history and no claim takes it."""
    ledger.admit(keyed(1, key="former"))
    assert ledger.claim(60, lane="codex", tracker_key="tracker") is None
    ledger.admit(keyed(2))
    claim = ledger.claim(60, lane="codex", tracker_key="tracker")
    assert claim is not None and (claim.repo, claim.issue) == ("tracker", 2)
    assert ledger.get("former", 1)["stage"] == "ready"


def test_a_row_of_a_former_tracker_is_never_claimed_by_the_chain_or_a_requeue(ledger: Ledger) -> None:
    """A former tracker's agent job is not taken by an agent lane, its needs_fix row is never
    requeued by the configured tracker's intake, nor counted as a stalled requeue."""
    for key in ("former", "tracker"):
        ledger.admit(keyed(1, key=key))
        ledger.advance(_must_claim(ledger, item=f"{key}#1"), "needs_fix",
                       reason="draft refused before push: draft response hit the output token limit")
    before_switch = [("former", 1), ("tracker", 1)]  # both stopped for an agent under the old config
    assert ledger.requeue_outcomes(before_switch, reason="r", now=later(), before=later(),
                                   environment="").agent_jobs == 2
    keys = [("tracker", 1)]  # intake requeues only the configured tracker's keys
    assert ledger.claim(60, lane="codex", jobs=("low",), tracker_key="tracker") is not None
    assert ledger.claim(60, lane="codex", jobs=("low",), tracker_key="tracker") is None
    assert ledger.get("former", 1)["stage"] == "needs_fix"
    ledger.admit(keyed(2, key="former"))
    ledger.advance(_must_claim(ledger, item="former#2"), "needs_fix", reason=CHECKS_FAILURE)
    assert requeue(ledger, [*keys, ("tracker", 2)], reason="retry", before=later()) == 0
    assert ledger.stale_needs_fix(before=later(), environment="", now=later(), tracker_key="tracker") == 0
    assert ledger.stale_needs_fix(before=later(), environment="", now=later()) == 1
    run, _ = admitting_runner(ledger, lambda _number: tracker_issue(), agents=["codex"])
    assert run.pick() == "idle"


@pytest.mark.parametrize("token", [False, True], ids=["no_token", "token"])
def test_a_runner_without_a_tracker_reader_never_claims(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, token: bool,
) -> None:
    """praxis#184 review: the canary entry point (`praxis-run --canary`) built its runner with no
    landing callbacks, so no tracker reader, and its pass drafted a closed issue's row. Every runner
    the factory builds reads the tracker through the runtime document's token; with none it holds
    the claim uncounted, naming why, and never drafts."""
    import argparse

    from test_runner import MODELS, Adapters

    from praxis import run

    ledger.admit(keyed())
    config = {"dsn_env": "PRAXIS_TEST_DSN", "command_timeout_seconds": 5, "lease_seconds": 80,
              "sweep_day": {"timezone_name": "UTC", "start_hour": 0}, "models": MODELS,
              "draft": ["codex"], "review": ["claude-api"],
              "native": {"github": {"tracker_repo": TRACKER, "ready_label": "ready",
                                    "token_env": "EXAMPLE_TRACKER_TOKEN", "api": "https://tracker.invalid"},
                         "routes": {ROUTED: {"base": "main", "target": "main", "check": ["gate"]}}}}
    monkeypatch.setenv("PRAXIS_TEST_DSN", ledger.dsn)
    read: list[str] = []
    if token:
        monkeypatch.setenv("EXAMPLE_TRACKER_TOKEN", "synthetic")

        def transport(_token: str, *, api: str) -> object:
            def answer(method: str, path: str, _body: object) -> object:
                read.append(f"{method} {api}{path}")
                return tracker_issue(state="closed")
            return answer

        monkeypatch.setattr(run, "http_transport", transport)
    else:
        monkeypatch.delenv("EXAMPLE_TRACKER_TOKEN", raising=False)
    args = argparse.Namespace(config=tmp_path / "runtime.json", lane=None, canary="codex",
                              item="tracker#1", probe=None)
    canary = run.runner(config, args)
    adapters = Adapters()
    canary.adapters = adapters
    outcome = canary.once()
    assert "draft" not in adapters.effects
    row = ledger.get("tracker", 1)
    if token:
        assert read == ["GET https://tracker.invalid/repos/example/tracker/issues/1"]
        assert outcome == "idle" and row["stage"] == "withdrawn"
        assert row["history"][-1]["reason_code"] == "issue_not_ready"
    else:
        assert outcome == "setup_hold" and row["stage"] == "ready"
        assert "no tracker reader: no tracker token" in canary.reason


def test_a_held_claim_shows_in_working_now_with_its_lane_and_lease(ledger: Ledger) -> None:
    for number in (1, 2, 3):
        ledger.admit(issue(number))
    held = ledger.claim(60, lane="deepseek", item="example/project#1", worker="example-host:4242")
    assert held is not None
    ledger.advance(_must_claim(ledger, lane="codex", item="example/project#2"), "drafted", head="a" * 40)
    rows = ledger.execute("SELECT * FROM praxis.working_now ORDER BY issue")
    assert [list(row) for row in rows] == [["worker", "model", "repo", "issue", "item", "stage", "since",
                                            "lease_until", "updated_at"]] * 2
    assert [(r["item"], r["stage"], r["model"]) for r in rows] == [
        ("example/project#1", "claimed", "deepseek"), ("example/project#2", "drafted", "codex")]
    assert rows[0]["worker"] == "example-host:4242"
    lease = ledger.execute("SELECT lease_until FROM praxis.issue_ledger WHERE issue=1")[0]["lease_until"]
    assert rows[0]["lease_until"] == lease is not None
    ledger.install()
    assert len(ledger.execute("SELECT 1 FROM praxis.working_now")) == 2


def test_recently_finished_lists_the_last_twenty_terminal_items_newest_first(ledger: Ledger) -> None:
    for number in range(1, 24):
        ledger.admit(issue(number))
    for number in range(1, 23):
        ledger.advance(_must_claim(ledger, item=f"example/project#{number}"), "needs_fix",
                       reason="checks did not pass")
    _must_claim(ledger, item="example/project#23")
    assert ledger.execute("SELECT count(*) n FROM praxis.issue_ledger WHERE stage='needs_fix'"
                          " AND done_at IS NULL") == [{"n": 0}]
    ledger.execute("UPDATE praxis.issue_ledger SET done_at=timestamptz '2026-01-01'+issue*interval '1 minute'"
                   " WHERE stage='needs_fix'")
    ledger.execute("UPDATE praxis.issue_ledger SET done_at=NULL,updated_at=timestamptz '2027-01-01'"
                   " WHERE issue=22")
    rows = ledger.execute("SELECT * FROM praxis.recently_finished")
    assert list(rows[0]) == ["repo", "issue", "item", "stage", "finished_at"]
    assert [r["issue"] for r in rows] == [22, *range(21, 2, -1)]
    assert rows[0]["finished_at"] == datetime(2027, 1, 1, tzinfo=rows[0]["finished_at"].tzinfo)


def test_console_views_schema_exposes_both_views_with_the_same_rows(ledger: Ledger) -> None:
    ledger.execute("DROP SCHEMA IF EXISTS console_test CASCADE")
    with pytest.raises(ValueError, match="schema console_test does not exist"):
        ledger.install(console_views_schema="console_test")
    assert ledger.execute("SELECT to_regnamespace('console_test') AS n") == [{"n": None}]
    ledger.execute("CREATE SCHEMA console_test")
    for number in (1, 2):
        ledger.admit(issue(number))
    _must_claim(ledger, item="example/project#1")
    ledger.advance(_must_claim(ledger, item="example/project#2"), "needs_fix", reason="checks did not pass")
    ledger.install(console_views_schema="console_test")
    ledger.install(console_views_schema="console_test")
    for console, own in (("praxis_working", "working_now"), ("praxis_done", "recently_finished")):
        rows = ledger.execute(f"SELECT * FROM console_test.{console} ORDER BY issue")
        assert len(rows) == 1 and rows == ledger.execute(f"SELECT * FROM praxis.{own} ORDER BY issue")
    ledger.execute("DROP SCHEMA console_test CASCADE")
