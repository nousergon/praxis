"""Integration tests require an explicitly supplied disposable Postgres database."""
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime

import psycopg2
import psycopg2.extras
import pytest

from praxis.ledger import Issue, Ledger, LostLease

DSN = os.environ.get("PRAXIS_TEST_DSN")


@pytest.fixture
def ledger():
    assert DSN, "Set PRAXIS_TEST_DSN to a disposable database; SQL tests must not skip"
    with psycopg2.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("DROP SCHEMA IF EXISTS praxis CASCADE")
            cur.execute("DROP SCHEMA IF EXISTS nousergon CASCADE")
    store = Ledger(DSN)
    store.install()
    return store


def issue(number=1, **kwargs):
    return Issue(repo="example/project", issue=number, files=["src/example.py"],
                 checks=["python -m pytest"], acceptance=["Returns the expected result"],
                 visibility="public", complexity="low", **kwargs)


def policy_runner(ledger, *, policy=True, waived=False):
    from test_runner import MODELS, Adapters

    from praxis.run import Runner
    from praxis.work_policy import load

    work_policy = {"lanes": [{"lane": name, "draft": row["draft"],
                               "visibility": row["visibility"]} for name, row in MODELS.items()],
                   "draft": ["codex"], "review": ["claude-api"]}
    config = load({"models": MODELS, "work_policy": work_policy})
    return Runner(ledger, Adapters(), lease_seconds=60, models=config["models"],
                  reviewers=config["review"], work_policy=work_policy if policy else None,
                  review_waiver={"active": True, "complexities": ["low"]} if waived else None)


def test_install_adds_policy_columns_without_replacing_existing_runs(ledger):
    ledger.admit(issue())
    claim = ledger.claim(60)
    ledger._execute("ALTER TABLE praxis.runs DROP COLUMN policy_rule, DROP COLUMN policy_sha")
    ledger.install()
    ledger.install()
    row = ledger._execute("SELECT * FROM praxis.runs WHERE run_id=%s", (claim.token,))[0]
    assert row["policy_rule"] is None and row["policy_sha"] is None
    assert row["issue"] == 1


@pytest.mark.parametrize("policy,waived", [(False, False), (False, True), (True, False), (True, True)])
def test_every_review_records_policy_provenance_and_terminal_updates_preserve_it(ledger, policy, waived):
    run = policy_runner(ledger, policy=policy, waived=waived)
    ledger.admit(issue())
    assert run.once() == "landed"
    row = ledger._execute("SELECT * FROM praxis.runs")[0]
    assert row["policy_sha"] == run.policy_sha
    assert row["policy_rule"] == (("tests_alone" if waived else "required") if policy else None)
    assert bool(ledger._execute("SELECT * FROM praxis.model_policy")) == policy


def test_worker_archives_changed_policy_once_without_rewriting_old_copy(ledger):
    run = policy_runner(ledger)
    assert run.once() == "idle"
    first = ledger._execute("SELECT * FROM praxis.model_policy ORDER BY model,complexity,visibility")
    assert len(first) == 18
    row = next(r for r in first if (r["model"], r["complexity"], r["visibility"]) ==
               ("codex", "low", "public"))
    assert (row["may_draft"], row["review"], row["reviewers"]) == (True, "required", ["claude-api"])
    assert row["ruling"] is None and row["ruled_at"] is None and row["validator_flag"] is None
    assert all(not r["may_draft"] for r in first if r["model"] != "codex")
    assert policy_runner(ledger).once() == "idle"  # a new process reads the same policy
    assert ledger._execute("SELECT * FROM praxis.model_policy ORDER BY model,complexity,visibility") == first
    old_sha = run.policy_sha
    run.review_waiver = {"active": True, "complexities": ["low"]}
    assert run.once() == "idle"
    assert run.policy_sha != old_sha
    assert ledger._execute("SELECT * FROM praxis.model_policy WHERE policy_sha=%s "
                           "ORDER BY model,complexity,visibility", (old_sha,)) == first
    assert ledger._execute("SELECT DISTINCT review FROM praxis.model_policy "
                           "WHERE policy_sha=%s AND complexity='low'", (run.policy_sha,)) == [
                               {"review": "tests_alone"}]


def test_no_reviewer_waits_count_each_selection_per_lane_and_sweep_day(ledger):
    from datetime import timedelta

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
    report = ledger.publish_daily(day, old_engine_lines=0, package_lines=0)
    assert report["no_reviewer_waits"] == {"codex": 2, "other": 1}
    assert ledger.daily(day - timedelta(days=1))["no_reviewer_waits"] == {"codex": 1}


def test_no_reviewer_waits_are_not_lost_between_concurrent_workers(ledger):
    now = datetime.now(UTC)
    selection = {"result": "wait: no allowed drafter with an allowed reviewer", "drafters": ["lane"],
                 "refusals": {"lane": None}}
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: ledger.record_selection(now, selection), range(6)))
    assert ledger.daily(ledger.calendar.day(now))["no_reviewer_waits"] == {"lane": 6}


def test_missing_spec_cannot_enter_ready(ledger):
    with pytest.raises(ValueError, match="checks"):
        ledger.admit(Issue("example/project", 1, ["a.py"], [], ["Works"], "public", "low"))
    with pytest.raises(ValueError, match="files"):
        ledger.admit(Issue("example/project", 1, [""], ["pytest"], ["Works"], "public", "low"))
    assert ledger.preview() == []


def test_an_issue_with_no_declared_files_enters_ready(ledger):
    """No Files paths: no edit surface is declared and the route's gate is the bound."""
    assert ledger.admit(Issue("example/project", 1, [], ["pytest"], ["Works"], "public", "low"))
    assert [row["issue"] for row in ledger.preview()] == [1]


def test_claim_is_atomic_and_fenced(ledger):
    ledger.admit(issue())
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(lambda _: Ledger(DSN).claim(60), range(2)))
    assert sum(c is not None for c in claims) == 1
    claim = next(c for c in claims if c)
    assert ledger.get("example/project", 1)["stage"] == "claimed"
    with pytest.raises(LostLease):
        ledger.advance(replace(claim, token="wrong"), "drafted", head="a" * 40)
    assert ledger.get("example/project", 1)["stage"] == "claimed"


def test_expired_claim_ends_needs_fix_and_cannot_land(ledger):
    ledger.admit(issue())
    claim = ledger.claim(60)
    assert ledger._execute("SELECT run_id FROM praxis.runs")[0]["run_id"] == claim.token
    with psycopg2.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    assert ledger.recover() == 1
    with pytest.raises(LostLease):
        ledger.advance(claim, "drafted", head="a" * 40)
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix"
    assert row["reason"] == "lease expired; inspect external effects before retry"
    assert ledger.claim(60) is None
    run = ledger._execute("SELECT * FROM praxis.runs")[0]
    assert run["outcome"] == "needs_fix" and run["ended_at"] is not None


def test_admit_never_overwrites_an_existing_claim(ledger):
    ledger.admit(issue())
    claim = ledger.claim(60)
    assert ledger.admit(issue()) == ""
    assert ledger.get(claim.repo, claim.issue)["claim_token"] == claim.token


def test_order_fit_and_preview_do_not_claim(ledger):
    ledger.admit(issue(2, priority=5))
    ledger.admit(issue(1, priority=1))
    assert [r["issue"] for r in ledger.preview()] == [1, 2]
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert ledger.claim(60).issue == 1


def test_reuse_schema_preserves_legacy_rows(ledger):
    with psycopg2.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO praxis.issue_ledger
                (repo,issue,stage,lane,owner,reason,since,updated_at)
                VALUES ('example/legacy',99,'building','old','sweep','held',now(),now())""")
    ledger.install()
    assert ledger.claim(60) is None
    assert ledger.get("example/legacy", 99)["stage"] == "building"


def test_explicit_adoption_only_takes_free_legacy_ready_row(ledger):
    with psycopg2.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.execute("""INSERT INTO praxis.issue_ledger
                (repo,issue,stage,lane,owner,reason,since,updated_at)
                VALUES ('tracker',77,'ready','','sweep','prepared',now(),now())""")
    row = Issue("tracker", 77, ["src/example.py"], ["pytest"], ["Works"], "private", "mid",
                target_repo="example/code")
    assert ledger.admit(row) == ""
    assert ledger.admit(row, adopt_ready=True) == "adopted"
    assert ledger.get("tracker", 77)["history"][-1]["reason"] == "adopted legacy ready issue"
    assert ledger.claim(60).repo == "tracker"
    assert ledger.admit(row, adopt_ready=True) == ""


def test_complexity_filter_preserves_high_issue_for_other_lane(ledger):
    ledger.admit(replace(issue(1), complexity="high", priority=0))
    ledger.admit(replace(issue(2), complexity="mid", priority=1))
    assert ledger.claim(60, complexities=("low", "mid")).issue == 2
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert ledger.claim(60).issue == 1


def later():
    from datetime import timedelta
    return datetime.now(UTC) + timedelta(seconds=5)


def test_a_failure_in_the_current_sweep_day_waits_for_the_next_day_to_requeue(ledger):
    # 2026-12-07: a same-day requeue left 14 of 34 claims in ready, counted unresolved.
    ledger.admit(issue())
    ledger.advance(ledger.claim(60), "needs_fix", reason="draft: ValueError")
    assert ledger.requeue([("example/project", 1)], reason="retry") == 0
    assert ledger.get("example/project", 1)["stage"] == "needs_fix"
    assert ledger.requeue([("example/project", 1)], reason="retry", before=later()) == 1


#: One example needs_fix reason per reason code (Brian 12-11 16:18Z question; Adviser proposal).
REASON_EXAMPLES = {
    "agent_job_failed": "agent job failed: proposal refused by review: the split leaves out refunds",
    "reconcile": "land: ValueError; landing uncertain; reconcile remote before retry",
    "setup_failed": "draft: adapter command failed: python exited 1: OSError",
    "gate_could_not_run": "draft: adapter command failed: python exited 1: TimeoutExpired",
    "token_limit": "draft refused before push: draft response hit the output token limit",
    "issue_unclear": "review did not pass at the exact head: the reviewer says unclear: which page?",
    "found_done_refused": "found done refused by review: the total is still wrong",
    "checks_red": "draft refused before push: draft checks red: tests red | failing: test_total",
    "review_findings": "review did not pass at the exact head: the total skips refunds",
    "draft_failed": "draft: ValueError",
}


@pytest.mark.parametrize("reason_code", list(REASON_EXAMPLES))
def test_each_failure_reason_maps_to_one_code_and_action(reason_code):
    """The one table (`REASONS`): every needs_fix reason has one code and one action, and no code
    goes untested."""
    from praxis.ledger import OTHER, REASONS, code
    assert set(REASON_EXAMPLES) == {*REASONS, OTHER}
    assert code(REASON_EXAMPLES[reason_code]) == reason_code


def test_a_fixable_failure_gets_one_more_draft_by_another_model_then_stops_for_an_agent(ledger):
    """At most two drafts: a fixable failure goes back to the shared queue for a model other than
    its last drafter; the second counted failure stays needs_fix with its action and code leading
    its reason, once."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    first = REASON_EXAMPLES["checks_red"]
    ledger.advance(ledger.claim(60, lane="codex"), "needs_fix", reason=first)
    assert ledger.requeue(keys, reason="requeued after one failure", before=later()) == 1
    assert ledger.claim(60, lane="codex") is None
    claim = ledger.claim(60, lane="deepseek")
    assert claim.failures == (first,)
    review = REASON_EXAMPLES["review_findings"]
    ledger.advance(claim, "needs_fix", reason=review)
    assert ledger.requeue(keys, reason="again", before=later()) == 0
    assert ledger.requeue(keys, reason="again", before=later()) == 0
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("needs_fix", "to_agent: fix (review_findings): " + review)


@pytest.mark.parametrize(("reason_code", "then"), [
    ("token_limit", "to_agent: split"), ("issue_unclear", "to_agent: rewrite"),
    ("found_done_refused", "to_agent: close")])
def test_an_item_level_failure_stops_for_an_agent_with_no_retry(ledger, reason_code, then):
    """A failure that says the item itself must change gets no second draft."""
    ledger.admit(issue())
    ledger.advance(ledger.claim(60), "needs_fix", reason=REASON_EXAMPLES[reason_code])
    assert ledger.requeue([("example/project", 1)], reason="retry", before=later()) == 0
    reason = REASON_EXAMPLES[reason_code]
    assert ledger.get("example/project", 1)["reason"] == f"{then} ({reason_code}): {reason}"


def stopped(ledger, number=1, reason_code="token_limit", **kwargs):
    """An admitted item stopped for an agent with `reason_code`'s example; its to_agent reason."""
    ledger.admit(issue(number, **kwargs))
    ledger.advance(ledger.claim(60, item=f"example/project#{number}"), "needs_fix",
                   reason=REASON_EXAMPLES[reason_code])
    ledger.requeue([("example/project", number)], reason="retry", before=later())
    return ledger.get("example/project", number)["reason"]


def test_an_agent_lane_takes_an_item_stopped_for_an_agent_before_any_ready_item(ledger):
    """Brian 12-11 16:21Z: the next agent addresses the specific flagged issue. Only an agent lane
    claims a to_agent row, ahead of ready work, and its job brief is the stop itself."""
    job = stopped(ledger, 1)
    ledger.admit(issue(2, priority=0))
    assert ledger.claim(60, lane="deepseek", item="example/project#1") is None
    claim = ledger.claim(60, lane="codex", agent=True)
    assert (claim.issue, claim.job) == (1, job)
    assert job.startswith("to_agent: split (token_limit): ")
    ready = ledger.claim(60, lane="codex", agent=True)
    assert (ready.issue, ready.job) == (2, "")


def test_an_agent_job_that_fails_waits_for_a_person_never_another_agent(ledger):
    """agent_job_failed: a job that ends without its action done is parked, so it never loops."""
    stopped(ledger, 1)
    claim = ledger.claim(60, lane="codex", agent=True)
    ledger.advance(claim, "needs_fix", reason="proposal refused by review: the split leaves out refunds")
    row = ledger.get("example/project", 1)
    assert row["reason"] == REASON_EXAMPLES["agent_job_failed"]
    assert ledger.requeue([("example/project", 1)], reason="retry", before=later()) == 0
    assert ledger.claim(60, lane="claude-api", agent=True) is None
    assert ledger.get("example/project", 1)["stage"] == "needs_fix"


def test_an_agent_job_unclaimed_before_a_call_stays_stopped_for_the_next_agent(ledger):
    job = stopped(ledger, 1)
    ledger.unclaim(ledger.claim(60, lane="codex", agent=True), reason="credit closed before a call was sent")
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"], row["holder"]) == ("needs_fix", job, "")
    assert ledger.claim(60, lane="claude-api", agent=True).job == job


def test_a_refiled_agent_job_is_terminal_with_its_receipt(ledger):
    stopped(ledger, 1)
    claim = ledger.claim(60, lane="codex", agent=True)
    ledger.advance(claim, "refiled", head="c" * 40, receipt={"filed": True, "issues": [7, 8]})
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reviewed_sha"], row["receipt"]["issues"]) == ("refiled", "c" * 40, [7, 8])
    assert ledger.daily(ledger.calendar.day(datetime.now(UTC)))["refiled"] == 1
def released(ledger, keys):
    """Requeue a gate_could_not_run row held under one environment once the environment changes."""
    ledger.requeue(keys, reason="retry", before=later(), environment="pin-a")
    return ledger.requeue(keys, reason="gate retry", before=later(), environment="pin-b")


def test_the_next_claim_carries_the_earlier_counted_failures_oldest_first(ledger):
    """The brief: the next drafter is told what failed before. A failure that says nothing about the
    draft (NO_RETRY_SPENT) is not part of it, and spends no draft."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    claim = ledger.claim(60)
    assert claim.failures == ()
    first = REASON_EXAMPLES["checks_red"]
    ledger.advance(claim, "needs_fix", reason=first)
    ledger.requeue(keys, reason="retry", before=later())
    gate = REASON_EXAMPLES["gate_could_not_run"]
    ledger.advance(ledger.claim(60, lane="deepseek"), "needs_fix", reason=gate)
    assert released(ledger, keys) == 1
    assert ledger.claim(60, lane="gemini").failures == (first,)


@pytest.mark.parametrize("setup", [
    "setup failed before a model call: fetch: adapter command failed: git exited 128: fatal: x",
    "draft: adapter command failed: python exited 1: CommandFailed: git exited 128",
    "draft: adapter command failed: python exited 1: OSError",
])
def test_a_setup_failed_before_a_model_call_never_spends_one_of_the_items_attempts(ledger, setup):
    """2026-12-08: a full disk failed Praxis's own Git setup on every claim, and 176 items that had
    already used their one requeue stayed needs_fix. A setup failure says nothing about the item:
    it never counts, so the item keeps its retry, and a real failure still counts."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    ledger.advance(ledger.claim(60), "needs_fix", reason="draft: ValueError")
    assert ledger.requeue(keys, reason="first retry", before=later()) == 1
    ledger.advance(ledger.claim(60, lane="deepseek"), "needs_fix", reason=setup)
    assert ledger.requeue(keys, reason="setup retry", before=later()) == 1
    assert ledger.get("example/project", 1)["stage"] == "ready"
    ledger.advance(ledger.claim(60, lane="deepseek"), "needs_fix", reason="draft: ValueError")
    assert ledger.requeue(keys, reason="again", before=later()) == 0


@pytest.mark.parametrize("never_judged", [
    'draft: adapter command failed: python exited 1: GateCouldNotRun: python exited 2: '
    '{"error": "TimeoutExpired"}',
    "draft: adapter command failed: python exited 1: GateCouldNotRun: python exited 2: "
    "...bin/node] | 4: 0xee18b5",
    "draft refused before push: draft checks red: the landing gate did not finish before the "
    "draft step deadline",
    "checks did not pass at the exact head: the landing gate did not start before the step deadline",
    "draft: adapter command failed: python exited 1: TimeoutExpired",
])
def test_a_gate_that_never_judged_the_draft_never_spends_one_of_the_items_attempts(ledger, never_judged):
    """2026-12-11: gates sharing one memory-capped service timed out, waited out their host permit
    or crashed, and 14 ready items that had already used their one requeue on such a failure stayed
    needs_fix while the ready queue sat at zero. A gate that never judged the draft says nothing
    about the item: it never counts, so the item keeps its retry; a real failure still counts."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    ledger.advance(ledger.claim(60), "needs_fix", reason="draft: ValueError")
    assert ledger.requeue(keys, reason="first retry", before=later()) == 1
    ledger.advance(ledger.claim(60, lane="deepseek"), "needs_fix", reason=never_judged)
    assert released(ledger, keys) == 1
    red = "draft refused before push: draft checks red: tests red"
    ledger.advance(ledger.claim(60, lane="deepseek"), "needs_fix", reason=red)
    assert ledger.requeue(keys, reason="again", before=later()) == 0


def test_uncertain_landing_and_expired_lease_are_never_requeued(ledger):
    for number, why in ((1, "land: ValueError; landing uncertain; reconcile remote before retry"),
                        (2, "lease expired; inspect external effects before retry")):
        ledger.admit(issue(number))
        claim = ledger.claim(60)
        ledger.advance(claim, "needs_fix", reason=why)
    assert ledger.requeue([("example/project", 1), ("example/project", 2)], reason="x", before=later()) == 0
    assert ledger.requeue([], reason="x") == 0


def test_a_pull_request_waiting_on_merge_is_never_requeued_or_readmitted(ledger):
    """A red line's pull request held open for a person's merge carries the issue: requeueing it
    would open a second pull request for the same issue."""
    from praxis.ledger import WAITING_ON_MERGE
    ledger.admit(issue())
    why = ("land refused before push: red line (held path .github/x.yml): "
           f"{WAITING_ON_MERGE} by Brian; https://github.com/example/project/pull/3")
    ledger.advance(ledger.claim(60), "needs_fix", reason=why)
    assert ledger.requeue([("example/project", 1)], reason="retry", before=later()) == 0
    assert ledger.admit(issue(), adopt_ready=True) == ""
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and row["reason"] == why


def legacy(number, stage, *, holder="", lease="NULL", engine=""):
    with psycopg2.connect(DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(f"""INSERT INTO praxis.issue_ledger
                (repo,issue,stage,lane,owner,reason,since,updated_at,holder,lease_until,engine,head_sha)
                VALUES ('tracker',%s,%s,'old','sweep','frozen',now(),now(),%s,{lease},%s,'abc')""",
                (number, stage, holder, engine))


def tracked(number):
    return Issue("tracker", number, ["src/example.py"], ["pytest"], ["Works"], "private", "mid",
                 priority=2, target_repo="example/code")


@pytest.mark.parametrize("stage", ["needs_fix", "intake", "reviewing", "landing", "building", "unknown"])
def test_frozen_old_row_is_adopted_to_ready_with_its_previous_stage(ledger, stage):
    legacy(5, stage, holder="old-lane", lease="now()-interval '1 hour'")
    assert ledger.adopt_frozen(tracked(5), note="adopted from frozen old sweep") == stage
    row = ledger.get("tracker", 5)
    assert (row["stage"], row["engine"], row["holder"], row["lease_until"], row["head_sha"]) == (
        "ready", "praxis-run", "", None, "")
    assert row["priority"] == 2
    assert row["history"][-1]["reason"] == "adopted from frozen old sweep"
    assert row["history"][-1]["previous_stage"] == stage
    assert ledger.claim(60).issue == 5
    assert ledger.adopt_frozen(tracked(5), note="again") is None


def test_frozen_adoption_refuses_live_lease_done_ready_and_own_rows(ledger):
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


def test_intake_defaults_are_recorded_with_the_specification_and_must_be_text(ledger):
    assert ledger.admit(issue(defaults=["complexity defaulted to mid", "repo derived from Files"]))
    spec = ledger.get("example/project", 1)["specification"]
    assert spec["defaults"] == ["complexity defaulted to mid", "repo derived from Files"]
    with pytest.raises(ValueError, match="defaults must be a list of strings"):
        issue(2, defaults=[3]).validate()


def test_each_history_entry_names_its_run_so_check_evidence_joins_the_run_row(ledger):
    ledger.admit(issue())
    claim = ledger.claim(60)
    ledger.advance(claim, "needs_fix", reason="checks did not pass", evidence={"measures": {"lint": 1}})
    entry = ledger.get("example/project", 1)["history"][-1]
    assert entry["run"] == claim.token and entry["evidence"]["measures"] == {"lint": 1}


def test_a_lane_that_declines_a_mark_never_claims_a_marked_or_unmarked_item(ledger):
    """A row's `decline` (e.g. red_line) is enforced at the claim: a marked item is left for other
    lanes, and an item admitted before marking says nothing about itself, so it is not claimed."""
    ledger._execute("INSERT INTO praxis.issue_ledger (repo,issue,stage,engine,specification,priority) "
                    "VALUES ('example/project',3,'ready','praxis-run',%s,0)",
                    (psycopg2.extras.Json({"complexity": "low", "visibility": "public"}),))
    ledger.admit(issue(1, marks=("red_line",), priority=1))
    ledger.admit(issue(2, priority=2))
    claim = ledger.claim(60, lane="declining", declined=("red_line",))
    assert claim is not None and claim.issue == 2
    assert ledger.claim(60, lane="declining", declined=("red_line",)) is None
    assert ledger.claim(60, lane="other").issue == 3
    assert ledger.claim(60, lane="other").issue == 1
    with pytest.raises(ValueError, match="invalid declined marks"):
        ledger.claim(60, declined=("Red Line",))


def test_marks_must_be_distinct_lowercase_names(ledger):
    with pytest.raises(ValueError, match="marks must be distinct lowercase names"):
        ledger.admit(issue(marks=("red_line", "red_line")))


def test_specification_refreshed_on_an_unleased_ready_row_only(ledger):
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


def test_a_ready_item_intake_no_longer_admits_is_withdrawn_and_readmitted_when_it_does(ledger):
    """2026-12-09: three issues declaring workflow files were admitted before intake refused such
    files; their rows stayed ready, were claimed, and each paid draft ended in a rejected push.
    Intake now withdraws a ready row it refuses, with its reason; withdrawn is not a failure, no
    lane claims it, and admit returns it to ready once intake admits the issue again."""
    ledger.admit(issue(1))
    ledger.admit(issue(2))
    refused = {("example/project", 1): "workflow files: the runner cannot push them"}
    assert ledger.withdraw(refused) == 1
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == (
        "withdrawn", "withdrawn: workflow files: the runner cannot push them")
    assert ledger.claim(60).issue == 2 and ledger.claim(60) is None
    assert ledger.withdraw(refused) == 0  # only a ready row moves
    assert ledger.admit(issue(1)) == "readmitted"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["reason"]) == ("ready", "admitted again")
    assert [h["stage"] for h in row["history"]] == ["ready", "withdrawn", "ready"]
    assert ledger.claim(60).issue == 1


def test_withdraw_never_moves_a_held_row_and_needs_a_reason(ledger):
    ledger.admit(issue(1))
    assert ledger.claim(60).issue == 1
    assert ledger.withdraw({("example/project", 1): "gated"}) == 0
    assert ledger.get("example/project", 1)["stage"] == "claimed"
    with pytest.raises(ValueError, match="reason"):
        ledger.withdraw({("example/project", 1): " "})


GATE = REASON_EXAMPLES["gate_could_not_run"]


def fail_gate(ledger, number=1, lane="deepinfra"):
    ledger.advance(ledger.claim(60, lane=lane, item=f"example/project#{number}"), "needs_fix", reason=GATE)


def test_gate_could_not_run_backs_off_doubling_and_is_recorded_on_the_row(ledger):
    """2026-12-11: items whose box gate exited 2 in its image build were re-claimed every 3.5 minutes
    with no bound. gate_could_not_run spends no attempt, but waits 15 minutes doubling to 4 hours."""
    from datetime import timedelta

    from praxis.ledger import backoff
    ledger.admit(issue())
    keys = [("example/project", 1)]
    fail_gate(ledger)
    assert ledger.requeue(keys, reason="retry", before=later()) == 0
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["hold"]["code"], row["hold"]["streak"]) == (
        "needs_fix", "gate_could_not_run", 1)
    held = datetime.fromisoformat(row["hold"]["until"]) - datetime.fromisoformat(row["history"][-1]["at"])
    assert held == timedelta(minutes=15)
    now = datetime.now(UTC)
    history = [{"stage": "needs_fix", "reason": GATE, "at": now.isoformat()}] * 6
    assert backoff(history[:3], now, "", {})["until"] == (now + timedelta(hours=1)).isoformat()
    assert backoff(history, now, "", {})["until"] == (now + timedelta(hours=4)).isoformat()
    assert backoff(history[:1], now + timedelta(minutes=15), "", {}) is None
    other = [{"stage": "needs_fix", "reason": "draft: ValueError", "at": now.isoformat()}]
    assert backoff(other, now, "", {}) is None


def test_gate_could_not_run_is_released_when_the_environment_changes(ledger):
    """The release follows the cause: a new pin or route configuration ends the hold at once."""
    ledger.admit(issue())
    keys = [("example/project", 1)]
    fail_gate(ledger)
    assert ledger.requeue(keys, reason="retry", before=later(), environment="pin-a") == 0
    assert ledger.get("example/project", 1)["hold"]["environment"] == "pin-a"
    assert ledger.requeue(keys, reason="retry", before=later(), environment="pin-a") == 0
    assert ledger.requeue(keys, reason="retry", before=later(), environment="pin-b") == 1
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["hold"]) == ("ready", {})


def test_a_route_whose_gate_could_not_run_is_not_drafted_while_its_items_are_held(ledger):
    """gate_could_not_run on two items of one target: its other ready items are not claimed, so no
    draft is spent on a gate that cannot run; another target's items still are."""
    for number in (1, 2, 3):
        ledger.admit(issue(number))
    ledger.admit(replace(issue(4), target_repo="example/other"))
    for number in (1, 2):
        fail_gate(ledger, number)
    keys = [("example/project", n) for n in (1, 2)]
    assert ledger.requeue(keys, reason="retry", before=later(), environment="pin-a") == 0
    assert ledger.claim(60).issue == 4
    assert ledger.claim(60) is None
    assert ledger.requeue(keys, reason="retry", before=later(), environment="pin-a") == 0
    assert ledger.requeue(keys, reason="retry", before=later(), environment="pin-b") == 2
    assert ledger.claim(60) is not None


def test_policy_metadata_is_archived_and_changes_digest_without_rewriting_history(ledger):
    run = policy_runner(ledger)
    metadata = {"model": "codex", "complexity": "low", "visibility": "public",
                "ruling": "example approval", "ruled_at": "2026-01-02T00:00:00Z",
                "validator_flag": "example warning"}
    run.work_policy["metadata"] = [metadata]
    assert run.once() == "idle"
    first_sha = run.policy_sha
    first = ledger._execute("SELECT * FROM praxis.model_policy WHERE policy_sha=%s "
                            "AND model='codex' AND complexity='low' AND visibility='public'", (first_sha,))[0]
    assert first["ruling"] == metadata["ruling"]
    assert first["ruled_at"].astimezone(UTC).isoformat() == "2026-01-02T00:00:00+00:00"
    assert first["validator_flag"] == metadata["validator_flag"]
    run.work_policy["metadata"][0] = {**metadata, "ruling": "updated approval"}
    assert run.once() == "idle"
    assert run.policy_sha != first_sha
    assert ledger._execute("SELECT * FROM praxis.model_policy WHERE policy_sha=%s "
                           "AND model='codex' AND complexity='low' AND visibility='public'",
                           (first_sha,)) == [first]


def test_no_reviewer_waits_exclude_own_budget_refused_and_missing_draft_adapter(ledger):
    now = datetime.now(UTC)
    ledger.record_selection(now, {"result": "wait: no allowed drafter with an allowed reviewer",
                                  "drafters": ["allowed", "budget", "adapter", "unknown"],
                                  "no_draft_adapter": ["adapter"],
                                  "refusals": {"allowed": None, "budget": "budget closed", "adapter": None}})
    assert ledger.daily(ledger.calendar.day(now))["no_reviewer_waits"] == {"allowed": 1}
