"""Ordered drafter and reviewer lists: first allowed wins, never same family, unknown stops."""
import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar, cast

import pytest
from test_runner import FINDING, HEAD, MODELS, Adapters
from test_runner_ledger import READY, issue
from test_runner_ledger import ledger as ledger

from praxis import metrics
from praxis.budget import spend_allowed
from praxis.chat import route_config
from praxis.ledger import Ledger
from praxis.ledger_spend import OWN_CALLS, own_calls_params
from praxis.models import table
from praxis.run import Runner, draft_order, select


def gemini_meter(now: datetime | None = None, **changes: object) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    meter: dict[str, Any] = {
        "line_usd": 10.0, "reserve_usd": 0.5, "spent_usd": 1.0, "next_call_usd": 0.5,
        "period_start": (now - timedelta(days=2)).isoformat(),
        "period_end": (now + timedelta(days=20)).isoformat(),
        # The provider's reading, fetched before the test's own calls: they add to it.
        "observed_at": (now - timedelta(minutes=5)).isoformat(), "max_age_seconds": 600,
    }
    return {**meter, **changes}


class Pool(Adapters):
    """Models in `stopped` report no meter; `failing` reviewers raise on their call."""
    FAMILY: ClassVar[dict[str, str]] = {name: spec["family"] for name, spec in MODELS.items()}

    def __init__(
        self,
        stopped: Iterable[str] = (),
        failing: Iterable[str] = (),
        gemini: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.stopped: set[str] = set(stopped)
        self.failing: set[str] = set(failing)
        self.gemini = gemini
        self.reviews: list[str] = []

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        result = super().invoke(step, payload)
        if step == "budget":
            if "codex" in self.stopped:
                del result["models"]["draft"]
            if "claude-api" in self.stopped:
                del result["credit"]["claude-api"]
            if "gemini" not in self.stopped:
                result["models"]["gemini"] = self.gemini or gemini_meter()
        if step == "draft":
            result["family"] = self.FAMILY[payload["lane"]]
        if step == "review":
            self.reviews.append(payload["reviewer"])
            if payload["reviewer"] in self.failing:
                raise RuntimeError("usage limit reached")
            result["family"] = self.FAMILY[payload["reviewer"]]
        return result


def selected(ledger: Ledger) -> dict[str, Any]:
    row = ledger.execute("SELECT budget_metrics FROM praxis.sweep_day")[0]
    selection: dict[str, Any] = row["budget_metrics"]["selection"]
    return selection


def run(
    ledger: Ledger,
    pool: Pool,
    drafters: Sequence[str] = ("claude-api",),
    reviewers: Sequence[str] = ("codex", "gemini"),
    *,
    models: dict[str, dict[str, Any]] | None = None,
    review_waiver: dict[str, Any] | None = None,
) -> str:
    return Runner(
        ledger, pool, lease_seconds=60, models=models if models is not None else MODELS,
        drafters=list(drafters), reviewers=list(reviewers), review_waiver=review_waiver, admission=READY
    ).once()


def test_codex_allowed_reviews_the_claude_draft(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool()
    assert run(ledger, pool) == "landed"
    assert pool.reviews == ["codex"]
    assert ledger.execute("SELECT reviewer FROM praxis.runs")[0]["reviewer"] == "codex"
    assert ledger.get("example/project", 1)["history"][3]["evidence"]["reviewer"] == "codex"


def test_codex_stopped_falls_back_to_gemini(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool(stopped={"codex"})
    assert run(ledger, pool) == "landed"
    assert pool.reviews == ["gemini"]
    selection = selected(ledger)
    assert selection["refusals"]["codex"] == "no usage meter"
    assert selection["reviewers_for_item"] == ["gemini"]


def test_codex_usage_refusal_mid_item_moves_to_gemini(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool(failing={"codex"})
    assert run(ledger, pool) == "landed"
    assert pool.reviews == ["codex", "gemini"]
    evidence = ledger.get("example/project", 1)["history"][3]["evidence"]
    assert evidence["reviewer"] == "gemini" and evidence["failed_reviewers"] == ["codex: RuntimeError"]


def test_findings_are_never_reshopped_to_another_reviewer(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool()
    pool.verdict, pool.findings = "findings", [{**FINDING, "message": "a blocking finding"}]
    assert run(ledger, pool) == "needs_fix"
    assert pool.reviews == ["codex"]


def test_both_reviewers_stopped_means_the_item_waits(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool) == "budget_stop"
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert "draft" not in pool.effects
    selection = selected(ledger)
    assert selection["result"].startswith("wait")


def test_drafter_family_is_never_its_own_reviewer(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool()
    assert run(ledger, pool, drafters=("codex",), reviewers=("codex", "gemini")) == "landed"
    assert pool.reviews == ["gemini"]
    assert select(["codex"], ["codex"], {"codex": None}, MODELS) == []


def test_drafter_list_falls_through_to_the_next_allowed_drafter(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool(stopped={"claude-api"})
    assert run(ledger, pool, drafters=("claude-api", "codex", "gemini"),
               reviewers=("codex", "gemini", "claude-api")) == "landed"
    assert ledger.execute("SELECT lane FROM praxis.runs")[0]["lane"] == "codex"
    assert pool.reviews == ["gemini"]


def test_gemini_budget_unknown_or_exhausted_is_stopped(ledger: Ledger) -> None:
    now = datetime.now(UTC)

    def allowed(
        meter: dict[str, Any],
        own: float | None = 0.0,
        today: float | None = 0.0,
        daily: float | None = 5.0,
    ) -> bool:
        return bool(spend_allowed(meter, own, now, own_today=today, daily_usd=daily)["allowed"])

    assert allowed(gemini_meter(now)) is True
    for changes in ({"spent_usd": None}, {"observed_at": (now - timedelta(hours=2)).isoformat()},
                    {"period_end": (now - timedelta(seconds=1)).isoformat()}, {"spent_usd": 9.1}):
        assert allowed(gemini_meter(now, **changes)) is False
    assert allowed(gemini_meter(now), own=None) is False
    # No daily line, or no reading of today's own spend, is unknown: unknown is a stop.
    assert allowed(gemini_meter(now), daily=None) is False and allowed(gemini_meter(now), today=None) is False
    ledger.admit(issue(complexity="mid"))
    pool = Pool(stopped={"codex"}, gemini={"line_usd": 10.0})
    assert run(ledger, pool) == "budget_stop"
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_gemini_own_recorded_spend_counts_against_its_line(ledger: Ledger) -> None:
    ledger.execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,callsite,family,cost_usd_estimate,record)
        VALUES ('a','t','a',now(),'praxis-gemini','google',8.2,'{}'),
               ('b','t','b',now(),'praxis-gemini','google',NULL,'{}'),
               ('c','t','c',now(),'other-lane','google',50,'{}')""")

    def spend(meter: dict[str, Any]) -> dict[str, Any]:
        return ledger.spend(meter, source="praxis-gemini", daily_usd=20.0, now=datetime.now(UTC))

    verdict = spend(gemini_meter(spent_usd=0.0))
    assert verdict["own_spent_usd"] == pytest.approx(8.7) and verdict["allowed"] is True
    assert verdict["own_today_usd"] == pytest.approx(8.7)
    verdict = spend(gemini_meter(spent_usd=0.4))
    assert verdict["allowed"] is False and verdict["reason"] == "period line reached"


def test_a_provider_reading_adds_only_own_calls_made_after_it_was_fetched(ledger: Ledger) -> None:
    """2026-12-23: admission and the metrics page added the month's own calls to a provider bill that
    already held them, reading the line near double; and the page left a meter out for the month
    after one unpriced call. Only calls after the reading's `fetched_at` add, an unpriced one at the
    bound its receipt recorded, in admission and on the page alike (`budget.own_calls_since`)."""
    ledger.execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,duration_ms,callsite,family,cost_usd_estimate,record)
        VALUES ('a','t','a',now()-interval '1 hour',1000,'praxis-gemini','google',4,'{}'),
               ('b','t','b',now(),1000,'praxis-gemini','google',1,'{}'),
               ('c','t','c',now(),1000,'praxis-gemini','google',NULL,
                '{"krepis": {"cost": {"bound_usd": 0.5}}}')""")
    meter = gemini_meter(spent_usd=2.0)
    verdict = ledger.spend(meter, source="praxis-gemini", daily_usd=20.0, now=datetime.now(UTC))
    assert verdict["own_spent_usd"] == pytest.approx(1.5)
    used, _ = metrics.budget_used({"gemini": meter}, lambda name, start, settled, unpriced: ledger.execute(
        "SELECT " + OWN_CALLS, own_calls_params(unpriced, [f"praxis-{name}"], start, settled))[0],
        datetime.now(UTC))
    assert used == {"gemini": pytest.approx(35.0)}  # (2.00 billed + 1.50 since) of a 10.00 line


def test_a_call_running_across_the_billing_poll_is_still_counted(ledger: Ledger) -> None:
    """Codex on PR 200: a call started before the provider's billing poll and settled after it may
    be missing from the bill, and counting only calls started after the poll dropped it too, so a
    near-full line admitted another call against an understated total. Every call not settled by the
    poll counts (an unknown duration too); one settled before it is the bill's."""
    ledger.execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,duration_ms,callsite,family,cost_usd_estimate,record)
        VALUES ('a','t','a',now()-interval '10 minutes',420000,'praxis-gemini','google',1,'{}'),
               ('b','t','b',now()-interval '20 minutes',60000,'praxis-gemini','google',4,'{}'),
               ('c','t','c',now()-interval '30 minutes',NULL,'praxis-gemini','google',2,'{}')""")
    verdict = ledger.spend(gemini_meter(spent_usd=2.0), source="praxis-gemini", daily_usd=20.0,
                           now=datetime.now(UTC))
    assert verdict["own_spent_usd"] == pytest.approx(3.0)  # across the poll and unknown; not settled


def _receipt(ledger: Ledger, call: str, ago: str, duration: str, bound: float | None,
             callsite: str = "praxis-gemini") -> None:
    record = json.dumps({"krepis": {"cost": {"bound_usd": bound}}} if bound is not None else {})
    ledger.execute(f"""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,duration_ms,callsite,family,cost_usd_estimate,record)
        VALUES (%s,'t',%s,now()-interval '{ago}',{duration},%s,'google',NULL,%s)""",
                   (call, call, callsite, record))


def _page(ledger: Ledger) -> tuple[object, str | None]:
    """The measurement pass's reading of the line (`metrics.facts`), from the meter the host reads,
    which carries no next-call figure of its own, and its unmeasured detail."""
    ledger.execute(metrics.SCHEMA)
    meter = {k: v for k, v in gemini_meter(spent_usd=2.0).items() if k != "next_call_usd"}
    found, detail = metrics.facts(ledger, datetime.now(UTC), {"gemini": meter}, {})
    return cast(dict[str, object], found["budget_used_pct"]).get("gemini"), detail.get("budget_used_pct")


def _admitted(ledger: Ledger) -> float:
    """Admission's own spend on the line (`Ledger.spend`), recording the figure it counted an unpriced
    call at with its selection, as the runner does (`Runner.refusals`)."""
    meter = gemini_meter(spent_usd=2.0)
    verdict = ledger.spend(meter, source="praxis-gemini", daily_usd=None, now=datetime.now(UTC))
    ledger.record_selection(datetime.now(UTC), {"result": "idle"}, {"gemini": meter["next_call_usd"]})
    return float(verdict["own_spent_usd"])


def test_an_unended_call_counts_at_its_bound_until_its_period_rolls_past_it(ledger: Ledger) -> None:
    """A call killed with its step never recorded an end. A billing reading fetched after it says
    nothing about whether the charge is in it (no reading is complete through a time), so the call
    is never settled by a time cutoff: admission and the page count it at its bound, failing closed."""
    _receipt(ledger, "a", "1 day", "NULL", 3.0)
    assert _admitted(ledger) == pytest.approx(3.0)
    assert _page(ledger)[0] == pytest.approx(50.0)  # (2.00 billed + 3.00 unended) of a 10.00 line


def test_a_killed_call_with_neither_cost_nor_bound_does_not_leave_its_line_unmeasured_all_month(
        ledger: Ledger) -> None:
    """2026-12-24: the all-lanes-spent page read unmeasured with every meter fresh. A chat call
    killed with its step before receipts carried their bound (2026-12-22) left a receipt with no
    end, cost or bound, which blinded its line for the month. It counts at the meter's unpriced-call
    figure (`budget.unpriced_call_usd`), on the page exactly as in admission, so the meter is known.
    Before admission has recorded a figure, the page names the meter and why."""
    _receipt(ledger, "a", "1 day", "NULL", None)
    reading, why = _page(ledger)
    assert reading is None and why is not None
    assert "gemini: 1 own call(s) with neither cost nor bound since " in why
    admitted = _admitted(ledger)
    assert admitted == pytest.approx(0.5)
    assert _page(ledger)[0] == pytest.approx(100 * (2.0 + admitted) / 10.0)


def test_a_spend_model_stops_at_its_own_daily_line(ledger: Ledger) -> None:
    ledger.execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,duration_ms,callsite,family,cost_usd_estimate,record)
        VALUES ('a','t','a',now(),1000,'praxis-gemini','google',4.6,'{}'),
               ('b','t','b',now()-interval '1 day',1000,'praxis-gemini','google',3,'{}')""")
    verdict = ledger.spend(gemini_meter(spent_usd=0.0), source="praxis-gemini", daily_usd=5.0,
                           now=datetime.now(UTC))
    assert verdict["allowed"] is False and verdict["reason"] == "daily stop reached"
    # Yesterday's call is already in the provider's reading: only today's adds to the period line.
    assert verdict["own_today_usd"] == pytest.approx(4.6) and verdict["own_spent_usd"] == pytest.approx(4.6)
    ledger.admit(issue(complexity="mid"))
    pool = Pool(stopped={"codex"})
    assert run(ledger, pool) == "budget_stop"
    assert selected(ledger)["refusals"]["gemini"] == "daily stop reached"


def test_private_item_waits_when_only_a_public_reviewer_is_allowed(ledger: Ledger) -> None:
    ledger.admit(replace(issue(complexity="mid"), visibility="private"))
    pool = Pool(stopped={"codex"})
    public = {**MODELS, "gemini": {**MODELS["gemini"], "visibility": ["public"]}}
    assert run(ledger, pool, models=public) == "idle"
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_a_public_only_drafter_never_claims_a_private_item(ledger: Ledger) -> None:
    ledger.admit(replace(issue(), visibility="private"))
    public = {**MODELS, "claude-api": {**MODELS["claude-api"], "visibility": ["public"]}}
    pool = Pool()
    assert run(ledger, pool, models=public) == "idle"
    assert "draft" not in pool.effects
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_low_lands_on_checks_without_a_reviewer_or_operator_waiver(ledger: Ledger) -> None:
    ledger.admit(issue())
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool) == "landed"
    assert pool.reviews == [] and "check" in pool.effects
    review = ledger.get("example/project", 1)["history"][3]["evidence"]
    assert (review["review"], review["verdict"], review["complexity"]) == ("waived", "waived", "low")
    assert review["reason"] == "review waived by the active policy"
    assert ledger.execute("SELECT reviewer FROM praxis.runs")[0]["reviewer"] == "waived"
    assert selected(ledger)["review_waived"] == {"complexities": ["low"], "drafters": []}
    assert selected(ledger)["waived"] is True


def test_shared_policy_outlives_the_drafter_waivers_hard_stop(ledger: Ledger) -> None:
    ledger.admit(issue())
    earlier = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    waiver = {"active": True, "drafters": ["codex"], "until": earlier}
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, review_waiver=waiver) == "landed"
    assert pool.reviews == []
    assert selected(ledger)["review_waived"] == {"complexities": ["low"], "drafters": []}


def test_a_waived_complexity_lands_even_where_no_reviewer_may_see_the_item(ledger: Ledger) -> None:
    ledger.admit(replace(issue(), visibility="private"))
    public = {**MODELS, **{name: {**MODELS[name], "visibility": ["public"]} for name in ("codex", "gemini")}}
    pool = Pool()
    assert run(ledger, pool, models=public) == "landed"
    assert pool.reviews == []


@pytest.mark.parametrize("complexity", ["mid", "high"])
def test_mid_and_high_complexity_require_another_family(
    ledger: Ledger, complexity: str,
) -> None:
    ledger.admit(replace(issue(), complexity=complexity))
    models = {**MODELS, "claude-api": {**MODELS["claude-api"], "draft": ["low", "mid", "high"]}}
    pool = Pool()
    assert run(ledger, pool, models=models) == "landed"
    assert pool.reviews == ["codex"]
    assert ledger.get("example/project", 1)["history"][3]["evidence"]["verdict"] == "pass"
    assert selected(ledger)["waived"] is False


def test_mid_complexity_waits_for_a_reviewer(ledger: Ledger) -> None:
    ledger.admit(replace(issue(), complexity="mid"))
    models = {**MODELS, "claude-api": {**MODELS["claude-api"], "draft": ["low", "mid", "high"]}}
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, models=models) == "budget_stop"
    assert "draft" not in pool.effects and ledger.get("example/project", 1)["stage"] == "ready"


def test_an_item_with_no_complexity_is_never_waived(ledger: Ledger) -> None:
    ledger.admit(issue())
    ledger.execute("UPDATE praxis.issue_ledger SET specification=specification-'complexity'")
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool) == "budget_stop"
    assert "draft" not in pool.effects and ledger.get("example/project", 1)["stage"] == "ready"


MID_DRAFTER: dict[str, dict[str, Any]] = {
    **MODELS,
    "claude-api": {**MODELS["claude-api"], "draft": ["low", "mid", "high"]},
}


def test_a_listed_drafter_lands_any_complexity_on_checks_before_the_hard_stop(ledger: Ledger) -> None:
    ledger.admit(replace(issue(), complexity="high"))
    later = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    waiver = {"active": True, "drafters": ["claude-api"], "until": later}
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "landed"
    assert pool.reviews == []
    review = ledger.get("example/project", 1)["history"][3]["evidence"]
    assert (review["verdict"], review["complexity"], review["drafter"]) == ("waived", "high", "claude-api")
    assert selected(ledger)["review_waived"]["drafters"] == ["claude-api"]


def test_a_drafter_waiver_stops_at_its_until_and_the_item_is_reviewed(ledger: Ledger) -> None:
    ledger.admit(replace(issue(), complexity="mid"))
    earlier = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    waiver = {"active": True, "drafters": ["claude-api"], "until": earlier}
    pool = Pool()
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "landed"
    assert pool.reviews == ["codex"] and selected(ledger)["waived"] is False
    ledger.admit(replace(issue(2), complexity="mid"))
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "budget_stop"
    assert "draft" not in pool.effects


def test_an_unlisted_drafter_is_reviewed_under_a_drafter_waiver(ledger: Ledger) -> None:
    ledger.admit(replace(issue(), complexity="mid"))
    waiver = {"active": True, "drafters": ["codex"], "until": "2999-01-01T00:00:00+00:00"}
    pool = Pool()
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "landed"
    assert pool.reviews == ["codex"]
    ledger.admit(replace(issue(2), complexity="mid"))
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "budget_stop"
    assert "draft" not in pool.effects and ledger.get("example/project", 2)["stage"] == "ready"


def test_a_listed_drafter_never_lands_an_item_with_no_complexity(ledger: Ledger) -> None:
    ledger.admit(issue())
    ledger.execute("UPDATE praxis.issue_ledger SET specification=specification-'complexity'")
    pool = Pool(stopped={"codex", "gemini"})
    waiver = {"active": True, "drafters": ["claude-api"], "until": "2999-01-01T00:00:00+00:00"}
    assert run(ledger, pool, review_waiver=waiver) == "budget_stop"
    assert "draft" not in pool.effects


def test_a_reviewer_answering_waived_is_no_pass(ledger: Ledger) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool()
    pool.verdict = "waived"
    # No valid verdict from any reviewer: held uncounted, never a pass and never a round.
    assert run(ledger, pool) == "setup_hold"
    row = ledger.get("example/project", 1)
    assert row["stage"] == "ready" and "check" not in pool.effects


@pytest.mark.parametrize("waiver", [
    {"active": False, "complexities": ["low"]},
    {"active": "true", "complexities": ["low"]},
    {"active": True, "until": "2099-01-01T00:00:00+00:00"},
    {"active": True},
    {"active": True, "complexities": []},
    {"active": True, "complexities": "low"},
    {"active": True, "complexities": ["low", "mid", "high"]},
    {"active": True, "complexities": [["low"]]},
    {"active": True, "complexities": ["low"], "until": "2099-01-01T00:00:00+00:00"},
    {"active": True, "complexities": ["low"], "drafters": ["claude-api"], "until": "2099-01-01"},
    {"active": True, "complexities": ["low"], "drafters": ["claude-api"], "until": "soon"},
    {"active": True, "complexities": ["low"], "drafters": ["claude-api"]},
    {"active": True, "drafters": ["claude-api"]},
    {"active": True, "drafters": ["claude-api"], "until": "2000-01-01T00:00:00+00:00"},
    {"active": True, "drafters": [], "until": "2099-01-01T00:00:00Z"},
    {"active": True, "drafters": "claude-api", "until": "2099-01-01T00:00:00Z"},
    {"active": True, "drafters": ["claude-api", "nobody"], "until": "2099-01-01T00:00:00Z"},
    {"active": True, "complexities": ["low"], "drafters": [], "until": "2099-01-01T00:00:00Z"},
    {"active": False, "drafters": ["claude-api"], "until": "2099-01-01T00:00:00Z"},
    ["low"],
    "low",
])
def test_off_expired_or_malformed_waiver_means_review_first(ledger: Ledger, waiver: object) -> None:
    ledger.admit(issue(complexity="mid"))
    pool = Pool(stopped={"codex", "gemini"})
    runner = Runner(ledger, pool, lease_seconds=60, models=MODELS,
                    drafters=["claude-api"], reviewers=["codex", "gemini"], admission=READY)
    object.__setattr__(runner, "review_waiver", waiver)
    assert runner.once() == "budget_stop"
    assert "draft" not in pool.effects


def test_gemini_route_must_be_direct_loopback_egress_with_prices() -> None:
    route: dict[str, Any] = {
        "kind": "api", "provider": "gemini", "route": "egress_proxy", "wire": "openai",
        "api_base_url": "http://127.0.0.1:8990", "deployment_id": "gemini-x",
        "upstream_host": "provider.invalid",
        "cache_pricing": {"cost_per_1m_input": 1.5, "cost_per_1m_output": 9,
                          "cost_per_1m_cache_read": 0.15},
    }
    assert route_config(route, "gemini")["url"] == "http://127.0.0.1:8990/chat/completions"
    bad_changes: tuple[dict[str, object], ...] = (
        {"provider": "litellm", "route": "litellm_proxy"},
        {"api_base_url": "https://router.invalid"},
        {"cache_pricing": {}},
        {"upstream_host": None},
    )
    for changes in bad_changes:
        with pytest.raises(ValueError):
            route_config({**route, **changes}, "gemini")
    with pytest.raises(ValueError, match="router did not resolve a direct loopback egress route"):
        route_config(route, "another-provider")


def test_head_constant_is_shared() -> None:
    assert len(HEAD) == 40


def test_a_dated_draft_order_runs_until_its_until_then_the_standing_list() -> None:
    config: dict[str, Any] = {
        "draft": ["codex", "claude-api", "gemini"],
        "draft_until": {"order": ["claude-api"], "until": "2026-12-08T15:00:00+00:00"},
    }
    assert draft_order(config, datetime(2026, 12, 8, 14, 59, tzinfo=UTC), MODELS) == ["claude-api"]
    standing = ["codex", "claude-api", "gemini"]
    assert draft_order(config, datetime(2026, 12, 8, 15, 0, tzinfo=UTC), MODELS) == standing
    assert draft_order({"draft": ["codex"]}, datetime.now(UTC), MODELS) == ["codex"]


@pytest.mark.parametrize("override", [{"order": ["claude-api"], "until": "2026-12-08T15:00:00"},
                                      {"order": ["unknown"], "until": "2026-12-08T15:00:00+00:00"},
                                      {"order": ["claude-api"]}])
def test_a_malformed_dated_draft_order_is_a_configuration_error(override: dict[str, object]) -> None:
    with pytest.raises((ValueError, KeyError)):
        draft_order({"draft": ["codex"], "draft_until": override}, datetime(2026, 12, 8, tzinfo=UTC), MODELS)


def test_spend_verdict_carries_the_headroom_a_call_may_use() -> None:
    now = datetime.now(UTC)
    meter: dict[str, Any] = {
        "line_usd": 10.0, "reserve_usd": 0.5, "spent_usd": 9.0, "next_call_usd": 0.1,
        "max_age_seconds": 900, "period_start": (now - timedelta(days=1)).isoformat(),
        "period_end": (now + timedelta(days=1)).isoformat(), "observed_at": now.isoformat(),
    }
    daily = spend_allowed(meter, 0.0, now, own_today=0.1, daily_usd=0.32)
    assert daily["allowed"] is True and daily["left_usd"] == pytest.approx(0.22)
    period = spend_allowed(meter, 0.3, now, own_today=0.0, daily_usd=0.32)
    assert period["allowed"] is True and period["left_usd"] == pytest.approx(0.2)


def test_a_row_without_a_daily_line_spreads_the_period_line_over_its_days() -> None:
    """The daily line is derived from the meter's own period line, so the line has one home."""
    now = datetime.now(UTC)
    meter: dict[str, Any] = {
        "line_usd": 10.0, "reserve_usd": 0.0, "spent_usd": 0.0, "next_call_usd": 0.1,
        "max_age_seconds": 900, "period_start": (now - timedelta(days=1)).isoformat(),
        "period_end": (now + timedelta(days=4)).isoformat(), "observed_at": now.isoformat(),
    }
    verdict = spend_allowed(meter, 0.0, now, own_today=1.0)
    assert verdict["daily_usd"] == pytest.approx(2.0) and verdict["left_usd"] == pytest.approx(1.0)
    assert spend_allowed(meter, 0.0, now, own_today=1.95)["reason"] == "daily stop reached"
    backwards = {**meter, "period_end": meter["period_start"]}
    assert spend_allowed(backwards, 0.0, now, own_today=0.0)["allowed"] is False


def test_two_rows_of_one_family_overspend_their_shared_period_line(ledger: Ledger) -> None:
    """Two rows on one meter (two models of one provider) spend one period line between them. Each
    row counting only its own calls let each spend the whole line: twice the line in one period."""
    models = table({**{k: dict(v) for k, v in MODELS.items()},
                    "gemini-mid": {**MODELS["gemini"], "target": "chat-model-mid", "meter_key": "gemini",
                                   "daily_usd": 20.0}})
    models["gemini"]["daily_usd"] = 20.0
    ledger.execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,callsite,family,cost_usd_estimate,record)
        VALUES ('a','t','a',now(),'praxis-gemini','google',8.2,'{}')""")
    runner = Runner(ledger, Pool(), lease_seconds=60, models=models, drafters=["codex"],
                    reviewers=["gemini-mid"], admission=READY)
    assert runner.line_sources("gemini-mid") == ("praxis-gemini", "praxis-gemini-mid")
    # 10.00 line - 0.90 other readers - 8.20 by the other row - 0.50 next call < 0.50 reserve.
    refusals = runner.refusals({"models": {"gemini": gemini_meter(spent_usd=0.9)}},
                               datetime.now(UTC), ["gemini", "gemini-mid"])
    assert refusals == {"gemini": "period line reached", "gemini-mid": "period line reached"}
    # The daily line stays each row's own: the other row's 8.20 today does not count against it.
    verdict = ledger.spend(gemini_meter(spent_usd=0.0), source="praxis-gemini-mid", daily_usd=1.0,
                           now=datetime.now(UTC), line_sources=runner.line_sources("gemini-mid"))
    assert verdict["own_spent_usd"] == pytest.approx(8.2) and verdict["own_today_usd"] == 0.0
    assert verdict["allowed"] is True
    # A hold by one row is headroom the other row cannot hold again.
    ledger.admit(issue(1))
    claim = ledger.claim(60)
    assert claim is not None
    held = ledger.spend(gemini_meter(spent_usd=0.0), source="praxis-gemini", daily_usd=20.0,
                        now=datetime.now(UTC), hold=(claim.token, None),
                        line_sources=runner.line_sources("gemini"))["held_usd"]
    assert held == pytest.approx(10.0 - 8.2 - 0.5)
    after = ledger.spend(gemini_meter(spent_usd=0.0), source="praxis-gemini-mid", daily_usd=20.0,
                         now=datetime.now(UTC), line_sources=runner.line_sources("gemini-mid"))
    assert after["allowed"] is False and after["reason"] == "period line reached"


def test_the_page_sums_every_row_that_spends_a_shared_line_as_admission_does(ledger: Ledger) -> None:
    """A second row on one meter left a killed receipt with neither cost nor bound. Admission counts
    it (`Runner.line_sources`); the page read only the callsite named by the meter, so it showed a
    known percentage that understated the line. Admission records the line's sources with its figure,
    and the page sums the same receipts."""
    models = table({**{k: dict(v) for k, v in MODELS.items()},
                    "gemini-mid": {**MODELS["gemini"], "target": "chat-model-mid", "meter_key": "gemini"}})
    _receipt(ledger, "a", "1 day", "NULL", None, callsite="praxis-gemini-mid")
    runner = Runner(ledger, Pool(), lease_seconds=60, models=models, drafters=["codex"],
                    reviewers=["gemini-mid"], admission=READY)
    runner.refusals({"models": {"gemini": gemini_meter(spent_usd=2.0)}}, datetime.now(UTC),
                    ["gemini", "gemini-mid"])
    ledger.record_selection(datetime.now(UTC), {"result": "idle"}, runner.unpriced, runner.sources)
    # (2.00 billed + 0.50 for the unpriced call by the other row) of a 10.00 line.
    assert _page(ledger)[0] == pytest.approx(25.0)


class Vague(Pool):
    """2026-12-23: the first reviewer (codex) answers a findings verdict that names no concrete defect:
    it argued each suspected point was correct. `findings` is what the second (gemini) answers."""

    def __init__(self, verdict: str = "pass", findings: list[dict[str, Any]] | None = None) -> None:
        super().__init__()
        self.second = (verdict, findings or [])

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        result = super().invoke(step, payload)
        if step != "review":
            return result
        if payload["reviewer"] == "codex":
            return {**result, "verdict": "findings", "findings": [{
                "message": "One real failure found. That case is correct; that is the intended behaviour",
                "trigger": "none", "wrong_result": "none", "locations": []}]}
        return {**result, "verdict": self.second[0], "findings": self.second[1]}


def test_a_fail_verdict_without_a_concrete_finding_is_invalid_and_uses_no_round(ledger: Ledger) -> None:
    """2026-12-23: a findings verdict with no finding at a file and line spent a review round on a
    sound draft. It is no verdict (`contract_refused`): the next reviewer is asked, and it is counted
    with the invalid verdicts, never as a round."""
    ledger.admit(issue(complexity="mid"))
    assert run(ledger, Vague()) == "landed"
    row = ledger.get("example/project", 1)
    reviewed = next(h for h in row["history"] if h["stage"] == "reviewed")["evidence"]
    assert reviewed["reviewer"] == "gemini" and reviewed["invalid_verdicts"] == {"contract_refused": 1}
    assert reviewed["failed_reviewers"][0].startswith(
        "codex: contract_refused: review verdict refused: a findings verdict locates")
    assert not any("review_failure" in (h.get("evidence") or {}) for h in row["history"])


#: A finding whose named test passed at the head (`adapters.GitAdapters.refuted`).
REFUTED: dict[str, Any] = {**FINDING, "reproduce": "tests/test_example.py::test_total"}


class Refuting(Pool):
    """The first reviewer's (codex) verdict is refuted by its own named test, or its reproduction
    could not run (`fault`); the second (gemini) answers `verdict`. The draft's gate ran a test module
    green, which each reviewer is given."""

    def __init__(self, verdict: str = "pass", fault: bool = False) -> None:
        super().__init__()
        self.verdict_given, self.fault = verdict, fault
        self.asked: list[tuple[str, object]] = []

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        result = super().invoke(step, payload)
        if step == "draft":
            return {**result, "gated_tests": ["tests/test_example.py"]}
        if step != "review":
            return result
        self.asked.append((payload["reviewer"], payload["gated_tests"]))
        if payload["reviewer"] == "codex":
            refused = ({"code": "reproduction_could_not_run", "detail": "the landing gate did not start"}
                       if self.fault else {"code": "refuted", "refuted": [REFUTED], "detail":
                                           "review verdict refuted: tests/test_example.py::test_total"})
            return {"head": payload["head"], "family": result["family"], "invalid_verdict": refused}
        if self.verdict_given == "unreachable":
            return {"head": payload["head"], "family": result["family"], "invalid_verdict": {
                "code": "route_unavailable", "detail": "model route unreachable: ConnectionRefusedError"}}
        findings = [FINDING] if self.verdict_given == "findings" else []
        return {**result, "verdict": self.verdict_given, "findings": findings}


@pytest.mark.parametrize("verdict", ["pass", "findings"])
def test_a_verdict_with_a_refuted_finding_is_invalid_even_if_other_findings_stand(
        ledger: Ledger, verdict: str) -> None:
    """2026-12-23: a review said a test failed when the gate had run it green at that head, and the
    item spent its last review round on it. A verdict any of whose named tests does not fail is no
    verdict (`refuted`): it uses no review round and never becomes a pass by dropping the finding; the
    next allowed reviewer decides at the same head, given the draft's gate record. The refuted findings
    stay in the history, whole, and the day's report counts the verdict under `invalid_verdicts`."""
    ledger.admit(issue(complexity="mid"))
    pool = Refuting(verdict)
    outcome = run(ledger, pool)
    row = ledger.get("example/project", 1)
    assert pool.asked == [("codex", ["tests/test_example.py"]), ("gemini", ["tests/test_example.py"])]
    assert row["history"][2]["evidence"]["gated_tests"] == ["tests/test_example.py"]
    if verdict == "pass":
        evidence = next(h for h in row["history"] if h["stage"] == "reviewed")["evidence"]
        assert outcome == "landed" and evidence["reviewer"] == "gemini"
        assert not any("review_failure" in (h.get("evidence") or {}) for h in row["history"])
    else:
        evidence = row["history"][-1]["evidence"]
        assert outcome == "needs_fix" and evidence["review_failure"]["findings"] == [FINDING]
    assert evidence["refuted"] == [REFUTED] and evidence["invalid_verdicts"] == {"refuted": 1}
    assert ledger.daily(datetime.now(UTC).date())["refused_drafts"]["invalid_verdicts"] == {"refuted": 1}


def test_a_refuted_verdict_beside_an_unreachable_reviewer_is_held_uncounted(ledger: Ledger) -> None:
    """With the only other reviewer unreachable, a refuted verdict leaves no valid verdict: the item is
    held uncounted like an outage, never a round
    (`test_runner.test_a_round_with_no_valid_verdict_never_uses_a_round`)."""
    ledger.admit(issue(complexity="mid"))
    assert run(ledger, Refuting("unreachable")) == "setup_hold"
    row = ledger.get("example/project", 1)
    assert (row["stage"], row["chain_error"]) == ("ready", False)
    assert "tests/test_example.py::test_total" in row["history"][-1]["reason"]


def test_a_sandbox_fault_while_reproducing_is_a_runner_fault(ledger: Ledger) -> None:
    """A reproduction the landing gate's sandbox could not run proves nothing about the finding or
    the draft: it is the runner's (`process.RunnerUnavailable`), so the item goes back to ready
    uncounted and the lane holds; no other reviewer is asked on a sandbox that cannot check findings."""
    from praxis.reasons import RUNNER_FAILED
    ledger.admit(issue(complexity="mid"))
    pool = Refuting(fault=True)
    assert run(ledger, pool) == "setup_hold"
    row = ledger.get("example/project", 1)
    assert [name for name, _ in pool.asked] == ["codex"]
    assert (row["stage"], row["chain_error"]) == ("ready", False)
    assert row["history"][-1]["reason"].startswith(f"{RUNNER_FAILED}review: Refusal: no reviewer gave")
    claim = ledger.claim(60, complexities=("mid",), lane="claude-api", visibilities=("public", "private"))
    assert claim is not None and not claim.failures and not claim.review_failures
    assert len(claim.runner_faults) == 1


def test_a_reproduction_fault_keeps_the_pushed_draft_for_a_review_only_retry(ledger: Ledger) -> None:
    """PR #199 review: a reproduction the sandbox could not run raised a bare runner fault, which
    dropped the review-retry record, so every later claim paid for a new draft at a head that was
    still pushed, and the three-fault backstop never counted it. It holds through the one
    no-valid-verdict path: the pushed head and a fault count ride to the next claim."""
    ledger.admit(issue(complexity="mid"))
    assert run(ledger, Refuting(fault=True)) == "setup_hold"
    claim = ledger.claim(60, complexities=("mid",), lane="claude-api", visibilities=("public", "private"))
    assert claim is not None and claim.review_retry is not None
    assert claim.review_retry["faults"] == 1 and claim.review_retry.get("branch")


def test_the_review_log_line_names_the_lane_the_verdict_and_the_finding_count(
    ledger: Ledger, capsys: pytest.CaptureFixture[str],
) -> None:
    """2026-12-23: the review step's log line named neither the reviewer nor what it answered."""
    ledger.admit(issue(complexity="mid"))
    assert run(ledger, Vague("findings", [FINDING, FINDING])) == "needs_fix"
    lines = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    assert [line["outcome"] for line in lines if line["step"] == "review example/project#1"] == [
        "ok lane=codex verdict=invalid:contract_refused findings=0: review verdict refused: "
        "a findings verdict locates at least one finding at a file and line",
        "ok lane=gemini verdict=fail findings=2"]
