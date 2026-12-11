"""Ordered drafter and reviewer lists: first allowed wins, never same family, unknown stops."""
from datetime import UTC, datetime, timedelta
from typing import ClassVar

import pytest
from test_runner import HEAD, MODELS, Adapters
from test_runner_ledger import issue, ledger  # noqa: F401

from praxis.budget import spend_allowed
from praxis.chat import route_config
from praxis.models import table
from praxis.run import Runner, select


def gemini_meter(now=None, **changes):
    now = now or datetime.now(UTC)
    meter = {"line_usd": 10.0, "reserve_usd": 0.5, "spent_usd": 1.0, "next_call_usd": 0.5,
             "period_start": (now - timedelta(days=2)).isoformat(),
             "period_end": (now + timedelta(days=20)).isoformat(),
             "observed_at": now.isoformat(), "max_age_seconds": 600}
    return {**meter, **changes}


class Pool(Adapters):
    """Models in `stopped` report no meter; `failing` reviewers raise on their call."""
    FAMILY: ClassVar[dict[str, str]] = {name: spec["family"] for name, spec in MODELS.items()}

    def __init__(self, stopped=(), failing=(), gemini=None):
        super().__init__()
        self.stopped, self.failing, self.gemini, self.reviews = set(stopped), set(failing), gemini, []

    def invoke(self, step, payload):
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


def selected(ledger):  # noqa: F811
    return ledger._execute("SELECT budget_metrics FROM praxis.sweep_day")[0]["budget_metrics"]["selection"]


def run(ledger, pool, drafters=("claude-api",), reviewers=("codex", "gemini"), **kwargs):  # noqa: F811
    return Runner(ledger, pool, lease_seconds=60, models=kwargs.pop("models", MODELS),
                  drafters=list(drafters), reviewers=list(reviewers), **kwargs).once()


def test_codex_allowed_reviews_the_claude_draft(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool()
    assert run(ledger, pool) == "landed"
    assert pool.reviews == ["codex"]
    assert ledger._execute("SELECT reviewer FROM praxis.runs")[0]["reviewer"] == "codex"
    assert ledger.get("example/project", 1)["history"][3]["evidence"]["reviewer"] == "codex"


def test_codex_stopped_falls_back_to_gemini(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool(stopped={"codex"})
    assert run(ledger, pool) == "landed"
    assert pool.reviews == ["gemini"]
    selection = selected(ledger)
    assert selection["refusals"]["codex"] == "no usage meter"
    assert selection["reviewers_for_item"] == ["gemini"]


def test_codex_usage_refusal_mid_item_moves_to_gemini(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool(failing={"codex"})
    assert run(ledger, pool) == "landed"
    assert pool.reviews == ["codex", "gemini"]
    evidence = ledger.get("example/project", 1)["history"][3]["evidence"]
    assert evidence["reviewer"] == "gemini" and evidence["failed_reviewers"] == ["codex: RuntimeError"]


def test_findings_are_never_reshopped_to_another_reviewer(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool()
    pool.verdict = "findings"
    assert run(ledger, pool) == "needs_fix"
    assert pool.reviews == ["codex"]


def test_both_reviewers_stopped_means_the_item_waits(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool) == "budget_stop"
    assert ledger.get("example/project", 1)["stage"] == "ready"
    assert "draft" not in pool.effects
    selection = selected(ledger)
    assert selection["result"].startswith("wait")


def test_drafter_family_is_never_its_own_reviewer(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool()
    assert run(ledger, pool, drafters=("codex",), reviewers=("codex", "gemini")) == "landed"
    assert pool.reviews == ["gemini"]
    assert select(["codex"], ["codex"], {"codex": None}, MODELS) == []


def test_drafter_list_falls_through_to_the_next_allowed_drafter(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool(stopped={"claude-api"})
    assert run(ledger, pool, drafters=("claude-api", "codex", "gemini"),
               reviewers=("codex", "gemini", "claude-api")) == "landed"
    assert ledger._execute("SELECT lane FROM praxis.runs")[0]["lane"] == "codex"
    assert pool.reviews == ["gemini"]


def test_gemini_budget_unknown_or_exhausted_is_stopped(ledger):  # noqa: F811
    now = datetime.now(UTC)
    def allowed(meter, own=0.0, today=0.0, daily=5.0):
        return spend_allowed(meter, own, now, own_today=today, daily_usd=daily)["allowed"]
    assert allowed(gemini_meter(now)) is True
    for changes in ({"spent_usd": None}, {"observed_at": (now - timedelta(hours=2)).isoformat()},
                    {"period_end": (now - timedelta(seconds=1)).isoformat()}, {"spent_usd": 9.1}):
        assert allowed(gemini_meter(now, **changes)) is False
    assert allowed(gemini_meter(now), own=None) is False
    # No daily line, or no reading of today's own spend, is unknown: unknown is a stop.
    assert allowed(gemini_meter(now), daily=None) is False and allowed(gemini_meter(now), today=None) is False
    ledger.admit(issue())
    pool = Pool(stopped={"codex"}, gemini={"line_usd": 10.0})
    assert run(ledger, pool) == "budget_stop"
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_gemini_own_recorded_spend_counts_against_its_line(ledger):  # noqa: F811
    ledger._execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,callsite,family,cost_usd_estimate,record)
        VALUES ('a','t','a',now(),'praxis-gemini','google',8.2,'{}'),
               ('b','t','b',now(),'praxis-gemini','google',NULL,'{}'),
               ('c','t','c',now(),'other-lane','google',50,'{}')""")
    def spend(meter):
        return ledger.spend(meter, source="praxis-gemini", daily_usd=20.0, now=datetime.now(UTC))
    verdict = spend(gemini_meter(spent_usd=0.0))
    assert verdict["own_spent_usd"] == pytest.approx(8.7) and verdict["allowed"] is True
    assert verdict["own_today_usd"] == pytest.approx(8.7)
    verdict = spend(gemini_meter(spent_usd=0.4))
    assert verdict["allowed"] is False and verdict["reason"] == "period line reached"


def test_a_spend_model_stops_at_its_own_daily_line(ledger):  # noqa: F811
    ledger._execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,callsite,family,cost_usd_estimate,record)
        VALUES ('a','t','a',now(),'praxis-gemini','google',4.6,'{}'),
               ('b','t','b',now()-interval '1 day','praxis-gemini','google',3,'{}')""")
    verdict = ledger.spend(gemini_meter(spent_usd=0.0), source="praxis-gemini", daily_usd=5.0,
                           now=datetime.now(UTC))
    assert verdict["allowed"] is False and verdict["reason"] == "daily stop reached"
    assert verdict["own_today_usd"] == pytest.approx(4.6) and verdict["own_spent_usd"] == pytest.approx(7.6)
    ledger.admit(issue())
    pool = Pool(stopped={"codex"})
    assert run(ledger, pool) == "budget_stop"
    assert selected(ledger)["refusals"]["gemini"] == "daily stop reached"


def test_private_item_waits_when_only_a_public_reviewer_is_allowed(ledger):  # noqa: F811
    from dataclasses import replace
    ledger.admit(replace(issue(), visibility="private"))
    pool = Pool(stopped={"codex"})
    public = {**MODELS, "gemini": {**MODELS["gemini"], "visibility": ["public"]}}
    assert run(ledger, pool, models=public) == "idle"
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_a_public_only_drafter_never_claims_a_private_item(ledger):  # noqa: F811
    from dataclasses import replace
    ledger.admit(replace(issue(), visibility="private"))
    public = {**MODELS, "claude-api": {**MODELS["claude-api"], "visibility": ["public"]}}
    pool = Pool()
    assert run(ledger, pool, models=public) == "idle"
    assert "draft" not in pool.effects
    assert ledger.get("example/project", 1)["stage"] == "ready"


LOW = {"active": True, "complexities": ["low"]}


def test_review_waiver_lands_a_listed_complexity_on_checks_with_a_waived_review_row(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, review_waiver=LOW) == "landed"
    assert pool.reviews == [] and "check" in pool.effects
    review = ledger.get("example/project", 1)["history"][3]["evidence"]
    assert (review["review"], review["verdict"], review["complexity"]) == ("waived", "waived", "low")
    assert ledger._execute("SELECT reviewer FROM praxis.runs")[0]["reviewer"] == "waived"
    assert selected(ledger)["review_waived"] == {"complexities": ["low"], "drafters": []}
    assert selected(ledger)["waived"] is True


def test_a_complexity_waiver_outlives_the_drafter_waivers_hard_stop(ledger):  # noqa: F811
    ledger.admit(issue())
    earlier = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    waiver = {**LOW, "drafters": ["codex"], "until": earlier}
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, review_waiver=waiver) == "landed"
    assert pool.reviews == []
    assert selected(ledger)["review_waived"] == {"complexities": ["low"], "drafters": []}


def test_a_waived_complexity_lands_even_where_no_reviewer_may_see_the_item(ledger):  # noqa: F811
    from dataclasses import replace
    ledger.admit(replace(issue(), visibility="private"))
    public = {**MODELS, **{name: {**MODELS[name], "visibility": ["public"]} for name in ("codex", "gemini")}}
    pool = Pool()
    assert run(ledger, pool, models=public, review_waiver=LOW) == "landed"
    assert pool.reviews == []


@pytest.mark.parametrize("complexity", ["mid", "high"])
def test_an_unlisted_complexity_is_reviewed_by_another_family_under_a_waiver(ledger, complexity):  # noqa: F811
    from dataclasses import replace
    ledger.admit(replace(issue(), complexity=complexity))
    models = {**MODELS, "claude-api": {**MODELS["claude-api"], "draft": ["low", "mid", "high"]}}
    pool = Pool()
    assert run(ledger, pool, models=models, review_waiver=LOW) == "landed"
    assert pool.reviews == ["codex"]
    assert ledger.get("example/project", 1)["history"][3]["evidence"]["verdict"] == "pass"
    assert selected(ledger)["waived"] is False


def test_an_unlisted_complexity_waits_for_a_reviewer_under_a_waiver(ledger):  # noqa: F811
    from dataclasses import replace
    ledger.admit(replace(issue(), complexity="mid"))
    models = {**MODELS, "claude-api": {**MODELS["claude-api"], "draft": ["low", "mid", "high"]}}
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, models=models, review_waiver=LOW) == "idle"
    assert "draft" not in pool.effects and ledger.get("example/project", 1)["stage"] == "ready"


def test_an_item_with_no_complexity_is_never_waived(ledger):  # noqa: F811
    ledger.admit(issue())
    ledger._execute("UPDATE praxis.issue_ledger SET specification=specification-'complexity'")
    every = {"active": True, "complexities": ["low", "mid", "high"]}
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, review_waiver=every) == "idle"
    assert "draft" not in pool.effects and ledger.get("example/project", 1)["stage"] == "ready"


MID_DRAFTER = {**MODELS, "claude-api": {**MODELS["claude-api"], "draft": ["low", "mid", "high"]}}


def test_a_listed_drafter_lands_any_complexity_on_checks_before_the_hard_stop(ledger):  # noqa: F811
    from dataclasses import replace
    ledger.admit(replace(issue(), complexity="high"))
    later = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    waiver = {"active": True, "complexities": ["low"], "drafters": ["claude-api"], "until": later}
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "landed"
    assert pool.reviews == []
    review = ledger.get("example/project", 1)["history"][3]["evidence"]
    assert (review["verdict"], review["complexity"], review["drafter"]) == ("waived", "high", "claude-api")
    assert selected(ledger)["review_waived"]["drafters"] == ["claude-api"]


def test_a_drafter_waiver_stops_at_its_until_and_the_item_is_reviewed(ledger):  # noqa: F811
    from dataclasses import replace
    ledger.admit(replace(issue(), complexity="mid"))
    earlier = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    waiver = {**LOW, "drafters": ["claude-api"], "until": earlier}
    pool = Pool()
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "landed"
    assert pool.reviews == ["codex"] and selected(ledger)["waived"] is False
    ledger.admit(replace(issue(2), complexity="mid"))
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "idle"
    assert "draft" not in pool.effects


def test_an_unlisted_drafter_is_reviewed_under_a_drafter_waiver(ledger):  # noqa: F811
    from dataclasses import replace
    ledger.admit(replace(issue(), complexity="mid"))
    waiver = {"active": True, "drafters": ["codex"], "until": "2999-01-01T00:00:00+00:00"}
    pool = Pool()
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "landed"
    assert pool.reviews == ["codex"]
    ledger.admit(replace(issue(2), complexity="mid"))
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, models=MID_DRAFTER, review_waiver=waiver) == "idle"
    assert "draft" not in pool.effects and ledger.get("example/project", 2)["stage"] == "ready"


def test_a_listed_drafter_never_lands_an_item_with_no_complexity(ledger):  # noqa: F811
    ledger.admit(issue())
    ledger._execute("UPDATE praxis.issue_ledger SET specification=specification-'complexity'")
    pool = Pool(stopped={"codex", "gemini"})
    waiver = {"active": True, "drafters": ["claude-api"], "until": "2999-01-01T00:00:00+00:00"}
    assert run(ledger, pool, review_waiver=waiver) == "idle"
    assert "draft" not in pool.effects


def test_a_reviewer_answering_waived_is_no_pass(ledger):  # noqa: F811
    ledger.admit(issue())
    pool = Pool()
    pool.verdict = "waived"
    assert run(ledger, pool) == "needs_fix"
    row = ledger.get("example/project", 1)
    assert row["stage"] == "needs_fix" and "check" not in pool.effects


@pytest.mark.parametrize("waiver", [
    {"active": False, "complexities": ["low"]},
    {"active": "true", "complexities": ["low"]},
    {"active": True, "until": "2099-01-01T00:00:00+00:00"},
    {"active": True},
    {"active": True, "complexities": []},
    {"active": True, "complexities": "low"},
    {"active": True, "complexities": ["low", "trivial"]},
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
def test_off_expired_or_malformed_waiver_means_review_first(ledger, waiver):  # noqa: F811
    ledger.admit(issue())
    pool = Pool(stopped={"codex", "gemini"})
    assert run(ledger, pool, review_waiver=waiver) == "budget_stop"
    assert "draft" not in pool.effects


def test_gemini_route_must_be_direct_loopback_egress_with_prices():
    route = {"kind": "api", "provider": "gemini", "route": "egress_proxy", "wire": "openai",
             "api_base_url": "http://127.0.0.1:8990", "deployment_id": "gemini-x",
             "upstream_host": "provider.invalid",
             "cache_pricing": {"cost_per_1m_input": 1.5, "cost_per_1m_output": 9,
                               "cost_per_1m_cache_read": 0.15}}
    assert route_config(route, "gemini")["url"] == "http://127.0.0.1:8990/chat/completions"
    for changes in ({"provider": "litellm", "route": "litellm_proxy"},
                    {"api_base_url": "https://router.invalid"}, {"cache_pricing": {}},
                    {"upstream_host": None}):
        with pytest.raises(ValueError):
            route_config({**route, **changes}, "gemini")
    with pytest.raises(ValueError):
        route_config(route, "another-provider")


def test_head_constant_is_shared():
    assert len(HEAD) == 40


def test_a_dated_draft_order_runs_until_its_until_then_the_standing_list():
    from datetime import UTC, datetime

    from praxis.run import draft_order
    config = {"draft": ["codex", "claude-api", "gemini"],
              "draft_until": {"order": ["claude-api"], "until": "2026-12-08T15:00:00+00:00"}}
    assert draft_order(config, datetime(2026, 12, 8, 14, 59, tzinfo=UTC), MODELS) == ["claude-api"]
    standing = ["codex", "claude-api", "gemini"]
    assert draft_order(config, datetime(2026, 12, 8, 15, 0, tzinfo=UTC), MODELS) == standing
    assert draft_order({"draft": ["codex"]}, datetime.now(UTC), MODELS) == ["codex"]


@pytest.mark.parametrize("override", [{"order": ["claude-api"], "until": "2026-12-08T15:00:00"},
                                      {"order": ["unknown"], "until": "2026-12-08T15:00:00+00:00"},
                                      {"order": ["claude-api"]}])
def test_a_malformed_dated_draft_order_is_a_configuration_error(override):
    from datetime import UTC, datetime

    from praxis.run import draft_order
    with pytest.raises((ValueError, KeyError)):
        draft_order({"draft": ["codex"], "draft_until": override}, datetime(2026, 12, 8, tzinfo=UTC), MODELS)


def test_spend_verdict_carries_the_headroom_a_call_may_use():
    from praxis.budget import spend_allowed
    now = datetime.now(UTC)
    meter = {"line_usd": 10.0, "reserve_usd": 0.5, "spent_usd": 9.0, "next_call_usd": 0.1,
             "max_age_seconds": 900, "period_start": (now - timedelta(days=1)).isoformat(),
             "period_end": (now + timedelta(days=1)).isoformat(), "observed_at": now.isoformat()}
    daily = spend_allowed(meter, 0.0, now, own_today=0.1, daily_usd=0.32)
    assert daily["allowed"] is True and daily["left_usd"] == pytest.approx(0.22)
    period = spend_allowed(meter, 0.3, now, own_today=0.0, daily_usd=0.32)
    assert period["allowed"] is True and period["left_usd"] == pytest.approx(0.2)


def test_two_rows_of_one_family_overspend_their_shared_period_line(ledger):  # noqa: F811
    """Two rows on one meter (two models of one provider) spend one period line between them. Each
    row counting only its own calls let each spend the whole line: twice the line in one period."""
    models = table({**{k: dict(v) for k, v in MODELS.items()},
                    "gemini-mid": {**MODELS["gemini"], "target": "chat-model-mid", "meter_key": "gemini",
                                   "daily_usd": 20.0}})
    models["gemini"]["daily_usd"] = 20.0
    ledger._execute("""INSERT INTO nousergon.llm_trace_v1
        (call_id,trace_id,span_id,started_at,callsite,family,cost_usd_estimate,record)
        VALUES ('a','t','a',now(),'praxis-gemini','google',8.2,'{}')""")
    runner = Runner(ledger, Pool(), lease_seconds=60, models=models, drafters=["codex"],
                    reviewers=["gemini-mid"])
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
    held = ledger.spend(gemini_meter(spent_usd=0.0), source="praxis-gemini", daily_usd=20.0,
                        now=datetime.now(UTC), hold=(claim.token, None),
                        line_sources=runner.line_sources("gemini"))["held_usd"]
    assert held == pytest.approx(10.0 - 8.2 - 0.5)
    after = ledger.spend(gemini_meter(spent_usd=0.0), source="praxis-gemini-mid", daily_usd=20.0,
                         now=datetime.now(UTC), line_sources=runner.line_sources("gemini-mid"))
    assert after["allowed"] is False and after["reason"] == "period line reached"
