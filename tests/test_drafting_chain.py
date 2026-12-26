"""The drafting chain: each item goes to the first lane in the configured drafting order that may take
it, and on down the order when that lane declines it, failed it or cannot run; its reviewers are the
same order reversed, of another family, after any lane that reviews the item's mark first."""
from __future__ import annotations

import json
from itertools import chain as joined
from itertools import combinations, product
from typing import Any

import pytest
from test_runner import Adapters
from test_runner_ledger import CHECKS_FAILURE, READY, issue, later, requeue
from test_runner_ledger import ledger as ledger

from praxis import issue_spec
from praxis.ledger import Ledger
from praxis.ledger_sql import lane_takes
from praxis.models import table, takes
from praxis.records import COMPLEXITIES, VISIBILITIES
from praxis.run import Runner, chains

BOTH = ["public", "private"]
CLI = {"transport": "cli", "visibility": BOTH, "meter": "pace", "draft_argv": ["agent"],
       "review_argv": ["agent"]}
DECLINED = [issue_spec.RED_LINE_MARK, issue_spec.UNCLASSIFIED_MARK, issue_spec.OVER_TOOL_CAP_MARK]
#: The ruled fleet (2026-12-22): the cheap lane drafts low and mid work and declines red-line,
#: unclassified and over-the-cap items; codex next; claude last, and claude reviews red lines first.
MODELS = table({
    "cheap": {**CLI, "family": "google", "meter_key": "draft", "draft": ["low", "mid"], "decline": DECLINED},
    "codex": {**CLI, "family": "openai", "meter_key": "draft", "draft": ["low", "mid", "high"]},
    "claude": {**CLI, "family": "anthropic", "meter_key": "review", "draft": ["low", "mid", "high"],
               "review_first": [issue_spec.RED_LINE_MARK]},
})
ORDER = ["cheap", "codex", "claude"]
REVIEWERS = ["claude", "codex", "cheap"]


def lane(ledger: Ledger, name: str, slots: dict[str, int] | None = None) -> Runner:
    return Runner(ledger, Adapters(), lease_seconds=60, models=MODELS, drafters=[name],
                  reviewers=REVIEWERS, configured=ORDER, draft_slots=slots or {}, admission=READY)


def mid(*marks: str) -> Any:
    return issue(complexity="mid", marks=marks)


def test_an_over_cap_item_deepinfra_declines_is_drafted_by_codex(ledger: Ledger) -> None:
    ledger.admit(mid(issue_spec.OVER_TOOL_CAP_MARK))
    assert lane(ledger, "cheap").pick() == "idle"
    picked = lane(ledger, "codex").pick()
    assert not isinstance(picked, str)
    # A reviewer reads the diff, not whole files: the tool cap's mark never keeps one from reviewing.
    assert picked[1] == ["claude", "cheap"]


@pytest.mark.parametrize("mark", [issue_spec.RED_LINE_MARK, issue_spec.UNCLASSIFIED_MARK])
def test_a_red_line_item_the_cheap_lane_declines_is_drafted_by_the_next_lane(
    ledger: Ledger, mark: str,
) -> None:
    """No mark is special-cased: any item the first lane declines walks on to the next."""
    ledger.admit(mid(mark))
    picked = lane(ledger, "codex").pick()
    assert not isinstance(picked, str)
    assert picked[1] == ["claude"] and picked[2] is False


def test_an_ordinary_low_item_the_cheap_lane_may_draft_is_never_claimed_by_a_later_lane(
    ledger: Ledger,
) -> None:
    ledger.admit(issue())
    assert lane(ledger, "codex").pick() == "idle"
    assert lane(ledger, "claude").pick() == "idle"
    assert ledger.get("example/project", 1)["stage"] == "ready"


def test_an_item_whose_lane_has_no_worker_slot_walks_on_and_the_claim_names_why(ledger: Ledger) -> None:
    ledger.admit(issue())
    picked = lane(ledger, "codex", slots={"codex": 1, "claude": 1}).pick()
    assert not isinstance(picked, str)
    assert ledger.get("example/project", 1)["history"][-1]["passed"] == {"cheap": "no draft slot"}


def test_an_item_its_lane_failed_walks_on_to_the_next_lane_not_back(ledger: Ledger) -> None:
    ledger.admit(issue())
    claim = ledger.claim(60, lane="cheap")
    assert claim is not None
    ledger.advance(claim, "needs_fix", reason=CHECKS_FAILURE)
    assert requeue(ledger, [("example/project", 1)], reason="requeued", before=later()) == 1
    assert lane(ledger, "claude").pick() == "idle"
    picked = lane(ledger, "codex").pick()
    assert not isinstance(picked, str) and picked[0].failures == (CHECKS_FAILURE,)


def test_a_claude_drafted_item_is_reviewed_by_codex_then_deepinfra() -> None:
    found = chains(MODELS, ORDER, REVIEWERS, "high", [], "private")
    assert found.drafters == ["codex", "claude"] and found.review_required
    assert found.reviewers == {"codex": ["claude", "cheap"], "claude": ["codex", "cheap"]}


def test_a_red_line_item_is_reviewed_by_its_first_reviewer_and_never_review_free() -> None:
    found = chains(MODELS, ORDER, REVIEWERS, "low", [issue_spec.RED_LINE_MARK], "public")
    assert found.drafters == ["codex", "claude"] and found.review_required
    assert found.reviewers == {"codex": ["claude"], "claude": ["codex"]}
    assert not chains(MODELS, ORDER, REVIEWERS, "low", [], "public").review_required


ROWS = [{"draft": ["low", "mid"], "visibility": ["public"], "decline": ["red_line"]},
        {"draft": ["high"], "visibility": BOTH, "decline": []}]
MARKS = ["red_line", "unclassified", "other"]


def test_the_python_and_sql_eligibility_rules_agree_on_every_item(ledger: Ledger) -> None:
    """`models.takes` serves callers holding one item's facts; `ledger_sql.lane_takes` serves claims. A
    drift between them would route a check or a reviewer differently from a claim."""
    sql = ("SELECT " + lane_takes("%s::text[]", "%s::text[]", "%s::text[]", visibility="%s::text")
           + " AS takes FROM (SELECT %s::jsonb AS specification) c")
    subsets = [list(s) for s in joined.from_iterable(combinations(MARKS, n) for n in range(len(MARKS) + 1))]
    for row, complexity, visibility, marks in product(ROWS, COMPLEXITIES, VISIBILITIES, subsets):
        found = ledger.execute(sql, (row["draft"], visibility, row["visibility"], row["decline"],
                                     row["decline"], json.dumps({"complexity": complexity, "marks": marks})))
        case = (row, complexity, visibility, marks)
        assert found[0]["takes"] is takes(row, complexity, visibility, marks), case
