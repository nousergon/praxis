"""An item's visibility: its target repository's, and the publication check on its exact issue text."""
from dataclasses import replace

import psycopg2
import psycopg2.extras
from test_fallback import Pool, run
from test_runner import MODELS
from test_runner_ledger import issue, ledger  # noqa: F401

from praxis.publication import PATTERNS, decide, issue_text, text_findings
from praxis.run import publisher

TRACKER = "example/tracker"
PUBLIC = "example/open-project"
#: The operator's configuration: which targets are public, and the private facts only it knows.
CONFIG = {"public_repos": [PUBLIC], "publication_patterns": {"bucket name": "example-private-bucket"}}
#: A public-only drafter, like a vendor cleared for public work alone.
PUBLIC_ONLY = {**MODELS, "claude-api": {**MODELS["claude-api"], "visibility": ["public"]}}


def tracked(number=1, target=PUBLIC, acceptance="Returns the expected result"):
    """An item from a private tracker: intake marks it private, whatever its target."""
    return replace(issue(number), repo="tracker", target_repo=target, visibility="private",
                   acceptance=[acceptance])


def specification(**changes):
    return {"repo": "tracker", "issue": 1, "target_repo": PUBLIC, "visibility": "private",
            "files": ["src/example.py"], "checks": ["pytest"], "acceptance": ["Works"], **changes}


def test_tracker_private_text_hides_public_work_until_its_target_and_text_are_cleared(ledger):  # noqa: F811
    """The failure: intake marks every item of a private tracker private, so a public-only model
    never claims, though the work is for a public repository and its text carries no private fact."""
    ledger.admit(tracked())
    assert run(ledger, Pool(), models=PUBLIC_ONLY) == "idle"  # no decision: intake's private holds
    assert run(ledger, Pool(), models=PUBLIC_ONLY, publish=publisher(CONFIG)) == "landed"
    row = ledger.get("tracker", 1)
    claimed = next(h for h in row["history"] if h["stage"] == "claimed")
    assert claimed["visibility"] == "public"
    assert claimed["visibility_reason"].startswith("public: target repository example/open-project is public")
    assert row["publication"]["digest"]


def test_an_item_failing_the_publication_check_stays_private(ledger):  # noqa: F811
    ledger.admit(tracked(acceptance="Read the report from example-private-bucket"))
    pool = Pool()
    assert run(ledger, pool, models=PUBLIC_ONLY, publish=publisher(CONFIG)) == "idle"
    assert "draft" not in pool.effects
    row = ledger.get("tracker", 1)
    assert row["stage"] == "ready"
    assert row["publication"]["visibility"] == "private"
    assert row["publication"]["reason"] == "private: publication check found bucket name"


def test_an_item_whose_target_is_not_listed_public_stays_private(ledger):  # noqa: F811
    ledger.admit(tracked(target="example/closed-project"))
    assert run(ledger, Pool(), models=PUBLIC_ONLY, publish=publisher(CONFIG)) == "idle"
    assert ledger.get("tracker", 1)["publication"]["reason"] == (
        "private: target repository example/closed-project is not listed public")


def test_a_private_cleared_drafter_still_claims_an_item_the_check_keeps_private(ledger):  # noqa: F811
    ledger.admit(tracked(acceptance="Read the report from example-private-bucket"))
    assert run(ledger, Pool(), publish=publisher(CONFIG)) == "landed"
    claimed = next(h for h in ledger.get("tracker", 1)["history"] if h["stage"] == "claimed")
    assert claimed["visibility"] == "private"


def test_a_text_changed_after_its_verdict_never_carries_the_verdict(ledger):  # noqa: F811
    """The verdict is on the exact text: a specification refreshed after it falls back to intake's
    private reading until it is decided again, and is then decided on its new text."""
    ledger.admit(tracked())
    assert ledger.publish(publisher(CONFIG)) == 1
    assert ledger.publish(publisher(CONFIG)) == 0  # decided once per text
    ledger.admit(tracked(acceptance="Read the report from example-private-bucket"))
    assert ledger.claim(60, lane="public-lane", visibilities=("public",)) is None
    assert ledger.publish(publisher(CONFIG)) == 1
    assert ledger.claim(60, lane="public-lane", visibilities=("public",)) is None
    assert ledger.get("tracker", 1)["publication"]["visibility"] == "private"


def test_a_verdict_is_never_written_over_a_text_it_did_not_read(ledger):  # noqa: F811
    """A specification refreshed between the read and the write keeps no verdict."""
    ledger.admit(tracked())

    def decide_then_change(spec):
        with psycopg2.connect(ledger.dsn) as conn, conn.cursor() as cur:
            cur.execute("UPDATE praxis.issue_ledger SET specification=specification||%s",
                        (psycopg2.extras.Json({"acceptance": ["changed"]}),))
        return "public", "public: test"
    assert ledger.publish(decide_then_change) == 0
    assert ledger.claim(60, lane="public-lane", visibilities=("public",)) is None


def test_a_publication_check_that_cannot_run_is_private(ledger):  # noqa: F811
    ledger.admit(tracked())
    assert ledger.publish(lambda spec: 1 / 0) == 1
    assert ledger.get("tracker", 1)["publication"]["reason"] == (
        "private: publication check could not run: ZeroDivisionError")
    visibility, why = decide(specification(), {**CONFIG, "publication_patterns": {"broken": "("}})
    assert (visibility, why.rsplit(" ", 1)[0]) == ("private", "private: publication check could not run:")
    assert decide(specification(), {**CONFIG, "publication_patterns": ["x"]})[0] == "private"


def test_unknown_target_visibility_is_private():
    assert decide(specification(), {}) == ("private", "private: public_repos is not configured")
    assert decide(specification(), {"public_repos": "example/open-project"})[0] == "private"
    assert decide(specification(target_repo=None, repo="tracker"), CONFIG)[0] == "private"
    assert publisher({}) is None


def test_each_generic_deployment_fact_keeps_the_issue_private():
    facts = {"cloud resource name": "arn:aws:iam::" + "1" * 12 + ":role/x",
             "cloud account id": "account " + "2" * 12, "access key id": "AKIA" + "A" * 16,
             "private key block": "-----BEGIN RSA " + "PRIVATE KEY-----", "instance id": "i-" + "0" * 17}
    assert set(facts) == set(PATTERNS)
    for name, fact in facts.items():
        assert decide(specification(acceptance=[fact]), CONFIG) == (
            "private", "private: publication check found " + name)


def test_json_escaping_never_hides_a_finding():
    """The prompt embeds `json.dumps` of the specification, where a newline before a fact becomes
    `\\n` and joins it to a word; the raw text is read too."""
    patterns = {"private network address": r"\b10(?:\.\d{1,3}){3}\b"}
    spec = specification(acceptance=["Point it at\n10.1.2.3"])
    assert "\\n10.1.2.3" in issue_text(spec)
    assert text_findings(spec, patterns) == ["private network address"]
