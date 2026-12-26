import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
import test_runner_ledger

from praxis import github, intake, issue_spec
from praxis.credit_tools import FILE_CAP_BYTES
from praxis.ledger import Ledger
from praxis.ledger_sql import COUNTED, DRAFT_ATTEMPTS, REVIEW_FAILURES
from praxis.process import Refusal
from praxis.reasons import (
    ENGINE,
    ISSUE_STOPS,
    LANDING_UNCERTAIN,
    MERGE_STATE_PARKS,
    PERSON_PARKS,
    RELABEL_STOPS,
    UNCOUNTED_CODES,
    AdmissionReason,
)
from praxis.records import Acceptance, Issue, Mark, ProposedIssue, Replacement
from praxis.review_findings import reviews_text

ledger = test_runner_ledger.ledger

TRACKER = "example/tracker"
TARGET = "example/project"
READY_LABEL = "ready-for-work"
NOW = datetime(2030, 1, 1, tzinfo=UTC)
#: A drafter row that takes every item, reviewed or not.
ANY_DRAFTER = {"name": "any", "draft": ["low", "mid", "high"], "visibility": ["public", "private"],
               "decline": []}
ANY_AGENT = {"jobs": ["low", "mid", "high"], "visibility": ["public", "private"], "decline": []}
BODY = ("Repo: project\n\n## Files\n- `src/app.py`\n\n## Checks\n- `pytest -q`"
        "\n\n## Acceptance\nWorks as described.")


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                    *args], check=True)


@pytest.fixture
def config(tmp_path: Path) -> intake.Config:
    origin = tmp_path.with_name(tmp_path.name + "-origin.git")
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "remote", "add", "origin", str(origin))
    (tmp_path / "src").mkdir()
    (tmp_path / "src/app.py").touch()
    (tmp_path / "src/source.py").touch()
    git(tmp_path, "add", "src")
    git(tmp_path, "commit", "-qm", "base")
    git(tmp_path, "push", "-q", "origin", "main")
    return intake.Config(
        tracker=TRACKER, tracker_key="tracker", checkouts={TARGET: tmp_path},
        stale_after=timedelta(minutes=5),
        ready_label=READY_LABEL, urgent_labels=("outage", "security-fix"),
        priority_labels=("critical", "important", "normal", "backlog"),
        classify=lambda repo, files, title, body, labels: [],
        claimable=(ANY_DRAFTER,), drafters=(ANY_DRAFTER,), agent_lanes=(ANY_AGENT,),
    )


def ready(number: int = 1, body: str = BODY, *labels: str, **fields: Any) -> dict[str, Any]:
    return {"number": number, "body": body, "state": "open",
            "labels": [{"name": name} for name in (READY_LABEL, *labels)], **fields}


def listing(*issues: dict[str, Any], dependencies: Mapping[int, object] | None = None) -> github.Transport:
    def request(method: str, path: str, data: object) -> object:
        assert method == "GET" and data is None
        if path.startswith(f"/repos/{TRACKER}/issues?"):
            assert parse_qs(urlsplit(path).query)["labels"] == [READY_LABEL]
            return list(issues)
        number = int(path.rsplit("/", 1)[-1])
        return (dependencies or {})[number]
    return request


def run(
    config: intake.Config, ledger: Ledger, transport: github.Transport, *, environment: str = "gate-a",
) -> dict[str, Any]:
    return intake.intake(config, ledger, transport, environment=environment, now=NOW)


def row(config: intake.Config, issue: dict[str, Any]) -> Issue | str:
    return intake.intake_row(issue, config, dict(config.checkouts), (), (), {})


def fail(ledger: Ledger, number: int, reason: str, history: list[dict[str, Any]] | None = None) -> None:
    ledger.execute("""
        UPDATE praxis.issue_ledger SET stage='needs_fix',reason=%s,since=%s,history=%s::jsonb
        WHERE repo='tracker' AND issue=%s
        """, (reason, NOW - timedelta(hours=1), json.dumps(history or []), number))


@pytest.mark.parametrize(("fields", "labels", "expected"), [
    ({"state": "closed"}, (), "not an open ready issue"),
    ({"pull_request": {}}, (), "not an open ready issue"),
    ({"labels": []}, (), "not an open ready issue"),
    ({}, ("gate:external",), "gated"),
    ({}, ("complexity:unknown",), "complexity not drafted"),
])
def test_unready_gated_or_unsupported_work_never_enters_ready(
    config: intake.Config, fields: dict[str, Any], labels: tuple[str, ...], expected: str,
) -> None:
    assert row(config, ready(1, BODY, *labels, **fields)) == expected


def test_urgent_and_first_list_work_cannot_wait_behind_priority_labels(config: intake.Config) -> None:
    config = replace(config, first_issues=frozenset({3}))
    observed = [row(config, entry) for entry in (
        ready(1, BODY, "backlog", "critical"), ready(2, BODY, "normal", "security-fix"),
        ready(3), ready(4), ready(5, BODY, "backlog"), ready(6, BODY, "outage"),
    )]
    assert [entry.priority for entry in observed if isinstance(entry, Issue)] == [1, 0, 0, 5, 4, 0]


def test_highest_complexity_wins_and_an_omitted_label_defaults_to_mid(config: intake.Config) -> None:
    mixed = row(config, ready(1, BODY, "complexity:low", "complexity:high"))
    unlabelled = row(config, ready())
    assert isinstance(mixed, Issue) and mixed.complexity == "high"
    assert isinstance(unlabelled, Issue) and unlabelled.complexity == "mid"


def test_workflow_files_are_refused_when_the_runner_cannot_push_them(config: intake.Config) -> None:
    config = replace(config, unpushable=(".github/workflows/",))
    assert row(config, ready(body=BODY.replace("`src/app.py`", "`.github/workflows/ci.yml` (create)"))) == (
        "workflow files: the runner cannot push them"
    )


def test_blank_unpushable_prefix_cannot_block_every_file(config: intake.Config) -> None:
    with pytest.raises(ValueError, match="unpushable"):
        replace(config, unpushable=("",))


def test_empty_unpushable_admits_workflow_files(config: intake.Config, ledger: Ledger) -> None:
    workflow = ".github/workflows/ci.yml"
    assert config.unpushable == ()
    body = BODY.replace("`src/app.py`", f"`{workflow}` (create)")
    assert run(config, ledger, listing(ready(body=body)))["admitted"] == 1
    assert ledger.get("tracker", 1)["specification"]["files"] == [workflow]


def test_excluded_missing_and_unrouted_targets_have_distinct_refusals(
    config: intake.Config, ledger: Ledger, tmp_path: Path,
) -> None:
    unavailable = "example/unavailable"
    config = replace(config, checkouts={**config.checkouts, unavailable: tmp_path / "absent"},
                     excluded_targets=frozenset({"example/excluded"}),
                     review_only_targets=frozenset({"example/reviewed"}))
    issues = [ready(n, BODY.replace("Repo: project", f"Repo: {name}"))
              for n, name in enumerate(("excluded", "unavailable", "unknown", "reviewed"), 1)]
    counts = run(config, ledger, listing(*issues))
    assert counts["Repo excluded: excluded"] == counts["Repo checkout missing: unavailable"] == 1
    assert counts["Repo review only: reviewed"] == 1
    assert ledger.get("tracker", 4)["reason"] == "withdrawn: Repo review only: reviewed"
    assert counts["Repo not targetable: unknown"] == 1


def test_later_page_failure_cannot_admit_or_requeue_a_partial_snapshot(config: intake.Config) -> None:
    def unreadable(method: str, path: str, data: object) -> object:
        page = parse_qs(urlsplit(path).query)["page"]
        if page == ["1"]:
            return [ready(n) for n in range(1, 101)]
        raise github.GitHubError("HTTP 503")

    assert run(config, Ledger(""), unreadable) == {intake.TRACKER_UNREADABLE: 1}


def test_full_listing_crosses_pages_and_excludes_pull_requests() -> None:
    def pages(method: str, path: str, data: object) -> object:
        page = parse_qs(urlsplit(path).query)["page"]
        if page == ["1"]:
            return [ready(n) for n in range(1, 101)]
        return [ready(101, pull_request={}), ready(102)]

    assert [issue["number"] for issue in intake.ready_issues(pages, TRACKER, READY_LABEL)] == [
        *range(1, 101), 102,
    ]


def test_malformed_listing_cannot_be_treated_as_a_successful_empty_tick(config: intake.Config) -> None:
    assert run(config, Ledger(""), listing(ready(labels=None))) == {intake.TRACKER_UNREADABLE: 1}


def test_unreadable_open_prerequisites_block_and_landed_or_closed_prerequisites_release(
    config: intake.Config, ledger: Ledger,
) -> None:
    assert run(config, ledger, listing(ready(3), ready(4)))["admitted"] == 2
    ledger.execute("UPDATE praxis.issue_ledger SET stage='landed' WHERE repo='tracker' AND issue=3")
    ledger.execute("UPDATE praxis.issue_ledger SET stage='found_done' WHERE repo='tracker' AND issue=4")
    counts = run(config, ledger, listing(
        ready(1), *(ready(n, BODY + f"\n\nBlocked-by: #{dependency}")
                    for n, dependency in enumerate((1, 3, 4, 20, 21, 22), 5)),
        dependencies={20: {"number": 20, "state": "closed"}, 21: {"number": 21, "state": "open"}},
    ))
    assert counts["admitted"] == 4
    assert counts["blocked by an open issue"] == 3
    assert "blocker released because landed" in ledger.get("tracker", 6)["specification"]["defaults"]
    assert ledger.get("tracker", 7)["stage"] == "ready"
    assert ledger.get("tracker", 8)["stage"] == "ready"


def test_one_invalid_specification_cannot_starve_later_admissions_or_immediate_requeue(
    config: intake.Config, ledger: Ledger,
) -> None:
    run(config, ledger, listing(ready(3)))
    fail(ledger, 3, "draft failed")
    unchecked = BODY.replace("## Checks\n- `pytest -q`\n\n", "")
    counts = run(config, ledger, listing(ready(1, unchecked), ready(2), ready(3)))
    assert counts["issue_checks_missing"] == counts["admitted"] == counts["requeued"] == 1
    assert ledger.get("tracker", 2)["specification"]["checks"] == ["pytest -q"]
    assert ledger.get("tracker", 3)["stage"] == "ready"


def test_a_refused_issue_is_named_with_its_code_in_the_intake_report(
    config: intake.Config, ledger: Ledger,
) -> None:
    counts = run(config, ledger, listing(ready(body=BODY.replace("- `pytest -q`", ""))))
    assert counts[intake.REFUSED] == {"tracker#1 issue_checks_missing": 1}
    assert counts["issue_checks_missing"] == 1


def test_the_refusal_report_never_carries_the_issue_text(
    config: intake.Config, ledger: Ledger,
) -> None:
    line = "Mirror the reader in `tracker/scripts/read.py`."
    counts = run(config, ledger, listing(ready(body=BODY + "\n\n" + line)))
    assert counts[intake.REFUSED] == {"tracker#1 issue_foreign_repository": 1}
    assert line in ledger.get("tracker", 1)["reason"]
    assert "tracker/scripts/read.py" not in json.dumps(counts[intake.REFUSED])
    assert counts["issue_foreign_repository"] == 1


def test_an_admitted_issue_is_not_listed_as_refused(config: intake.Config, ledger: Ledger) -> None:
    counts = run(config, ledger, listing(ready(1), ready(2, BODY.replace("- `pytest -q`", ""))))
    assert counts[intake.REFUSED] == {"tracker#2 issue_checks_missing": 1}
    assert counts["admitted"] == counts["issue_checks_missing"] == 1
    assert run(config, ledger, listing(ready(1)))[intake.REFUSED] == {}


def test_string_refusals_are_named_without_changing_their_counts(
    config: intake.Config, ledger: Ledger,
) -> None:
    counts = run(config, ledger, listing(ready(1, BODY, "gate:external")))
    assert counts[intake.REFUSED] == {"tracker#1 gated": 1}
    assert counts["gated"] == 1


def test_classifier_receives_target_text_labels_and_files_and_refreshes_marks(
    config: intake.Config, ledger: Ledger,
) -> None:
    assert run(config, ledger, listing(ready()))["admitted"] == 1

    def classify(repo: str, files: list[str], title: str, body: str, labels: list[str]) -> list[str]:
        assert (repo, files, title, labels) == (TARGET, ["src/app.py"], "Title", [READY_LABEL])
        assert "Works" in body
        return ["red_line"]
    root = config.checkouts[TARGET]
    with (root / "src/app.py").open("wb") as handle:
        handle.truncate(FILE_CAP_BYTES + 1)
    counts = run(replace(config, classify=classify), ledger, listing(ready(title="Title")))
    assert counts["refreshed"] == 1
    assert ledger.get("tracker", 1)["specification"]["marks"] == ["red_line", "over_tool_cap"]


def test_configured_frozen_files_never_enter_ready(config: intake.Config, ledger: Ledger) -> None:
    root = config.checkouts[TARGET]
    paths = Path("frozen.txt")
    (root / paths).write_text("# Frozen files\nsrc/app.py # frozen\n")
    counts = run(replace(config, frozen_list=paths), ledger, listing(ready()))
    assert counts["target file is frozen"] == 1


def test_missing_configured_frozen_path_list_is_unreadable(config: intake.Config) -> None:
    config = replace(config, frozen_list=Path("missing.txt"))
    assert run(config, Ledger(""), listing(ready())) == {"frozen path list unreadable": 1}


def test_generated_files_are_removed_and_held_specs_refresh_before_release(
    config: intake.Config, ledger: Ledger,
) -> None:
    body = BODY.replace("- `src/app.py`", "- `src/app.py`\n- `src/source.py`")
    run(config, ledger, listing(ready(body=body)))
    fail(ledger, 1, "draft failed")
    (config.checkouts[TARGET] / ".gitattributes").write_text("src/app.py linguist-generated=true\n")
    counts = run(config, ledger, listing(ready(body=body)))
    assert counts["specification refreshed while held"] == counts["requeued"] == 1
    result = ledger.get("tracker", 1)
    assert result["specification"]["files"] == ["src/source.py"]
    assert "is generated" in result["specification"]["acceptance"][-1]
    assert result["stage"] == "ready"


def test_frozen_legacy_work_is_adopted_only_with_an_audit_note(config: intake.Config, ledger: Ledger) -> None:
    run(config, ledger, listing(ready()))
    ledger.execute("UPDATE praxis.issue_ledger SET stage='drafted',engine='' WHERE repo=%s AND issue=1",
                   (config.tracker_key,))
    assert run(config, ledger, listing(ready()))["already in ledger"] == 1
    config = replace(config, frozen_adoption_note="Previous engine retired")
    counts = run(config, ledger, listing(ready()))
    assert counts[intake.ADOPTED] == counts[f"{intake.ADOPTED} drafted"] == 1
    assert ledger.get("tracker", 1)["engine"] == ENGINE
    assert ledger.get("tracker", 1)["reason"] == "Previous engine retired"


def test_stale_alarm_counts_requeueable_rows_missing_from_the_listing(
    config: intake.Config, ledger: Ledger,
) -> None:
    run(config, ledger, listing(ready(1), ready(2)))
    fail(ledger, 1, "draft failed")
    fail(ledger, 2, "draft failed")
    counts = run(config, ledger, listing(ready(2, BODY, "gate:external"), dependencies={1: ready(1)}))
    assert counts["withdrawn"] == counts[intake.STALE_NEEDS_FIX] == 1
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"
    assert ledger.get("tracker", 2)["stage"] == "withdrawn"


def test_an_unlabelled_issue_needs_fix_row_is_withdrawn_not_counted_stale_and_a_relabel_readmits_it(
    config: intake.Config, ledger: Ledger,
) -> None:
    """A person took the ready label off a needs_fix item to hold it. Intake lists only ready issues,
    so the row was never requeued nor withdrawn and `stale needs_fix` stayed open for good. An
    unreadable issue's readiness is unknown, so its row stays counted."""
    run(config, ledger, listing(ready(1), ready(2), ready(3)))
    for number in (1, 2, 3):
        fail(ledger, number, "draft failed")
    held = {1: ready(1, labels=[]), 2: ready(2, state="closed")}
    counts = run(config, ledger, listing(dependencies=held))
    assert counts["withdrawn"] == 2 and counts[intake.STALE_NEEDS_FIX] == 1
    assert ledger.get("tracker", 1)["reason"] == "withdrawn: issue unlabelled"
    assert ledger.get("tracker", 2)["reason"] == "withdrawn: issue closed"
    assert ledger.get("tracker", 3)["stage"] == "needs_fix"
    counts = run(config, ledger, listing(ready(1)))
    assert counts["requeued"] == 1 and ledger.get("tracker", 1)["stage"] == "ready"


def test_gate_digest_changes_unhold_admissible_rows_and_withdraw_refused_rows(
    config: intake.Config, ledger: Ledger,
) -> None:
    run(config, ledger, listing(ready(1), ready(2)))
    reason = "GateCouldNotRun: process unavailable"
    history = [{"stage": "needs_fix", "reason": reason, "at": (NOW - timedelta(seconds=1)).isoformat()}]
    fail(ledger, 1, reason, history)
    fail(ledger, 2, reason, history)
    assert run(config, ledger, listing(ready(1), ready(2)))["requeued"] == 0
    counts = run(config, ledger, listing(ready(1), ready(2, BODY, "gate:external")), environment="gate-b")
    assert counts["requeued"] == counts["withdrawn"] == 1


def test_a_partial_match_cannot_authorize_infrastructure_recovery() -> None:
    classes = {"provider unavailable": re.compile(r"provider unavailable: HTTP 5[0-9]{2}")}
    assert intake.infra_retry_class("provider unavailable: HTTP 503", classes) == "provider unavailable"
    assert intake.infra_retry_class("not provider unavailable: HTTP 503", classes) is None
    assert intake.infra_retry_class("provider unavailable: HTTP 503; tests red", classes) is None


def test_retry_spent_uses_structured_codes_and_legacy_exempt_reasons() -> None:
    counted = {"stage": "needs_fix", "reason_code": "draft_failed"}
    exempt = {"stage": "needs_fix", "reason": "GateCouldNotRun: no worker"}
    structured_exempt = {"stage": "needs_fix", "reason": "other", "reason_code": "gate_could_not_run"}
    assert not intake.retry_spent([counted, exempt, structured_exempt, {"stage": "ready"}, None])
    assert intake.retry_spent([counted, {"stage": "needs_fix", "reason": "checks red"}])
    assert not intake.retry_spent(None)


def test_infra_recovery_can_release_spent_rows_once_even_when_its_marker_is_lost(
    config: intake.Config, ledger: Ledger, tmp_path: Path,
) -> None:
    run(config, ledger, listing(*(ready(n) for n in (1, 2, 3, 4))))
    reason = "provider unavailable: HTTP 503"
    history = [{"stage": "needs_fix", "reason": reason}] * 2
    for n in (1, 2, 3, 4):
        fail(ledger, n, "checks red" if n == 2 else reason, history)
    ledger.execute("UPDATE praxis.issue_ledger SET holder='worker' WHERE repo='tracker' AND issue=3")
    ledger.execute("UPDATE praxis.issue_ledger SET engine='' WHERE repo='tracker' AND issue=4")
    recovery = intake.InfraRecovery(tmp_path / "recovery.json", "One retry for provider outage",
                                    {"provider": re.compile(re.escape(reason))})
    config = replace(config, infra_recovery=recovery)
    counts = run(config, ledger, listing(*(ready(n) for n in (1, 2, 3, 4))))
    assert counts["infra retry: provider"] == 1
    assert counts["infra retry: provider (candidates that had spent their retry)"] == 1
    assert ledger.get("tracker", 1)["reason"] == recovery.reason
    assert all(ledger.get("tracker", n)["stage"] == "needs_fix" for n in (2, 3, 4))
    assert json.loads(recovery.marker.read_text())["reason"] == recovery.reason
    fail(ledger, 1, reason, ledger.get("tracker", 1)["history"])
    assert intake.infra_retry(ledger, [("tracker", 1)], recovery, now=NOW) == {}
    recovery.marker.unlink()
    assert intake.infra_retry(ledger, [("tracker", 1)], recovery, now=NOW) == {}
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"


def test_stale_recovery_requires_prior_recovery_and_a_file_absent_from_refreshed_specs(
    config: intake.Config, ledger: Ledger, tmp_path: Path,
) -> None:
    run(config, ledger, listing(ready(1), ready(2), ready(3)))
    reason = "file cap: src/app.py"
    prior = "Prior infrastructure recovery"
    history = [{"stage": "ready", "reason": prior}, {"stage": "needs_fix", "reason": reason}]
    fail(ledger, 1, reason, history)
    fail(ledger, 2, reason, history)
    fail(ledger, 3, reason)
    recovery = intake.StaleRecovery(tmp_path / "stale.json", "Stale file recovery", prior,
                                    re.compile(r"file cap: (?P<path>\S+)"))
    config = replace(config, stale_recovery=recovery)
    edited = BODY.replace("src/app.py", "src/source.py")
    counts = run(config, ledger, listing(ready(1, edited), ready(2), ready(3, edited)))
    assert counts["infra retry: released again after a stale specification"] == 1
    assert ledger.get("tracker", 1)["reason"] == recovery.reason
    assert ledger.get("tracker", 2)["reason"] != recovery.reason
    assert ledger.get("tracker", 3)["reason"] != recovery.reason
    recovered_history = ledger.get("tracker", 1)["history"]
    fail(ledger, 1, reason, recovered_history)
    recovery.marker.unlink()
    assert intake.infra_retry_stale(ledger, [("tracker", 1)], recovery, now=NOW) == {
        "infra retry: released again after a stale specification": 0,
    }



def test_conflicting_repo_lines_refuse_before_checkout_selection(config: intake.Config) -> None:
    with pytest.raises(intake.ContractRefused, match="issue_required_field"):
        row(config, ready(body="Repo: other\n" + BODY))

@pytest.mark.parametrize(("body", "code"), [
    pytest.param(BODY.removeprefix("Repo: project\n\n"), "issue_required_field",
                 marks=pytest.mark.reason("issue_required_field")),
    pytest.param(BODY.split("\n\n## Acceptance")[0], "issue_required_field"),
    pytest.param(BODY.replace("- `src/app.py`", ""), "issue_required_field"),
    pytest.param(BODY.replace("src/app.py", "src/untracked.py"), "issue_file_missing_at_base",
                 marks=pytest.mark.reason("issue_file_missing_at_base")),
    pytest.param(BODY.replace("- `pytest -q`", ""), "issue_checks_missing",
                 marks=pytest.mark.reason("issue_checks_missing")),
    pytest.param("Size: 11\n" + BODY, "issue_size_exceeded", marks=pytest.mark.reason("issue_size_exceeded")),
])
def test_contract_refuses_before_classification_and_counts_each_refusal(
    config: intake.Config, ledger: Ledger, body: str, code: AdmissionReason,
) -> None:
    (config.checkouts[TARGET] / "src/untracked.py").touch()

    def classify(*_args: object) -> list[str]:
        pytest.fail("a refused issue reached the classifier")

    config = replace(config, classify=classify)
    for _ in range(2):
        assert run(config, ledger, listing(ready(body=body)))[code] == 1
    # Never admitted, yet the issue rests withdrawn with its code, never a silent skip.
    (refused,) = ledger.execute("SELECT stage, history FROM praxis.issue_ledger")
    assert refused["stage"] == "withdrawn"
    assert [entry.get("reason_code") for entry in refused["history"]] == [code]
    day = ledger.calendar.day(NOW)
    assert ledger.daily(day)["intake_contract_refusals"] == {code: 2}
    assert ledger.publish_daily(day, package_lines=0, agent_lanes=(), tracker_key=None)[
        "intake_contract_refusals"] == {code: 2}


def test_file_added_on_the_remote_after_the_last_fetch_is_not_missing_at_base(
    config: intake.Config, ledger: Ledger, tmp_path: Path,
) -> None:
    # The box's checkout is fetched only when a draft runs on its repository, so its base ref lags
    # the remote: a file added upstream since then was refused as issue_file_missing_at_base.
    upstream = tmp_path.with_name(tmp_path.name + "-upstream")
    git(tmp_path, "clone", "-q", str(tmp_path.with_name(tmp_path.name + "-origin.git")), str(upstream))
    (upstream / "src/added.py").touch()
    git(upstream, "add", "src/added.py")
    git(upstream, "commit", "-qm", "add a file")
    git(upstream, "push", "-q", "origin", "main")
    counts = run(config, ledger, listing(ready(1, BODY.replace("src/app.py", "src/added.py")),
                                         ready(2, BODY.replace("src/app.py", "src/added.py"))))
    assert counts["admitted"] == 2 and "issue_file_missing_at_base" not in counts
    assert ledger.get("tracker", 1)["specification"]["files"] == ["src/added.py"]


@pytest.mark.reason("base_fetch_failed")
def test_unfetchable_base_refuses_its_issues_instead_of_reading_a_stale_tree(
    config: intake.Config, ledger: Ledger, tmp_path: Path,
) -> None:
    git(tmp_path, "remote", "set-url", "origin", str(tmp_path / "absent.git"))
    counts = run(config, ledger, listing(ready(1), ready(2)))
    assert counts["base_fetch_failed"] == 2 and "admitted" not in counts
    assert ledger.daily(ledger.calendar.day(NOW))["intake_contract_refusals"] == {"base_fetch_failed": 2}


def test_base_refs_must_track_an_origin_branch(config: intake.Config) -> None:
    with pytest.raises(ValueError, match="base_refs"):
        replace(config, base_refs={TARGET: "refs/heads/main"})


def test_tracked_base_survives_a_dirty_checkout_and_creation_counts_toward_the_limit(
    config: intake.Config, ledger: Ledger,
) -> None:
    (config.checkouts[TARGET] / "src/app.py").unlink()
    config = replace(config, max_issue_size=2)
    two = BODY.replace("- `src/app.py`", "- `src/app.py`\n- `src/new.py` (create)")
    three = two.replace("- `src/app.py`", "- `src/app.py`\n- `src/source.py`")
    counts = run(config, ledger, listing(ready(1, two), ready(2, three), ready(3, "Size: 3\n" + two)))
    assert counts["admitted"] == 1 and counts["issue_size_exceeded"] == 2
    assert ledger.get("tracker", 1)["specification"]["files"] == ["src/app.py", "src/new.py"]
    globbed = BODY.replace("src/app.py", "src/*.py")
    assert run(config, ledger, listing(ready(4, globbed)))["admitted"] == 1
    assert ledger.get("tracker", 4)["specification"]["files"] == ["src/app.py", "src/source.py"]


def test_replacements_use_the_stored_files_and_the_same_admission_bound(
    config: intake.Config, ledger: Ledger,
) -> None:
    record = Replacement(repo=TARGET, issue=ProposedIssue(
        title="Add files", changes={"src/app.py": "Update app", "src/new.py": "Add module"}, inputs=[],
        acceptance=Acceptance(kind="command", target="pytest -q", expected="passes"),
    ), created_files=["src/new.py"])
    (key,) = ledger.record_replacements([record])
    child = ready(body=issue_spec.refile_marker(9, key))
    assert run(replace(config, max_issue_size=1), ledger, listing(child))["issue_size_exceeded"] == 1
    assert run(config, ledger, listing(child))["admitted"] == 1
    assert ledger.get("tracker", 1)["specification"]["files"] == ["src/app.py", "src/new.py"]


#: The fleet of the 2026-12-22 failure: one lane drafts low and mid work and declines the red-line mark
#: and the tool cap's; the other drafts high work only.
CHEAP = {"name": "cheap", "draft": ["low", "mid"], "visibility": ["public", "private"],
         "decline": [issue_spec.RED_LINE_MARK, issue_spec.OVER_TOOL_CAP_MARK]}
HIGH = {**ANY_DRAFTER, "name": "high", "draft": ["high"]}


@pytest.mark.reason("no_drafter")
def test_an_item_no_configured_drafter_may_take_is_refused_with_its_reason(
    config: intake.Config, ledger: Ledger,
) -> None:
    """A red-line mid item sat ready for 100 minutes: the only mid lane declines the mark and the
    other drafts high only. Intake refuses it, by name, every pass it stays ready, and withdraws a row
    admitted before the rule; a lane later in the chain that takes it lets it in."""
    def red_line(*_args: object) -> list[str]:
        return [issue_spec.RED_LINE_MARK]

    config = replace(config, classify=red_line,
                     claimable=(CHEAP, HIGH), drafters=(CHEAP, HIGH))
    assert run(replace(config, claimable=(ANY_DRAFTER,)), ledger, listing(ready()))["admitted"] == 1
    for _ in range(2):
        counts = run(config, ledger, listing(ready()))
        assert counts["no_drafter"] == 1 and "admitted" not in counts
        assert counts[intake.UNDRAFTABLE] == {"tracker#1 no_drafter mid marks=red_line": 1}
    assert ledger.get("tracker", 1)["stage"] == "withdrawn"
    assert ledger.daily(ledger.calendar.day(NOW))["intake_contract_refusals"] == {"no_drafter": 2}
    later = {**HIGH, "draft": ["low", "mid", "high"]}
    counts = run(replace(config, claimable=(CHEAP, later), drafters=(CHEAP, later)), ledger, listing(ready()))
    assert counts[intake.UNDRAFTABLE] == {} and ledger.get("tracker", 1)["stage"] == "ready"


@pytest.mark.reason("no_reviewer")
def test_an_item_no_reviewer_may_take_is_refused_with_its_reason(
    config: intake.Config, ledger: Ledger,
) -> None:
    """A drafter may take it, but no reviewer of another family may see it at a complexity that needs
    review: it would stop after its draft, so intake refuses it instead."""
    config = replace(config, claimable=({**ANY_DRAFTER, "draft": ["low"]},))
    counts = run(config, ledger, listing(ready()))
    assert counts["no_reviewer"] == 1
    assert counts[intake.UNDRAFTABLE] == {"tracker#1 no_reviewer mid marks=none": 1}
    assert ledger.get("tracker", 1)["history"][-1]["reason_code"] == "no_reviewer"


def test_an_item_is_judged_at_its_publication_verdict_not_before_it(
    config: intake.Config, ledger: Ledger,
) -> None:
    """With only a public lane, an item whose verdict is still to come may yet be public, so it is
    admitted; once its verdict says private, no lane may ever take it and it is refused."""
    public = {**ANY_DRAFTER, "visibility": ["public"]}
    config = replace(config, claimable=(public,), drafters=(public,))
    assert run(config, ledger, listing(ready()))["admitted"] == 1
    assert ledger.publish(lambda _spec: ("private", "private: test")) == 1
    counts = run(config, ledger, listing(ready()))
    assert counts["no_drafter"] == 1 and ledger.get("tracker", 1)["stage"] == "withdrawn"


def test_no_configured_drafter_refuses_every_item(config: intake.Config, ledger: Ledger) -> None:
    """Fail closed: an empty drafter set is not one that takes everything."""
    counts = run(replace(config, claimable=(), drafters=()), ledger, listing(ready()))
    assert counts["no_drafter"] == 1


def test_a_generated_file_does_not_mark_an_item_over_the_tool_cap(
    config: intake.Config, ledger: Ledger,
) -> None:
    """A 281 KB type-checker baseline, declared in Files and not marked linguist-generated, marked its
    item over the tool cap, which the only lane declines. A configured generated-file pattern leaves
    it out, with its note, before the mark is computed."""
    root = config.checkouts[TARGET]
    (root / "baseline.json").write_text("x" * (FILE_CAP_BYTES + 1))
    git(root, "add", "baseline.json")
    git(root, "commit", "-qm", "baseline")
    git(root, "push", "-q", "origin", "main")
    body = BODY.replace("- `src/app.py`", "- `src/app.py`\n- `baseline.json`")
    config = replace(config, claimable=(CHEAP,), drafters=(CHEAP,))
    assert run(config, ledger, listing(ready(body=body)))["no_drafter"] == 1
    note = "baseline.json is regenerated by the type checker."
    counts = run(replace(config, generated_files={"baseline.json": note}), ledger, listing(ready(body=body)))
    assert counts["admitted"] == 1
    specification = ledger.get("tracker", 1)["specification"]
    assert specification["files"] == ["src/app.py"] and specification["marks"] == []
    assert specification["acceptance"][-1] == note


def test_an_item_no_lane_may_take_pages_naming_the_item_and_its_mark() -> None:
    from praxis import metrics
    from praxis.records import default_conditions

    subject = "tracker#1 no_drafter mid marks=red_line"
    found = {"intake.undraftable": {subject: 1}}
    rule = {"undraftable": default_conditions()["undraftable"]}
    assert [row["key"] for row in metrics.evaluate(rule, found, {}, "link")] == [f"undraftable:{subject}"]
    assert metrics.evaluate(rule, {"intake.undraftable": {}}, {}, "link") == []
    assert [row["key"] for row in metrics.evaluate(rule, {}, {}, "link")] == ["undraftable-unmeasured"]


def refusal(ledger: Ledger, number: int = 1) -> tuple[str | None, str]:
    """The code and reason an issue rests withdrawn with."""
    found = ledger.get("tracker", number)
    assert found["stage"] == "withdrawn"
    return found["history"][-1].get("reason_code"), found["reason"]


@pytest.mark.reason("issue_foreign_repository")
@pytest.mark.parametrize("line", [
    "Port `check()` from example/other/scripts/check.py.",
    "Port it from https://github.com/someone/library/blob/main/x.py.",
    "Mirror the reader in `tracker/scripts/read.py`.",
])
def test_an_issue_that_needs_a_repository_the_writer_cannot_read_is_refused_before_drafting(
    config: intake.Config, ledger: Ledger, line: str,
) -> None:
    """2026-12-23: a writer was told to port code from a repository it cannot read and stopped
    spec_blocked; another needed a reader that lives in another repository. Both writers spent a
    round on each. Intake refuses such an issue, naming the line, before any writer starts."""
    counts = run(config, ledger, listing(ready(body=BODY + "\n\n" + line)))
    assert counts["issue_foreign_repository"] == 1 and "admitted" not in counts
    code, reason = refusal(ledger)
    assert code == "issue_foreign_repository" and line.rstrip(".") in reason


@pytest.mark.parametrize("line", [
    "See example/other#3 and https://github.com/example/other/issues/4 for context.",
    "Read `src/project/app.py` and example/project/src/app.py.",
    "Port the parser from example/shared/parse.py.",
])
def test_issue_references_the_target_and_readable_repositories_do_not_refuse_an_issue(
    config: intake.Config, ledger: Ledger, line: str,
) -> None:
    """A false refusal costs a rewrite: an issue or pull request link names context, not code, and
    the target and every configured readable repository are the writer's to read."""
    config = replace(config, readable_repos=frozenset({"example/shared"}))
    body = BODY.replace("Repo: project", "Repo: project\nBlocked by: example/other#2") + "\n\n" + line
    assert run(config, ledger, listing(ready(body=body)))["admitted"] == 1


def test_a_failed_base_fetch_does_not_hide_a_refusal_the_text_alone_decides(
    config: intake.Config, ledger: Ledger,
) -> None:
    """Else one failed fetch would change the reason of a withdrawn issue and back, and post its stop
    notice again each time."""
    git(config.checkouts[TARGET], "remote", "set-url", "origin", "file:///nowhere")
    line = "Port `check()` from https://github.com/someone/library/blob/main/x.py."
    assert run(config, ledger, listing(ready(body=BODY + "\n\n" + line)))["issue_foreign_repository"] == 1


@pytest.mark.parametrize(("line", "admitted"), [
    ("`tracker/edge/config.yaml` keeps its name.", True),
    ("Every `tracker/*/config.yaml`, and tracker/edge.", True),
    ("Leave tracker/edge/other.yaml out: open work adds it.", True),
    ("Mirror the reader in `tracker/scripts/read.py`.", False),
])
def test_a_folder_of_the_target_named_like_another_repository_is_its_own(
    config: intake.Config, ledger: Ledger, line: str, admitted: bool,
) -> None:
    """2026-12-23: a configuration repository keeps one folder per product, named like the product's
    repository, and an issue naming its own files there was refused as needing that repository. A
    path in a folder the target does not have is still the other repository's."""
    root = config.checkouts[TARGET]
    (root / "tracker/edge").mkdir(parents=True)
    (root / "tracker/edge/config.yaml").touch()
    git(root, "add", "tracker")
    git(root, "commit", "-qm", "product folder")
    git(root, "push", "-q", "origin", "main")
    counts = run(config, ledger, listing(ready(body=BODY + "\n\n" + line)))
    assert counts.get("admitted", 0) == int(admitted)
    assert counts.get("issue_foreign_repository", 0) == int(not admitted)


@pytest.mark.parametrize(("line", "admitted"), [
    ("The new file holds the settings.", True),
    ("Mirror the reader in `tracker/scripts/read.py`.", False),
])
def test_declaring_a_new_file_does_not_make_the_code_to_port_the_targets_own(
    config: intake.Config, ledger: Ledger, line: str, admitted: bool,
) -> None:
    """A new product folder may have a repository's name, so its declaration is no refusal. Prose that
    names the same path is judged by the base alone: it may be the other repository's file."""
    body = BODY.replace("- `src/app.py`", "- `src/app.py`\n- `tracker/scripts/read.py` (create)")
    assert body != BODY
    counts = run(config, ledger, listing(ready(body=body + "\n\n" + line)))
    assert counts.get("admitted", 0) == int(admitted)
    assert counts.get("issue_foreign_repository", 0) == int(not admitted)


@pytest.mark.parametrize(("body", "labels"), [
    (BODY, ()),
    (BODY, ("complexity:high",)),
    (BODY, ("gate:external",)),
    (BODY.replace("- `pytest -q`", ""), ()),
    (BODY.replace("src/app.py", "src/absent.py"), ()),
    (BODY.replace("Works as described.", "After merge, the nightly job writes the report."), ()),
    (BODY + "\n\nMirror the reader in `tracker/scripts/read.py`.", ()),
    (BODY.replace("Repo: project", "Repo: elsewhere"), ()),
    (BODY.replace("Works as described.", "Red line."), ()),
    (issue_spec.refile_marker(9, "a" * 64), ()),
])
def test_the_check_before_filing_gives_the_answer_the_pass_gives(
    config: intake.Config, ledger: Ledger, body: str, labels: tuple[str, ...],
) -> None:
    """A filer that asks first must never be told yes about an issue the pass then refuses, or no
    about one it admits: both answers, code and detail included, come from `intake.judge`."""
    def classify(_repo: str, _files: list[str], _title: str, text: str, _labels: list[str]) -> list[Mark]:
        return [issue_spec.RED_LINE_MARK] if "Red line." in text else []

    config = replace(config, classify=classify, claimable=(CHEAP, HIGH), drafters=(CHEAP, HIGH))
    answer = intake.check(config, body, labels=labels)
    run(config, ledger, listing(ready(1, body, *labels)))
    found = ledger.get("tracker", 1)
    assert answer["accepted"] is (found["stage"] == "ready")
    if answer["accepted"]:
        assert (answer["complexity"], answer["files"], answer["marks"]) == tuple(
            found["specification"][name] for name in ("complexity", "files", "marks"))
    else:
        said = f"{answer['code']}: {answer['detail']}" if answer["detail"] else answer["code"]
        assert found["reason"] == f"withdrawn: {said}"


def test_the_check_names_open_work_an_issue_waits_for_and_does_not_refuse_it(config: intake.Config) -> None:
    answer = intake.check(config, BODY + "\n\nBlocked by: #7")
    assert answer["accepted"] is True and answer["blocked_by"] == [7]


def test_an_unreadable_repository_is_no_answer_about_the_issue(config: intake.Config, tmp_path: Path) -> None:
    """A filer rewrites a refused issue; a fetch that failed says nothing about its text."""
    git(tmp_path, "remote", "set-url", "origin", str(tmp_path / "absent.git"))
    with pytest.raises(Refusal, match="the issue could not be checked: base_fetch_failed"):
        intake.check(config, BODY)


@pytest.mark.reason("issue_acceptance_outside_pull_request")
@pytest.mark.parametrize("acceptance", [
    "After merge, the nightly job writes the report.",
    "The dashboard shows the figure in production.",
    "Works as described.\n\nDone when the next scheduled run records a row.",
])
def test_an_issue_whose_acceptance_needs_a_production_change_is_refused(
    config: intake.Config, ledger: Ledger, acceptance: str,
) -> None:
    """A pull request's landing gate can prove only what the pull request holds: an acceptance met
    after a merge, a deploy or a later run can never be met by a draft."""
    body = BODY.replace("Works as described.", acceptance)
    counts = run(config, ledger, listing(ready(body=body)))
    assert counts["issue_acceptance_outside_pull_request"] == 1
    code, reason = refusal(ledger)
    assert code == "issue_acceptance_outside_pull_request" and acceptance.splitlines()[-1] in reason


@pytest.mark.reason("issue_acceptance_outside_pull_request")
@pytest.mark.parametrize("acceptance", [
    "**Works as described.**\n\nDone when the next scheduled run records a row.",
    "**Works as described.**\n\nDone after merge, when the nightly job writes the report.",
    "- Works.\n\n### Verification\n\nThe dashboard shows the figure in production.",
])
def test_a_bold_line_inside_the_acceptance_does_not_hide_an_after_merge_line_from_intake(
    config: intake.Config, ledger: Ledger, acceptance: str,
) -> None:
    """Review of praxis PR 255: the check cut the Acceptance at its first bold line or heading, so a
    Done line after one was admitted, though a reviewer must answer it and no draft can meet it. The
    whole section `_sections` returns is read."""
    body = BODY.replace("Works as described.", acceptance)
    assert run(config, ledger, listing(ready(body=body)))["issue_acceptance_outside_pull_request"] == 1
    code, reason = refusal(ledger)
    assert code == "issue_acceptance_outside_pull_request" and acceptance.splitlines()[-1] in reason


@pytest.mark.parametrize("acceptance", [
    "`pytest -q` passes.\n\n### Implementation\n- `src/app.py`: rerun the test after the production change.",
    "Works as described.\n\nDone means the production code returns the row.",
    "The fix lands in the production code path; `pytest -q` passes.",
])
def test_an_acceptance_about_production_code_is_admitted(
    config: intake.Config, ledger: Ledger, acceptance: str,
) -> None:
    """Codex review of PR 187: a fully local acceptance was refused because its nested Implementation
    section said to rerun a test "after the production change", the repository's production code.
    Production code, or a change to it, is what a pull request holds."""
    body = BODY.replace("Works as described.", acceptance)
    assert run(config, ledger, listing(ready(body=body)))["admitted"] == 1


def test_an_acceptance_verified_in_production_is_refused(config: intake.Config, ledger: Ledger) -> None:
    body = BODY.replace("Works as described.", "The fix is verified in production.")
    assert run(config, ledger, listing(ready(body=body)))["issue_acceptance_outside_pull_request"] == 1


def test_background_about_production_does_not_refuse_an_issue(config: intake.Config, ledger: Ledger) -> None:
    body = "In production the report is late.\n\n" + BODY
    assert run(config, ledger, listing(ready(body=body)))["admitted"] == 1


@pytest.mark.reason("issue_acceptance_without_lines")
@pytest.mark.parametrize("acceptance", ["<div>Works as described.</div>",
                                        "### Done when"])
def test_an_acceptance_section_with_no_line_to_answer_is_refused(
    config: intake.Config, ledger: Ledger, acceptance: str,
) -> None:
    """Review of strategy#62: an Acceptance section that held text but parsed to no line let review
    pass with no acceptance answered, and a review-free item land unchecked."""
    body = BODY.replace("Works as described.", acceptance)
    assert run(config, ledger, listing(ready(body=body)))["issue_acceptance_without_lines"] == 1
    assert refusal(ledger)[0] == "issue_acceptance_without_lines"


@pytest.mark.parametrize("acceptance", ["### Done when\n- Works as described.",
                                        "**`src/app.py` works**\n\n- Works as described.",
                                        "**Works as described.**\n\n- Works as described."])
def test_a_deeper_heading_or_bold_line_opening_the_acceptance_is_its_content(
    config: intake.Config, acceptance: str,
) -> None:
    """Review of strategy#62: a leading `### Done when` or bold criterion cut the section to nothing."""
    item = row(config, ready(body=BODY.replace("Works as described.", acceptance)))
    assert isinstance(item, Issue)
    assert "Works as described." in issue_spec.acceptance_lines(item.acceptance)[-1]


@pytest.mark.reason("issue_base_inputs_missing")
def test_an_issue_whose_new_code_has_no_base_files_to_read_is_refused_before_drafting(
    config: intake.Config, ledger: Ledger,
) -> None:
    """2026-12-23: two items whose declared files were all new ended spec_blocked from both writers,
    asking to read the modules their code calls: a writer reads only its declared files. Such an
    item that cites base code must list it under Required base files, which its writer may then read
    and never change. A self-contained new module citing no base code is admitted (one landed)."""
    created = BODY.replace("- `src/app.py`", "- `src/new.py` (create)").replace(
        "Works as described.", "Calls `parse()` from `src/source.py`.")
    counts = run(config, ledger, listing(ready(body=created)))
    assert counts["issue_base_inputs_missing"] == 1
    code, reason = refusal(ledger)
    assert code == "issue_base_inputs_missing" and "src/source.py" in reason
    named = created + "\n\n### Required base files\n- `src/source.py`\n"
    assert run(config, ledger, listing(ready(body=named)))["admitted"] == 1
    assert ledger.get("tracker", 1)["specification"]["inputs"] == ["src/source.py"]
    absent = named.replace("- `src/source.py`", "- `src/absent.py`")
    assert run(config, ledger, listing(ready(2, absent)))["issue_file_missing_at_base"] == 1
    alone = BODY.replace("- `src/app.py`", "- `src/new.py` (create)")
    assert run(config, ledger, listing(ready(3, alone)))["admitted"] == 1
    edits = BODY.replace("Works as described.", "Calls `parse()` from `src/source.py`.")
    assert run(config, ledger, listing(ready(4, edits)))["admitted"] == 1


def test_every_ready_issue_intake_does_not_claim_rests_withdrawn_with_its_reason(
    config: intake.Config, ledger: Ledger,
) -> None:
    """2026-12-23: a ready issue with no checks was refused every pass and only counted, so nothing
    said why it was never claimed. Each one rests withdrawn with its reason; a new reason replaces the
    old one, and an issue admitted later leaves it."""
    no_checks = BODY.replace("- `pytest -q`", "")
    run(config, ledger, listing(ready(1, no_checks), ready(2, BODY, "gate:external")))
    assert refusal(ledger, 1)[0] == "issue_checks_missing"
    assert refusal(ledger, 2) == (None, "withdrawn: gated")
    run(config, ledger, listing(ready(1, BODY.replace("src/app.py", "src/absent.py"))))
    assert refusal(ledger, 1) == ("issue_file_missing_at_base",
                                  "withdrawn: issue_file_missing_at_base: src/absent.py")
    run(config, ledger, listing(ready(1)))
    assert ledger.get("tracker", 1)["stage"] == "ready"


def tracker(*issues: dict[str, Any], deleted: list[str] | None = None) -> tuple[github.Transport, list[str]]:
    """A mutable ready listing with comments and recorded label removals."""
    posted: list[str] = []
    removed = deleted if deleted is not None else []

    def request(method: str, path: str, data: object) -> object:
        if method == "DELETE":
            removed.append(path)
            parent, label = path.rsplit("/labels/", 1)
            number = int(parent.rsplit("/", 1)[-1])
            issue = next(issue for issue in issues if issue["number"] == number)
            issue["labels"] = [entry for entry in issue["labels"] if entry["name"] != unquote(label)]
            return issue["labels"]
        if "/comments" in path:
            if method == "POST":
                assert isinstance(data, dict)
                posted.append(str(cast(dict[str, object], data)["body"]))
                return {"html_url": "https://example.invalid/c"}
            return [{"body": body} for body in posted]
        read = listing(*(issue for issue in issues if {"name": READY_LABEL} in issue["labels"]))
        assert data is None
        return read(method, path, None)
    return request, posted


def stop_for_review(ledger: Ledger) -> str:
    secret = "token=ghp_" + "a1B2" * 8
    findings = {"verdict": "findings", "reviewer_reason": f"The parser drops rows ({secret}).",
                "findings": [{"ruleId": None, "message": "Empty input raises.", "trigger": "an empty file",
                              "wrong_result": f"a ValueError naming {secret}",
                              "locations": [{"path": "src/app.py", "startLine": 3, "endLine": 3}]}]}
    reason = "review_rounds_exhausted: review did not pass at the exact head"
    fail(ledger, 1, reason, [{"stage": "needs_fix", "at": "2029-12-31T23:00:00+00:00", "reason": reason,
                              "reason_code": "review_rounds_exhausted",
                              "evidence": {"review_failure": findings}}])
    return reason


def test_an_item_that_stops_with_no_retry_left_says_why_once_on_the_issue(
    config: intake.Config, ledger: Ledger,
) -> None:
    """2026-12-23: four of five items stopped (spec_blocked from every writer, review rounds spent)
    and nothing said so for an hour. The stop is announced once on its tracker issue, with its code,
    its reason and the last review's findings, masked; a pass after says nothing. 2026-12-24: it
    pages no one (`test_a_single_stopped_item_pages_no_one`)."""
    run(config, ledger, listing(ready()))
    reason = stop_for_review(ledger)
    transport, posted = tracker(ready())
    counts = run(config, ledger, transport)
    assert counts[intake.STOPPED] == {"tracker#1 review_rounds_exhausted": 1}
    (comment,) = posted
    assert "`review_rounds_exhausted`" in comment and reason in comment
    assert "- `src/app.py:3`: Empty input raises.\n  - trigger: an empty file" in comment
    assert intake.STOP_ACTION["needs_fix"].format(ready_label=READY_LABEL) in comment
    assert "ghp_" not in comment and "[REDACTED]" in comment
    assert run(config, ledger, transport)[intake.STOPPED] == {} and len(posted) == 1


def stops(ledger: Ledger) -> list[dict[str, Any]]:
    return ledger.stops("tracker", claimable=(ANY_DRAFTER,), agent_lanes=(ANY_AGENT,))


def stopped_draft(
    ledger: Ledger, reason: str, codes: list[str], lane: str = "drafter-a", first: int = 0,
) -> None:
    """Item 1 failed once per code in `codes`, each by a run of drafter lane `lane`, the first at hour
    20 + `first` of the day before NOW."""
    history: list[dict[str, Any]] = []
    for n, reason_code in enumerate(codes, start=first):
        token = f"run-{n}"
        ledger.execute("""INSERT INTO praxis.runs
            (run_id,key,kind,name,lane,repo,issue,doing,started_at,last_seen,source,updated_at)
            VALUES (%s,'tracker#1','issue','Issue #1',%s,'tracker',1,'needs_fix',now(),now(),%s,now())""",
                       (token, lane, "praxis-" + lane))
        history.append({"stage": "needs_fix", "at": f"2029-12-31T2{n}:00:00+00:00", "reason": reason,
                        "reason_code": reason_code, "run": token})
    fail(ledger, 1, reason, history)


def test_a_needs_fix_stop_with_no_issue_comment_is_said_once_with_its_lane_code_and_reason(
    config: intake.Config, ledger: Ledger,
) -> None:
    """A counted needs_fix that requeue sends to another drafter stood on its issue with nothing said:
    a person saw an item stand still and could not tell why. Each counted stop is said once, with its
    drafter lane, its code, its reason cut to the reason bound and its next step; an uncounted one
    (a runner fault) and a later pass say nothing."""
    from praxis.process import REASON_CHARS

    run(config, ledger, listing(ready()))
    reason = "checks did not pass at the exact head: " + "x" * (REASON_CHARS + 100)
    stopped_draft(ledger, reason, ["checks_red"])
    transport, posted = tracker(ready())
    counts = run(config, ledger, transport)
    assert counts["requeued"] == 1 and counts[intake.STOPPED] == {"tracker#1 checks_red": 1}
    (comment,) = posted
    assert "`checks_red`, drafter lane `drafter-a`" in comment
    assert reason[:REASON_CHARS - 3] + "..." in comment and reason not in comment
    assert intake.DRAFT_NEXT["retry"] in comment
    assert "<!-- praxis-stop:2029-12-31T20:00:00+00:00 -->" in comment
    assert ledger.get("tracker", 1)["stage"] == "ready"
    assert run(config, ledger, transport)[intake.STOPPED] == {} and len(posted) == 1

    stopped_draft(ledger, "setup failed (runner could not start)", ["setup_failed"], first=1)
    assert run(config, ledger, transport)[intake.STOPPED] == {} and len(posted) == 1


@pytest.mark.parametrize(("agent_lanes", "next_step"), [((ANY_AGENT,), "agent"), ((), "person")])
def test_a_stop_whose_retries_are_spent_names_the_agent_job_or_that_it_waits_for_a_person(
    config: intake.Config, ledger: Ledger, agent_lanes: tuple[dict[str, list[str]], ...], next_step: str,
) -> None:
    """A second counted failure stops the item for an agent job; when no configured agent lane may take
    that job, no drafter is left for the item and its notice says it now waits for a person."""
    config = replace(config, agent_lanes=agent_lanes)
    run(config, ledger, listing(ready()))
    stopped_draft(ledger, "checks did not pass at the exact head: tests red", ["checks_red", "checks_red"])
    transport, posted = tracker(ready())
    assert run(config, ledger, transport)[intake.STOPPED] == {"tracker#1 checks_red": 1}
    (comment,) = posted
    assert intake.DRAFT_NEXT[next_step].format(action="to_agent: fix") in comment
    assert ledger.get("tracker", 1)["reason"].startswith("to_agent: fix (checks_red)")
    assert run(config, ledger, transport)[intake.STOPPED] == {} and len(posted) == 1


def test_a_failed_notice_is_retried_until_it_posts(config: intake.Config, ledger: Ledger) -> None:
    run(config, ledger, listing(ready(body=BODY.replace("- `pytest -q`", ""))))
    counts = run(config, ledger, listing(ready(body=BODY.replace("- `pytest -q`", ""))))
    assert counts[intake.STOPPED] == {"tracker#1 issue_checks_missing": 1}
    assert counts[intake.STOP_NOTICE_FAILED] == 1
    transport, posted = tracker()
    assert run(config, ledger, transport)[intake.STOPPED] == {"tracker#1 issue_checks_missing": 1}
    assert len(posted) == 1 and "`issue_checks_missing`" in posted[0]


def test_the_stop_notice_lists_whole_findings_and_never_cuts_one() -> None:
    """2026-12-23: a review_rounds_exhausted notice carried only the last review, as free text cut
    mid-sentence. It lists each round's findings in their structured form (file:line, trigger, wrong
    result); past its length cap it drops whole findings, keeping the newest round first, and says
    how many it left out."""
    from praxis.review_findings import REVIEW_TEXT_CHARS

    def finding(n: int) -> dict[str, Any]:
        return {"ruleId": None, "message": f"finding {n} " + "x" * 120, "trigger": f"input {n}",
                "wrong_result": f"result {n} is wrong",
                "locations": [{"path": f"src/m{n}.py", "startLine": n, "endLine": n}]}

    def round_of(numbers: range, reviewer: str) -> dict[str, Any]:
        return {"stage": "needs_fix", "reason_code": "review_findings", "evidence": {
            "reviewer": reviewer, "review_failure": {
                "verdict": "findings", "reviewer_reason": "One real failure found. That case is corr",
                "findings": [finding(n) for n in numbers]}}}

    history = [round_of(range(1, 3), "gemini"), round_of(range(3, 60), "claude-api")]
    comment = intake.stop_comment({"reason": "review_rounds_exhausted: review did not pass",
                                   "stage": "needs_fix", "code": "review_rounds_exhausted",
                                   "history": history, "marker": "m"}, READY_LABEL)
    whole = [f"- `src/m{n}.py:{n}`: finding {n} {'x' * 120}\n  - trigger: input {n}\n"
             f"  - wrong result: result {n} is wrong" for n in range(1, 60)]
    shown = [text for text in whole if text in comment]
    # Never a part of a finding: each finding's file:line appears only with the finding whole.
    assert all((f"`src/m{n}.py:{n}`" in comment) == (whole[n - 1] in comment) for n in range(1, 60))
    assert whole[2] in comment and "Round 2, claude-api:" in comment
    omitted = len(whole) - len(shown)
    assert omitted > 0 and f"({omitted} more findings omitted)" in comment
    assert "That case is corr" not in comment
    action = intake.STOP_ACTION["needs_fix"].format(ready_label=READY_LABEL)
    review = comment.split("The review rounds' findings:\n\n", 1)[1].split("\n\n" + action)[0]
    assert len(review) <= REVIEW_TEXT_CHARS


def test_the_omitted_findings_note_never_takes_the_text_past_its_cap() -> None:
    """Codex review of praxis#193: the "(N more findings omitted)" note was added after the cap was
    spent, so a notice could run past it. The note is counted within the cap, at every cap."""
    from praxis.review_findings import bounded_rounds
    rounds = [("Round 1, a:", [f"- `src/a.py:{n}`: " + "y" * (n % 17 + 20) for n in range(40)]),
              ("Round 2, b:", [f"- `src/b.py:{n}`: " + "z" * (n % 13 + 30) for n in range(40)])]
    for limit in range(40, 3000, 7):
        text = bounded_rounds(rounds, limit)
        assert len(text) <= limit, limit
        assert text.endswith("omitted)")
        whole = {unit for _, units in rounds for unit in units}
        assert all(line in whole for line in text.split("\n") if line.startswith("- "))


def test_a_review_exhausted_stop_takes_off_the_ready_label_once_its_notice_posts(
    config: intake.Config, ledger: Ledger,
) -> None:
    issue = ready()
    deleted: list[str] = []
    transport, posted = tracker(issue, deleted=deleted)
    run(config, ledger, transport)
    stop_for_review(ledger)

    def ordered(method: str, path: str, data: dict[str, Any] | None) -> object:
        if method == "DELETE":
            assert len(posted) == 1
            assert ledger.get("tracker", 1)["stop_notice"] is None
        return transport(method, path, data)

    run(config, ledger, ordered)
    stopped = ledger.get("tracker", 1)
    assert stopped["stage"] == "needs_fix" and issue["labels"] == []
    assert stopped["stop_unlabelled"] == stopped["stop_notice"] == stopped["history"][-1]["at"]
    run(config, ledger, ordered)
    assert len(posted) == 1 and deleted == [f"/repos/{TRACKER}/issues/1/labels/{READY_LABEL}"]
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"


def test_relabelling_a_review_exhausted_item_readmits_it_with_a_fresh_review_budget(
    config: intake.Config, ledger: Ledger,
) -> None:
    issue = ready()
    transport, posted = tracker(issue)
    run(config, ledger, transport)
    reason = stop_for_review(ledger)
    ledger.execute("""UPDATE praxis.issue_ledger SET head_sha=%s,reviewed_sha=%s,
        receipt='{"old":true}',pull=7,chain_error=true WHERE repo='tracker' AND issue=1""",
                   ("a" * 40, "a" * 40))
    run(config, ledger, transport)
    old = ledger.get("tracker", 1)
    issue["body"] = BODY.replace("src/app.py", "src/source.py").replace("Works as described.", "Fixed.")
    assert run(config, ledger, transport).get("readmitted after relabel", 0) == 0
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"
    issue["labels"].append({"name": READY_LABEL})
    counts = run(config, ledger, transport)
    assert counts["readmitted after relabel"] == 1 and counts.get("admitted", 0) == 0
    new = ledger.get("tracker", 1)
    assert new["stage"] == "ready" and new["reason"] == "readmitted after relabel"
    assert new["since"] != old["since"] and new["since"] == new["updated_at"]
    assert new["specification"]["files"] == ["src/source.py"]
    assert "Fixed." in new["specification"]["acceptance"]
    assert (new["head_sha"], new["reviewed_sha"], new["receipt"], new["pull"], new["chain_error"]) == (
        "", "", {}, None, False)
    assert new["history"][:-1] == old["history"]
    assert new["history"][-1] == {"stage": "ready", "at": new["history"][-1]["at"],
                                  "reason": "readmitted after relabel", "relabelled": True}
    assert reviews_text(new["history"]) == ""
    claim = ledger.claim(60)
    assert claim is not None and claim.review_failures == () and claim.failures == (reason,)
    assert len(posted) == 1


@pytest.mark.parametrize("stop_code", RELABEL_STOPS)
def test_a_relabelled_item_gets_its_draft_attempts_again(
    config: intake.Config, ledger: Ledger, stop_code: str,
) -> None:
    issue = ready()
    transport, _ = tracker(issue)
    run(config, ledger, transport)
    stop_for_review(ledger)
    stop = ledger.get("tracker", 1)["history"][-1]
    stop.update(reason=stop_code, reason_code=stop_code)
    failure = {"stage": "needs_fix", "reason": "draft failed", "reason_code": "draft_failed"}
    old = [failure, failure, stop]
    fail(ledger, 1, stop_code, old)
    assert intake.retry_spent(old)
    run(config, ledger, transport)
    assert issue["labels"] == []
    issue["labels"].append({"name": READY_LABEL})
    assert run(config, ledger, transport)["readmitted after relabel"] == 1
    history = ledger.get("tracker", 1)["history"]
    assert history[:-1] == old and not intake.retry_spent(history)
    # Both SQL and Python start at zero; the next two draft failures consume the new budget.
    for attempts in range(3):
        current = history + [failure] * attempts
        ledger.execute("UPDATE praxis.issue_ledger SET history=%s::jsonb WHERE repo='tracker' AND issue=1",
                       (json.dumps(current),))
        assert ledger.execute("SELECT " + DRAFT_ATTEMPTS + " AS n FROM praxis.issue_ledger",
                              COUNTED)[0]["n"] == attempts
        assert intake.retry_spent(current) is (attempts == 2)
    claim = ledger.claim(60)
    assert claim is not None and claim.failures == tuple(h["reason"] for h in history + [failure] * 2
                                                       if h["stage"] == "needs_fix"
                                                       and h.get("reason_code") not in UNCOUNTED_CODES)


@pytest.mark.parametrize("stop_code", RELABEL_STOPS)
@pytest.mark.parametrize("marker", [None, "an older stop"])
def test_a_stop_whose_label_was_never_taken_off_is_not_readmitted(
    config: intake.Config, ledger: Ledger, stop_code: str, marker: str | None,
) -> None:
    issue = ready()
    run(config, ledger, listing(issue))
    stop_for_review(ledger)
    history = ledger.get("tracker", 1)["history"]
    history[-1].update(reason=stop_code, reason_code=stop_code)
    fail(ledger, 1, stop_code, history)
    ledger.execute("UPDATE praxis.issue_ledger SET stop_unlabelled=%s WHERE repo='tracker' AND issue=1",
                   (marker,))
    candidate = row(config, issue)
    assert isinstance(candidate, Issue)
    assert ledger.admit(candidate) == ""
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"
    # Neither a stale acknowledgement nor another engine may authorize a removal marker.
    ledger.noticed("tracker", 1, "a superseded notice", unlabelled=True)
    assert ledger.get("tracker", 1)["stop_unlabelled"] == marker
    ledger.execute("UPDATE praxis.issue_ledger SET engine='other' WHERE repo='tracker' AND issue=1")
    ledger.noticed("tracker", 1, history[-1]["at"], unlabelled=True)
    assert ledger.get("tracker", 1)["stop_unlabelled"] == marker


def test_a_failed_label_removal_is_retried_and_does_not_readmit(
    config: intake.Config, ledger: Ledger, monkeypatch: pytest.MonkeyPatch,
) -> None:
    issue = ready()
    deleted: list[str] = []
    transport, posted = tracker(issue, deleted=deleted)
    run(config, ledger, transport)
    stop_for_review(ledger)
    logs: list[tuple[object, ...]] = []

    def record_log(*args: object) -> None:
        logs.append(args)

    monkeypatch.setattr(intake, "log", record_log)

    def failing(method: str, path: str, data: dict[str, Any] | None) -> object:
        if method == "DELETE":
            raise github.GitHubError("unavailable", status=503)
        return transport(method, path, data)

    for _ in range(2):
        counts = run(config, ledger, failing)
        assert counts[intake.STOP_NOTICE_FAILED] == 1
        stopped = ledger.get("tracker", 1)
        assert stopped["stage"] == "needs_fix"
        assert stopped["stop_notice"] is stopped["stop_unlabelled"] is None
    assert len(posted) == 1 and issue["labels"] == [{"name": READY_LABEL}]
    assert logs == [("tracker#1", "stop_unlabel", "retry:GitHubError", "praxis-intake")] * 2
    assert intake.STOP_NOTICE_FAILED not in run(config, ledger, transport)
    assert len(deleted) == len(posted) == 1 and issue["labels"] == []
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"
    issue["labels"].append({"name": READY_LABEL})
    assert run(config, ledger, transport)["readmitted after relabel"] == 1


@pytest.mark.parametrize("guard", ["engine", "holder", "lease_until", "replacement", "reason_code"])
def test_a_matching_removal_marker_preserves_admission_guards(
    config: intake.Config, ledger: Ledger, guard: str,
) -> None:
    run(config, ledger, listing(ready()))
    stop_for_review(ledger)
    history = ledger.get("tracker", 1)["history"]
    ledger.noticed("tracker", 1, history[-1]["at"], unlabelled=True)
    if guard == "reason_code":
        history[-1]["reason_code"] = "draft_failed"
        ledger.execute("UPDATE praxis.issue_ledger SET history=%s::jsonb", (json.dumps(history),))
    else:
        values = {"engine": "other", "holder": "worker", "lease_until": NOW, "replacement": "a" * 64}
        ledger.execute(f"UPDATE praxis.issue_ledger SET {guard}=%s", (values[guard],))
    candidate = row(config, ready())
    assert isinstance(candidate, Issue)
    assert ledger.admit(candidate) == ""
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"


def test_the_withdrawn_stop_notice_does_not_ask_for_a_relabel(config: intake.Config, ledger: Ledger) -> None:
    issue = ready(body=BODY.replace("- `pytest -q`", ""))
    deleted: list[str] = []
    transport, posted = tracker(issue, deleted=deleted)
    run(config, ledger, transport)
    assert len(posted) == 1 and intake.STOP_ACTION["withdrawn"] in posted[0]
    assert "label" not in posted[0] and deleted == []
    assert issue["labels"] == [{"name": READY_LABEL}]
    issue["body"] = BODY
    assert run(config, ledger, transport)["admitted"] == 1
    assert ledger.get("tracker", 1)["stage"] == "ready"


def test_a_missing_file_stop_tells_the_issue_to_mark_a_new_file_create(
    config: intake.Config, ledger: Ledger,
) -> None:
    """A listed file absent at the base is usually a new file missing its `(create)` mark, so the
    withdrawn notice names it and says to mark it; any other withdrawn code keeps today's text."""
    issue = ready(body=BODY.replace("src/app.py", "src/absent.py"))
    transport, posted = tracker(issue)
    run(config, ledger, transport)
    assert len(posted) == 1
    assert "`src/absent.py`" in posted[0] and "`(create)`" in posted[0]
    assert intake.STOP_ACTION["withdrawn"] in posted[0]
    other = ready(2, body=BODY.replace("- `pytest -q`", ""))
    other_transport, other_posted = tracker(other)
    run(config, ledger, other_transport)
    assert len(other_posted) == 1 and "`issue_checks_missing`" in other_posted[0]
    assert "(create)" not in other_posted[0]


def expire_lease(ledger: Ledger, *, intent: bool = False) -> None:
    """Claim item 1 and let its lease lapse, as a restart orphans it; `intent`: mid-landing, with its
    landing intent recorded (`Ledger.intend_landing`)."""
    claim = ledger.claim(60)
    assert claim is not None and claim.issue == 1
    if intent:
        ledger.execute("""UPDATE praxis.issue_ledger SET receipt=jsonb_build_object(
            'repo','example/project','branch','praxis/run','target','main','run',claim_token)""")
    ledger.execute("UPDATE praxis.issue_ledger SET lease_until=now()-interval '1 second'")
    assert ledger.recover() == 1


def readmit_by_relabel(config: intake.Config, ledger: Ledger, issue: dict[str, Any],
                       transport: github.Transport) -> dict[str, Any]:
    """A person adds the ready label back: the item is readmitted for a fresh attempt."""
    assert issue["labels"] == []
    assert run(config, ledger, transport).get("readmitted after relabel", 0) == 0
    issue["labels"].append({"name": READY_LABEL})
    counts = run(config, ledger, transport)
    assert counts["readmitted after relabel"] == 1 and counts.get("admitted", 0) == 0
    new = ledger.get("tracker", 1)
    assert new["stage"] == "ready" and new["reason"] == "readmitted after relabel"
    assert new["history"][-1]["relabelled"] is True and new["receipt"] == {}
    assert not intake.retry_spent(new["history"])
    return counts


def test_a_lease_expiry_park_is_announced_and_a_relabel_readmits_it(
    config: intake.Config, ledger: Ledger,
) -> None:
    """2026-12-24: seven items whose leases a restart orphaned sat parked `reconcile` with their
    ready label on and no notice, and removing and re-adding the label changed nothing. The park is
    announced once with its code, its reason and what to check (never a rewrite of the issue), the
    label comes off, and a relabel re-arms it."""
    issue = ready()
    deleted: list[str] = []
    transport, posted = tracker(issue, deleted=deleted)
    run(config, ledger, transport)
    expire_lease(ledger)
    counts = run(config, ledger, transport)
    assert counts[intake.PARKED] == {"tracker#1 reconcile": 1} and counts[intake.STOPPED] == {}
    (comment,) = posted
    assert "`reconcile`" in comment and "lease expired" in comment
    assert "pull request or branch from the run exists" in comment
    assert "Rewrite" not in comment and "rewrite" not in comment.lower()
    assert intake.PARK_RELABEL.format(ready_label=READY_LABEL) in comment
    assert deleted == [f"/repos/{TRACKER}/issues/1/labels/{READY_LABEL}"]
    parked = ledger.get("tracker", 1)
    assert parked["stop_unlabelled"] == parked["stop_notice"] == parked["history"][-1]["at"]
    assert run(config, ledger, transport).get(intake.PARKED) == {} and len(posted) == 1
    readmit_by_relabel(config, ledger, issue, transport)
    assert len(posted) == 1


def test_a_review_unavailable_park_is_announced_and_a_relabel_readmits_it(
    config: intake.Config, ledger: Ledger,
) -> None:
    """2026-12-24: two items parked `review_unavailable` kept their label and got no notice. The
    notice names each reviewer's reason, masked, says nothing about the issue text, and a relabel
    re-arms the item with a fresh review budget."""
    issue = ready()
    transport, posted = tracker(issue)
    run(config, ledger, transport)
    secret = "token=ghp_" + "c3D4" * 8
    reason = "review could not produce a verdict: 3 review steps in a row gave none at " + "a" * 40
    fail(ledger, 1, reason, [{"stage": "needs_fix", "at": "2029-12-31T23:00:00+00:00", "reason": reason,
                              "reason_code": "review_unavailable", "evidence": {
                                  "failed_reviewers": ["gemini: HTTP 503",
                                                       f"claude-api: broke the contract {secret}"],
                                  "invalid_verdicts": {"unreachable": 1}}}])
    counts = run(config, ledger, transport)
    assert counts[intake.PARKED] == {"tracker#1 review_unavailable": 1} and counts[intake.STOPPED] == {}
    (comment,) = posted
    assert "`review_unavailable`" in comment and reason in comment
    assert "- gemini: HTTP 503" in comment and "- claude-api: broke the contract" in comment
    assert "ghp_" not in comment and "[REDACTED]" in comment
    assert "rewrite" not in comment.lower() and intake.PARK_ACTION["review_unavailable"] in comment
    counts = readmit_by_relabel(config, ledger, issue, transport)
    claim = ledger.claim(60)
    assert claim is not None and claim.review_failures == () and len(posted) == 1


@pytest.mark.parametrize("kind", ["landing uncertain", "lease expired mid-landing"])
def test_an_uncertain_landing_is_never_readmitted_by_a_relabel(
    config: intake.Config, ledger: Ledger, kind: str,
) -> None:
    """A landing that may have opened a pull request is settled by branch (`resolve_landings`); a
    readmit could open a second one. It is never announced, its label stays on, and a relabel, or a
    removal marker forged onto it, never readmits it."""
    issue = ready()
    deleted: list[str] = []
    transport, posted = tracker(issue, deleted=deleted)
    run(config, ledger, transport)
    if kind == "landing uncertain":
        reason = "land: CommandFailed" + LANDING_UNCERTAIN
        fail(ledger, 1, reason, [{"stage": "needs_fix", "at": "2029-12-31T23:00:00+00:00",
                                  "reason": reason, "reason_code": "reconcile"}])
    else:
        expire_lease(ledger, intent=True)
    assert stops(ledger) == []
    for _ in range(2):
        counts = run(config, ledger, transport)
        assert counts[intake.PARKED] == {} and counts.get("readmitted after relabel", 0) == 0
    parked = ledger.get("tracker", 1)
    assert parked["stage"] == "needs_fix" and parked["stop_unlabelled"] is None
    assert posted == [] and deleted == [] and issue["labels"] == [{"name": READY_LABEL}]
    issue["labels"] = []
    run(config, ledger, transport)
    issue["labels"] = [{"name": READY_LABEL}]
    assert run(config, ledger, transport).get("readmitted after relabel", 0) == 0
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"


@pytest.mark.parametrize("park_code", MERGE_STATE_PARKS)
def test_a_merge_state_park_is_never_readmitted_by_a_relabel(
    config: intake.Config, ledger: Ledger, park_code: str,
) -> None:
    """A park about a pull request already opened (state unknown) or merged keeps today's behaviour
    and its own alarm: no notice, its label stays on, and neither a relabel nor a forged removal
    marker readmits it, since a fresh attempt could open a second pull request."""
    issue = ready()
    deleted: list[str] = []
    transport, posted = tracker(issue, deleted=deleted)
    run(config, ledger, transport)
    reason = {"merge_unknown": "pull request state unknown: HTTP 502",
              "unapproved_merge": "unapproved_merge: merged with no approval"}[park_code]
    fail(ledger, 1, reason, [{"stage": "needs_fix", "at": "2029-12-31T23:00:00+00:00", "reason": reason,
                              "reason_code": park_code}])
    ledger.execute("""UPDATE praxis.issue_ledger SET pull=7,
        receipt='{"branch":"praxis/run","pull":7}' WHERE repo='tracker' AND issue=1""")
    assert park_code not in RELABEL_STOPS and stops(ledger) == []
    assert run(config, ledger, transport)[intake.PARKED] == {}
    assert posted == [] and deleted == [] and issue["labels"] == [{"name": READY_LABEL}]
    issue["labels"] = []
    run(config, ledger, transport)
    issue["labels"] = [{"name": READY_LABEL}]
    ledger.noticed("tracker", 1, "2029-12-31T23:00:00+00:00", unlabelled=True)
    assert run(config, ledger, transport).get("readmitted after relabel", 0) == 0
    parked = ledger.get("tracker", 1)
    assert parked["stage"] == "needs_fix" and parked["pull"] == 7


def test_every_person_park_has_one_action_that_never_asks_for_a_rewrite() -> None:
    """The parks come from `reasons.REASONS` (one home); each that is not an issue stop has exactly one
    action in its notice, so a new park code cannot be announced with no action or a wrong one."""
    assert set(intake.PARK_ACTION) == set(PERSON_PARKS) - set(ISSUE_STOPS)
    assert set(PERSON_PARKS) <= set(RELABEL_STOPS)
    assert all("rewrite" not in text.lower() for text in intake.PARK_ACTION.values())


def test_a_park_written_before_this_release_is_announced_on_the_first_pass_within_its_window(
    config: intake.Config, ledger: Ledger,
) -> None:
    """A row parked before parks were announced kept its label and has no notice or removal marker:
    the first pass announces it, so a person can re-arm it; one older than STOP_NOTICE_WINDOW is not
    announced."""
    issue = ready()
    transport, posted = tracker(issue)
    run(config, ledger, transport)
    reason = "no_cross_family_reviewer: none for public"
    fail(ledger, 1, reason, [{"stage": "needs_fix", "at": "2029-12-31T23:00:00+00:00", "reason": reason,
                              "reason_code": "no_cross_family_reviewer"}])
    ledger.execute("UPDATE praxis.issue_ledger SET updated_at=now()-interval '2 days'")
    assert run(config, ledger, transport)[intake.PARKED] == {} and posted == []
    ledger.execute("UPDATE praxis.issue_ledger SET updated_at=now()-interval '1 hour'")
    assert run(config, ledger, transport)[intake.PARKED] == {"tracker#1 no_cross_family_reviewer": 1}
    assert len(posted) == 1 and issue["labels"] == []
    readmit_by_relabel(config, ledger, issue, transport)


@pytest.mark.parametrize("status", [404, 403, 500, None])
def test_removing_an_absent_label_is_successful_and_quotes_the_label(status: int | None) -> None:
    def request(method: str, path: str, data: object) -> object:
        assert (method, path, data) == (
            "DELETE", f"/repos/{TRACKER}/issues/1/labels/ready%20%2F%20work", None)
        raise github.GitHubError("failed", status=status)

    if status == 404:
        assert github.unlabel(request, TRACKER, 1, "ready / work") is None
    else:
        with pytest.raises(github.GitHubError):
            github.unlabel(request, TRACKER, 1, "ready / work")


@pytest.mark.parametrize("epochs", [("redesign_issue", "relabelled"), ("relabelled", "redesign_issue")])
def test_review_budgets_use_the_later_redesign_or_relabel_epoch(
    config: intake.Config, ledger: Ledger, epochs: tuple[str, str],
) -> None:
    run(config, ledger, listing(ready()))
    stop_for_review(ledger)
    review = ledger.get("tracker", 1)["history"][-1]
    failure = {"stage": "needs_fix", "reason": "draft failed", "reason_code": "draft_failed"}
    history = [review, {"stage": "ready", epochs[0]: True}, failure, review,
               {"stage": "ready", epochs[1]: True}, review]
    fail(ledger, 1, review["reason"], history)
    rows = ledger.execute("SELECT " + REVIEW_FAILURES + " AS reviews," + DRAFT_ATTEMPTS
                          + " AS attempts FROM praxis.issue_ledger", COUNTED)
    assert rows[0]["reviews"] == [review["evidence"]["review_failure"]]
    assert rows[0]["attempts"] == int(epochs[0] == "relabelled")
    assert reviews_text(history).count("Round ") == 1
    assert not intake.retry_spent(history)
