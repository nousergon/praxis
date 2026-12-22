import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from test_runner_ledger import ledger as ledger

from praxis import github, intake, issue_spec
from praxis.credit_tools import FILE_CAP_BYTES
from praxis.ledger import ENGINE, AdmissionReason, Ledger
from praxis.records import Acceptance, Issue, ProposedIssue, Replacement

TRACKER = "example/tracker"
TARGET = "example/project"
READY_LABEL = "ready-for-work"
NOW = datetime(2030, 1, 1, tzinfo=UTC)
#: A drafter row that takes every item, reviewed or not.
ANY_DRAFTER = {"name": "any", "draft": ["low", "mid", "high"], "visibility": ["public", "private"],
               "decline": []}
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
        claimable=(ANY_DRAFTER,), drafters=(ANY_DRAFTER,),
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


def fail(ledger: Ledger, number: int, reason: str, history: list[dict[str, str]] | None = None) -> None:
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
                     excluded_targets=frozenset({"example/excluded"}))
    issues = [ready(n, BODY.replace("Repo: project", f"Repo: {name}"))
              for n, name in enumerate(("excluded", "unavailable", "unknown"), 1)]
    counts = run(config, ledger, listing(*issues))
    assert counts["Repo excluded: excluded"] == counts["Repo checkout missing: unavailable"] == 1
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
    counts = run(config, ledger, listing(ready(2, BODY, "gate:external")))
    assert counts["withdrawn"] == counts[intake.STALE_NEEDS_FIX] == 1
    assert ledger.get("tracker", 1)["stage"] == "needs_fix"
    assert ledger.get("tracker", 2)["stage"] == "withdrawn"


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
    assert ledger.execute("SELECT issue FROM praxis.issue_ledger") == []
    day = ledger.calendar.day(NOW)
    assert ledger.daily(day)["intake_contract_refusals"] == {code: 2}
    assert ledger.publish_daily(day, package_lines=0, agent_lanes=())[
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
    assert ledger.execute("SELECT issue FROM praxis.issue_ledger") == []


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
