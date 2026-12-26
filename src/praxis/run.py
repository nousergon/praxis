"""A single bounded claim -> draft -> review -> checks -> stage loop."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import combinations
from pathlib import Path
from select import select as select_fds
from typing import Any, Literal, NamedTuple, Protocol, TypeVar, assert_never, cast, get_args

import psycopg2
from nousergon_lib.agent_heartbeat import log
from nousergon_lib.review_policy import review_required
from pydantic import ValidationError

from praxis import app_review, issue_spec, review_request, sandbox
from praxis.budget import unpriced_call_usd
from praxis.github import (
    API,
    ISSUE_GONE,
    GitHubError,
    Transport,
    close_earlier_drafts,
    close_landed,
    comment_once,
    commit_messages,
    http_transport,
    issue_comments,
    notify_withdrawn,
    read_issue,
    read_pull,
    tracker_closed,
    unarmed_open,
)
from praxis.guards import is_dict, is_list
from praxis.issue_spec import OVER_TOOL_CAP_MARK, RED_LINE_MARK, UNCLASSIFIED_MARK
from praxis.ledger import Ledger
from praxis.ledger_base import Claim, LostLease
from praxis.models import Meter, argv, takes, uncapped_until
from praxis.policy import RED_LINE_MARKS, hands_merge, landing_red_lines
from praxis.process import (
    GITHUB_STEPS,
    STDOUT_BYTES,
    STEP_END,
    STEP_GRACE,
    STEP_SECONDS_MAX,
    UNCLASSIFIED_CHILD_FAILURE,
    CommandFailed,
    Refusal,
    RunnerUnavailable,
    child_environment,
    credential_failure,
    failure_summary,
    failure_tail,
    github_outage,
    quoted_reason,
)
from praxis.reasons import (
    CHECKS_REFUSED,
    DONE_UNPROVEN,
    FOUND_DONE,
    LANDING_UNCERTAIN,
    PROPOSAL_REFUSED,
    PROPOSAL_REFUSED_VALID,
    REASONS,
    REFILED,
    REVIEW_EXHAUSTED,
    REVIEW_REFUSED,
    RUNNER_FAILED,
    RUNNER_SPEC_BLOCKED,
    TRACKER_CLOSED_REASON,
    WITHDRAWN,
    ReasonCode,
    code,
)
from praxis.records import (
    COMPLEXITIES,
    FILE_RECEIPT,
    HOST_FAULT_GATE_CODES,
    REJECTED_DRAFT,
    RUN_REPORT,
    SHA,
    VISIBILITIES,
    CanaryReport,
    CycleReport,
    DoneCheck,
    DoneRefusal,
    GateRefusal,
    Issue,
    ProbeReport,
    Refused,
    Replacement,
    ReplacementPolicy,
    ReplacementRefused,
    ReviewStepResult,
    StepFailure,
    pushed_draft,
    validated,
)
from praxis.review_findings import rejected
from praxis.verdict import verdict_refusal

DEFAULT_REVIEW_ROUND_LIMIT = 2

SettledKind = Literal["found_done", "proposal"]
RefusalStep = Literal["draft", "land"]


#: The no-change outcomes a draft step may end with instead of a draft: a found-done claim, or an agent
#: job's split or rewrite proposal. Found-done claims use the deterministic landing gate at the
#: current base; proposals use an opposite-family reviewer. Each names its effectful step.
SETTLED: dict[SettledKind, tuple[str, str]] = {
    "found_done": ("close", "found done"),
    "proposal": ("file", "proposal"),
}
#: What a failed effectful step leaves uncertain, added to its chain-error reason (`reasons.REASONS`).
UNCERTAIN = {"land": LANDING_UNCERTAIN,
             "close": "; closing uncertain; reconcile the issue before retry",
             "file": "; filing uncertain; reconcile the tracker before retry"}
#: A land step opens pull requests, so the adapter must also answer `state`: without it every item
#: would wait at `pending_merge` with no signal. Refused at startup, never left waiting.
NO_STATE_STEP = "land opens pull requests but no state step settles them"
#: A claim pass reads a pending pull request only when no pass read it within this many seconds.
#: Every slot's pass reads them, and serve wakes every eligible slot when work arrives (`host.tick`);
#: without this each woken slot would read every one of them, so GitHub calls grew with the slot
#: count. Below serve's in-flight cadence (`records.Cadence`), so each of its passes still reads
#: each pull request once.
READ_AGAIN_SECONDS = 30


def source_lines(paths: list[Path]) -> int:
    """Non-blank, non-comment lines: the one counter for package_lines."""
    return sum(1 for p in paths if p.is_file() for line in p.read_text().splitlines()
               if line.strip() and not line.lstrip().startswith("#"))


#: How many review steps in a row may give no valid verdict at one head before the item is parked for
#: a person (`review_unavailable`): a backstop against a reviewer that never answers validly, set wide.
REVIEW_FAULT_LIMIT = 3
#: How many review steps in a row at one head may find the host unable to run their reproduction
#: (`records.HOST_FAULT_GATE_CODES`) before the item is parked for a person (`review_unavailable`),
#: never counted. A backstop against an outage that never ends retrying one head forever, set wide:
#: each retry waits out a setup hold (`process.PAUSES`), so it parks only after hours of outage.
HOST_FAULT_LIMIT = 12
#: How long admission passes a model over after its provider refused a call for payment
#: (`credit.PaymentRefused`, at a draft or a review; `Ledger.payment_refused`). A prepaid balance
#: gives no other signal that it was topped up, so the next call after the rest is the probe: a
#: refused call costs nothing, and an item the rest lets through keeps its pushed draft for the
#: review. One with no pushed draft to keep is counted instead (`Runner.review`).
CREDIT_REST = timedelta(hours=1)


class ReviewUnavailable(RunnerUnavailable):
    """No allowed reviewer gave a valid verdict: each was unreachable, failed, broke the findings
    contract or was refuted by its own tests. Nothing judged the draft, so it is never a review
    round (2026-12-24: a round with no verdict was counted, and an item could exhaust its review rounds on
    invalid verdicts alone): the item goes back to ready uncounted, as for any runner fault, with
    each reviewer's reason, the count of calls that yielded no verdict by reason code
    (`invalid_verdicts`) and the findings their tests refuted (`refuted`). `retry` is what its next
    claim reads (`Ledger.unclaim`): the pushed draft, reviewed again without a new draft
    (`Runner.carry`), and how many review steps in a row gave no valid verdict at that head."""

    retry: dict[str, Any]

    def __init__(self, failures: list[str], invalid_verdicts: dict[str, int],
                 refuted: list[dict[str, Any]] | None = None) -> None:
        nodes = sorted({str(finding.get("reproduce")) for finding in refuted or []})
        super().__init__("no reviewer gave a valid verdict"
                         + (f"; refuted {', '.join(nodes)}" if nodes else ""))
        self.failures = failures
        self.invalid_verdicts = invalid_verdicts
        self.refuted = refuted or []


class ReviewCreditClosed(ReviewUnavailable):
    """Every reviewer asked was refused for payment (`credit_closed`): those reviewer lanes' budget
    stop, the same as a draft's closed credit (`Runner.budget_stop`), never a review fault. The
    pushed draft is kept for its review (`retry`), with the fault counts it already had."""


class Adapters(Protocol):
    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]: ...


Step = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class LandingRoute:
    """Operator hooks for a route that still needs its own landing and state steps."""

    policy: Callable[[dict[str, Any]], Mapping[str, object]]
    land: Step
    state: Step


@dataclass(frozen=True)
class LandingCallbacks:
    """Credential and route callbacks supplied by the runner's operator."""

    github_token: Callable[[str, dict[str, Any]], str]
    tracker_repo: str
    tracker_transport: Transport
    routes: Mapping[str, LandingRoute] = field(default_factory=dict[str, LandingRoute])
    #: A push-mode transport for a target repository: the follow-ups on its pull requests
    #: (`Runner.follow_up`). None leaves them due, logged, never done with another identity.
    repo_transport: Callable[[str], Transport] | None = None


#: Leads the uncounted hold of a claim whose tracker issue could not be read (`Runner.claim`).
ISSUE_UNREAD = "setup failed before a model call: claim: issue state unreadable: "


def follow_up(callbacks: LandingCallbacks, row: dict[str, Any]) -> bool:
    """Do the GitHub follow-up a settled pull request's row owes (`Ledger.follow_ups`): a landed
    item's earlier open drafts closed (`github.close_earlier_drafts`), or the open pull request of a
    row withdrawn `tracker_closed` commented once (`github.notify_withdrawn`). True once done; False
    leaves it due, so the next pass retries it. The row's outcome never depends on it."""
    receipt = row["receipt"] if is_dict(row["receipt"]) else {}
    repo, pull = str(receipt.get("repo") or row["repo"]), int(row["pull"])
    if callbacks.repo_transport is None:
        log(f"{repo}#{pull}", "follow_up", "retry:no_repo_transport", "praxis-tracker")
        return False
    transport = callbacks.repo_transport(repo)
    if row["stage"] == "landed":
        return close_earlier_drafts(transport, repo=repo, pull=pull, item_tracker=str(row["repo"]),
                                    issue=int(row["issue"]))
    return notify_withdrawn(transport, repo=repo, pull=pull,
                            reason=str(row["reason"]).removeprefix(TRACKER_CLOSED_REASON))


class ClaimHeld(Exception):
    """A claim's tracker issue could not be read: the item went back uncounted and the lane holds."""


def no_reader(why: str) -> Callable[[int], dict[str, Any]]:
    """A tracker reader that cannot read: every claim through it is held uncounted, naming `why`
    (`Runner.admitted`). Never a reader that answers ready."""
    def refuse(_number: int) -> dict[str, Any]:
        raise Refusal(f"no tracker reader: {why}")
    return refuse


@dataclass(frozen=True)
class Admission:
    """What every claim re-checks before its item may be drafted (2026-12-22: in two minutes, nine
    drafts of long-closed issues from stale ready rows, seven of them for a repository with no
    landing route). `routable` are the repositories an item may be drafted for (`issue_spec.draft_route`),
    None where the operator's own commands land; `read_issue` reads the configured tracker's issue.
    Every runner has one (`Runner`, `runner`): one that cannot read (`no_reader`) holds every claim,
    so no runner claims an issue it has not read."""

    tracker: str
    ready_label: str
    routable: frozenset[str] | None
    read_issue: Callable[[int], dict[str, Any]]

    def __post_init__(self) -> None:
        if not self.ready_label.strip():
            raise ValueError("an admission needs the ready label intake admits by")

    def refusal(self, number: int, target: str) -> tuple[issue_spec.ClaimRefusal, str] | None:
        """Why the item of tracker issue `number`, targeting `target`, may not be drafted, or None:
        no landing route for its target, else its issue as `issue_spec.claim_refusal` reads it. A
        tracker that answers the issue is gone is a refusal; any other failed read raises, and
        unknown is never claimable. The claim (`Runner.admitted`) and the operator's report
        (`host.unclaimable`) both decide by it."""
        if self.routable is not None and target not in self.routable:
            return "no_landing_route", target
        try:
            issue = self.read_issue(number)
        except GitHubError as exc:
            if exc.status in ISSUE_GONE:
                return "issue_not_ready", f"HTTP {exc.status}"
            raise
        return issue_spec.claim_refusal(issue, target=target, ready_label=self.ready_label,
                                        repo_org=self.tracker.split("/", 1)[0])


#: The adapter child's structured step line (`agent_heartbeat.log`): exactly these keys.
LOG_KEYS = frozenset({"run_id", "step", "outcome", "source"})


def forward_lines(pending: bytearray) -> None:
    """Write each complete structured step line in `pending` to this process's stderr, as it
    arrives, and drop the complete lines. A child's lines were kept only for a failure's tail, so
    on success its per-step times never reached the journal (2026-12-24: four drafts ran the whole
    step and nobody could say where the time went). Anything else stays in the capture only."""
    *lines, rest = bytes(pending).split(b"\n")
    del pending[:]
    pending.extend(rest[-STDOUT_BYTES:])
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if (is_dict(record) and frozenset(record) == LOG_KEYS
                and all(isinstance(v, str) for v in record.values())):
            print(json.dumps(record), file=sys.stderr, flush=True)


def capture_stderr(proc: subprocess.Popen[bytes], timeout: float) -> bytes:
    """Drain the stderr pipe while retaining only the last MiB, forwarding the child's structured
    step lines (`forward_lines`)."""
    assert proc.stderr is not None
    deadline = time.monotonic() + timeout
    captured = bytearray()
    pending = bytearray()
    clipped = False
    while (remaining := deadline - time.monotonic()) > 0:
        if not select_fds([proc.stderr], [], [], min(remaining, 0.1))[0]:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stderr.fileno(), 64 * 1024)
        if not chunk:
            break
        captured.extend(chunk)
        pending.extend(chunk)
        forward_lines(pending)
        if len(captured) > STDOUT_BYTES:
            del captured[:-STDOUT_BYTES]
            clipped = True
    else:
        raise subprocess.TimeoutExpired(proc.args, timeout)
    _ = proc.wait(timeout=max(0, deadline - time.monotonic()))
    if clipped:
        # Drop the leading partial line before masking, so it cannot expose a split credential.
        return bytes(captured.partition(b"\n")[2])
    return bytes(captured)


class CommandAdapters:
    """JSON stdin/stdout commands supplied by trusted operator configuration.

    Only draft and review may invoke models. Others are deterministic probes/actions.
    Subprocess groups are killed on timeout so a child cannot continue landing.
    """
    def __init__(self, commands: dict[str, list[str]], timeout_seconds: int, *,
                 github_token_env: str | None = None, landing: LandingCallbacks | None = None,
                 draft_grace_seconds: int = 0) -> None:
        required = {"budget", "draft", "review", "check", "land"}
        optional = {"state", "probe", "release", "close", "file"}
        if not required <= set(commands) <= required | optional or not all(map(argv, commands.values())):
            raise ValueError("five step argv command lists, and optionally state, probe, release, close "
                             "and file, are required")
        if not 1 <= timeout_seconds <= STEP_SECONDS_MAX:
            raise ValueError("invalid command timeout")
        if not 0 <= draft_grace_seconds <= STEP_SECONDS_MAX - timeout_seconds:
            raise ValueError("invalid draft grace")
        self.commands = commands
        self.timeout_seconds = timeout_seconds
        #: Seconds the draft step's kill waits past its end, for its gate's permit wait (STEP_GRACE).
        self.draft_grace_seconds = draft_grace_seconds
        self.github_token_env = github_token_env
        self.landing = landing
        self.unclassified_child_failures = 0

    def invoke(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.landing is not None and step in ("land", "state"):
            return self.landing_step(self.landing, step, payload)
        return self.command(step, payload)

    def landing_step(self, callbacks: LandingCallbacks, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        repo = str(payload["repo"])
        route = callbacks.routes.get(repo)
        if step == "land" and route is not None:
            if route.policy(payload)["allowed"] is not True:
                return {"head": payload["head"], "landed": False, "pushed": False,
                        "reason": "route policy no longer permits this draft"}
            return route.land(payload)
        if step != "state" or "pull" not in payload:
            return self.command(step, payload)
        pull = int(payload["pull"])
        answer = self.command(step, payload) if route is None else route.state(payload)
        item = payload.get("item")
        if answer.get("state") == "merged" and item and not close_landed(
                callbacks.tracker_transport, callbacks.tracker_repo,
                repo=repo, pull=pull, item_tracker=str(item["repo"]), issue=int(item["issue"])):
            return {"state": "open"}
        if answer.get("state") == "open" and item and not hands_merge(payload):
            # An open pull request whose tracker issue closed is withdrawn so it frees its files
            # (`Ledger.settle_merges`), only when its recorded receipt shows Praxis never handed it
            # to GitHub's merge (`policy.hands_merge`) and GitHub reports it unmerged, auto-merge
            # off and out of the merge queue (`github.unarmed_open`, a person's arming): one handed
            # or armed will still land, so it keeps waiting to be settled and recorded.
            why = tracker_closed(callbacks.tracker_transport, callbacks.tracker_repo,
                                 item_tracker=str(item["repo"]), issue=int(item["issue"]))
            if why is not None and callbacks.repo_transport is not None and unarmed_open(
                    callbacks.repo_transport(repo), repo=repo, number=pull):
                return {"state": "tracker_closed", "reason": why}
        return answer

    def command(self, step: str, payload: dict[str, Any]) -> dict[str, Any]:
        """The step's result: the child's whole stdout as one JSON object. A child that failed writes
        its `records.StepFailure` there instead (`process.run_step`), which names the failure and
        carries a landing gate's refusal code as `CommandFailed.gate_refusal`; one that wrote no such
        record is an unclassified child failure. Stderr is kept only as a bounded, credential-masked
        tail in that case, for logging. Classification uses stdout alone."""
        # Temporary files bound Python memory; an oversized stdout document is refused whole.
        # The GitHub token reaches only the steps that call GitHub (process.GITHUB_STEPS), never a
        # model step: every other child gets the bare environment.
        extra = (self.github_token_env,) if step in GITHUB_STEPS and self.github_token_env else ()
        env = child_environment(extra)
        # The step's end, set once here: the adapter cuts its children before this kill.
        env[STEP_END] = f"{time.time() + self.timeout_seconds:.3f}"
        grace = self.draft_grace_seconds if step == "draft" else 0
        if grace:
            env[STEP_GRACE] = str(grace)
        if extra and self.landing is not None:
            env[extra[0]] = self.landing.github_token(step, payload)
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as request:
            _ = request.write(json.dumps(payload).encode())
            _ = request.seek(0)
            with subprocess.Popen(self.commands[step], stdin=request, stdout=output,
                                  stderr=subprocess.PIPE, start_new_session=True,
                                  env=env) as proc:
                try:
                    captured = capture_stderr(proc, self.timeout_seconds + grace)
                finally:
                    # Kill the group on a timeout, and reap any descendant left after a clean exit.
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
            size = output.tell()
            if size > STDOUT_BYTES and not proc.returncode:
                raise ValueError(f"stdout over limit: {size} bytes")
            output.seek(0)
            document = output.read(STDOUT_BYTES) if size <= STDOUT_BYTES else b""
            if proc.returncode:
                tail = ""
                try:
                    failure = StepFailure.model_validate_json(document)
                except ValidationError:
                    failure = StepFailure(failure=UNCLASSIFIED_CHILD_FAILURE)
                    tail = failure_tail(captured.decode("utf-8", errors="replace"))
                # A valid record can itself report an exception that run_step could not classify.
                detail = failure.failure
                if detail == UNCLASSIFIED_CHILD_FAILURE:
                    self.unclassified_child_failures += 1
                failed = CommandFailed(Path(self.commands[step][0]).name, proc.returncode, detail,
                                       gate_refusal=failure.gate_refusal, reason_code=failure.reason_code,
                                       credential=failure.credential, stderr_tail=tail,
                                       github=failure.github)
                if failed.stderr_tail:
                    logging.getLogger(__name__).error("%s: %s: %s", step, failed, failed.stderr_tail)
                raise failed
        result = json.loads(document)
        if not is_dict(result):
            raise TypeError("adapter must return a JSON object")
        return result


def chain_error(step: str, exc: BaseException) -> tuple[str, dict[str, Any] | None]:
    """Pure. A claim's chain error as its needs_fix reason and typed evidence. A refused or failed
    credential leads the reason with its code (`reasons.REASONS`) and the helper's reason code, and
    rides as `credential_failure`; the token never reaches either."""
    reason = (f"{step}: {exc}" if isinstance(exc, (CommandFailed, ReviewUnavailable))
              else f"{step}: {type(exc).__name__}")
    evidence: dict[str, Any] = {}
    if (credential := credential_failure(exc)) is not None:
        reason = f"{step}: {credential.code}: {credential.reason}"
        evidence["credential_failure"] = credential.model_dump()
    reason += UNCERTAIN.get(step, "")
    if isinstance(exc, ReviewUnavailable):
        evidence |= {"invalid_verdicts": exc.invalid_verdicts, "failed_reviewers": exc.failures,
                     **({"refuted": exc.refuted} if exc.refuted else {})}
    elif isinstance(exc, CommandFailed):
        evidence |= {**({"gate_refusal": exc.gate_refusal} if exc.gate_refusal else {}),
                     **({"gate_reason_code": exc.reason_code} if exc.reason_code else {})}
    return reason, evidence or None


def refused_draft(evidence: dict[str, Any], head: str, branch: str) -> dict[str, Any]:
    """Move the step's locations into the one record describing its refused draft."""
    record = validated(REJECTED_DRAFT, {"head": head, "branch": branch,
                                        "locations": evidence.get("locations") or [],
                                        "dropped": evidence.get("dropped") or {}})
    return {**{k: v for k, v in evidence.items() if k not in ("locations", "dropped")},
            "rejected": REJECTED_DRAFT.dump_python(record, mode="json")}


def review_result(result: dict[str, Any], payload: Mapping[str, Any]) -> Refused | None:
    """Validate the adapter's whole result at the requested head, against the acceptance lines the
    step's verdict answers (`issue_spec.reviewed_lines`). The findings rule has one home,
    `records.ReviewVerdict`; this is its second use at a second boundary, not a second check: the
    adapter step is a child process or an operator's command (`CommandAdapters`), so its result is
    untrusted input here whatever the adapter validated. Only what needs the repository (a cited
    path changed or present at the head) is checked in the adapter alone (`GitAdapters.cited`)."""
    try:
        if "invalid_verdict" in result:
            return Refused.model_validate(result["invalid_verdict"])
        answer = ReviewStepResult.model_validate(
            result, context={"head": payload["head"], "proposal": result.get("proposal_checked") is True,
                             "acceptance": len(issue_spec.reviewed_lines(payload))})
    except ValidationError as exc:
        return verdict_refusal(exc)
    del result["reason"]
    result["reviewer_reason"] = answer.reason
    return None


#: How a review step's log line names its verdict (`review_label`).
VERDICT_LABELS: dict[str, str] = {"pass": "pass", "findings": "fail", "unclear": "unclear"}


def review_label(reviewer: str, result: dict[str, Any], refused: Refused | None) -> str:
    """Pure. A review step's log label: the reviewing lane, its verdict (pass, fail, unclear, or
    invalid with the refusal's code), how many findings it gave and how many its tests refuted."""
    findings = result.get("findings")
    count = len(cast(list[object], findings)) if refused is None and isinstance(findings, list) else 0
    verdict = (f"invalid:{refused.code}" if refused is not None
               else VERDICT_LABELS.get(str(result.get("verdict")), "unknown"))
    refuted = f" refuted={len(refused.refuted)}" if refused is not None and refused.refuted else ""
    return f"lane={reviewer} verdict={verdict} findings={count}{refuted}"


def unproven(found: dict[str, Any], base: str, check: dict[str, Any] | None = None) -> DoneRefusal | None:
    """Pure. Why a done claim's evidence does not prove the issue (`records.DoneRefusal`), or None:
    the claim must cite a test, the gate must check a non-empty range ending at the base, and its
    report must list tests among which every cited one ran and passed. Without `check`, only what
    the claim itself decides, so a claim that cannot close spends no gate run. Reads only the
    adapters' typed fields, never prose."""
    cited = found.get("tests")
    if not is_list(cited) or not cited:
        return "no_cited_test"
    if check is None:
        return None
    if check.get("since") != found.get("since") or check.get("head") != base:
        return "range_mismatch"
    try:
        record = DoneCheck.model_validate(check)
    except ValidationError:
        return "check_unreadable"
    if not record.changed:
        return "no_diff"
    tests = record.tests
    if record.selected is None or tests is None:
        return "no_test_report"
    if record.selected < 1:
        return "no_tests_selected"
    passed = all(isinstance(t, str) and tests.get(t) == "passed" for t in cited)
    return None if passed else "cited_test_not_passed"


def found_done_comment(claim: Claim, found: dict[str, Any], check: dict[str, Any], lane: str) -> str:
    """The closing evidence and deterministic gate verdict, without attributing a model review."""
    target = claim.specification.get("target_repo") or claim.repo
    lines = [f"Found already done at `{check['head']}` in {target}. The landing gate passed over "
             f"`{check['since']}..{check['head']}`, the change the evidence names, and ran and passed "
             "each cited test. No reviewer model was called. Closed by Praxis with this evidence.",
             "", "**Drafter's evidence:** " + str(found.get("evidence") or ""), ""]
    for title, key in (("Tests passed", "tests"), ("Locations", "locations"), ("Commits", "commits"),
                       ("Pull requests", "pulls")):
        if found.get(key):
            lines += [f"**{title}:**", *(f"- `{item}`" for item in found[key]), ""]
    lines += ["**Gate verdict:** green (`found_done_gate_green`).", "",
              f"Generated-by: Praxis (drafted by {lane}, checked by the landing gate)"]
    return "\n".join(lines)


def validate_order(names: object, kind: str, models: dict[str, dict[str, Any]]) -> list[str]:
    if not is_list(names) or not names or not all(isinstance(n, str) for n in names):
        raise ValueError(f"invalid {kind} order")
    ordered = [n for n in names if isinstance(n, str)]
    if len(ordered) != len(set(ordered)) or not set(ordered) <= set(models):
        raise ValueError(f"invalid {kind} order")
    return ordered


def eligible_drafters(config: dict[str, Any], now: datetime, models: dict[str, dict[str, Any]]) -> list[str]:
    """Every model the configuration lets draft beyond tonight: the standing `draft` list, which a
    dated override never removes for good, then any model the override in force adds. Whether an
    item's last drafter may retry it reads tonight's `draft_order` instead (`Runner.alternates`):
    a lane a `draft_until` omits takes nothing tonight, so the item does not wait for it."""
    return list(dict.fromkeys(validate_order(config.get("draft"), "drafting", models)
                              + draft_order(config, now, models)))


Filter = tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]


def claim_filters(models: Mapping[str, Mapping[str, Any]], drafter: str, reviewers: Sequence[str], *,
                  agent: bool) -> list[Filter]:
    """Pure. The (complexities, jobs, visibilities) filters an agent lane claims agent jobs with
    (`jobs`, at every complexity: they push no draft), only where a reviewer may see them: a job may
    file a split or rewrite, which no waiver lands unreviewed. So `pick` never claims an agent job it
    cannot carry; one no reviewer may see stays queued and counted (`agent_lanes`). Ready items are
    claimed by `drafting_rows`."""
    seen = {name: models[name]["visibility"] for name in models}
    reviewed = tuple(v for v in seen[drafter] if any(v in seen[r] for r in reviewers))
    return [((), COMPLEXITIES, reviewed)] if agent and reviewed else []


#: The complexities the shared review policy lands on checks alone (`review_required`).
REVIEW_FREE: tuple[str, ...] = tuple(level for level in COMPLEXITIES if not review_required(level))
#: Marks whose items are never landed on checks alone, whatever their complexity or a waiver: the
#: marks that are a red line before any diff exists (`policy.RED_LINE_MARKS`, their one home).
NEVER_REVIEW_FREE: tuple[str, ...] = RED_LINE_MARKS


def review_free(complexity: object, marks: Sequence[str] | None, free: Sequence[str]) -> bool:
    """Pure. The one never-review-free rule: an item lands on checks alone only when its complexity is
    in `free` (a worker's waived complexities, `waivable`) and it has no `NEVER_REVIEW_FREE` mark. A
    red line is reviewed by another family at every complexity. `pick`, its adoption claim and
    `chains` decide by it; `drafting_rows` is its claim filter."""
    return complexity in free and set(NEVER_REVIEW_FREE).isdisjoint(marks or ())
#: Marks that bound only a drafter, never a reviewer: a file past the tool loop's read cap limits the
#: drafter's whole-file reads, while a reviewer reads the diff alone (`brief.REVIEW_DIFF_BYTES`).
DRAFT_ONLY_MARKS: tuple[str, ...] = (issue_spec.OVER_TOOL_CAP_MARK,)


def reviews(row: Mapping[str, Any], visibility: str, marks: Sequence[str]) -> bool:
    """Pure. Whether a lane `row` may review an item of this visibility and marks: `models.takes` at
    any complexity, with the marks that bind only a drafter (`DRAFT_ONLY_MARKS`) left out."""
    return takes(row, None, visibility, [m for m in marks if m not in DRAFT_ONLY_MARKS])


def reviewing_rows(models: Mapping[str, Mapping[str, Any]],
                   reviewers: Sequence[str]) -> tuple[dict[str, Any], ...]:
    """Pure. The named reviewers as rows a claim judges by `ledger_sql.lane_takes`: `reviews`, each named
    by its family, which a kept draft's reviewer must not share."""
    return tuple({"name": models[r]["family"], "draft": list(COMPLEXITIES),
                  "visibility": list(models[r]["visibility"]),
                  "decline": [m for m in models[r]["decline"] if m not in DRAFT_ONLY_MARKS]}
                 for r in reviewers)


def drafting_rows(models: Mapping[str, Mapping[str, Any]], names: Sequence[str],
                  reviewers: Sequence[str] | None,
                  rule: tuple[tuple[str, ...], tuple[str, ...]] = (REVIEW_FREE, ()),
                  ) -> tuple[dict[str, Any], ...]:
    """Pure. The rows (`ledger_sql.DRAFTING_ROW`) the named drafters claim ready items with, each judged
    by `ledger_sql.lane_takes`, the one eligibility rule. Without `reviewers`, each drafter's own row:
    what it may draft, review aside. With them, the pairs a claim may carry: the drafter with each
    reviewer of another family, as one row that both take (the visibilities both read, the marks
    either declines), and the complexities it lands on checks alone under `rule` (`waivable`), which
    no item with a `NEVER_REVIEW_FREE` mark is. Static: whether a lane may run now is the caller's.
    One input for claims (their own filters, `others` and `before`) and for intake's refusal of an
    item no lane, or no reviewer, may ever take (`host.intake_config`)."""
    rows: list[dict[str, Any]] = []
    for name in names:
        row = models[name]
        if not row["draft"]:
            continue
        if reviewers is None:
            rows.append({"name": name, "draft": list(row["draft"]), "visibility": list(row["visibility"]),
                         "decline": list(row["decline"])})
            continue
        for reviewer in reviewers:
            other = models[reviewer]
            both = [v for v in row["visibility"] if v in other["visibility"]]
            if other["family"] != row["family"] and both:
                rows.append({"name": name, "draft": list(row["draft"]), "visibility": both,
                             "decline": sorted({*row["decline"], *(m for m in other["decline"]
                                                                   if m not in DRAFT_ONLY_MARKS)})})
        free = [level for level in row["draft"] if level in waivable(rule, name)]
        if free:
            rows.append({"name": name, "draft": free, "visibility": list(row["visibility"]),
                         "decline": sorted({*row["decline"], *NEVER_REVIEW_FREE})})
    return tuple(dict(found) for found in dict.fromkeys(json.dumps(r, sort_keys=True) for r in rows)
                 for found in [json.loads(found)])


class Chains(NamedTuple):
    """Who may take one item: the drafting chain (`drafters`, in the configured drafting order),
    each drafter's reviewing chain (`reviewers`), and whether the item needs a review at all."""
    drafters: list[str]
    reviewers: dict[str, list[str]]
    review_required: bool


def review_chain(models: Mapping[str, Mapping[str, Any]], order: Sequence[str], reviewers: Sequence[str],
                 family: str, marks: Sequence[str], visibility: str) -> list[str]:
    """Pure. The reviewers of a draft by `family` of an item with `marks` and `visibility`, in the order
    they are asked: first each lane whose row names one of the marks in `review_first`, then the
    drafting `order` reversed, then any other configured reviewer; only those of another family that
    read the visibility and decline none of the marks (`reviews`)."""
    first = [r for r in reviewers if set(models[r].get("review_first", ())) & set(marks)]
    walk = dict.fromkeys([*first, *reversed([n for n in order if n in reviewers]), *reviewers])
    return [r for r in walk if models[r]["family"] != family
            and reviews(models[r], visibility, marks)]


def chains(models: Mapping[str, Mapping[str, Any]], order: Sequence[str], reviewers: Sequence[str],
           complexity: str, marks: Sequence[str], visibility: str,
           rule: tuple[tuple[str, ...], tuple[str, ...]] = (REVIEW_FREE, ())) -> Chains:
    """Pure. The drafting and reviewing chains for an item of this complexity, marks and visibility
    under the configured drafting `order` and `reviewers`: every lane that may draft it, in order,
    and for each the reviewers its draft is offered to (`review_chain`). An item needs review unless
    its complexity lands on checks alone under `rule` and it has no `NEVER_REVIEW_FREE` mark. What
    `praxis config check` walks; claims and intake apply the same rule through `drafting_rows`."""
    drafters = [n for n in order if models[n]["draft"] and takes(models[n], complexity, visibility, marks)]
    required = not review_free(complexity, marks, rule[0])
    return Chains(drafters, {n: review_chain(models, order, reviewers, models[n]["family"], marks,
                                             visibility)
                             for n in drafters}, required)


def draft_order(config: dict[str, Any], now: datetime, models: dict[str, dict[str, Any]]) -> list[str]:
    """The drafting order: a dated override until its `until`, then the standing `draft` list."""
    # `draft_until` is {"order": [...], "until": an aware ISO time}, so a one-night order reverts
    # on its own. A malformed override is a configuration error, never a silent standing list.
    from praxis.models import dated
    window = {"draft": {"order": config.get("draft")}, "draft_until": config.get("draft_until")}
    return validate_order(dated(window, "draft", {"order"}, now)["order"], "drafting", models)


def drafted(draft: dict[str, Any], family: str) -> tuple[str, str]:
    """A pushed draft's exact head and isolated branch, from the configured drafting family."""
    head, branch = draft.get("head", ""), draft.get("branch")
    if not isinstance(head, str) or not SHA.fullmatch(head) or draft.get("family") != family:
        raise ValueError("draft requires an exact head from the configured drafting family")
    if not isinstance(branch, str) or not branch or branch in ("main", "stage"):
        raise ValueError("draft requires an isolated branch")
    return head, branch


def waivable(rule: tuple[tuple[str, ...], tuple[str, ...]], drafter: str) -> tuple[str, ...]:
    """Pure. The complexities a waiver (`Runner.waived`) lands on checks alone for this drafter."""
    complexities, drafters = rule
    return COMPLEXITIES if drafter in drafters else complexities


def select(drafters: list[str], reviewers: list[str], refusals: dict[str, str | None],
           models: Mapping[str, Mapping[str, Any]], waived: bool = False) -> list[tuple[str, list[str]]]:
    """Each allowed drafter, in order, with its allowed opposite-family reviewers, in order.
    Under a review waiver a drafter needs no reviewer."""
    pairs: list[tuple[str, list[str]]] = []
    for drafter in drafters:
        if refusals.get(drafter, "not evaluated") is not None or not models[drafter]["draft"]:
            continue
        allowed = [r for r in reviewers if models[r]["family"] != models[drafter]["family"]
                   and refusals.get(r, "not evaluated") is None]
        if allowed or waived:
            pairs.append((drafter, allowed))
    return pairs


#: The marks Praxis itself sets on an item, whose every combination `coverage_gaps` walks.
ITEM_MARKS = (RED_LINE_MARK, UNCLASSIFIED_MARK, OVER_TOOL_CAP_MARK)


def coverage_gaps(models: Mapping[str, Mapping[str, Any]], order: Sequence[str],
                  reviewers: Sequence[str]) -> list[str]:
    """Pure. Every complexity x visibility x set of the marks Praxis sets (`ITEM_MARKS`) whose
    `chains` name no drafter, or that needs review while no drafter in the chain has a reviewer of
    another family (a red line needs one at every complexity). Dated drafter waivers are temporary
    and not counted. The one enumeration `praxis config check` refuses on."""
    gaps: list[str] = []
    sets = [marks for size in range(len(ITEM_MARKS) + 1) for marks in combinations(ITEM_MARKS, size)]
    for complexity in COMPLEXITIES:
        for visibility in VISIBILITIES:
            for marks in sets:
                where = f"{complexity}/{visibility}/{'+'.join(marks) or 'unmarked'}"
                found = chains(models, order, reviewers, complexity, list(marks), visibility)
                if not found.drafters:
                    gaps.append(f"{where}: no drafter may draft it")
                elif found.review_required and not any(found.reviewers.values()):
                    gaps.append(f"{where}: needs review and no other-family reviewer may review it")
    return gaps


def send_beat(destination: str, run_id: str, lane: str, repo: str, issue: int, step: str, status: str,
              started_at: str) -> bool:
    """Write one heartbeat record of a run and log its outcome; whether it was written."""
    from nousergon_lib import agent_heartbeat as heartbeat
    ref = f"{repo}#{issue}"
    outcome = heartbeat.send(heartbeat.record(
        harness="praxis", session_id=run_id, status=status, at=datetime.now(UTC), started_at=started_at,
        agent_type=lane, model=lane, repo=repo, doing=f"{step} {ref}", step=step, ref=ref), destination)
    log(run_id, "heartbeat", outcome, "praxis-" + lane)
    return outcome == "ok"


def publish_ends(ledger: Ledger, destination: str | None, source: str) -> int:
    """The ending record (status `ended`, its step the run's outcome) of every run the ledger ended
    whose ending is unpublished (`Ledger.publish_ends`), whichever path ended it and whichever lane
    ran it: the one writer of every run's ending, called by each slot's pass and terminal step and by
    serve's tick while any is pending (`host.tick`), so a failed write is retried with no slot awake.
    Without a heartbeat destination nothing is written or marked. Telemetry: a database failure is
    logged under `source` and never stops a pass; `run_ends_unpublished` counts what stays."""
    if not destination:
        return 0
    from nousergon_lib import agent_heartbeat as heartbeat

    def send(row: dict[str, Any]) -> bool:
        started = row["started_at"]
        return send_beat(destination, str(row["run_id"]), str(row["lane"]), str(row["repo"]),
                         int(row["issue"]), str(row["outcome"] or "ended"), "ended",
                         heartbeat.iso(started) if isinstance(started, datetime) else "")
    try:
        return ledger.publish_ends(send)
    except psycopg2.Error as exc:
        log("run-ends", "publish", type(exc).__name__, source)
        return 0


class Runner:
    def __init__(self, ledger: Ledger, adapters: Adapters, *, lease_seconds: int,
                 models: dict[str, dict[str, Any]], trace_spool: Path | None = None,
                 gate_runs: Path | None = None,
                 drafters: list[str] | None = None, reviewers: list[str] | None = None,
                 review_waiver: dict[str, Any] | None = None, item: str | None = None,
                 heartbeat: str | None = None,
                 publish: Callable[[dict[str, Any]], tuple[str, str]] | None = None,
                 agents: list[str] | None = None, work_policy: dict[str, Any] | None = None,
                 configured: list[str] | None = None, drafting: list[str] | None = None,
                 review_round_limit: int = DEFAULT_REVIEW_ROUND_LIMIT,
                 draft_slots: Mapping[str, int] | None = None, tracker_key: str | None = None,
                 admission: Admission) -> None:
        if type(review_round_limit) is not int or review_round_limit < 1:
            raise ValueError("review_round_limit must be a positive integer")
        self.review_round_limit = review_round_limit
        self.models, self.item = models, item  # `item`: claim only this repo#issue (a canary)
        self.drafters = validate_order(drafters or list(models)[:1], "drafting", models)
        #: Every model the configuration lets draft (`eligible_drafters`: the standing list, whatever
        #: a dated override omits tonight), before `--lane` narrows this worker to one: the static
        #: set the drafting chain (`ahead`), the review order and the agent lanes read.
        self.configured = validate_order(configured, "drafting", models) if configured else self.drafters
        #: Tonight's drafting order (`draft_order`), before `--lane` narrows this worker to one: the
        #: lanes that may take an item now, whose free slots keep its last drafter from retrying it
        #: (`alternates`). By default every configured drafter.
        self.drafting = validate_order(drafting, "drafting", models) if drafting else self.configured
        #: The lanes that take agent jobs (items stopped `TO_AGENT`) before ready items.
        self.agents: set[str] = set(validate_order(agents, "agent", models)) if agents else set()
        self.reviewers = validate_order(reviewers or list(models), "review", models)
        self.review_waiver = review_waiver or {}
        self.ledger, self.adapters, self.trace_spool = ledger, adapters, trace_spool
        #: The landing gate's run spool (`sandbox.store`): the gate has no database credential.
        self.gate_runs = gate_runs
        #: The gate spool's backlog after the last drain (`sandbox.Backlog`), reported every pass.
        self.gate_backlog: sandbox.Backlog | None = None
        commands = getattr(adapters, "commands", {})
        if isinstance(commands, dict) and "land" in commands and "state" not in commands:
            raise ValueError(NO_STATE_STEP)
        self.lease_seconds = lease_seconds
        self.lane = self.drafters[0]
        #: Each dollar-line model's admitted headroom from the latest refusals; sent with every step.
        self.spend_left: dict[str, float] = {}
        #: When GitHub said to call again after it rate-limited this pass, as epoch seconds, or None.
        self.retry_at: float | None = None
        #: Each dollar-line model's meter and admission time, from which a step holds its headroom.
        self.meters: dict[str, tuple[dict[str, Any], datetime]] = {}
        #: Each spend meter's unpriced-call figure admission used this pass (`budget.unpriced_call_usd`),
        #: recorded with the selection so the page counts those calls the same.
        self.unpriced: dict[str, float] = {}
        #: Each spend meter's call sources admission counted this pass (`line_sources`), recorded
        #: with the selection so the page sums the same receipts.
        self.sources: dict[str, tuple[str, ...]] = {}
        #: Each model's configured draft slots (`runner.slots`), among which its drafts share its line.
        self.draft_slots: Mapping[str, int] = draft_slots or {}
        self.draft_family = models[self.lane]["family"]
        self.review_family = ""
        #: The heartbeat destination from config (nousergon_lib.agent_heartbeat); None writes none.
        self.heartbeat, self.claimed_at = heartbeat, ""
        #: The last claim's terminal reason, printed with its outcome for the host's alarm.
        self.reason = ""
        #: Each ready item's visibility verdict on its exact issue text (`publication.decide`), run
        #: before every claim; None leaves each item at intake's visibility.
        self.publish = publish
        self.work_policy = work_policy
        self.policy_sha: str | None = None
        #: The configured tracker's ledger key (`issue_spec.tracker_key`): only its rows are claimed.
        self.tracker_key = tracker_key
        #: The review list's desk (`review_request.Desk`), or None: this runner answers no request.
        self.requests: review_request.Desk | None = None
        #: The reviewer App's review settings (`app_review.settings_of`), or None: switched off.
        self.review_app: Mapping[str, Any] | None = None
        #: What each claim re-checks before a draft (`admitted`): required, so no runner claims
        #: unread (praxis#184 review: a canary runner built without a tracker reader drafted a closed
        #: issue's row).
        self.admission = admission

    def run_row(self, claim: Claim, step: str, *, terminal: bool = False, reason: str = "",
                reviewer: str = "") -> None:
        """A claim's run row, and its heartbeat: every claim and step writes both, whatever the model.
        A terminal step's heartbeat is its run's ending record, written by the one writer of every
        ending (`publish_ends`). A step of a run the ledger already ended writes neither
        (`Ledger.record_run`), so its ending stays its last record."""
        recorded = self.ledger.record_run(claim, lane=self.lane, step=step, terminal=terminal, reason=reason,
                               reviewer=reviewer, family=self.draft_family,
                               policy_sha=self.policy_sha if step == "review" else None,
                               policy_rule=("tests_alone" if reviewer == "waived" else "required")
                               if step == "review" and self.policy_sha else None)
        if terminal:
            self.publish_ends()
        elif recorded:
            self.beat(claim, step, "working")

    def beat(self, claim: Claim, step: str, status: str) -> None:
        if not self.heartbeat:
            return
        from nousergon_lib import agent_heartbeat as heartbeat
        now = datetime.now(UTC)
        self.claimed_at = self.claimed_at or heartbeat.iso(now)
        send_beat(self.heartbeat, claim.token, self.lane, claim.repo, claim.issue, step, status,
                  self.claimed_at)

    def publish_ends(self) -> int:
        """`publish_ends` from this runner's pass and terminal steps."""
        return publish_ends(self.ledger, self.heartbeat, "praxis-" + self.lane)

    def waived(self, now: datetime) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return the shared review-free complexities and any active dated drafter waivers."""
        free = REVIEW_FREE
        waiver = self.review_waiver
        if not is_dict(waiver) or waiver.get("active") is not True:
            return free, ()
        drafters = waiver.get("drafters")
        until = waiver.get("until")
        if (not is_list(drafters) or not drafters or not isinstance(until, str)
                or not all(isinstance(name, str) and name in self.models for name in drafters)):
            return free, ()
        try:
            stop = datetime.fromisoformat(until)
        except ValueError:
            return free, ()
        if stop.tzinfo is None or now >= stop:
            return free, ()
        return free, tuple(dict.fromkeys(name for name in drafters if isinstance(name, str)))

    def refusals(self, budget: dict[str, Any], now: datetime,
                 names: list[str]) -> dict[str, str | None]:
        """Why each listed model may not run now, or None. Unknown is always a refusal."""
        raw_models = budget.get("models")
        models: dict[str, Any] = raw_models if is_dict(raw_models) else {}
        raw_unavailable = budget.get("unavailable")
        unavailable: dict[str, Any] = raw_unavailable if is_dict(raw_unavailable) else {}
        raw_credit = budget.get("credit")
        credits_map: dict[str, Any] = raw_credit if is_dict(raw_credit) else {}
        result: dict[str, str | None] = {}
        closed = self.ledger.payment_refused(["praxis-" + name for name in names], now - CREDIT_REST)
        for name in names:
            spec = self.models[name]
            meter = models.get(spec["meter_key"])
            if name in unavailable:
                result[name] = f"unavailable: {unavailable[name]}"
                continue
            if (at := closed.get("praxis-" + name)) is not None:
                result[name] = f"credit closed: its provider refused a call for payment at {at}"
                continue
            meter_kind: Meter = spec["meter"]
            match meter_kind:
                case "prepaid":
                    result[name] = None  # The provider refuses at zero (`chat.credit_spent`).
                case "credit":
                    credit = credits_map.get(name)
                    allowed = is_dict(credit) and credit.get("allowed") is True
                    result[name] = None if allowed else "credit admission not confirmed"
                case "pace":
                    if not is_dict(meter) or not meter:
                        result[name] = "no usage meter"
                    else:
                        key = spec["meter_key"]
                        verdict = self.ledger.budget({key: meter}, now)["models"][key]
                        result[name] = None if verdict["allowed"] is True else verdict["reason"]
                case "spend":
                    if not is_dict(meter) or not meter:
                        result[name] = "no spend meter"
                    else:
                        verdict = self.ledger.spend(
                            meter, source="praxis-" + name, daily_usd=spec.get("daily_usd"), now=now,
                            line_sources=self.line_sources(name), uncapped_until=uncapped_until(spec))
                        result[name] = None if verdict["allowed"] is True else verdict["reason"]
                        self.spend_left[name] = verdict["left_usd"] if verdict["allowed"] is True else 0.0
                        self.meters[name] = (meter, now)
                        self.sources[spec["meter_key"]] = self.line_sources(name)
                        if (figure := unpriced_call_usd(meter)) is not None:
                            self.unpriced[spec["meter_key"]] = figure
                case _:
                    assert_never(meter_kind)
        return result

    def line_sources(self, name: str) -> tuple[str, ...]:
        """The call sources of every dollar-line row on `name`'s meter: one period line is spent by
        all of them, however many rows (models) of a family read it."""
        key = self.models[name]["meter_key"]
        return tuple(sorted("praxis-" + other for other, spec in self.models.items()
                            if spec["meter"] == "spend" and spec["meter_key"] == key))

    def hold(self, name: str, step: str, claim: str) -> float:
        """Hold a dollar-line model's headroom for one step of a claim, atomically in the ledger, and
        return the held amount the step may spend: a review holds its one request's bound (the
        meter's `max_call_usd`), a draft its equal share among the model's draft slots (a model with
        no slots entry has one). Worker slots never spend one headroom twice."""
        meter, admitted = self.meters[name]
        want = meter.get("max_call_usd") if step == "review" else None
        verdict = self.ledger.spend(meter, source="praxis-" + name,
                                    daily_usd=self.models[name].get("daily_usd"), now=admitted,
                                    hold=(claim, want if type(want) in (int, float) else None),
                                    share=max(1, self.draft_slots.get(name, 1)) if step == "draft" else 1,
                                    line_sources=self.line_sources(name),
                                    uncapped_until=uncapped_until(self.models[name]))
        return verdict.get("held_usd", 0.0)

    def invoke(self, step: str, payload: dict[str, Any], *, ref: str = "", label: str = "") -> dict[str, Any]:
        """One adapter step and its log line: the step and the item's `repo#issue` (`ref`, else the
        payload's tracker issue), its outcome and the reason code of what it answered or raised (or
        `label`, the item's outcome a release follows), so an operator reads which item failed how
        without the run id (2026-12-22: 80 minutes to find a failure logged by run id alone). A step
        that answered or raised a reason quotes it after the code, on one line (`quoted_reason`):
        only a stop posted it on the issue, so two spec_blocked rounds of one item said only their
        code (2026-12-24)."""
        from nousergon_lib.agent_heartbeat import log

        from praxis.telemetry import drain
        # A claim's draft or review spends only what it held for its own model; nothing else. An
        # adopted pull request's draft step only checks out its head and calls no model: it holds none.
        specification: object = payload.get("specification")
        adopted = step == "draft" and is_dict(specification) and bool(specification.get("adopt"))
        claimed, model = step in ("draft", "review") and not adopted, payload.get("reviewer", self.lane)
        held, left = claimed and model in self.meters, {} if claimed else dict(self.spend_left)
        outcome, why = "error", ""
        if not ref and payload.get("tracker_repo") and payload.get("tracker_issue"):
            ref = f"{payload['tracker_repo']}#{payload['tracker_issue']}"
        try:
            if held:
                left[model] = self.hold(model, step, payload["claim"])
            result = self.adapters.invoke(step, {**payload, "spend_left_usd": left})
        except Exception as exc:
            why = chain_error(step, exc)[0]
            label = code(why)
            raise
        else:
            outcome = "ok"
            if step == "review":
                # The one validation of a review step's answer: an answer that is no verdict rides
                # on as `invalid_verdict`, and the runner asks the next reviewer (`Runner.review`).
                if (refused := review_result(result, payload)) is not None:
                    result = {"invalid_verdict": refused.model_dump()}
                    # Its reason after the code, masked and bounded (2026-12-24: the log said only
                    # `invalid:contract_refused`, and `Refused.detail` was written nowhere an
                    # operator reads).
                    why = failure_tail(refused.detail)
                label = review_label(str(payload.get("reviewer", "")), result, refused)
                return result
            answered = result.get("reason") if is_dict(result) and result.get("pushed") is False else None
            if answered is not None and result.get("unclaim") is True:
                label = "setup_failed" if result.get("setup") else "budget_stop"
            elif isinstance(answered, str) and answered:
                label = code(answered)
            why = answered if isinstance(answered, str) else ""
            return result
        finally:
            if self.trace_spool is not None:
                drain(self.ledger, self.trace_spool, payload.get("run_id"))
            if held:  # Settled: the drained receipts now carry the step's actual cost. Released on failure.
                self.ledger.release(payload["claim"])
            if step == "check":  # The landing gate spooled its run record: store it now.
                self.store_gate_runs()
            said = f"{outcome} {label}".strip()
            said += f": {quoted_reason(' '.join(why.split()))}" if why.strip() else ""
            log(payload.get("run_id", "admission"), f"{step} {ref}".strip(), said, "praxis-" + self.lane)

    def waived_review(self, claim: Claim, head: str) -> dict[str, Any]:
        """Record the active policy's waiver at the exact head, without claiming a review pass."""
        self.step, self.review_family = "review", ""
        self.run_row(claim, "review", reviewer="waived")
        return {"head": head, "review": "waived", "family": "", "verdict": "waived",
                "reviewer": "waived", "reason": "review waived by the active policy",
                "complexity": claim.specification["complexity"], "drafter": self.lane}

    def review(self, claim: Claim, payload: dict[str, Any], reviewers: list[str], *,
               ask: Callable[[dict[str, Any], str], dict[str, Any]] | None = None) -> dict[str, Any]:
        """The first listed reviewer that answers. A failed call (a usage refusal, an outage), or a
        verdict its own named tests refuted, moves to the next allowed opposite-family reviewer at the
        same head, using no review round; a verdict is never re-asked. Refuted findings ride on, whole,
        as `refuted`. A reproduction the gate's sandbox could not run stops the walk: the item is held
        uncounted like any step with no valid verdict, never judged on an unchecked finding; one that
        could not run for the host's or the network's fault (`records.HOST_FAULT_GATE_CODES`) adds
        nothing to the REVIEW_FAULT_LIMIT count; it counts toward HOST_FAULT_LIMIT instead. `ask`
        replaces the held claim's step (`call`) for a review request, which no item row holds."""
        step = ask or partial(self.call, claim, "review")
        failures: list[str] = []
        invalid: dict[str, int] = {}
        refuted: list[dict[str, Any]] = []
        host_fault = False
        closed = 0  # Reviewers refused for payment: their lanes' budget stop, never a fault.
        for reviewer in reviewers:
            self.review_family = self.models[reviewer]["family"]
            started = time.monotonic()
            try:
                review = step({**payload, "reviewer": reviewer}, reviewer)
            except LostLease:
                raise
            except (RuntimeError, ValueError, TypeError, OSError, subprocess.TimeoutExpired) as exc:
                failures.append(f"{reviewer}: " + (str(exc) if isinstance(exc, CommandFailed)
                                                   else type(exc).__name__))
            else:
                if "invalid_verdict" in review:  # Validated once, by `invoke`.
                    refused = Refused.model_validate(review["invalid_verdict"])
                    # No verdict to keep (`adapters.GitAdapters.ask`, the one place each is decided,
                    # or the command adapter contract): the next reviewer is asked, and the
                    # refusal is counted by its code.
                    failures.append(f"{reviewer}: {refused.code}: {refused.detail}")
                    if refused.code == "credit_closed":
                        closed += 1
                        continue
                    invalid[refused.code] = invalid.get(refused.code, 0) + 1
                    refuted += [finding.model_dump(mode="json", exclude_none=True)
                                for finding in refused.refuted]
                    if refused.code == "reproduction_could_not_run":
                        # A sandbox that cannot check findings cannot check the next reviewer's
                        # either: hold now, through the same retry record and fault count (PR #199
                        # review: a bare runner fault dropped both and re-drafted every claim). A
                        # host or network fault (the package index unreachable) is no reviewer's: it
                        # never adds to the fault count, only to the wider HOST_FAULT_LIMIT one.
                        host_fault = refused.gate_reason_code in HOST_FAULT_GATE_CODES
                        break
                    continue
                review.update(seconds=time.monotonic() - started, reviewer=reviewer,
                              failed_reviewers=failures, **({"invalid_verdicts": invalid} if invalid else {}),
                              **({"refuted": refuted} if refuted else {}))
                return review
        # No valid verdict: never a round. The claim boundary holds the item uncounted to review this
        # head again, or parks it once REVIEW_FAULT_LIMIT steps in a row gave none, or HOST_FAULT_LIMIT
        # in a row found the host unable to reproduce.
        head, prior = payload.get("head"), claim.review_retry or {}
        was_pushed = bool(payload.get("branch")) and head != payload.get("base")
        # With no pushed draft to keep (an agent job, an issue found done) each uncounted stop would buy
        # a new one, without end: that step counts.
        budget = was_pushed and bool(closed) and closed == len(failures)
        unavailable = (ReviewCreditClosed if budget else ReviewUnavailable)(failures, invalid, refuted)
        pushed = pushed_draft(payload) | {"family": self.draft_family} if was_pushed else {}
        def prior_count(key: str) -> int:
            value = prior.get(key) if prior.get("head") == head else 0
            return value if type(value) is int else 0
        unavailable.retry = {"head": head, **pushed,
                             "faults": prior_count("faults") + (0 if host_fault or budget else 1),
                             "host_faults": prior_count("host_faults") + (1 if host_fault else 0)}
        raise unavailable

    def budget_stop(self, claim: Claim, reason: str,
                    review_retry: dict[str, Any] | None = None) -> tuple[str, str]:
        """A model's budget closed, at the draft before any call or at the review
        (`ReviewCreditClosed`): nothing about the item. It goes back where it was claimed from
        uncounted, a pushed draft kept for its review (`review_retry`), and the lane stops at its
        budget; admission passes a model its provider refused for payment over for CREDIT_REST."""
        self.ledger.unclaim(claim, reason=reason, review_retry=review_retry)
        return "budget_stop", reason

    def call(self, claim: Claim, step: str, payload: dict[str, Any], reviewer: str = "") -> dict[str, Any]:
        """One step of a held claim: its run row, the lease check, then the adapter."""
        self.step = step
        self.run_row(claim, step, reviewer=reviewer)
        self.ledger.assert_owned(claim)
        return self.invoke(step, payload)

    def refused(self, claim: Claim, step: RefusalStep, result: dict[str, Any]) -> str:
        """A step that refused before pushing anything is a certain needs_fix, not a chain error:
        a draft the drafting rules turned down, or a landing that stage moved under. Its reason."""
        why = result.get("reason") or None
        match step:
            case "draft":
                done = "drafted"
            case "land":
                done = "landed"
            case _:
                assert_never(step)
        if result.get("pushed") is not False or result.get(done) is not False or not isinstance(why, str):
            return ""
        # A refusal that already leads with a reason code (an item-level outcome) is recorded as it
        # stands, so the ledger routes it by that code; any other is a draft refusal.
        coded = any(why.startswith(name + ": ") for name in REASONS)
        return self.fail(claim, result, reason=why if coded else f"{step} refused before push: {why}")

    def fail(self, claim: Claim, evidence: dict[str, Any], *, reason: str,
             job_failure: bool = True) -> str:
        """A certain needs_fix with its reason and evidence; returns the reason, led by
        `PROPOSAL_REFUSED_VALID` when it refuses a contract-valid proposal."""
        reason = self.settled_reason(reason, evidence)
        # A refused draft's record is written only by `refuse`: no other evidence may carry one.
        evidence = {k: v for k, v in evidence.items() if k != "rejected"}
        self.ledger.advance(claim, "needs_fix", reason=reason, evidence=evidence,
                            job_failure=job_failure)
        return reason

    def refuse_review(self, claim: Claim, evidence: dict[str, Any],
                      reason: str, reason_code: ReasonCode, *, failed: bool = True) -> str:
        """Record one failed review step; once its budget is spent the item stops for a person
        (`REVIEW_EXHAUSTED`, an issue stop): its tracker notice carries the rounds' findings
        (`intake.stop_comment`), and only a relabel starts a fresh review budget."""
        if failed:
            evidence["review_failure"] = {key: evidence.pop(key) for key in
                                          ("verdict", "reviewer_reason", "findings", "failed_reviewers")
                                          if key in evidence}
        if len(claim.review_failures) + failed >= self.review_round_limit:
            reason_code = REVIEW_EXHAUSTED
            reason = f"{REVIEW_EXHAUSTED}: {reason}"
        self.ledger.advance(claim, "needs_fix", reason=reason, reason_code=reason_code, evidence=evidence)
        return reason

    @staticmethod
    def settled_reason(reason: str, evidence: dict[str, Any]) -> str:
        """Pure. `reason`, led by `PROPOSAL_REFUSED_VALID` when `evidence` is a review of a proposal
        (``evidence["proposal_checked"]``, which the adapter sets only after ``proposal_issue``
        accepted the proposal, so every such refusal is a reviewer's second opinion of a valid
        proposal, whichever part of the rubric it cites). The reason then names the review as the
        cause, and a reviewer that dismissed a valid proposal becomes traceable on its own. A refusal
        the review did not decide (the file or close command) keeps its own reason."""
        if (evidence.get("proposal_checked") is True and reason.startswith(PROPOSAL_REFUSED)
                and not reason.startswith(PROPOSAL_REFUSED_VALID)):
            return PROPOSAL_REFUSED_VALID + reason[len(PROPOSAL_REFUSED):].lstrip(": ")
        return reason

    def store_gate_runs(self) -> None:
        """Store the landing gate's spooled run records (`sandbox.store`, which logs each file it
        quarantines) and keep the spool's backlog for the pass's report. Telemetry: a storage
        failure is logged and the file stays for the next drain; it never stops the claim."""
        if self.gate_runs is None:
            return
        try:
            stored = sandbox.store(self.ledger, self.gate_runs, source="praxis-" + self.lane)
            self.gate_backlog = stored.backlog
        except (psycopg2.Error, OSError) as exc:
            log("gate-runs", "store", type(exc).__name__, "praxis-" + self.lane)
            self.gate_backlog = sandbox.backlog(self.gate_runs, time.time())

    def pick(self) -> tuple[Claim, list[str], bool] | str:
        """Claim the first ready item for the first allowed drafter with an allowed reviewer (or, under
        a review waiver, an item it may land unreviewed), and record that pairing with every refusal and
        whether the item's review is waived; or the idle or budget_stop outcome."""
        if self.trace_spool is not None:
            from praxis.telemetry import drain
            drain(self.ledger, self.trace_spool)
        self.store_gate_runs()
        self.ledger.recover()
        # A slot that died while serve lived (killed, out of memory) left its claim held: released
        # now by the next pass of any slot, never at its lease's end.
        self.ledger.release_orphans()
        if unended := self.ledger.end_unheld_runs():
            log("run-ends", "unended", ", ".join(unended[:10]), "praxis-" + self.lane)
        self.publish_ends()
        rule = self.waived(datetime.now(UTC))
        self.record_policy(rule)
        names = list(dict.fromkeys(self.drafters + self.reviewers
                                   + [n for d in self.drafters for n in self.ahead(d)]))
        budget = self.adapters.invoke("budget", {"lane": self.lane, "models": names})
        now = datetime.now(UTC)
        refusals = self.refusals(budget, now, names)
        selection: dict[str, Any] = {"at": now.isoformat(), "drafters": self.drafters,
                                     "reviewers": self.reviewers, "refusals": refusals,
                                     "review_waived": {"complexities": list(rule[0]),
                                                       "drafters": list(rule[1])},
                                     "no_draft_adapter": [d for d in self.drafters
                                                          if not self.models[d]["draft"]]}
        pairs = select(self.drafters, self.reviewers, refusals, self.models, any(rule))
        seen = {name: self.models[name]["visibility"] for name in self.models}
        if self.publish is not None and pairs:
            selection["published"] = self.ledger.publish(self.publish)
        eligible = [r for r in self.reviewers if refusals.get(r, "not evaluated") is None]
        families = {v: [self.models[r]["family"] for r in eligible if v in seen[r]]
                    for v in ("public", "private")}
        if (eligible or rule[0]) and (adopted := self.admitted(partial(
                self.ledger.claim, self.lease_seconds, tracker_key=self.tracker_key, lane=self.lane,
                item=self.item, adopt_reviewers=families,
                adopt_review_free=rule[0],
                author_families=tuple(sorted({model["family"] for model in self.models.values()}))))):
            family = adopted.specification["adopt"]["author_family"]
            self.draft_family = family
            reviewers = [r for r in eligible if adopted.visibility in seen[r]
                         and self.models[r]["family"] != family]
            waived = review_free(adopted.specification.get("complexity"),
                                 adopted.specification.get("marks"), rule[0])
            selection.update(result="claimed", author_family=family, reviewers_for_item=reviewers,
                             waived=waived, item=f"{adopted.repo}#{adopted.issue}")
            self.record_claimed(now, selection, self.lane)
            self.claimed_at = ""
            self.beat(adopted, "claimed", "working")
            return adopted, reviewers, waived
        # A retry goes to a model other than its last drafter; only when no allowed lane can claim
        # anything that way does a lane retry its own failure, and then only an item no other lane in
        # tonight's order that may draft it has a free slot for (2026-12-15: three high items, which
        # one lane alone drafts, sat ready for 3 days; 2026-12-26: five retries queued behind one
        # busy slot while three idled).
        for drafter, reviewers, same_drafter in [(d, r, same) for same in (False, True) for d, r in pairs]:
            declined: tuple[str, ...] = tuple(self.models[drafter]["decline"])
            passed = self.passed(drafter, refusals)
            before = self.chain_ahead(drafter, passed)
            # Agent jobs first, then ready items by each row the drafter may claim with now.
            filters: list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = [
                *[(*found, declined) for found in self.claim_filters(drafter, reviewers)],
                *[(tuple(row["draft"]), (), tuple(row["visibility"]), tuple(row["decline"]))
                  for row in drafting_rows(self.models, [drafter], reviewers, rule)]]
            claim = next((c for complexities, lane_jobs, visibilities, marks in filters
                          if (c := self.admitted(partial(
                              self.ledger.claim, self.lease_seconds, tracker_key=self.tracker_key,
                              complexities=complexities, lane=drafter, visibilities=visibilities,
                              item=self.item, jobs=lane_jobs, declined=marks,
                              others=self.alternates(drafter), retry_own=same_drafter,
                              slots=self.lane_slots(), before=before,
                              passed=passed,
                              open_reviewers=reviewing_rows(self.models, eligible))))
                          is not None), None)
            if claim is not None:
                selection["last_drafter_retry"] = claim.last_drafter_retry
                break
        else:
            paired = any(reviewers for _, reviewers in pairs)
            selection["result"] = "idle" if paired else "wait: no allowed drafter with an allowed reviewer"
            self.ledger.record_selection(now, selection, self.unpriced, self.sources)
            self.explain_idle(now, pairs, refusals, rule, eligible)
            return "idle" if paired else "budget_stop"
        idle_lane = self.lane
        marks = list(claim.specification.get("marks") or [])
        # The draft is this lane's, or the one the item keeps for its review, which another family may
        # have written: then this lane's own model may be its reviewer.
        kept = claim.review_retry or {}
        family = (str(kept.get("family")) if kept.get("branch") and not claim.job
                  else self.models[drafter]["family"])
        reviewers = [r for r in review_chain(self.models, self.configured, self.reviewers, family, marks,
                                             claim.visibility) if r in eligible]
        waiver = review_free(claim.specification.get("complexity"), marks,
                             self.lands_unreviewed(rule, drafter, job=claim.job))
        self.lane, self.draft_family = drafter, self.models[drafter]["family"]
        selection.update(result="claimed", drafter=drafter, reviewers_for_item=reviewers, waived=waiver,
                         item=f"{claim.repo}#{claim.issue}")
        self.record_claimed(now, selection, idle_lane)
        self.claimed_at = ""
        self.beat(claim, "claimed", "working")
        return claim, reviewers, waiver

    def chain_ahead(self, drafter: str, passed: Mapping[str, str]) -> tuple[dict[str, Any], ...]:
        """The static rows of the lanes ahead of `drafter` that may take work now (`Ledger.claim`'s
        `before`). A canary's one pinned item is the operator's choice of lane, so it walks no chain."""
        return () if self.item else drafting_rows(
            self.models, [n for n in self.ahead(drafter) if n not in passed], self.reviewers)

    def record_claimed(self, now: datetime, selection: dict[str, Any], lane: str) -> None:
        """A pass that claimed: its selection, and the drop of `lane`'s kept idle account
        (`Ledger.record_unclaimable`), the one home of both for every claim path."""
        self.ledger.record_selection(now, selection, self.unpriced, self.sources)
        self.ledger.record_unclaimable(now, lane, None)

    def explain_idle(self, now: datetime, pairs: list[tuple[str, list[str]]],
                     refusals: Mapping[str, str | None], rule: tuple[tuple[str, ...], tuple[str, ...]],
                     eligible: list[str]) -> None:
        """After a pass that claimed nothing: the unleased ready rows counted, per drafter it tried, by
        the first claim rule that kept it from each (`Ledger.unclaimable_reasons`, with the arguments of
        its last claim, `retry_own` included), kept for the stall alert (`Ledger.record_unclaimable`)
        and logged as one line when the counts changed since this lane's last account. With no ready
        row there is nothing to explain."""
        found = {drafter: self.ledger.unclaimable_reasons(
            lane=drafter, rows=drafting_rows(self.models, [drafter], reviewers, rule),
            others=self.alternates(drafter), retry_own=True, slots=self.lane_slots(),
            before=self.chain_ahead(drafter, self.passed(drafter, refusals)), item=self.item,
            tracker_key=self.tracker_key, open_reviewers=reviewing_rows(self.models, eligible))
            for drafter, reviewers in pairs}
        found = {drafter: reasons for drafter, reasons in found.items() if reasons}
        if self.ledger.record_unclaimable(now, self.lane, found or None):
            log(f"praxis-idle:{self.lane}", "unclaimable", json.dumps(found, sort_keys=True),
                "praxis-" + self.lane)

    def admitted(self, take: Callable[[], Claim | None]) -> Claim | None:
        """The first item `take` (`Ledger.claim` under this runner's tracker key) claims that may be
        drafted now, each claimed item re-checked first
        (`Admission.refusal`): one no lane may draft now (its issue not ready, its target changed or
        unrouted) is retired with its reason code (`Ledger.retire`), never drafted nor counted, and
        the next is claimed. A tracker read that fails puts the item back uncounted and holds the lane
        (`ClaimHeld`), as GitHub's own failures hold every step. An adopted pull request is the
        operator's route, never re-read here, but lands only where an item may be drafted."""
        while (claim := take()) is not None:
            routable = self.admission.routable
            refused: tuple[issue_spec.ClaimRefusal, str] | None = None
            try:
                if "adopt" not in claim.specification:
                    refused = self.admission.refusal(
                        claim.issue, str(claim.specification.get("target_repo") or claim.repo))
                elif routable is not None and claim.repo not in routable:
                    refused = "no_landing_route", claim.repo
            except Exception as exc:  # noqa: BLE001 - unknown is never claimable: an uncounted hold.
                reason = ISSUE_UNREAD + failure_summary(exc)
                outage = github_outage(exc)
                self.retry_at = outage.retry_at if outage is not None else None
                self.ledger.unclaim(claim, reason=reason)
                self.run_row(claim, "setup_hold", terminal=True, reason=reason)
                raise ClaimHeld(reason) from None
            if refused is None:
                return claim
            reason_code, why = refused
            self.ledger.retire(claim, reason_code, why)
            self.run_row(claim, WITHDRAWN, terminal=True, reason=f"{reason_code}: {why}")
            log(claim.token, "claim", f"withdrawn {reason_code} {claim.repo}#{claim.issue}",
                "praxis-" + self.lane)
        return None

    def claim_filters(self, drafter: str, reviewers: list[str]) -> list[Filter]:
        """No I/O. `claim_filters` for this runner's models and agent lanes."""
        return claim_filters(self.models, drafter, reviewers, agent=drafter in self.agents)

    @staticmethod
    def lands_unreviewed(rule: tuple[tuple[str, ...], tuple[str, ...]], drafter: str, *,
                         job: str) -> tuple[str, ...]:
        """Pure. The complexities whose claim by `drafter` lands on checks alone under the waiver
        `rule`: none for an agent job (`Claim.job`), whose split or rewrite no waiver lands
        unreviewed. `pick` records the claim's waiver by it, as `drafting_rows` claims by `waivable`."""
        return () if job else waivable(rule, drafter)

    def agent_lanes(self) -> tuple[dict[str, list[str]], ...]:
        """Every agent-job filter any configured agent lane may ever claim with, for the stranded
        agent-job count (`Ledger.unclaimable_agent_jobs`): `select` and `claim_filters` over every
        configured drafter that is an agent lane and the configured reviewers, with no budget refusal
        since a refusal is transient. A waiver claims no agent job (`claim_filters`), so none applies.
        An agent job counts exactly when no pass of `pick` could claim it: a private job that the
        agent lane sees but no reviewer of another family does counts, whatever the waiver."""
        able: dict[str, str | None] = {name: None for name in self.models}
        return tuple({"jobs": list(jobs), "visibility": list(visibilities),
                      "decline": list(self.models[drafter]["decline"])}
                     for drafter, reviewers in select([d for d in self.configured if d in self.agents],
                                                      self.reviewers, able, self.models)
                     for _, jobs, visibilities in self.claim_filters(drafter, reviewers)
                     if jobs)

    def alternates(self, drafter: str) -> tuple[dict[str, Any], ...]:
        """The claim rows of every other drafter in tonight's order with the configured reviewers
        (`drafting_rows`): when none of them that may claim an item has a free slot
        (`Ledger.claim`'s `slots`), its last drafter may retry it."""
        return drafting_rows(self.models, [name for name in self.drafting if name != drafter],
                             self.reviewers)

    def lane_slots(self) -> dict[str, int] | None:
        """Each lane's configured worker slots (`runner.slots`), which `Ledger.claim` compares with
        the claims each lane holds; None when no slots are configured (a worker outside serve), so
        every alternate counts as free."""
        return dict(self.draft_slots) if self.draft_slots else None

    def ahead(self, drafter: str) -> list[str]:
        """The lanes before `drafter` in the configured drafting order: the drafting chain an item
        walks, from the first lane that may take it, before it reaches this one."""
        return self.configured[:self.configured.index(drafter)] if drafter in self.configured else []

    def passed(self, drafter: str, refusals: Mapping[str, str | None]) -> dict[str, str]:
        """Each lane ahead of `drafter` that cannot take work now, with why: its budget or credit
        stop, or no worker slot configured for it. An item such a lane would draft walks on to the
        next lane in the chain (`Ledger.claim`'s `before`), and the claim records these reasons."""
        found: dict[str, str] = {}
        for name in self.ahead(drafter):
            if (why := refusals.get(name)) is not None:
                found[name] = f"refused: {why}"
            elif self.draft_slots and not self.draft_slots.get(name):
                found[name] = "no draft slot"
        return found

    def record_policy(self, rule: tuple[tuple[str, ...], tuple[str, ...]]) -> None:
        """Snapshot the policy read by this worker, including effective config review waivers.

        Optional cell annotations are archived with the effective rules, never inferred.
        Config-only workers have no policy provenance.
        """
        if self.work_policy is None:
            self.policy_sha = None
            return
        rows = [{"model": name, "complexity": complexity, "visibility": visibility,
                 "may_draft": name in self.work_policy["draft"] and complexity in model["draft"]
                 and visibility in model["visibility"],
                 "review": "tests_alone" if complexity in waivable(rule, name) else "required",
                 "reviewers": [r for r in self.work_policy["review"]
                               if self.models[r]["family"] != model["family"]
                               and visibility in self.models[r]["visibility"]]}
                for name, model in sorted(self.models.items())
                for complexity in COMPLEXITIES for visibility in VISIBILITIES]
        metadata = {(cell["model"], cell["complexity"], cell["visibility"]): cell
                    for cell in self.work_policy.get("metadata", [])}
        for row in rows:
            cell = metadata.get((row["model"], row["complexity"], row["visibility"]), {})
            row.update({key: cell.get(key) for key in ("ruling", "ruled_at", "validator_flag")})
        digest = hashlib.sha256(json.dumps({"policy": self.work_policy, "rows": rows},
                                          sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if digest != self.policy_sha:
            self.ledger.record_policy(digest, rows)
            self.policy_sha = digest

    def carry(self, claim: Claim, reviewers: list[str], waiver: bool) -> tuple[str, str]:
        """Draft, review, check and land one claimed item: (outcome, reason)."""
        payload: dict[str, Any] = {"repo": claim.specification.get("target_repo") or claim.repo,
                                   "tracker_repo": claim.repo, "tracker_issue": claim.issue,
                                   "issue": claim.issue, "claim": claim.token,
                                   "specification": claim.specification, "lane": self.lane,
                                   "run_id": claim.token, "draft_family": self.draft_family,
                                   "failures": list(claim.failures), "job": claim.job,
                                   "rejected": list(claim.rejected),
                                   "runner_faults": list(claim.runner_faults)}
        payload["review_failures"] = list(claim.review_failures)
        if (not claim.job and review_required(claim.specification.get("complexity"))
                and len(claim.review_failures) >= self.review_round_limit):
            return "needs_fix", self.refuse_review(
                claim, {}, "a person decides before another review", REVIEW_EXHAUSTED, failed=False)
        retry = claim.review_retry or {}
        if retry.get("branch") and not claim.job:
            # The last review step gave no valid verdict on this pushed draft: review it again at its
            # head, under its own drafter's family (whose reviewers `pick` chose), with no new draft
            # (`adapters.GitAdapters.resume`).
            payload["review_retry"] = retry
            self.draft_family = str(retry.get("family"))
        started = time.monotonic()
        draft = self.call(claim, "draft", payload)
        draft["seconds"] = time.monotonic() - started
        if draft.get("unclaim") is True and draft.get("pushed") is False:
            # Nothing was sent to a model: the family's budget closed, or Praxis's own setup (fetch,
            # worktree) failed; or the landing gate never started for the draft (gate busy). The item
            # goes back to ready; a setup failure holds the lane, since every claim would fail the
            # same way, and names its step for the operator's alarm.
            reason = str(draft.get("reason") or "credit closed before a call was sent")
            if type(draft.get("retry_at")) in (int, float):
                self.retry_at = float(draft["retry_at"])
            if draft.get("gate_busy") is True:
                # The gate never started (`credit_tools.GateBusy`): uncounted, its work kept.
                self.ledger.unclaim(claim, reason=reason)
                return "gate_busy", reason
            if not draft.get("setup"):
                return self.budget_stop(claim, reason)
            self.ledger.unclaim(claim, reason=reason)
            return "setup_hold", reason
        if (draft.get("pushed") is False and not claim.job and claim.runner_faults and not claim.failures
                and not claim.review_failures and code(str(draft.get("reason") or "")) == "spec_blocked"
                and not any(r.startswith(RUNNER_SPEC_BLOCKED) for r in claim.runner_faults)):
            # The item's only earlier failures were the runner's, so a drafter's spec_blocked answer is
            # read as one more (2026-12-22: three items stopped for a rewrite on a broken box): the item
            # goes back to ready uncounted and the lane holds. Once per item: a second answer stands.
            reason = RUNNER_SPEC_BLOCKED + str(draft["reason"]).removeprefix("spec_blocked: ")
            self.ledger.unclaim(claim, reason=reason)
            return "setup_hold", reason
        for kind in SETTLED:
            if isinstance(draft.get(kind), dict) and draft.get("pushed") is False and (
                    kind == "found_done" or claim.job):
                return self.settle(kind, claim, payload, draft, reviewers)
        if reason := self.refused(claim, "draft", draft):
            return "needs_fix", reason
        if claim.job:
            # An agent job splits, rewrites or closes the issue; it never lands a draft of its own.
            return "needs_fix", self.fail(claim, draft, reason="an agent job may not push a draft")
        head, branch = drafted(draft, self.draft_family)
        # Everything review and landing read of the pushed draft (`records.PUSHED_DRAFT`), among it
        # the listed files it left unchanged with its drafter's reasons, and its review rubric.
        payload.update(pushed_draft(draft), head=head, branch=branch, base=draft.get("base", ""),
                       target=draft.get("target"), gated_tests=draft.get("gated_tests") or [],
                       gated_checks=draft.get("gated_checks") or [])
        self.ledger.advance(claim, "drafted", head=head, evidence=draft)
        # Shared policy or a dated drafter waiver: land on checks alone, recorded as waived, never as
        # a pass. A waiver never reaches a red line: a waived draft's exact range is checked first,
        # and one that crosses a red line (`policy.landing_red_lines`) is reviewed by another
        # family, as at every complexity, before it may land.
        early = self.call(claim, "check", payload) if waiver else None
        if (early is not None and early.get("head") == head and early.get("passed") is True
                and landing_red_lines(claim.specification.get("marks"), early.get("red_lines"))):
            waiver = False
        review = self.waived_review(claim, head) if waiver else self.review(claim, payload, reviewers)
        if (review.get("family") != self.review_family
                or (not waiver and review.get("family") == self.draft_family)
                or review.get("verdict") != ("waived" if waiver else "pass")):
            written = refused_draft(review, head, branch)
            if (adopted := claim.specification.get("adopt")) and review.get("family") == self.review_family:
                # An adopted pull request already stands at this head: its verdict is written there too.
                self.app_review(claim, repo=payload["repo"], pull=int(adopted["pull"]), head=head,
                                review=review, writer=self.draft_family)
            reason_code: ReasonCode = "issue_unclear" if review["verdict"] == "unclear" else "review_findings"
            return "needs_fix", self.refuse_review(
                claim, written, REVIEW_REFUSED + rejected(head, branch), reason_code)
        self.ledger.advance(claim, "reviewed", head=head, evidence=review)
        check = early if early is not None else self.call(claim, "check", payload)
        if check.get("head") != head or check.get("passed") is not True:
            detail = check.get("detail")
            reason = (CHECKS_REFUSED + rejected(head, branch)
                      + (": " + detail if isinstance(detail, str) and detail else ""))
            reason_code = ("gate_could_not_run" if check.get("reason_code") == "gate_could_not_run"
                           else "checks_red")
            self.ledger.advance(claim, "needs_fix", reason=reason,
                                evidence=refused_draft(check, head, branch), reason_code=reason_code)
            return "needs_fix", reason
        # The intent is recorded before anything is opened, so a landing whose answer is lost is
        # found again by branch rather than left as an open pull request with no receipt. An
        # adoption opens nothing (its pull request exists), so it has no intent: a pull request
        # found on its branch would prove nothing about this landing.
        if not claim.specification.get("adopt"):
            self.ledger.intend_landing(claim, head=head, intent={
                "repo": payload["repo"], "branch": branch, "target": payload["target"],
                "complexity": claim.specification.get("complexity")})
        receipt = self.call(claim, "land", payload)
        if reason := self.refused(claim, "land", receipt):
            return "needs_fix", reason
        pull = receipt.get("pull")
        adopt = claim.specification.get("adopt")
        if (receipt.get("head") != head or receipt.get("pending_merge") is not True
                or (adopt and pull != adopt["pull"])
                or type(pull) is not int or pull < 1
                or not isinstance(receipt.get("url"), str) or not receipt["url"]
                or not receipt.get("target") or receipt.get("target") != payload["target"]):
            raise ValueError("pull request receipt is missing or inconsistent")
        # What GitHub was told, under the one rule (`policy.landing_red_lines`): a landing that
        # records a red line, or none at all, is never handed over, whatever the adapter answered.
        lines = landing_red_lines(claim.specification.get("marks"), receipt.get("red_lines"))
        receipt = {**receipt, "red_lines": lines,
                   "auto_merge": receipt.get("auto_merge") is True and not lines}
        self.ledger.pending_merge(claim, head=head, pull=pull, receipt=receipt,
                                  evidence={"check": check, "receipt": receipt})
        self.app_review(claim, repo=payload["repo"], pull=pull, head=head, review=review,
                        writer=self.draft_family)
        return "pending_merge", ""

    def settle(self, kind: SettledKind, claim: Claim, payload: dict[str, Any], draft: dict[str, Any],
               reviewers: list[str]) -> tuple[str, str]:
        """Close an evidenced already-done claim on its current-base landing gate, without a model.
        A split or rewrite proposal still requires an opposite-family review before filing."""
        step, name = SETTLED[kind]
        base, found = draft.get("base", ""), draft[kind]
        if not isinstance(base, str) or not SHA.fullmatch(base):
            raise ValueError(f"{name} requires the exact base it was made at")
        claimed = str(draft.get("reason") or "draft made no changes")
        if step not in getattr(self.adapters, "commands", {}):
            return "needs_fix", self.fail(claim, draft, reason=claimed + f"; {name}: no {step} command")
        payload.update({"head": base, "base": base, kind: found})
        reason = ""
        if kind == "found_done":
            if why := unproven(found, base):
                return "needs_fix", self.fail(claim, {"found": found, "done_refusal": why},
                                              reason=f"{DONE_UNPROVEN}: {why}")
            check = self.call(claim, "check", payload)
            if check.get("passed") is not True:
                detail = check.get("detail")
                return "needs_fix", self.fail(
                    claim, check, job_failure=False,
                    reason="claimed_done_gate_red" + (
                        ": " + failure_tail(detail) if isinstance(detail, str) and detail else ""))
            if why := unproven(found, base, check):
                return "needs_fix", self.fail(claim, {"found": found, "check": check, "done_refusal": why},
                                              reason=f"{DONE_UNPROVEN}: {why}")
            payload["check"] = check
            payload["comment"] = found_done_comment(claim, found, check, self.lane)
            evidence = {"found": found, "check": check}
            reason = "found_done_gate_green"
        else:
            review = self.review(claim, payload, reviewers)
            if (review.get("family") != self.review_family
                    or review.get("family") == self.draft_family or review.get("verdict") != "pass"):
                return "needs_fix", self.fail(claim, review, reason=PROPOSAL_REFUSED)
            evidence = {"proposal": found, "review": review}
            try:
                original = claim.specification
                policy = ReplacementPolicy(
                    visibility=original["visibility"], complexity=original["complexity"],
                    priority=original.get("priority", 99), marks=list(original.get("marks", ())))
                replacements = [Replacement.model_validate({**issue["record"], "policy": policy})
                                for issue in found["issues"]]
                keys = self.ledger.record_replacements(replacements)
                payload["replacements"] = [record.model_dump(mode="json") for record in replacements]
                receipt = self.confirm_filed(claim, self.call(claim, step, payload), keys)
            except LostLease:
                raise
            except Exception as exc:  # noqa: BLE001 - every uncertain filing requires reconciliation.
                why = exc.reason if isinstance(exc, ReplacementRefused) else "receipt_invalid"
                evidence.update(replacement_refusal=why, filing_error=type(exc).__name__)
                reason = f"replacement {why}" + UNCERTAIN["file"]
                return "needs_fix", self.fail(claim, evidence, reason=reason)
            self.ledger.advance(claim, REFILED, head=base, receipt=receipt, evidence=evidence)
            return REFILED, ""
        receipt = self.call(claim, step, payload)
        if receipt.get("closed") is False and isinstance(receipt.get("reason"), str):
            return "needs_fix", self.fail(claim, receipt,
                                          reason=f"{name} refused before {step}: {receipt['reason']}")
        if receipt.get("closed") is not True:
            raise ValueError("close receipt is missing or does not say closed")
        self.ledger.advance(claim, FOUND_DONE, head=base, receipt=receipt, reason=reason, evidence=evidence)
        return FOUND_DONE, reason

    def confirm_filed(self, claim: Claim, receipt: object, keys: list[str]) -> dict[str, Any]:
        """Verify the filed keys. Ordinary intake alone may enqueue the replacements."""
        try:
            filed = FILE_RECEIPT.validate_python(receipt)
        except ValidationError as exc:
            raise ReplacementRefused("receipt_invalid") from exc
        if sorted(item.key for item in filed.issues) != sorted(keys):
            raise ReplacementRefused("key_dropped")
        self.ledger.assert_owned(claim)
        for record in self.ledger.replacements(keys).values():
            if isinstance(record, str):
                raise ReplacementRefused(record)
        return filed.model_dump(mode="json")

    def reconcile(self, inspect: Callable[[dict[str, Any]], dict[str, Any]] | None = None, *,
                  read_again_seconds: float = 0) -> dict[str, int]:
        """Settle every landing from the operator's `state` step: first each landing parked as
        uncertain that recorded its intent, found again by branch (`Ledger.resolve_landings`); then
        each pull request waiting at `pending_merge` not read within `read_again_seconds`, where
        merged lands it, a closed or ejected pull request is needs_fix and an unknown state is a
        refusal. Absent the step, nothing is settled and the items keep waiting."""
        if "state" not in getattr(self.adapters, "commands", {}):
            return {}

        def find(intent: dict[str, Any]) -> dict[str, Any]:
            keys = ("repo", "branch", "target", "complexity")
            return self.adapters.invoke("state", {key: intent[key] for key in keys if key in intent})

        def native_state(payload: dict[str, Any]) -> dict[str, Any]:
            return self.adapters.invoke("state", payload)

        resolved = self.ledger.resolve_landings(find)
        settled = self.ledger.settle_merges(inspect or native_state, read_again_seconds=read_again_seconds)
        landing = getattr(self.adapters, "landing", None)
        if isinstance(landing, LandingCallbacks):
            for row in self.ledger.follow_ups():
                # One row's failure (a transport or token error) is logged and left due; the other
                # due rows still run this pass.
                try:
                    done = follow_up(landing, row)
                except Exception as exc:  # noqa: BLE001 - retried by the next pass, never fatal.
                    log(f"{row['repo']}#{row['issue']}", "follow_up", f"retry:{type(exc).__name__}",
                        "praxis-tracker")
                    continue
                if done:
                    self.ledger.noticed(str(row["repo"]), int(row["issue"]), str(row["marker"]))
        return {**settled, **{f"landing_{key}": count for key, count in resolved.items()}}

    def once(self) -> str:
        self.reconcile(read_again_seconds=READ_AGAIN_SECONDS)
        if (answered := self.request()) is not None:
            return answered
        try:
            picked = self.pick()
        except ClaimHeld as held:
            self.reason = str(held)
            return "setup_hold"
        if isinstance(picked, str):
            return picked
        claim = picked[0]
        self.step, outcome, reason = "draft", "needs_fix", ""
        try:
            outcome, reason = self.carry(*picked)
        except LostLease:
            # Never write through a superseded token or claim that an uncertain merge failed.
            self.ledger.recover()
            outcome, reason = "lease_lost", "claim lost; inspect external effects"
        except ReviewCreditClosed as stop:
            try:
                outcome, reason = self.budget_stop(
                    claim, "credit closed at review: " + failure_tail("; ".join(stop.failures)), stop.retry)
            except LostLease:
                self.ledger.recover()
                outcome, reason = "lease_lost", "claim lost; inspect external effects"
        except Exception as exc:  # noqa: BLE001 - claim boundary; records chain_error and releases lease.
            outage = github_outage(exc)
            # GitHub's own failure says nothing about the item: it is held uncounted like a setup
            # failure, never fed to a drafter, and the lane rests until GitHub's retry time. A landing
            # GitHub may have half done (a server error while opening its pull request) stays uncertain.
            # A model route no reviewer could reach (`RouteUnavailable`), or any other part of the
            # runner that could not run (`RunnerUnavailable`), is held the same way.
            parked = isinstance(exc, ReviewUnavailable) and (
                exc.retry["faults"] >= REVIEW_FAULT_LIMIT or exc.retry["host_faults"] >= HOST_FAULT_LIMIT)
            held = ((outage is not None and (self.step not in UNCERTAIN or outage.throttled))
                    or isinstance(exc, RunnerUnavailable)) and not parked
            reason, evidence = ((f"{RUNNER_FAILED}{self.step}: {failure_summary(exc)}",
                                 chain_error(self.step, exc)[1]) if held else chain_error(self.step, exc))
            if held:
                outcome = "setup_hold"
                self.retry_at = outage.retry_at if outage is not None else None
            try:
                if held:
                    # The one return of a runner fault (`Ledger.unclaim`), as for a setup hold: a plain
                    # item to ready, an agent job to needs_fix with its own instruction, the fault in
                    # history where the runner-fault count reads it, never a counted failure. A review
                    # with no valid verdict keeps its per-reviewer evidence there for the day's report.
                    self.ledger.unclaim(claim, reason=reason, evidence=evidence, review_retry=(
                        exc.retry if isinstance(exc, ReviewUnavailable) else None))
                elif isinstance(exc, ReviewUnavailable):
                    # The backstop: a person fixes the reviewers; never counted against the item.
                    reason = (f"review could not produce a verdict: {exc.retry['faults']} review steps in a "
                              f"row gave none at {exc.retry['head']}"
                              + (f"; {exc.retry['host_faults']} found the host unable to reproduce"
                                 if exc.retry["host_faults"] else "")
                              + (f": {failure_tail('; '.join(exc.failures))}" if exc.failures else ""))
                    self.ledger.advance(claim, "needs_fix", reason=reason, reason_code="review_unavailable",
                                        evidence={**(evidence or {}), "review_retry": exc.retry},
                                        job_failure=False)
                else:
                    self.ledger.advance(claim, "needs_fix", reason=reason, chain_error=True,
                                        evidence=evidence)
            except LostLease:
                self.ledger.recover()
                outcome = "lease_lost"
        finally:
            self.run_row(claim, outcome, reason=reason, terminal=True)
            self.reason = reason
            self.release(claim, outcome)
        if outcome == "pending_merge" and self.reconcile(read_again_seconds=READ_AGAIN_SECONDS):
            row = self.ledger.get(claim.repo, claim.issue)
            if row["stage"] in ("landed", "needs_fix"):
                outcome = str(row["stage"])
                reason = str(row["reason"]) if outcome == "needs_fix" else ""
                self.run_row(claim, outcome, reason=reason, terminal=True)
                self.reason = reason
        return outcome

    def release(self, claim: Claim, outcome: str) -> None:
        """Remove the claim's worktree whatever its `outcome`, which its log line names with the
        item's reason code. A failed release is logged and never changes the outcome; the host's
        retention pass (`retention.worktrees`) removes what it leaves once the claim's lease ends."""
        if "release" not in getattr(self.adapters, "commands", {}):
            return
        with suppress(Exception):
            self.invoke("release", {"repo": claim.specification.get("target_repo") or claim.repo,
                                    "claim": claim.token, "run_id": claim.token},
                        ref=f"{claim.repo}#{claim.issue}", label=outcome + (
                            f" {code(self.reason)}" if outcome in ("needs_fix", "setup_hold") and self.reason
                            else ""))


    def request(self) -> str | None:
        """Answer the oldest waiting review request (`review_request`), or None when none waits or
        no reviewer may take it now, so the pass goes on to the items. The claim boundary of a
        request, as `once` is an item's: a request a later round superseded, or whose lease ran out,
        posts nothing; a runner fault or a step with no valid verdict puts it back to wait and holds
        the lane, as for an item."""
        if self.requests is None or (taken := self.ledger.claim_request(self.lease_seconds)) is None:
            return None
        claim = Claim(repo=taken["repo"], issue=taken["pull"], token=taken["claim_token"],
                      specification={"review_request": taken["prompt"], "repo": taken["repo"],
                                     "pull": taken["pull"], "round": taken["round"]},
                      visibility="private")
        outcome, self.reason = "setup_hold", ""
        try:
            outcome = self.answer(self.requests, claim, taken["head"])
        except LostLease:
            outcome = "review_superseded"
        except Exception as exc:  # noqa: BLE001 - claim boundary: the request waits again, uncounted.
            outage = github_outage(exc)
            self.retry_at = outage.retry_at if outage is not None else None
            self.reason = f"review request held: {failure_summary(exc)}"
            self.ledger.unclaim_request(claim.token, self.reason)
            self.ledger.unclaim_request(claim.token, self.reason, stage="posted")
        finally:
            self.release(claim, outcome or "idle")
        return outcome

    def answer(self, desk: review_request.Desk, claim: Claim, head: str) -> str | None:
        """Review one claimed request's pull request at its exact head, through the steps an adopted
        pull request takes to review (its `draft` step checks the head out, then `review`), and post
        the one verdict comment. No landing step is reachable from here."""
        repo, pull, ref = claim.repo, claim.issue, f"{claim.repo}#{claim.issue}"
        transport = desk.connect(repo)
        read = read_pull(transport, repo, pull)
        if why := review_request.moved(read, head):
            return self.end_request(claim, "cancelled", why)
        # A verdict already on the pull request for this head (an earlier reviewer's, or this
        # request's own retry after a lost answer) answers it: one comments read per claim, never
        # per idle tick, and no model call.
        if review_request.answered(issue_comments(transport, repo, pull), head):
            return self.end_request(claim, "cancelled", "already_answered")
        _, branch, source = review_request.head_of(read)
        if source != repo:
            return self.end_request(claim, "refused", "fork_pull_request")
        writer = review_request.writer_family(commit_messages(transport, repo, pull), branch, desk.settings)
        if writer is None:
            return self.end_request(claim, "refused", "writer_family_unknown")
        prompt = claim.specification["review_request"]
        visibility = (self.publish({"target_repo": repo, "review_request": prompt})[0]
                      if self.publish is not None else "private")
        claim = Claim(repo=repo, issue=pull, token=claim.token, specification=claim.specification,
                      visibility=visibility)
        configured = [r for r in self.reviewers if self.models[r]["family"] != writer
                      and reviews(self.models[r], visibility, [])]
        if not configured:
            return self.end_request(claim, "refused", "no_cross_family_reviewer")
        refusals = self.refusals(self.adapters.invoke("budget", {"lane": self.lane, "models": configured}),
                                 datetime.now(UTC), configured)
        if not (eligible := [r for r in configured if refusals[r] is None]):
            self.ledger.unclaim_request(claim.token, "no reviewer of another family may run now: "
                                        + "; ".join(f"{r}: {refusals[r]}" for r in configured))
            return None
        adoption = {"pull": pull, "head": head, "branch": branch, "author_family": writer}
        payload: dict[str, Any] = {"repo": repo, "claim": claim.token, "run_id": claim.token, "issue": pull,
                                   "lane": self.lane, "specification": {"adopt": adoption}}
        checked = self.invoke("draft", payload, ref=ref)
        if checked.get("unclaim") is True:
            raise RunnerUnavailable(str(checked.get("reason") or "the head could not be checked out"))
        if checked.get("drafted") is not True or checked.get("head") != head:
            return self.end_request(claim, "cancelled", "head_moved")
        self.draft_family = writer

        def ask(step: dict[str, Any], _reviewer: str) -> dict[str, Any]:
            if not self.ledger.request_held(claim.token):
                raise LostLease("review request no longer held")
            return self.invoke("review", step, ref=ref)
        review = self.review(claim, {"repo": repo, "claim": claim.token, "run_id": claim.token, "head": head,
                                     "base": checked.get("base"), "branch": branch, "draft_family": writer,
                                     "specification": claim.specification, "gated_tests": []},
                             eligible, ask=ask)
        if review.get("family") in ("", writer) or review.get("family") != self.review_family:
            return self.end_request(claim, "refused", "same_family_reviewer")
        if why := review_request.moved(read_pull(transport, repo, pull), head):
            return self.end_request(claim, "cancelled", why)
        verdict = {key: review.get(key)
                   for key in ("verdict", "family", "reviewer", "reviewer_reason", "findings")}
        if not self.ledger.settle_request(claim.token, "posted", verdict=verdict):
            return "review_superseded"
        text = review_request.verdict_comment(review, head, round_=int(claim.specification["round"]),
                                              writer=writer)
        try:
            comment_once(transport, repo, pull, text)
        except Exception:
            self.ledger.unclaim_request(claim.token, "verdict comment not posted", stage="posted")
            raise
        self.app_review(claim, repo=repo, pull=pull, head=head, review=review, writer=writer, text=text)
        log(claim.token, f"review_request {ref}", f"posted {verdict['verdict']} by {verdict['family']}",
            "praxis-" + self.lane)
        return "review_posted"

    def app_review(self, claim: Claim, *, repo: str, pull: int, head: str, review: Mapping[str, Any],
                   writer: str, text: str | None = None) -> None:
        """Ask the reviewer's App to write a decided verdict at `head` as its GitHub review
        (`app_review.request`), when switched on. Only a verdict another family gave is sent, and
        nothing it answers changes the comment, the item or the merge decision."""
        family = str(review.get("family") or "")
        if self.review_app is None or family in ("", writer):
            return
        app_review.request(self.review_app, repo=repo, pull=pull, head=head,
                           verdict=str(review.get("verdict")), reviewer=family, writer=writer,
                           body=text if text is not None else review_request.verdict_comment(
                               review, head, round_=None, writer=writer),
                           run_id=claim.token, lane=self.lane)

    def end_request(self, claim: Claim, stage: str, reason: review_request.RequestReason) -> str:
        """Settle a held request without a verdict, logged once with its reason code."""
        self.reason = reason
        settled = self.ledger.settle_request(claim.token, stage, reason)
        log(claim.token, f"review_request {claim.repo}#{claim.issue}", f"{stage} {reason}",
            "praxis-" + self.lane)
        return f"review_{stage}" if settled else "review_superseded"


def roles(config: dict[str, Any], models: dict[str, dict[str, Any]], args: argparse.Namespace,
          drafters: list[str]) -> tuple[list[str], list[str]]:
    """The drafting and review orders. A canary model takes its one role (drafter if its row
    drafts, else reviewer) on its one item, and no order is changed for anything else."""
    reviewers = validate_order(config.get("review"), "review", models)
    if args.lane and args.lane not in drafters:
        raise ValueError("drafting lane is not enabled")
    if not args.canary:
        return ([args.lane] if args.lane else drafters), reviewers
    if args.canary not in models or not args.item or args.lane:
        raise ValueError("a canary needs a model row and --item, and no --lane")
    return ([args.canary], reviewers) if models[args.canary]["draft"] else (drafters, [args.canary])


def waiver(config: dict[str, Any], models: dict[str, dict[str, Any]],
           args: argparse.Namespace) -> dict[str, Any] | None:
    """The worker's review waiver. A drafting canary runs exactly as the worker does, so it reads the
    same waiver; a reviewing canary (its row drafts nothing) takes none, since a waived review would
    leave the model under test unused."""
    if args.canary and not models[args.canary]["draft"]:
        return None
    return config.get("review_waiver")


def draft_grace(config: dict[str, Any], timeout: int, lease: int) -> int:
    """Pure. The draft step's grace (`process.STEP_GRACE`): the native gate's permit wait
    (`records.GateHost`), cut to what the fixed lease has over its four command timeouts and 60
    seconds, so a claim never outlives its lease, and to STEP_SECONDS_MAX. None for an operator's
    own commands, whose gate Praxis does not run."""
    native = config.get("native")
    if not is_dict(native):
        return 0
    from praxis.records import GateHost
    wait = native.get("gate_permit_wait_seconds", GateHost.model_fields["permit_wait_seconds"].default)
    return max(0, min(int(wait), lease - (4 * timeout + 60), STEP_SECONDS_MAX - timeout))


def runner(
    config: dict[str, Any], args: argparse.Namespace, *, landing: LandingCallbacks | None = None,
) -> Runner:
    """The configured runner. Its orders are fallback lists: the first allowed drafter with an
    allowed opposite-family reviewer runs."""
    from praxis.models import table
    from praxis.sweep_day import SweepCalendar
    from praxis.work_policy import load
    config = load(config)
    timeout, lease = int(config["command_timeout_seconds"]), int(config["lease_seconds"])
    # All four effectful commands must finish before this fixed lease expires.
    if lease < 4 * timeout + 60:
        raise ValueError("lease must cover all four command timeouts plus 60 seconds")
    commands: dict[str, list[str]]
    token_env = None
    if "native" in config:
        github = config["native"].get("github")
        if is_dict(github) and isinstance(github.get("token_env"), str):
            token_env = github["token_env"]
        module = [sys.executable, "-m", "praxis.adapters", "--config", str(args.config.resolve())]
        from praxis.adapters import ADAPTER_STEPS
        commands = {step: [*module, step] for step in ADAPTER_STEPS}
    else:
        raw_commands = config.get("commands")
        if not is_dict(raw_commands):
            raise ValueError("five step argv command lists, and optionally probe, release, close and file, "
                             "are required")
        commands = raw_commands
    models = table(config.get("models"))
    agents: list[str] = config.get("agent_lanes") or []
    if agents and "native" in config:
        native = config["native"]
        github = native.get("github")
        if not native.get("close_command") or not is_dict(github) or not github.get("tracker_repo"):
            raise ValueError("agent lanes need native close_command and github.tracker_repo")
    now = datetime.now(UTC)
    drafters, reviewers = roles(config, models, args, draft_order(config, now, models))
    native: dict[str, Any] = config.get("native") or {}
    settings: object = native.get("github")
    named: object = settings.get("tracker_repo") if is_dict(settings) else None
    tracker = named if isinstance(named, str) else landing.tracker_repo if landing is not None else None
    admission = admission_of(native, tracker, landing)
    spool = config.get("native", {}).get("trace_spool")
    gate_runs = config.get("native", {}).get("gate_runs_spool")
    built = Runner(Ledger(os.environ[config["dsn_env"]], calendar=SweepCalendar(**config["sweep_day"])),
                  CommandAdapters(commands, timeout, github_token_env=token_env, landing=landing,
                                  draft_grace_seconds=draft_grace(config, timeout, lease)),
                  lease_seconds=lease, models=models,
                  trace_spool=Path(spool) if spool else None,
                  gate_runs=Path(gate_runs) if gate_runs else None, drafters=drafters, reviewers=reviewers,
                  item=args.item, review_waiver=waiver(config, models, args),
                  heartbeat=config.get("heartbeat", {}).get("destination"),
                  publish=publisher(config.get("native", {})), agents=agents,
                  work_policy=config.get("work_policy"),
                  configured=eligible_drafters(config, now, models),
                  drafting=draft_order(config, now, models),
                  review_round_limit=config.get("review_round_limit", DEFAULT_REVIEW_ROUND_LIMIT),
                  draft_slots=config.get("slots") or {},
                  tracker_key=issue_spec.tracker_key(tracker) if isinstance(tracker, str) else None,
                  admission=admission)
    built.requests = requests_desk(config, landing)
    built.review_app = app_review.settings_of(config)
    return built


def requests_desk(config: Mapping[str, Any], landing: LandingCallbacks | None) -> review_request.Desk | None:
    """The runner's review-request desk from the runtime document's `review_requests` (the host's
    review list settings), with GitHub reached through the operator's per-repository token; None
    without a list or an operator's credentials, so such a runner answers no request."""
    settings = config.get("review_requests")
    if not is_dict(settings) or landing is None:
        return None
    native: Mapping[str, Any] = config.get("native") or {}
    hub: object = native.get("github")
    api: object = hub.get("api") if is_dict(hub) else None
    address = api if isinstance(api, str) and api else API
    return review_request.Desk(settings=cast(Any, settings), connect=lambda repo: http_transport(
        landing.github_token("review", {"repo": repo}), api=address))


UNLABELLED = "unlabelled"


def admission_of(native: Mapping[str, Any], tracker: str | None,
                 landing: LandingCallbacks | None) -> Admission:
    """The runner's `Admission` from the runtime document's `native` settings, whatever entry point
    builds the runner (the host's worker, `praxis-run`, a canary): the configured tracker and its
    ready label (`github.tracker_repo`, `github.ready_label`), the routes that can land, and a reader
    through the operator's tracker transport, else through the token the native adapters read
    (`github.token_env`). Whatever is missing makes a reader that holds every claim, naming it."""
    settings: object = native.get("github")
    github: Mapping[str, Any] = settings if is_dict(settings) else {}
    label: object = github.get("ready_label")
    routes: object = native.get("routes")
    token_env: object = github.get("token_env")
    api: object = github.get("api")
    reader = no_reader("no tracker configured")
    if isinstance(tracker, str):
        named = tracker
        if landing is not None:
            transport = landing.tracker_transport
            reader = partial(read_issue, transport, named)
        elif isinstance(token_env, str) and os.environ.get(token_env):
            transport = http_transport(os.environ[token_env],
                                       api=api if isinstance(api, str) and api else API)
            reader = partial(read_issue, transport, named)
        else:
            reader = no_reader("no tracker token in the configured environment")
    if not isinstance(label, str) or not label.strip():
        label, reader = UNLABELLED, no_reader("no ready label configured")
    routable = (frozenset(repo for repo, route in routes.items() if issue_spec.draft_route(route))
                if is_dict(routes) else None)
    return Admission(tracker=tracker or "", ready_label=label, routable=routable, read_issue=reader)


def publisher(native: dict[str, Any]) -> Callable[[dict[str, Any]], tuple[str, str]] | None:
    """The operator's visibility decision when it lists its public repositories, else None: every
    item then keeps intake's visibility."""
    if "public_repos" not in native:
        return None
    from praxis.publication import decide
    return lambda specification: decide(specification, native)


RunReportType = ProbeReport | CanaryReport | CycleReport
Report = TypeVar("Report", ProbeReport, CanaryReport)
REPORT_REFUSALS: tuple[GateRefusal, ...] = get_args(GateRefusal)


class ReportRefused(ValueError):
    """A probe or canary child report could not prove an outcome."""

    def __init__(self, reason: GateRefusal, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


def refusal_counts(reports: Sequence[Mapping[str, object]]) -> dict[str, int]:
    """Count report refusals under the same codes the gate uses, including zero counts."""
    counts: dict[str, int] = dict.fromkeys(REPORT_REFUSALS, 0)
    for report in reports:
        reason = report.get("refusal")
        if reason in counts:
            counts[str(reason)] += 1
    return counts


def read_report(path: Path, model: type[Report], code: int) -> Report:
    """Read one typed report and check it against the child's exit status."""
    try:
        text = path.read_bytes()
    except OSError:
        raise ReportRefused("verdict_missing", f"exit {code} with no report") from None
    try:
        report = RUN_REPORT.validate_json(text)
    except ValidationError as exc:
        raise ReportRefused("verdict_invalid", f"{exc.error_count()} validation error(s)") from None
    if not isinstance(report, model):
        raise ReportRefused("verdict_invalid", f"a {report.kind} report, not a {model.__name__}")
    if int(not report.ok) != code:
        raise ReportRefused("verdict_exit_mismatch", f"exit {code} with ok={report.ok}")
    return report


def run_report(command: Sequence[str], model: type[Report], timeout: float) -> Report:
    """Run a probe or canary command and read its report from a fresh result file."""
    with tempfile.TemporaryDirectory(prefix="praxis-run-report-") as scratch:
        document = Path(scratch) / "report.json"
        ran = subprocess.run([*command, "--result-file", str(document)], capture_output=True, text=True,
                             timeout=timeout, check=False)
        return read_report(document, model, ran.returncode)


def probe_report(report: dict[str, Any]) -> ProbeReport:
    """Pure. A probe's report (`models.probe`) as its typed record."""
    family = report.get("family")
    return ProbeReport(kind="probe", model=str(report["model"]),
                       family=family if isinstance(family, str) else None,
                       route=str(report.get("route", "")), stop=str(report["stop"]),
                       sent=report.get("sent") is True, ok=report["ok"] is True)


def write_report(path: Path | None, report: RunReportType) -> None:
    """Write `report` to `path` as one JSON document (`records.RUN_REPORT`), whole or not at all:
    a reader never sees a partial file."""
    if path is None:
        return
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(RUN_REPORT.dump_json(report))
    partial.replace(path)


def run_with_landing(
    bind: Callable[[dict[str, Any]], LandingCallbacks], argv: Sequence[str] | None = None,
) -> int:
    """Run a pass with operator callbacks bound to the loaded configuration."""
    return main(argv, make_runner=lambda config, args: runner(config, args, landing=bind(config)))


def run(config_path: Path, args: Sequence[str], *,
        bind: Callable[[dict[str, Any]], LandingCallbacks] | None = None) -> int:
    """Run an explicit operator pass. Claim loops use the long-running entry point."""
    if not args:
        raise ValueError("claims run only under the always-on serve step")
    argv = ["--config", str(config_path), *args]
    return run_with_landing(bind, argv) if bind is not None else main(argv)


def _cycle_report(run: Runner, outcome: str, reason: str) -> CycleReport:
    adapters, spool = run.adapters, run.gate_backlog
    return CycleReport(kind="cycle", lane=run.lane, result=outcome, reason=reason, retry_at=run.retry_at,
                       unclassified_child_failures=(adapters.unclassified_child_failures
                                                    if isinstance(adapters, CommandAdapters) else 0),
                       spool_files=None if spool is None else spool.files,
                       oldest_spool_age_seconds=None if spool is None else spool.oldest_seconds)


def main(
    argv: Sequence[str] | None = None, *,
    make_runner: Callable[[dict[str, Any], argparse.Namespace], Runner] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--lane")
    parser.add_argument("--admit", type=Path)
    parser.add_argument("--probe", metavar="MODEL", help="prove one model's stop and route; claims nothing")
    parser.add_argument("--send", action="store_true", help="with --probe: one tiny model round trip")
    parser.add_argument("--canary", metavar="MODEL", help="probe --send, then one --item end to end")
    parser.add_argument("--item", metavar="OWNER/REPO#N")
    parser.add_argument("--result-file", type=Path, metavar="PATH",
                        help="write the probe, canary or worker pass report here as one JSON document "
                             "(records.RunReport, run_report.schema.json); stdout stays for people")
    args = parser.parse_args(argv)
    if args.result_file is not None:
        if args.dry_run or args.admit:
            raise ValueError("--result-file reports a probe, a canary or a worker pass")
        # A file left by an earlier run never reads as this run's report.
        args.result_file.unlink(missing_ok=True)
    config = json.loads(args.config.read_text())
    run = (make_runner or runner)(config, args)
    ledger = run.ledger
    if (args.probe or args.dry_run or args.canary) and args.admit:
        raise ValueError("dry-run and probe cannot admit")
    if args.probe or args.canary:
        from praxis.models import canary, probe
        report = canary(run, args.canary) if args.canary else probe(run, args.probe, args.send)
        typed: RunReportType = (CanaryReport(kind="canary", probe=probe_report(report),
                                             canary=str(report["canary"]), ok=report["ok"] is True)
                                if args.canary else probe_report(report))
        write_report(args.result_file, typed)
        print(json.dumps(report))
        return int(not typed.ok)
    if args.dry_run:
        print(json.dumps(ledger.preview(args.limit)))
        return 0
    admit_rows: list[dict[str, Any]] = json.loads(args.admit.read_text()) if args.admit else []
    for row in admit_rows:
        ledger.admit(Issue(**row))
    if args.admit:
        return 0
    if "native" in config and run.trace_spool is None:
        raise ValueError("native execution requires a durable trace_spool")
    try:
        outcome = run.once()
    except CommandFailed as exc:
        # A failure before claiming work (e.g. budget) still has an outcome and a failure count.
        if args.result_file is not None:
            write_report(args.result_file, _cycle_report(run, "error", str(exc)))
        raise
    # Every pass publishes, idle or not: the pass already wrote its selection to the same daily
    # row, so this wakes no database, and a ledger whose only open work no lane may claim (every
    # pass idle) still reports its stranded agent-job count rather than nothing.
    metrics = ledger.publish_daily(
        ledger.calendar.day(datetime.now(UTC)),
        package_lines=source_lines(sorted(Path(__file__).parent.glob("*.py"))),
        agent_lanes=run.agent_lanes(), tracker_key=run.tracker_key)
    spool = run.gate_backlog
    if spool is not None:
        metrics = {**metrics, "spool_files": spool.files, "oldest_spool_age_seconds": spool.oldest_seconds}
    if args.result_file is not None:
        write_report(args.result_file, _cycle_report(run, outcome, run.reason))
    print(json.dumps({"result": outcome, "results": {run.lane: outcome}, "reason": run.reason,
                      "metrics": metrics}))
    return int(outcome in ("needs_fix", "lease_lost"))


if __name__ == "__main__":
    raise SystemExit(main())
