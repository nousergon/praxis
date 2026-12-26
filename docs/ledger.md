# Issue ledger and sequential runner

For operators connecting a coding assistant and an independent reviewer to a repository.
Deployment addresses, credentials, repository lists, budgets and authority rules belong in private configuration.

## Data contract

The runner reuses `praxis.issue_ledger`, keyed by the actual tracker `(repo, issue)`.
`specification.target_repo` identifies a different code repository when necessary.
Schema installation is additive and does not adopt, reset or rewrite legacy rows.
Only rows with `engine = 'praxis-run'` can be claimed by this implementation.

Stages are ready, claimed, drafted, reviewed, pending_merge, needs_fix, landed, found_done, refiled
and withdrawn.
Tracker intake validates the [issue admission contract](decisions/2026-12-20-issue-admission-contract.md)
before classification or enqueueing. The sweep-day report counts contract refusals under
`intake_contract_refusals`. Every ready issue intake does not admit rests `withdrawn` with its
reason, a contract refusal's history entry with its `reason_code`, including an issue that never had a
row, so no ready issue is skipped silently. Intake refuses, by fixed rules before any writer starts,
an issue that names a repository its writer cannot read (`issue_foreign_repository`), whose acceptance
needs a result outside the pull request (`issue_acceptance_outside_pull_request`), whose Acceptance
section has text but no line a reviewer could answer (`issue_acceptance_without_lines`), or whose
declared files are all new while it cites base code it does not list under `Required base files`
(`issue_base_inputs_missing`); the rules
are `issue_spec.foreign_repository`, `issue_spec.acceptance_outside_pull_request`,
`issue_spec.acceptance_without_lines` and `intake.validate_contract`. A stop only a rewrite resolves (`reasons.ISSUE_STOPS`: those refusals, an
agent job that failed, review rounds spent) is announced once on its tracker issue
(`intake.notify_stops`, recorded in `stop_notice`), as is a park that waits on a person. Neither pages:
only three stops or parks in a row with one code page, once, as a class (`praxis-same-reason-stops`
on `same_reason_stop_run`). A stop or park no tracker notice reaches (an adopted pull request, an
unsettled landing, `merge_unknown`) pages alone instead (`praxis-unannounced-stop`).
The operator must establish that the issue is open, dependency-free and authorized before admission.
Admission returns what it wrote: `admitted`, `adopted`, `refreshed`, or nothing. It overwrites
only an unleased ready row: an explicit `adopt_ready=True` call may adopt a legacy row only while
its engine is empty and owner is sweep, and this engine's own ready row takes intake's new reading
of the issue (its Files, Checks or `marks`) when that differs. Each appends a history record;
active and terminal rows remain untouched.
Short tracker keys require an explicit target_repo. Stop legacy producers before adoption.
Withdrawal rests an unleased row whose issue intake now refuses, with intake's reason: a ready row,
or a needs_fix row from before the current sweep day that requeue would send back to ready, decided
by requeue's own eligibility function under the gate environment the caller must pass, the same
digest it gives requeue. Agent jobs, parked rows, rows in their backoff and legacy
proposal refusals stay needs_fix. A needs_fix row moves only while its reason, claim token and age
are still those read, in one statement, so a newer failure is never withdrawn. Readmission returns the row to the stage it left, a needs_fix
row with its own failure reason, so withdrawal never spends or refunds a retry.
`stale_needs_fix(before=, environment=, now=)` counts the needs_fix rows from before `before` that
requeue would send back to ready at `now`, by that same eligibility function over every row and with
the same gate-environment digest: an admitted one is requeued at once and a refused one withdrawn, so
any here means neither acted. `withdraw` and the count take `now` with no default: the caller passes
the one instant its intake pass gave requeue, so a backoff that ends during the pass never counts a
row that pass saw held. The operator chooses `before` from its own intake interval and reports
the count; the runner's daily record does not carry it, because the runner does not know the
operator's gate environment.

## Agent jobs

A needs_fix row whose reason leads with `to_agent: <action> (<code>):` (`reasons.REASONS`: split,
rewrite, close, or fix after `ATTEMPTS` counted drafts) stopped for an agent. Only a lane listed in
the runner configuration's `agent_lanes` claims it, before any ready item, at any complexity (its
model's `draft` complexities bound only the ready items it drafts, since an agent job pushes no
draft) and under the same visibility, mark and hold filters, as an agent job: its draft step is
briefed with that reason instead of the implementation task and changes no file. A typed done claim takes the found-done path: the deterministic landing gate checks the current base over
the exact range from the merge base of the evidence commits' parents to the pinned base.
Closure requires a non-empty Git tree diff and confirmation from `close_command`. No reviewer model is called. The claim must
cite each test that proves it by pytest node id (`records.DoneClaim.tests`), and every cited test
must be in the gate's report-log and have passed (`run.unproven`). The terminal `found_done` row
records `found_done_gate_green`, the drafter's evidence and the gate verdict; the item is never
requeued. A moved base or red or missing verdict prevents closure; an uncertain close parks the item
for reconciliation without recording terminal success.
A split or rewrite proposes one acceptance result per replacement issue. The proposer names the
files to edit, the changes to make, any needed files at the current base, and a concrete file,
named test, command or S3 object key with its expected result. Missing inputs or an invalid
proposal produce `spec_blocked` before review or filing. Each checked replacement is a typed
`records.Replacement`. Praxis sends its rendered title and body to an opposite-family reviewer at
the exact base. On a pass it stores the record, including the inherited issue policy, in
`praxis.replacement` under the SHA-256 of its canonical JSON.

Native filing uses the GitHub transport and `native.github.tracker_repo`. Each child carries
`<!-- praxis-replacement:<original>:<record key> -->`, which identifies the issue on a retry. Once the
original is closed, the filer returns a `records.FileReceipt` mapping issue numbers to record keys.

The runner verifies all receipt keys against the stored records. Ordinary intake reads the marker
and validates the immutable record against the issue admission contract and configured base. Only
then does the ledger write its specification and keep the key in `issue_ledger.replacement`.
Refresh skips keyed rows. A filing exception, invalid receipt, dropped
key or missing, invalid or mismatched record stops the reviewed proposal with `filing uncertain`.
Intake refuses unreadable keys before inserting a child. Both paths count refusals by code in
`refused_drafts.replacement_refusals`.
That reviewer decides only what the contract leaves open: whether the proposal answers the stop and
its issues together cover the original acceptance, and whether each issue says what to change in its
named files and how that is checked. The contract already settled the form (writable files, one
structured acceptance, every input present at the base, the split's count), and the reviewer is told
not to report those as findings; a finding names a question left unanswered or a contradiction in the
proposal's own text. The review records `proposal_checked`, and a refusal of a proposal that met the
contract leads its reason with `proposal refused by review of a contract-valid proposal: `, so a
reviewer that dismisses a valid proposal is traceable on its own.
A proposal always needs a reviewer of another family, and a waiver cannot file one, so an agent
lane claims an agent job only at a visibility such a reviewer sees, waiver or not. A job no reviewer
may see is never claimed: it stays queued and counts in `unclaimable_agent_jobs` until a person
configures one. Anything else ends needs_fix led by `agent job failed:`, which waits for a person
and is never claimed by another agent. Intake gives older proposal review refusals one repair
through the new format if their issues are still admissible. Agent lanes require both commands in
the native configuration.

## Outcome reasons

Every non-landing outcome records what it is, so a failure is not re-drafted when its cause is the
item's specification or the operator's configuration:

- `claimed_done_gate_red`: the drafter's typed done claim (`records.DoneClaim`) was checked at the
  unchanged base, and the landing gate was red. No reviewer is called, no close runs, and the item
  waits for a person; the evidence names the base and the gate's detail.
- `done_unproven`: the done claim's evidence does not prove the issue, for one reason
  (`records.DoneRefusal`): `no_cited_test`, `range_mismatch`, `check_unreadable` (the gate result
  failed validation), `no_diff` (the range has no tree changes), `no_test_report` (no readable
  report-log), `no_tests_selected`, or `cited_test_not_passed`.
  Nothing closes; the evidence carries the code as `done_refusal`, the daily report counts each under
  `refused_drafts.done_refusals`, and another model drafts the item.
- `spec_blocked`: the drafter says the work needs a file outside the issue's Files, a tool, or an
  exception to a frozen area. Its text is kept, and the item stops for an agent rewrite that changes
  the specification before the refile path.
- `out_of_scope_files`: the draft changed files outside the issue's Files. The reason lists them, and
  the item stops for an agent rewrite so the rewritten specification declares the real edit surface.
- `rubric_incomplete`: a draft that changed files did not end with its typed change answer
  (`records.ChangeAnswer`), or did not answer every line of the fleet review rubric
  (`nousergon_lib.review_rubric`) with a passing status and evidence. Nothing is pushed, and another
  model drafts the item. The landing step refuses with the same code when the pull request body,
  the commit message followed by the rendered `yaml` rubric block (`records.pull_body`), fails
  `nousergon_lib.pr_rubric`'s check: no pull request is opened without its block.
- `untouched_files`: the draft left a file the issue lists unchanged (a deletion counts as a change)
  and its change answer (`records.ChangeAnswer`) gave no reason for it under `untouched`. Checked after the draft, before the
  gate and review. It is counted, and another model drafts the item, told to finish every listed file
  or say why it is untouched. A stated reason passes to the reviewer, who judges it.
- `review_rounds_exhausted` stops the item once its failed review rounds reach the configured
  `review_round_limit` (default 2). Checks have their own routing and use none of this budget.
  Another model round would not help, so a person decides: the stop's one tracker notice
  (`intake.stop_comment`) posts every failed round's findings (`file:line` and message, bounded) on
  the original issue and takes its ready label off. Adding the label again starts a new attempt with
  fresh draft and review budgets. Praxis opens no new issue for it. An adopted pull request has no
  tracker issue, so `praxis-unannounced-stop` pages it, and a new head does not re-arm it
  (`refresh_adopted`). The daily report counts the structured stop code. A ready history entry
  carrying `redesign_issue`, written before this rule, still starts a fresh review budget.
- A review step in which no reviewer gave a valid verdict (each unreachable, failed, off the
  findings contract, or refuted by its own named test) is never a review round: the item goes back
  to ready uncounted, as a runner fault, with each reviewer's reason and the counts under
  `invalid_verdicts` in its history, and a `review_retry` entry naming its pushed draft (head,
  branch, base, target, drafter family, gated tests) and how many such steps in a row it has had at
  that head. The next claim reads it (`Claim.review_retry`, ended by any later entry but the claim)
  and reviews that head again under the drafter's family, with no new draft; a branch that no longer
  holds the head is drafted anew. After `run.REVIEW_FAULT_LIMIT` (3) such steps in a row at one head
  the item is parked for a person as `review_unavailable`, announced on its tracker issue, and never counted
  against the item or its drafter. A step whose reproduction the host could not run
  (`records.HOST_FAULT_GATE_CODES`) adds nothing to that count, only to `host_faults`, parked the
  same way after the wider `run.HOST_FAULT_LIMIT` (12) in a row at one head.

- `merge_conflicted`: GitHub reported the waiting pull request unmergeable with its base
  (`mergeable` false or `mergeable_state` dirty; null is not yet computed and waits), open or
  ejected from the merge queue. The state step turns its auto-merge off and comments
  `superseded: merge_conflicted` once; the pull request stays open, since GitHub's close cannot be
  pinned to a head, and only a person can merge it after resolving it. A fresh read at the reviewed
  head then decides: merged settles as landed, a moved head is unknown. The next intake pass
  requeues the item, which is drafted again on the
current base. The first conflict spends no attempt; a repeat is recorded as `draft_failed`, so
  the attempt cap stops an item that keeps conflicting.

- `base_checks_red`: a pending pull request's required checks are red and every red one failed
  outside the change, red on its base commit too or before the change's code ran
  (`github.outside_change`). It leads the pull request's needs_fix reason. The first occurrence per
  relabel epoch is not counted against the item, and a repeat is (`COUNTED_ON_REPEAT`), since the
  failure is not the draft's. The daily report measures it per target repository as
  `base_checks_red_24h`, and the packaged condition `praxis-base-checks-red` pages, naming the red
  checks.

- `tracker_closed` (a withdrawal, not a needs_fix reason): the tracker issue of a pull request
  still open and unmerged at `pending_merge` was closed or is gone, for example when a reviewed
  rewrite replaced it. The state read also reads the tracker issue
  (`github.tracker_closed`). Only a pull request GitHub reports open, unmerged, with auto-merge off
  and not in its merge queue is withdrawn (`github.unarmed_open`): one armed or queued, by Praxis
  or a person, still lands, so its row keeps waiting to be settled and recorded. The row is withdrawn with
  this code, out of flight, so it no longer holds its files from a ready item, such as the
  replacement itself (system-ops#464). Its receipt and pull are kept, and it is never counted
  against the item or its drafter. Praxis does not close the pull request, since no merged pull
  request supersedes it: it comments once, naming the closed issue and any replacement the
  issue's last comment names, and a person decides whether to close it (`github.notify_withdrawn`).

- `no_cross_family_reviewer`: no reviewer of another family was configured for the item. The
  runner no longer records it (such an agent job is never claimed); rows that carry it still wait
  for a person.

## Gate backoff

A needs_fix whose landing gate never judged the draft (`gate_could_not_run`) spends no attempt, but
`requeue` holds it for 15 minutes, doubled per consecutive such failure up to 4 hours, recorded in
the row's `hold` column (code, streak, until, environment). The hold ends early when the operator's
`requeue(environment=...)` digest (its pin and route configuration) differs from the one it was
held under. While two or more items of one target repository are held, its other items are not
claimed, so no draft is spent on a gate that cannot run.

## Visibility at claim

Intake's `visibility` is the tracker's reading: a private tracker marks every item private, even
work for a public repository. When the operator's native configuration lists `public_repos`, the
runner decides each unleased ready row before every claim (`praxis.publication.decide`, no model
call): `public` only when the item's target repository is listed and its issue text, exactly as the
drafting prompt embeds it (`json.dumps` of the specification, and each raw string value), matches
none of the generic deployment-fact patterns or the operator's `publication_patterns`. Anything
else is `private`: an unlisted target, a finding, a missing list or a check that cannot run.

The verdict is stored in the `publication` column with its reason and the MD5 digest of the exact
specification it read, and is written only while the row still holds that specification. A claim
takes the verdict only while the digest still matches, else intake's own visibility, and records
the visibility and its reason on the claim's history entry.

The adapters decide again at send time, and then check the whole prompt exactly as it would be
sent, framing and gate line included, for a draft and for a review: a model whose row lacks
`private` is refused before any worktree or call on any finding. The gate line names each
absolute path in the route's `check` by its file name only, so the prompt never says where the
operator installed it. A red gate's output goes back to such a drafter only when it passes the same
check; otherwise a fixed line says the gate is red and its output was withheld.

Claims use one atomic UPDATE with FOR UPDATE SKIP LOCKED. A random claim token fences every transition.
Each claim first takes a transaction advisory lock in its own statement, so claims run one at a
time and each sees the previous one committed. A ready item is not claimed while an item of the same
tracker (or an adopted pull request) and target repository that declares a common file (or either declares none) is claimed, drafted,
reviewed, at pending_merge, or parked with an uncertain landing. It waits without spending an
attempt, and the measurement pass reports it as `files_busy`, naming each blocker, its stage and
its age.
A ready item whose last counted failure this lane drafted (`LAST_DRAFTER`) waits for another lane in
tonight's drafting order that may take it while one has a free slot (`MAY_RETRY` over `SLOTS_FULL`:
fewer claimed, drafted or reviewed rows under a live lease whose run that lane records than its
configured `slots`); otherwise its last drafter may retry it, and the claim's history entry records
`last_drafter_retry`. The idle pass's account (`unclaimable_reasons`) applies the same fragment, so
it names `waits_for_other_drafter` only while the claim would wait.
Expired claims become needs_fix with a reconciliation reason. They never retry automatically:
an interrupted external operation might already have pushed a branch or stage.
Inspect the repository and receipt before explicitly authorizing any later retry.

Additional columns: engine and claim_token (text), specification/receipt/history (JSONB),
priority (integer, lower first), head_sha/reviewed_sha (40-character Git IDs), chain_error (boolean),
done_at/lease_until (timestamps). Existing holder, stage, reason and identity columns are reused.
History records stage, timestamp and evidence, including review usage and elapsed seconds.
`specification.defaults` lists the intake defaults the operator applied to the issue (for example
a repository derived from its Files, or a defaulted complexity), so each is counted, not assumed.

`praxis.runs` holds one row per claim. With no turn, output or per-run spend cap, each run row
measures what those caps bounded, from the claim's call receipts in `nousergon.llm_trace_v1`:
`call_count` and `cost_usd` over every call; `turns`, `tokens_out` and `max_turn_tokens_out`
(the largest single turn) over the draft step, a CLI session counting its own turns; and
`max_request_tokens`, the largest single request's input tokens (cache reads included where the
provider reports them separately). `family` is the drafter's family. Each receipt records its
`step`, and a CLI session its `turns` and `max_turn_output_tokens`.

A run ends once, in the statement that ends its claim, whichever path that is: a terminal step,
`pending_merge`, an unclaim, a retired claim, lease expiry, an orphan's release, or a settled or
refreshed pull request (`ledger_sql.RUN_ENDS`: `ended_at`, `outcome`, `reason`). A run already
ended takes no further step, so a slot that lost its lease never reopens it. Each pass ends any run
whose claim the ledger no longer holds with no ending written, as `released` with the reason
`run_unended`, and the measurement pass counts those and any such run still open after an hour
(`runs_unended`, paged by `praxis-runs-unended`). Every ended run's ending heartbeat record
(status `ended`, its step the outcome) is written once (`publish_ends`); the console's working
table reads those heartbeat records, so a run with none reads as working, then not responding.

The optional native `measure_command` (an argv list; `{base}` and `{repo}` are replaced) runs at the check step
on the exact head and its JSON answer rides in the check evidence as `measures`. It is
report-only: a failed measure is recorded as `{"error": ...}` and never changes the verdict.
The bare `python`, `ruff` and `basedpyright` commands use the running release's executables.
A policy refusal's `reason` is carried into the needs_fix reason. Each history entry a transition
appends names its claim as `run`, the run row's `run_id`, so evidence joins to its run.

The existing nightly table `praxis.sweep_day` receives `runner_metrics` and `budget_metrics` JSONB columns.
No additional metrics table is needed: this is an aggregate of the issue ledger, and the nightly
table already owns daily aggregates. The runner leaves other producers' columns unchanged.
Every runner pass writes `runner_metrics`, idle or not, so a ledger whose every pass idles still
reports its counts.
Fields: claimed, landed, needs_fix, unresolved, chain_errors, expired_leases, ready,
unclaimable_agent_jobs (item counts; the last counts agent jobs no configured agent lane may claim:
`Runner.agent_lanes` builds every agent-job filter from the routing `pick` claims with, a reviewer
of another family that sees the visibility (no waiver claims an agent job), and `ledger_sql.lane_takes`, the
filter `claim` applies, decides each job against them);
gate_refusals (needs_fix entries whose landing gate's stdout proved no outcome, by the typed
`evidence.gate_refusal` each carries (`records.GateRefusal`: `verdict_missing`, `verdict_invalid`,
`verdict_exit_mismatch`; `brief.gate_document`), never matched in the reason text; the entry keeps
its own reason code, `gate_could_not_run` or `checks_red`);
last_drafter_retries (claims in the day whose history entry records `last_drafter_retry`: a retry
its last drafter took because no other lane that may draft it had a free slot);
package_lines (non-blank, non-comment source lines); clean/complete_day (booleans).
A clean observation requires a completed configured sweep day and at least one landed item,
all claims terminal, no chain error and no expired claim.
Current-day observations are provisional; do not treat them as permission to add a worker.

## Review requests

The host configuration's `review_requests` names a review list: a GitHub issue whose comments each
ask Praxis to review one pull request it did not write. A request comment's first line is
`CODEX REVIEW READY <repo>#<pr> r<round> <40-hex head>` (a short repository name resolves against
the routes) and its remaining text is the round's prompt. `trailers` and `branches` map a commit's
`Co-Authored-By` value (any case) and a head-branch prefix to a model family.

`praxis.review_requests` holds one row per `(repo, pull, round, head)`: the list comment's id
(`comment`), `prompt`, `requested_at` (the comment's time), `stage`, `reason`, `claim_token`,
`lease_until`, the spend hold (`hold_source`, `hold_usd`), `verdict` (JSONB: verdict, family,
reviewer, reason, findings), and `created_at`, `updated_at` and `done_at`. The table is new, so its
installation locks no existing table. Stages are pending, claimed and the terminal posted,
cancelled, superseded and refused. Intake (`Ledger.admit_requests`) inserts what is new and, in the
same transaction, rests every waiting request that a later round of the same pull request replaces
(a higher round, or the same round asked later) `superseded`, a claimed one included. A request
naming a repository with no route is recorded `refused` (`repository_unrouted`).
A `review_only` route is enough for a request: its repository is checked out and reviewed, while
intake refuses an issue targeting it and a claim retires any row for it (`no_landing_route`).

Serve reads the list inside its ledger pass, after the items' intake, only when the list's print
(its comment count and update time, one GitHub call) changed since the last pass read it; at rest
that print is part of what serve compares on GitHub alone (`host.Watch`), so an unchanged list adds
no ledger call. A newly waiting request wakes the slots; one left waiting gives each idle tick a
ledger pass. The intake report carries `review requests admitted` and `review requests waiting`.

Each slot's pass first claims the oldest waiting request (`Runner.request`; a claimed one whose
lease ran out counts as waiting) before any item. It reads the pull request: closed or at another
head cancels it (`pull_closed`, `head_moved`), as does a comment already on the pull request,
from any author, whose first line is `PASS at head <head>` or `FAIL at head <head>` for the
request's head (`already_answered`: a past reviewer's verdict, or Praxis's own retry after a lost
answer; one comments read per claim, never per idle tick); a head in another repository refuses it
(`fork_pull_request`). The writer's family is every commit's co-authors and the branch prefix,
mapped by configuration; anything but exactly one family refuses it (`writer_family_unknown`). The
reviewers are the configured review order's rows of another family that see the request's
visibility (`publication.decide` over the repository and the prompt), else it is refused
(`no_cross_family_reviewer`); those the budget admits now take it, and with none it waits. The
adopted pull request's `draft` step checks the head out (no model call, no spend hold), and the
ordinary `review` step runs with the existing prompt, forced verdict tool and the request's text,
walking the reviewers as an item's review does. A verdict from the writer's family is refused
(`same_family_reviewer`). The head is read again before posting; a moved head cancels the request.
The row then moves to `posted` only while its claim still holds it, so a superseded round is never
posted, and one comment is put on the pull request whose first line is `PASS at head <sha>` or
`FAIL at head <sha>`, naming the reviewer's family beside the writer's and listing the findings
(else the reviewer's reason). A comment GitHub does not take returns the row to pending; a runner
fault or a step with no valid verdict puts it back to wait and holds the lane. No check, landing,
state, label or push step is reachable from a request.

### The reviewer App's review

The host configuration's `review_app` (`function`, and optionally `region` and `role`; off by
default) asks the reviewer's GitHub App to write each verdict Praxis decides at a pull request head
as a GitHub review, with `nousergon-agent-pr-call review` (`app_review`): a request's verdict, right
after its comment and with the same text; a landing's pass, once its pull request is open; and an
adopted pull request's refusal. Switching it on is one line, `"enabled": true`. It is in addition
to the comment: a refusal or failure never changes the comment, the item or the merge decision, and
is one log line, `app_review <repo>#<pull>`, whose outcome is `written` or `refused <reason>`.

The measurement pass reports `review_request_oldest_minutes`, the age of the oldest waiting
request, and the packaged condition `praxis-review-request-waiting` pages above 120 minutes.

## Commands

Install `praxis-sweep` from a reviewed, immutable commit. Set the environment variable named by
`dsn_env` to the database connection string; do not put a credential in command arguments.

Praxis deploy installs the ledger and telemetry schemas with the worker’s database connection
before activating each release.
`praxis-run --config PRIVATE.json --admit ISSUES.json` validates and inserts explicitly supplied issues.
`praxis-run --config PRIVATE.json --dry-run --limit 3` reads ready rows without calling an
adapter, claiming work or changing the schema.
`praxis-run --config PRIVATE.json` processes at most one issue and writes daily metrics.

Configuration supplies command_timeout_seconds, lease_seconds,
sweep_day (timezone_name as an IANA timezone and start_hour as a local hour), the model
table with its draft and review orders ([the model table](credit-lane.md#the-model-table)), and either:
- commands: budget, draft, review, check and land (optionally state, probe), each an argv list; or
- native: repositories (target identity to existing checkout path), worktrees directory,
  routes, policy_command, budget_command, timeout_seconds, and github (token_env naming the
  environment variable that holds the token, and optionally api for a non-public endpoint).

Every command consumes JSON on stdin and emits one JSON object. No shell is involved.
A `review` command returns the [review verdict](../src/praxis/review_verdict.schema.json) with
the exact head from stdin and the reviewer's `family` alongside it. The runner records refused
verdicts in `invalid_verdicts`.
The outer command deadline kills the process group. The fixed lease must cover all four
effectful command deadlines plus at least 60 seconds. Worktrees remain available for diagnosis.
The optional `state` step receives `{"repo", "pull"}` and answers `{"state"}` from GitHub; the
runner runs it before claiming, so a merged pull request becomes the day's landing and a closed,
ejected, checks-red or unknown one becomes its recorded reason, and a read that raised waits for the
next pass.

Only draft and review may call a model. Budget, policy, checks, landing and state must be deterministic.
Budget returns a `models` object keyed by `draft` and `review`, each containing usage_percent,
observed_at, window_start, window_end (timezone-aware ISO timestamps), daily_allowance_points,
max_age_seconds, pace_cap_percent and pace_hours. The pace line is
`min(pace_cap_percent, pace_cap_percent * hours_since_window_start / pace_hours)`.
The window end controls validity, not the slope. The stop is the higher of that line and
the day's starting usage plus daily_allowance_points. Equality stops.
The deterministic runner freezes the first valid usage read for each configured sweep day
under a database row lock, until the next local boundary. The row's day key is the local date
on which that boundary started; day_start is the corresponding UTC instant. Both boundary
instants are calculated from local dates so DST days can span a different number of hours.
Unknown, stale, future-dated or invalid usage stops; a changed window requires reconciliation.
Daily budget_metrics records start_usage, stop, pace, rule, observed_at, the pace parameters
and allowed per worker.
Private configuration sets the allowance and normalizes the operator's existing meter records.
Policy consumes the pinned payload and returns allowed:true plus the same head only for work
inside the operator's merge authority; it must enforce reserved paths and holds.
Each target repository has one route, as data: `base` (the branch a draft is cut from),
`target` (the branch the pull request is opened against, whose native merge queue lands it;
`{claim}` makes a per-claim branch) and `check` (the repository's actual gate argv; `{base}`,
`{head}` and `{report_log}` are substituted). `{report_log}` is the file the gate writes pytest's
report-log to (`pytest --report-log`, JSON Lines), the record of the tests it ran; a found-done claim
closes only on it. Exit 1 is a red verdict. A repository with no route is refused before
any effect.
Optional route field: `trailer` (the commit's anchored line; `{tracker}` and `{issue}` are
substituted, default `Tracker: {tracker}`).

The native adapter cuts a `praxis/` branch directly from the fetched base commit before drafting.
It rejects changes outside the issue's Files, commits with a `Tracker:` trailer naming the tracker
issue, pushes the isolated branch, asks the API reviewer about the complete pinned diff, runs
policy and checks, then opens a pull request from that branch to the route's target and asks
GitHub to merge it through the repository's configured merge action. A red-line item opens the
same pull request but is never handed to auto-merge: a person merges it. Praxis never pushes to
the target branch. The item records the pull request and waits at `pending_merge`; a later loop
reads GitHub's state. Merged is `landed`; closed unmerged, ejected from the merge queue, or with
a required check red is `needs_fix` with its reason; an answered unknown state is a refusal with its
reason and is never recorded as landed. The required checks are the target branch's own: its
rulesets' `required_status_checks`, else its classic protection (`github.required_checks`), never a
list in Praxis's configuration. A branch that requires none is refused as unknown before it is
handed to auto-merge, since GitHub would merge it unchecked. A read that raised answered nothing: the item keeps waiting with
`reconcile retry: <error class>` as its reason and the next pass reads GitHub again, so an
outcome is always read, never inferred from a failed read.
A settled pull request can owe one GitHub follow-up (`Ledger.follow_ups`): a landed item's other
open pull requests (a `praxis/` head and the same `Implement <item>` title) are closed, each with one
comment naming the merged one (`github.close_earlier_drafts`), and a `tracker_closed` row's pull
request gets its one comment. The runner does it after the settle pass (`run.follow_up`) and marks it
done (`Ledger.noticed`). A failure is logged with its reason and retried on the next pass for a day
(`STOP_NOTICE_WINDOW`), and it never changes the row's outcome.
GitHub's auto-merge never updates a branch. So when an own pull request that was handed to
auto-merge (no red line, no adoption) waits `behind` a base that requires up-to-date branches,
the state step updates it. It uses GitHub's update-branch, pinned to the recorded head
(`github.update_behind`, the same `update_branch` call adoption uses), and it does this before
any terminal decision based on the old head's checks. That old head's red check may come from a
cause the base has since fixed. A red line is never updated or followed, because its approval
is tied to its exact head. The moved head is followed only when it is GitHub's merge
(`checkout.follow_update`), which is checked in two ways:

- Provenance: the commit has exactly two parents, the first is the recorded head, and the base
  contains the second (`github.update_parent`).
- Content: in the repository's checkout, `git merge-tree --write-tree` (Git 2.38 or later)
  merges the two parents cleanly into exactly the moved head's tree.

The ledger records a followed head as the receipt's `head` (the move kept in `followed`), and the
item keeps waiting. Any other moved head stays unknown, with its reason. An own pull request
handed to auto-merge that waits 6 hours pages `pending-merge-armed-stuck`
(`pending_merge_armed_oldest_minutes`); a held pull request's wait (`pending_merge_oldest_minutes`)
is on the metrics page, since it waits on a person.
Configure the draft command with workspace sandboxing and without network/production credentials.
The reviewer uses the API key named by key_env and returns pass/findings with a reason.
A review is only an input to the deterministic gates, never permission to widen authority.
Child commands receive only basic path, home, locale and temporary-directory environment variables.
Only the outer review adapter receives its configured review key; its Git subprocesses do not.
Install-schema alone returns without claiming work or running an adapter.

## Validation

Set PRAXIS_TEST_DSN to a disposable database: tests drop its praxis schema.
CI provides Postgres and runs every SQL test; absence of the database is a failure, not a skip.
Real Git fixtures verify stage writes, concurrent movement, policy refusals and worktree isolation.
