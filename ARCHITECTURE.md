# Architecture

One module per concern. Each row names the one thing the module owns; a fact or
decision lives in exactly one of them. `tests/test_simplicity.py` fails when a
module in `src/praxis/` has no row here, or a row names no module.

| Module | Owns |
|---|---|
| `__init__.py` | The package version |
| `ledger.py` | The durable issue state machine: admission writes, withdrawal, claim (agent jobs first for agent lanes), lease, advance, requeue, the failure reason codes and their actions (`REASONS`), the runner failures a drafter never sees and no attempt counts (`SETUP_FAILURE`), failed review rounds and redesign requests, daily refusal counts, admission from stored replacement records by key, the per-claim spend hold, each ready item's recorded publication verdict, the one lane eligibility rule (`lane_takes`) and whether any drafting row may take an item (`no_drafter`: claims, the drafting chain's `before`, and intake's `undraftable`), canary candidate queries and recorded item reasons, and the pending-merge wait settled by GitHub's reported pull request state, each read once per window across concurrent passes, and the items in flight that set serve's cadence (`in_flight`) |
| `run.py` | The bounded loop (claim, draft, review, checks, open the pull request, proven close, reviewed refile or redesign), filing receipt validation and refusal recording, exact-range done evidence checks (`unproven`), model pairing, the drafting and reviewing chains (`drafting_rows`, `review_chain`, and `chains` for one item's facts), the one never-review-free rule (`review_free`), the coverage of every complexity, visibility and mark set by the chains (`coverage_gaps`, which `praxis config check` refuses on), GitHub's own failures held as the runner's, operator landing and credential callback wiring, the chain error's reason and typed evidence (`chain_error`), and the CLI with typed `--result-file` writing, reading and refusal counts |
| `adapters.py` | The native step adapters: worktree, draft, review prompt, model probe, agreement between the landing gate's exit status and its tagged document (including unstarted gates and the done check’s Git range, tree diff and pytest report-log), exact-range landing policy with operator-supplied classification and holds, native GitHub landing, state and filing, proving a moved head is exactly GitHub's update merge (`follow_update`: `git merge-tree --write-tree` in the checkout); provisioning a routed repository's checkout with its credential helper (`configure_helper`, the one writer) and host-configured Git commit identity, and whether a checkout's configured helpers resolve as Git resolves them (`helper_refusal`) |
| `github.py` | The GitHub REST calls through one `Transport`, and which failures are GitHub's own (`GitHubError.outage`: a rate limit or server error, with its retry time): pull request opening and labeling, merge queue and state, the one way a pull request is taken back from GitHub's merge (`release`: auto-merge off and out of the merge queue, undoing only what Praxis's own login did, used by `hold`, the conflict path and both routes' check-state disarm), holding a pull request for a person (`hold`, auto-merge off and out of the merge queue, each confirmed by GitHub, else `HoldUnconfirmed`; a person's handoff is left) and settling a held merge by who merged it (`held_merged`), updating a branch from its base (`update_branch`) and the provenance of GitHub's update merge (`update_parent`), the base branch's required checks (rulesets, else classic protection) and their red runs, redesign issues, tracker reads and closure, labeled issue reconciliation through `IssueTracker`, and filing typed replacement issues with retry lookup by their record key |
| `alerts.py` | The alert intake: reading the alert log window and how many stored records it dropped, resolving each sender against the published observability registry, keying conditions by (component, condition) from typed fields, the window's one completeness verdict (coverage plus decode, identity and condition refusals), filing, updating, reopening and closing condition issues, report-only mode and the emitted run record |
| `models.py` | The operator's model table (family, transport, complexities, visibility, stop), one item's eligibility for a row (`takes`, the Python face of `ledger.lane_takes`), its dated one-day windows and the turn-on probe |
| `canary.py` | Canary item selection, scheduling, rearming, requeue decisions, run orchestration and versioned receipts with operator-supplied adapters |
| `work_policy.py` | Resolving a validated work policy's lane scopes and orders over configured execution settings, shared by the runner and native adapters |
| `gate.py` | The landing gate's local checks: publication and credential scans of added lines, and execution of touched or cited tests, with memory-kill classification, the three-dot changed-path set, runtime-download detection, and the host gate: its `flock` permits, one emitted document and its run record |
| `records.py` | Typed boundaries for work policy, ledger items, refused drafts and their SARIF-style locations, review and drafter answers, the tagged landing gate document, child step failures, done checks, replacement records and filing receipts, pytest report-log lines, and the stored JSON object log reader (`json_sequence`) with the alert record it validates (`AlertRecord`). Owns validation, typed refusal codes and published JSON Schema generation, including the operator's host configuration and required Git commit identity, the measurement pass's metric registry (`METRICS`) every alert condition is validated against, and the GitHub App grants derived from its routes |
| `intake.py` | Tracker admission against the issue contract and Git base, generated files left out before marks, refusal of an item no lane or reviewer may ever take (`claimable`), held specification refresh before requeue, operator-authorized infrastructure recovery, and refusal and stale-row counts |
| `issue_spec.py` | Issue contract and JSON Schema, issue-body sections, repository targeting, generated-file pattern matching (`generated`), intake marks and the refile record marker shared by GitHub retry lookup and ordinary intake |
| `release_channel.py` | Release eligibility from GitHub CI, tested-wheel identity, the host lock each release publishes, and published release verification |
| `release_review.py` | Applying the shared review policy at release and posting or verifying GitHub review records bound to an exact commit |
| `verdict.py` | Reviewer answers: the forced verdict tool, each transport's typed envelope, and review verdict validation and classification (`verdict_refusal`) |
| `credit.py` | The credit lane's thin caller of the router's `messages` command; the loopback route check and bounded read the chat client uses |
| `credit_tools.py` | The credit-lane read, edit and test tool loop for drafting, and its conversation compaction |
| `chat.py` | The router-resolved chat-wire client, spoken to callers in the Messages shape: which form a resolved route takes (direct loopback egress, or a target the router serves itself at the operator's router address with Praxis's router key, read by the router's own credential reader) and the router's spent-credit answer (the provider's code on a 429) as a closed credit |
| `publication.py` | Which items a public-only model may read: the target repository's visibility and the publication check on the exact issue text, and the generic deployment-fact patterns |
| `budget.py` | Usage and spend meter construction from the operator's configured readings (plan window, credit line and its period, monthly dollar lines, including a line read from the row's own receipts on an exclusive credential), and pacing and spend admission |
| `store.py` | Reading and replacing operator-named S3 objects and listing a prefix (`Store`), through boto3 |
| `metrics.py` | The tick's measurement pass: the sweep day's measured columns and their DDL, the facts read from the ledger (among them the reaction latency, `pending_unread_seconds`), run and trace tables and budget meters, the one evaluator of the alert conditions in force (`records.declared_conditions`: the packaged `alert_conditions.yaml` plus the host file's own), which pages an unmeasured fact, and the console page record |
| `sandbox.py` | The offline test container contract for operators: ordered image input digests and OCI tags, Podman and Docker argv and worker flag policy, request and result handling, and the spooled run record and its store into the operator's `test_gate_runs` |
| `process.py` | Release tool resolution, the GitHub App credential helper's one `credential.helper` value (its Git name, found on PATH) and Git's lookup of a helper value (`helper_program`), child environments, output masking, the child step boundary and its typed failure summary (with the GitHub App credential helper's refusal, `credential_failure`), whether a step's failure is the runner's own rather than the draft's (`runner_fault`, GitHub's own failures included through `github_outage`, and a model route the router could not resolve, `RouteUnavailable`), the shared-checkout lock and `Refusal`; the worker-slot pass loop and the slot memory room read from the service's cgroup v2 limits |
| `telemetry.py` | Content-free call receipts: each call's receipt, the spool and its drain to Postgres (the agent heartbeat and log line are `nousergon_lib.agent_heartbeat`) |
| `sweep_day.py` | The configured sweep calendar day |
| `qualify.py` | Route probe envelopes, spend-figure freshness, model registry validation and the draft setup check (installation qualification is `host.qualify`) |
| `policy.py` | What may land: the shared red-line classifier (`nousergon_lib.redline`) over the operator's policy file, on each exact head and on each issue intake admits (its red-line mark), the authority check on an exact head with its red-line lines, the one rule for handing a pull request to GitHub's merge on every route (`landing_red_lines`: never a red line by marks or by the exact range, an unclassified range is red line 3) and a queue route's landing (its pull request opened with its `Red-line:` trailer, GitHub auto-merge enabled once only when no red line is found) and state (a red line found handed to GitHub's merge is held, `github.hold`) |
| `host.py` | The operator's `praxis` command: host configuration loading (`records.HostConfig`), the runtime document with every host path and hook derived from it, the ledger DSN read by SSM parameter name, the one registry of hooked step kinds (`STEPS`) that rendering, dispatch and qualification read, GitHub App tokens by mode, the always-on `serve` (slots, the tick's intake, in-flight count and wake, its cadence (`pass_seconds`: the idle tick, and passes of intake and wake between ticks while work is in flight, stretched to the configured GitHub call budget), then on the idle tick each registered tick step (the alert intake, then the measurement pass with the quarantined gate-run count), its serve record with liveness, last-successful-tick progress and each routed checkout's credential helper, rewritten to the canonical value and resolved on its PATH before its first record (`heal_helpers`)), `budget` (the meters the runner's budget adapter reads), `work` (one record per logical slot, written at start and after every pass; a replacement process inherits the slot's last pass), `health` (progress: this serve generation is live, its intake ticked and every configured slot completed a recent pass; `--ready`, for deploys: live and every slot started; both red while a checkout's helper cannot run), `beat` (the heartbeat, the one paging signal, sent only on progress), `qualify` (installation readiness, including Git commit identity drift), `checkout` and `close`; only hooks it dispatches are rendered |
| `deploy.py` | `praxis deploy`: the host's release lifecycle (fetch the operator's configuration repository, releases content-addressed by the digest of the configuration directory and Praxis pin they are built from, a virtualenv per release host lock verified against its pinned SHA-256, qualification as the worker, write-ahead activation record before `previous` and `current` swap atomically, recovery of an interrupted activation from that record, rendered worker, beat and deploy units, each bounded by its optional `deploy.caps` memory cap, `praxis health --ready` of the running release's generation on every run, health window, total rollback and hold, pruning) and the signals it publishes (`--contract`) |

## How it runs

The ledger is the queue; the operator's lease-queue design is the contract. The operator runs
one always-on worker per drafting lane, with a configured number of parallel slots per lane.
Each slot loops: `run.py --lane <lane>` settles any pull request GitHub has merged or refused,
claims one item, and carries it through draft, review, checks and a pull request opened against
the repository's native merge queue, then the slot claims the next. When the queue is empty a slot
waits for serve's wake (intake or requeue left work, or a pull request awaits GitHub), with a slow
fallback poll; while anything is in flight serve looks again every minute or two rather than on its
idle tick (`host.pass_seconds`); at a budget stop it idles rather
than exits. No timer drives the sweep: `tests/test_simplicity.py` fails if a timer unit is shipped. The
timers `praxis deploy` renders run the liveness beat and the release reconciler; neither claims work. Slots
share one repository checkout, so parent-repository Git commands take `process.locked` in turn.

## Simplicity guards

- `tests/test_simplicity.py`: this map, no behaviour keyed on a specific repository,
  issue number or model id, and a test naming every reason code.
- A weekly dead-code report (`.github/workflows/dead-code.yml`), report-only.


### Adopting an existing pull request

An operator can admit an item keyed by repository and pull request number with
`adopt: {pull, branch, head, author_family}`. The family must match a configured model family.
The draft step pins the remote head in a detached worktree. The shared review policy
determines whether that head needs opposite-family review. Dated drafter waivers apply to new drafts. An adopted item is never an agent job:
a failure that would stop it for an agent parks it for a person (`adopt_stopped`).

The operator owns the existing-PR landing route and supplies a reconciliation callback to the
runner. It can use `github.refresh_adopted` to protect exact-head approval and update the branch
from its base after disabling any stale automatic merge, through GitHub's update-branch operation
pinned to the approved head (`expected_head_sha`), so a head pushed in between is refused, not
updated. A head that changed returns `adopt_refreshed` with that head, and the ledger invalidates
the old receipt before the item can be reviewed again. A merged verdict must carry the verified head. The daily record counts
distinct adopted items claimed that day.
