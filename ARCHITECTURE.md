# Architecture

One module per concern. Each row names the one thing the module owns; a fact or
decision lives in exactly one of them. `tests/test_simplicity.py` fails when a
module in `src/praxis/` has no row here, or a row names no module.

| Module | Owns |
|---|---|
| `__init__.py` | The package version |
| `ledger.py` | The durable issue state machine: intake, withdrawal, claim (agent jobs first for agent lanes), lease, advance, requeue, the failure reason codes and their actions (`REASONS`), failed review rounds and redesign requests, daily counts of reviewer, done-evidence, landing-gate document and filed-replacement refusals, the stored replacement records read back by key, the per-claim spend hold, each ready item's recorded publication verdict, and the pending-merge wait settled only by GitHub's reported pull request state |
| `run.py` | The bounded loop (claim, draft, review, checks, open the pull request, or a proven close, reviewed refile with its filed issues admitted from their typed records, or redesign), exact-range done evidence checks (`unproven`), model pairing and the CLI with its typed `--result-file` report |
| `adapters.py` | The native step adapters: worktree, draft, review prompt, model probe, landing gate results, read from the gate's exit status and its one tagged stdout document, which must agree (including unstarted gates and the done check’s Git range, tree diff and pytest report-log), pull request opening and the GitHub state read |
| `github.py` | The GitHub REST calls through one `Transport`: open a pull request, hand it to the repository's merge queue, read its state, and the tracker issue operations (linked redesign issues, the idempotent found-done close, the landing close and reviewed refiling, each found again by its receipt); no deployment facts |
| `models.py` | The operator's model table (family, transport, complexities, visibility, stop), its dated one-day windows and the turn-on probe |
| `work_policy.py` | Resolving a validated work policy's lane scopes and orders over configured execution settings, shared by the runner and native adapters |
| `records.py` | The typed records read from outside the process (work policy, ledger item, a refused draft and its SARIF-style locations, the review and drafter answer contracts, the landing gate's tagged document (green, red, could_not_run) and its refusal codes, a child step's failure record carrying a gate refusal code, a reviewer call's refusal codes, done checks and their refusal codes, a replacement issue's record and the file command's receipt, and pytest report-log lines), their validation, refusal text naming each failed field, and the one generator of the shipped JSON Schemas, with the strict structured-output check on answer schemas |
| `issue_spec.py` | Issue-body sections, repository targeting and intake marks |
| `verdict.py` | Reviewer answers: the forced verdict tool, each transport's typed envelope, and review verdict validation and classification (`verdict_refusal`) |
| `credit.py` | The credit lane's thin caller of the router's `messages` command; the loopback route check and bounded read the chat client uses |
| `credit_tools.py` | The credit-lane read, edit and test tool loop for drafting, and its conversation compaction |
| `chat.py` | The router-resolved chat-wire client, spoken to callers in the Messages shape |
| `publication.py` | Which items a public-only model may read: the target repository's visibility and the publication check on the exact issue text, and the generic deployment-fact patterns |
| `budget.py` | Usage and spend pacing from meter records |
| `process.py` | Child environments, output masking, the child step boundary and its typed failure summary, the shared-checkout lock and `Refusal` |
| `telemetry.py` | Content-free call receipts: each call's receipt, the spool and its drain to Postgres (the agent heartbeat and log line are `nousergon_lib.agent_heartbeat`) |
| `sweep_day.py` | The configured sweep calendar day |

## How it runs

The ledger is the queue; the operator's lease-queue design is the contract. The operator runs
one always-on worker per drafting lane, with a configured number of parallel slots per lane.
Each slot loops: `run.py --lane <lane>` settles any pull request GitHub has merged or refused,
claims one item, and carries it through draft, review, checks and a pull request opened against
the repository's native merge queue, then the slot claims the next. When the queue is empty a slot
waits for an intake or requeue notice, with a slow fallback poll; at a budget stop it idles rather
than exits. There is no timer: `tests/test_simplicity.py` fails if a timer unit is shipped. Slots
share one repository checkout, so parent-repository Git commands take `process.locked` in turn.

## Simplicity guards

- `tests/test_simplicity.py`: this map, no behaviour keyed on a specific repository,
  issue number or model id, and a test naming every reason code.
- A weekly dead-code report (`.github/workflows/dead-code.yml`), report-only.


### Adopting an existing pull request

An operator can admit an item keyed by repository and pull request number with
`adopt: {pull, branch, head, author_family}`. The family must match a configured model family.
The draft step pins the remote head in a detached worktree. The runner requires review from a
different family and ignores drafting waivers for adoption. An adopted item is never an agent job:
a failure that would stop it for an agent parks it for a person (`adopt_stopped`).

The operator owns the existing-PR landing route and supplies a reconciliation callback to the
runner. It can use `github.refresh_adopted` to protect exact-head approval and update the branch
from its base after disabling any stale automatic merge, through GitHub's update-branch operation
pinned to the approved head (`expected_head_sha`), so a head pushed in between is refused, not
updated. A head that changed returns `adopt_refreshed` with that head, and the ledger invalidates
the old receipt before the item can be reviewed again. A merged verdict must carry the verified head. The daily record counts
distinct adopted items claimed that day.
