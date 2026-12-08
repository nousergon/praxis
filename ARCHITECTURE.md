# Architecture

One module per concern. Each row names the one thing the module owns; a fact or
decision lives in exactly one of them. `tests/test_simplicity.py` fails when a
module in `src/praxis/` has no row here, or a row names no module.

| Module | Owns |
|---|---|
| `__init__.py` | The package version |
| `ledger.py` | The durable issue state machine: intake, claim, lease, advance, requeue, daily report, and the per-claim spend hold |
| `run.py` | The bounded loop (claim, draft, review, checks, land), model pairing and the CLI |
| `adapters.py` | The native step adapters: worktree, draft, review prompt, model probe, checks, landing |
| `models.py` | The operator's model table (family, transport, complexities, visibility, stop), its dated one-day windows and the turn-on probe |
| `verdict.py` | Reviewer answers: the forced verdict tool, agent output and the one verdict object in text |
| `credit.py` | The credit lane's thin caller of the router's `messages` command; the loopback route check and bounded read the chat client uses |
| `credit_tools.py` | The credit-lane read, edit and test tool loop for drafting |
| `chat.py` | The router-resolved chat-wire client, spoken to callers in the Messages shape |
| `budget.py` | Usage and spend pacing from meter records |
| `process.py` | Child environments, output masking, failure summaries, the shared-checkout lock and `Refusal` |
| `telemetry.py` | Content-free call receipts: each call's receipt, the spool and its drain to Postgres |
| `sweep_day.py` | The configured sweep calendar day |
| `heartbeat.py` | The agent heartbeat: the one record every working agent writes, whatever its model or harness, the request records its hook events capture (an ask received as a candidate, promoted to work by the agent's own work action or promise, or answered; a thread resolved; an explicit close), and their one writer to a configured destination |

## How it runs

The ledger is the queue; the operator's lease-queue design is the contract. The operator runs
one always-on worker per drafting lane, with a configured number of parallel slots per lane.
Each slot loops: `run.py --lane <lane>` claims one item and carries it through draft, review,
checks and landing, then the slot claims the next. When the queue is empty a slot waits for an
intake or requeue notice, with a slow fallback poll; at a budget stop it idles rather than
exits. There is no timer: `tests/test_simplicity.py` fails if a timer unit is shipped. Slots
share one repository checkout, so parent-repository Git commands take `process.locked` in turn.

## Simplicity guards

- `tests/test_simplicity.py`: this map, no behaviour keyed on a specific repository,
  issue number or model id, and a test naming every reason code.
- A weekly dead-code report (`.github/workflows/dead-code.yml`), report-only.
