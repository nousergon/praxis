# Architecture

One module per concern. Each row names the one thing the module owns; a fact or
decision lives in exactly one of them. `tests/test_simplicity.py` fails when a
module in `src/praxis/` has no row here, or a row names no module.

| Module | Owns |
|---|---|
| `__init__.py` | The package version |
| `ledger.py` | The durable issue state machine: intake, claim, lease, advance, requeue, daily report |
| `run.py` | The bounded loop (claim, draft, review, checks, land), model pairing and the CLI |
| `adapters.py` | The native step adapters: worktree, draft, review prompt, model probe, checks, landing |
| `models.py` | The operator's model table (family, transport, complexities, visibility, stop), its dated one-day windows and the turn-on probe |
| `verdict.py` | Reviewer answers: the forced verdict tool, agent output and the one verdict object in text |
| `credit.py` | The credit-lane endpoint client and its admission refusals |
| `credit_tools.py` | The credit-lane read, edit and test tool loop for drafting |
| `chat.py` | The router-resolved chat-wire client, spoken to callers in the Messages shape |
| `budget.py` | Usage and spend pacing from meter records |
| `process.py` | Child environments, sandboxing, failure summaries and `Refusal` |
| `telemetry.py` | Content-free call receipts: the spool and its drain to Postgres |
| `sweep_day.py` | The configured sweep calendar day |

## Simplicity guards

- `size_budget.toml` with `scripts/check_size.py`: package, file and function ceilings.
  Raising one needs a new `reason`. Listed exceptions are deletion targets.
- `tests/test_simplicity.py`: this map, no behaviour keyed on a specific repository,
  issue number or model id, and a test naming every reason code.
- A weekly dead-code report (`.github/workflows/dead-code.yml`), report-only.
