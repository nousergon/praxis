# The issue ledger lease

`praxis.ledger.lease` is how every lane takes work: one table, `praxis.issue_ledger`, one row per
issue, and a lease on the row while a lane works on it.

## The table

| Column | Meaning |
|---|---|
| `repo`, `issue` | The key. `repo` is a bare repository name. |
| `stage` | One of `lease.STAGES`. A lane holds a row only in `lease.HELD` (`building`, `reviewing`, `landing`). |
| `lane` | The lane or lanes (comma separated) that worked the row last. |
| `owner` | `sweep` for rows the sweep may claim. Any other owner's rows are never claimed. |
| `holder`, `lease_until` | The lane holding the row and until when. Empty and null when free. |
| `attempt` | Counted attempts. Only grows. |
| `reason`, `since`, `updated_at` | Why the row is where it is, and since when. |

The schema name `praxis` is the package's own. Whatever writes the table from evidence (the tick)
must never erase a live lease; that writer is the deployment's.

## Calls

- `claim(cur, lane, stages, into, now, among=..., rung=..., max_attempt=...)` takes the first free
  row with one `UPDATE ... (SELECT ... FOR UPDATE SKIP LOCKED LIMIT 1)`, so two lanes never hold one
  row. The lease is the stage limit (`lease.STUCK_AFTER`).
- `renew` extends a live lease; `None` means the lease is lost and the lane must stop.
- `release` frees the row into a stage with `<outcome>: <reason>` in one statement.
- `claimable` is the same rule as a pure function. The tests pin it against `CLAIM` on Postgres, and
  `praxis.ledger.memory.MemoryBook` uses it, so a lane tested in memory follows the database's rule.
- `plan_reviews` and `release_reviews` run a review lane through the ledger: one lease per issue,
  held in `reviewing`, with items that name no issue handed back to their author.

## What a deployment passes in

- The database address: `connect(database_url)` (needs the `postgres` extra).
- A `Grammar(owner, tracker, alias)`: the organisation whose `owner/repo#N` refs count, the tracker
  repository a bare `I123` names, and an optional short alias for it.
- The tracker name for `ledger_key`, and, for `release_reviews`, which lanes' passes are required.

Run the Postgres tests with `PRAXIS_LEDGER_TEST_DSN` set to a throwaway database; they drop and
recreate the table.
