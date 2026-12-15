# SQLite default store; Postgres as an optional extra

- Status: accepted
- Date: 2026-12-15
- Scope: the ledger and telemetry storage used by `praxis-run`

## Context

The core package required `psycopg2-binary` and `nousergon-lib` for every installation, and the
ledger SQL lived in `ledger.py` with Postgres-specific syntax throughout. A fresh `pip install`
without extras could not run a claim/land cycle on SQLite, and CI could only exercise storage
with a Postgres service. The operator's box has a Postgres run record that must remain unchanged
after its pin bump, so the existing Postgres SQL and row shapes are the compatibility contract.

## Criteria

Core install with no extras; no third-party package for the default store; one shared record and
claim contract (`records.Issue`, `Claim`, the ledger state machine); one home for each backend's
SQL; Postgres behavior preserved exactly; early failure on an unknown DSN/backend.

## Standards considered

| Option | Why not chosen |
|---|---|
| SQLAlchemy Core | Adds a large required dependency and an expression layer over the two dialects. The queue's claim, lease, history and aggregate statements already exist as tested Postgres SQL; porting them would change the box's SQL surface and add a second abstraction for the same facts. |
| An ORM (for example SQLAlchemy ORM or Django ORM) | A row-object model is a poor fit for set-based claim (`FOR UPDATE SKIP LOCKED`), JSON history, partial updates and upserts, and would add a dependency and migration machinery while duplicating the existing schema. |
| Raw DB-API with two dialects (chosen) | Stdlib `sqlite3` for the default, optional `psycopg2` for Postgres, behind one `typing.Protocol`. No new runtime dependency beyond Pydantic; the Postgres implementation keeps the original SQL and row shape; SQLite implements the same operations with its own dialect; all SQL lives in one module per backend. |

## Decision

`store.Store` is the single ledger storage interface. `store_sqlite.SQLiteStore` is selected by
default (`sqlite:///praxis.db`) and uses stdlib `sqlite3`; `store_postgres.PostgresStore` is
selected for `postgres://` or `postgresql://` DSNs and imports `psycopg2` lazily on first use.
`ledger.Ledger` keeps the state machine, validation, reason classification and daily arithmetic;
the stores own persistence and SQL. The typed records in `records.py` / `models.py` remain the
shared input contract; `Claim` and `RequeueOutcome` keep their existing shapes.

Telemetry drains call receipts through the same store, so the trace table exists on both
backends. Heartbeat and step logging use stdlib `logging` (one JSON line per event); the operator
may attach a file handler through the `heartbeat` config instead of importing a private package.

## SQL feature map

| Postgres feature in `store_postgres.py` | SQLite equivalent in `store_sqlite.py` |
|---|---|
| `FOR UPDATE SKIP LOCKED` in `claim` | `BEGIN IMMEDIATE` write transaction: one writer picks and updates the first eligible row atomically. |
| `SELECT ... FOR UPDATE` on `praxis.sweep_day` in `budget`; `pg_advisory_xact_lock` in `spend` | `BEGIN IMMEDIATE` serializes the read-verdict-write transaction for that day/line (a coarser writer lock, sufficient for one SQLite file). |
| `jsonb` columns and operators (`->`, `->>`, `||`, `?`, `?|`, `jsonb_set`, `jsonb_build_object`, `jsonb_agg`, `jsonb_array_elements*`) | `TEXT` columns holding canonical JSON, decoded to Python objects on read; history/marks/visibility arithmetic is Python over the parsed values, with JSON functions only where a single statement needs them. |
| `ON CONFLICT ... DO UPDATE` / `ON CONFLICT DO NOTHING` | SQLite `ON CONFLICT ... DO UPDATE` and `INSERT OR IGNORE`, including `WHERE` on the trace upsert. |
| `timestamptz` and `date` | ISO-8601 UTC microsecond text and ISO date text; the store normalizes to timezone-aware `datetime` / `date` on read, and comparisons use normalized UTC strings. |
| `text[]` (`reviewers`, `unnest(...)`) | JSON text lists and parameterized per-row loops/`IN (...)`; multi-row rewrites use one transaction and the same reason/token/age guards. |
| `md5(specification::text)` | Python `hashlib.md5` over the canonical stored JSON text. |
| `starts_with`, regex `~`/`!~`, `ANY(...)` over arrays, `cardinality`, `jsonb_typeof` | Python `str.startswith`, compiled `re`, set/list membership over parsed JSON, and schema validation in `records.py` / `models.py`. |
| `coalesce`, `FILTER (WHERE ...)`, `CASE` in trace rollups | Equivalent Python aggregation of the selected trace rows inside the run upsert transaction. |
| Additive `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` migrations | `PRAGMA table_info` check plus additive `ALTER TABLE ... ADD COLUMN` in `install()`. |

## Consequences

- `dependencies` is Pydantic only; `postgres` is an extra carrying `psycopg2-binary`. No `router`
  extra is needed: the router credit adapter is stdlib and imported only when a router transport
  is configured.
- CI has a no-extras SQLite job and keeps the Postgres job with `PRAXIS_TEST_DSN`; the ledger test
  fixture runs SQLite always and adds Postgres when that DSN is set.
- The operator's box keeps its `dsn_env` Postgres DSN and receives the unchanged Postgres schema,
  SQL and run record; only its installation adds the `postgres` extra.
- No second record shape is introduced: records.py/models.py remain the contract and the ledger
  reads/writes the same validated `Issue` specification.
