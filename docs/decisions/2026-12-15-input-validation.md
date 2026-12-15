# Input validation: one typed declaration per record

- Status: accepted (pending review)
- Date: 2026-12-15
- Scope: the typed records Praxis reads from outside the process

## Context

Praxis reads records from outside the process: the operator's config (the work policy, the model
table), ledger items that intake admits, and adapter replies. Before this decision each record was
checked by hand. An inventory of `origin/main` at `ed7f293`:

| Where | What | Lines |
|---|---|---|
| `ledger.py` `Issue.validate` | 11 `raise ValueError` checks on the ledger item, plus `_is_list`/`_is_seq` guards | 36 |
| `work_policy.py` `load` | jsonschema call, 7 `raise ValueError` checks, `schema_validator`, TypeGuard helpers | 45 |
| `work_policy.schema.json` | the hand-written JSON Schema (added 2026-12-11), used only by `work_policy.load` and its test | 56 |
| `models.py` `check`/`table` | the model row: a 15-clause `problems` list, 4 TypeGuards, `words`/`marks`/`argv` | ~75 |
| `run.py`, `adapters.py`, `chat.py`, `credit.py`, `verdict.py` | adapter replies and receipts: about 30 `raise ValueError`/`TypeError` on JSON from a child process or HTTP | ~60 |

In all, `src/` held 112 `raise ValueError`/`TypeError` sites; most of the rest are state-machine
rules (a transition, a lease, a limit), not input shape, and stay where they are.

The hand checks share three faults. Each says *that* a record is wrong but not *which field*
(`malformed work policy`, `model x: invalid or incomplete row`). The JSON Schema and the Python
checks are two homes for the same fact (the schema's `enum` and `COMPLEXITIES`). And a field the
code does not know is silently accepted by every hand check except the work policy.

## Criteria

Strict typing under basedpyright; JSON Schema export from the same declaration; error text that
names the field; runtime cost; dependency weight; fail closed on unknown fields; ecosystem standard.

## Options, measured

Each option implemented the same record, the work policy with all of today's rules (lane scope,
distinct orders, orders and metadata naming known lanes, distinct metadata cells, aware ruling
times). Measured on Python 3.13, a four-lane policy, 20,000 validations each. Scripts are not
committed; the Pydantic version is `src/praxis/records.py`.

| | Pydantic 2.13 | msgspec 0.23 | attrs 26.1 + cattrs 26.2 | jsonschema 4.26 + TypedDict |
|---|---|---|---|---|
| Lines (non-blank, non-comment) | 57 | 59 | 63 | 51 + 56-line schema file |
| basedpyright strict | 0 errors | 0 errors | 9 errors (validator lists are partially unknown) | 2 errors (`iter_errors` overload) |
| JSON Schema export | yes, `TypeAdapter.json_schema` (2020-12) | yes, `msgspec.json.schema` | none built in | the schema is the source; types written twice |
| Bad enum at `lanes[2].draft[0]` | `lanes[2].draft[0]: Input should be 'low', 'mid' or 'high'` | ``Invalid enum value 'unknown' - at `$.lanes[2].draft[0]` `` | `While structuring WorkPolicy (1 sub-exception)` (needs `transform_error` for a path) | `$.lanes[2].draft[0]: 'unknown' is not one of [...]` (echoes the input) |
| Unknown field | refused, names it | refused, names it | refused (`forbid_extra_keys`) | refused, names it |
| Validate time | 6.5 µs | 6.9 µs | 22.9 µs | 335 µs |
| Import time (cold) | 65 ms | 57 ms | 19 ms | 105 ms |
| New installed weight for Praxis | **0**: `nousergon-lib`, already a dependency, requires Pydantic | +0.7 MB | +1.2 MB | 0 (today's dependency, 2.6 MB with `rpds`, `referencing`) |
| Ecosystem | the de facto standard (FastAPI, the OpenAI and Anthropic SDKs, `nousergon-lib`) | niche, fast | common for classes, rarely for input validation | the interchange standard, not a typing tool |

## Decision

**Pydantic v2**, validating stdlib dataclasses and `TypedDict`s through `TypeAdapter`, in one
module, `records.py`. Every record is declared once; validation and the published JSON Schema both
come from that declaration; `extra="forbid"` refuses unknown fields; a rule a schema cannot express
(distinct items, an aware time, a cross-field rule) is a named validator beside the record.

Validation is **strict** (`strict=True`, `revalidate_instances="always"`): a value of the wrong type
is refused, never coerced, and the ledger writes the validated record's JSON dump
(`Issue.specification`). Lax mode validated a converted copy (a set as a list, bytes as text) while
the original was written, which then failed JSON serialization; the value validated is now the value
written. Each format the records share (complexities, visibilities, mark syntax, the head SHA, an
aware time, the lane scope) has one declaration in `records.py` that `models.py`, the ledger and
the schema export import; a model table row and a work policy lane validate their scope through the
same `LaneScope` record.

A constraint is declared once and carries both its schema keyword and its runtime check: `UNIQUE`
(`uniqueItems`) and `_Pattern` (`pattern`, or `not: {pattern}` for a refused shape). A published
pattern ends a value at `END`, `(?![\s\S])`, never `$`: Python's `re` lets `$` match before a final
line feed and ECMA-262 does not, so `red_line\n` would be a mark in one dialect only. The runtime
searches with Python's `re`; the patterns use syntax both dialects read alike. An integral JSON float
(`1.0`) is the integer Draft 2020-12 says it is; a fractional one is refused. A work policy lane's
scope is validated once; the model table `load` builds (`models.ModelTable`) travels with the config
to the runner and the native adapter, and `table` returns it as is. Patterns use no `\s`/`\S` shorthand, whose meaning differs between Python,
ECMA-262 and the validator's engine; non-blank text names `str.isspace`'s characters explicitly
(`BLANKS`). `tests/test_records.py` sets every field of a full valid record to each value of a fixed
pool, and fails when the runtime and the shipped schema disagree, unless the runtime refuses alone by
a named cross-field rule.

Why the others lost:

- **msgspec** ties Pydantic on typing, speed and error text, but would be a new dependency while
  Pydantic is already installed, and its constraints (`Meta`) cannot express distinct items, so
  those rules move into `__post_init__` and out of the exported schema.
- **attrs + cattrs** has no schema export, fails basedpyright strict on its validator lists, and its
  errors name no field without an extra transform step.
- **jsonschema** keeps two homes for every field (the schema and the Python types), validates 50
  times slower, and echoes the rejected input into the error, which for an issue body may be private
  text.

Refusal text never carries the input value (`records.refusal`), so it is safe to count and log.

## Consequences

- `work_policy.schema.json` is now generated; `ledger_item.schema.json` is new. Both ship in the
  wheel. `tests/test_records.py` fails when a committed schema differs from its record; regenerate
  with `python -m praxis.records`.
- `jsonschema` leaves the runtime dependency list; `pydantic>=2.11,<3` joins it explicitly.
  `jsonschema` stays a `dev` dependency only, for that parity matrix.
- `Issue` construction still never refuses; `Issue.validate()` does, so an intake batch still
  refuses one malformed item rather than all of them.
- Remaining records, each its own change: the model row (`models.check`), whose unknown-field
  refusal needs a census of the operator's live keys first; the runner config (`run.runner`); and the
  adapter replies (verdict and agent results, chat and credit responses, budget results, receipts).
