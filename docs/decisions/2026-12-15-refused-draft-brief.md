# The refused draft in the next brief

- Status: accepted (pending review)
- Date: 2026-12-15
- Scope: how a retry or agent fix job reads the pushed draft that review or the landing gate refused

## Context

A review or checks refusal concerns lines of a pushed draft, and the next drafter or agent job
starts at the base. The first fix told it to fetch the draft with Git. A tool-loop lane has only
file tools and the landing gate (`credit_tools.TOOLS`), so it could not read the lines it was asked
to fix.

## Decision

1. **The runner reads the draft, not the model.** The draft step fetches each refused draft and puts
   its diff into the brief for every lane (`GitAdapters.rejected_changes`). A read-only Git tool for
   the tool loop was rejected: it would serve one lane type, and the CLI lanes would still need a
   second way to the same fact.
2. **One record, written once.** The runner writes the refused draft's record
   (`records.RejectedDraft`: head, branch, locations, dropped) into the refusal's history evidence
   (`Runner.refuse`, the only writer). The next claim reads it back from history entries whose
   reason leads with `REVIEW_REFUSED` or `CHECKS_REFUSED` (`ledger.REJECTED`). Reason text only
   displays head and branch and is never parsed, because it repeats a reviewer's or gate's words.
3. **Bounded by the review bound, cut only between hunks.** The brief fits `REVIEW_DIFF_BYTES`,
   the bound the reviewer is held to, located hunks included. Past it, `patch_brief` takes, each
   while it fits, the located hunks, then the rest of the located files, then other hunks in patch
   order, and names what it left out.
4. **Locations are structured data, never read from prose.** See below.

## Locations: SARIF-style structured data

The standard is SARIF 2.1.0 (OASIS), the interchange format static analysers and CI systems use to
report a result's physical location: `artifactLocation.uri` and `region.startLine` /
`region.endLine`. Praxis declares the flattened form `{"path", "startLine", "endLine"}` as a typed
contract (`records.Location`, a frozen Pydantic model that forbids undeclared fields), and the two
verdicts that carry it:

- `records.GateVerdict`: a red landing gate's whole stdout, one document parsed only by
  `model_validate_json` (the gate writes all else on stderr; stdout over the bound is refused by
  its size, never cut). The gate fills `locations` from its tools' own JSON: ruff
  `--output-format json` (`filename`, `location.row`, `end_location.row`), basedpyright
  `--outputjson` (`file`, `range.start.line`, `range.end.line`, zero-based), pytest junit XML or
  `--report-log` (`file`, `line`). `properties` is SARIF's property bag for a gate's own extras.
- `records.ReviewVerdict` with `records.Finding` (a SARIF result: `message` and `locations`): a
  reviewer's whole answer on every transport, parsed only by `model_validate_json`. Its JSON
  Schema is the credit transport's forced tool input, an `events` (codex exec) reviewer's
  `--output-schema` (the shipped `review_verdict.schema.json`), and told in full to any other
  transport, whose whole reply must be the object. Because a model's structured-output facility
  reads it, it is an answer schema in the OpenAI Structured Outputs strict subset: every object
  closed, every property required (an optional value is a nullable type, never an omitted key).
  The wire schema carries the shape only: its keywords are an explicit allowed list
  (`records.STRICT`: types, properties, required, items, enum, const, closed objects, `anyOf`,
  `$defs`, `$ref`, title and description). Every value constraint (non-blank text, path syntax, the
  40-hex head, line bounds) is enforced by the record on parse, where a failure is a recorded
  `contract_refused`, never put on the wire: `records.WireSchema`, a Pydantic `GenerateJsonSchema`,
  drops them in one place, so the record stays their one home. `records.json_schema` is the one
  generator of every shipped schema and refuses an answer schema with any keyword outside the list
  (`records.strict_violations`); `tests/test_records.py` walks every shipped file. Codex CLI
  0.174.0 had rejected earlier schemas for a non-required `locations`, then for lookaround in a
  `pattern`; record schemas, which no model reads, keep their value constraints.
- `records.DoneClaim` (or `records.Proposal`, told apart by `action`, `records.DRAFTER_ANSWER`):
  a drafter's whole answer when it changes nothing. A done claim's `locations` reuse
  `records.Location` (a test is the lines of its function, so no test-id field is needed),
  with typed `commits` and `pulls`; `evidence` is shown, never searched.

No answer is searched for JSON: a verdict or claim inside a fence or prose is refused. A verdict
that fails its contract is refused with the failed fields named (fail closed): a review answer is
no verdict, recorded and counted by its reason code (`records.VerdictRefusal`: `command_failed`,
`malformed_envelope`, `contract_refused`, `wrong_head`, each decided only in
`adapters.GitAdapters.ask`, the one exit of verdict acquisition), and the next reviewer is asked; a
red gate's refusal records why
(`dropped: {"invalid_verdict": 1}`); a drafter's answer is no claim. Nothing falls back to reading
text. `adapters.locate` keeps a location only when its path is byte-equal to
one the draft changed (`git diff --name-only -z`, read as bytes), records it once, caps the record
at 50, and counts each dropped location by reason. With no location, the brief keeps patch order:
nothing is guessed. Each refused draft's record holds the filtered locations once; history keeps
only the findings' messages for display. The daily report (`ledger.refused_drafts`) counts, on the
day each entry was written, located and unlocated refusals and dropped locations by reason, with
reviewer calls that yielded no verdict under `invalid_verdicts`, by code, so an emitter that gives
none, or wrong ones, shows. The brief on refused drafts is written only through `adapters.Brief`,
which counts every byte it emits (lead, headings, hunks and the omission note) and refuses a write
past its bound, so what is emitted is what is counted.

## Rejected: free-text location matching

Reading `path:line` out of a finding's or gate's prose was built and reviewed over nine rounds on
this change, and each round found another class of false or missed location:

| Rule tried | Failure found in review |
|---|---|
| A single cut at 12,000 characters | a finding on the last hunk was lost |
| Substring match per changed path | `other-mod.py:19` located a changed `mod.py` |
| Text-mode pipe | `x\rcited.txt` arrived as `x\ncited.txt` |
| Masked display line | control characters in a path were folded away |
| Non-overlapping search per path | `xa.py a.py a.py:7`: an invalid occurrence consumed the valid one |
| Every candidate, longest overall wins | `a.py:7, b.py:9` with `7, b.py` changed replaced both true ones |
| POSIX leftmost-longest tokenizer | still a heuristic: prose decides what a location is |
| One verdict object searched for in a reply | a verdict-shaped example in prose was taken as the answer |
| `path:line` and `path::test` read from a `NO-CHANGE: done` line | the same class, on the done path |

A location is a fact the tool that found the failure already knows; recovering it from prose that
tool or a model wrote is guessing. The tokenizer, the JSON scavenger, the done-line extractor, their
tests and every text reader of evidence were deleted.

## Process output is read only as whole documents

The same class reaches every child process, so each one hands Praxis a whole document and nothing
is read from a line of text: a gate's verdict is its whole stdout; a child adapter step's result,
or its failure (`records.StepFailure`, summarized from the exception object by
`process.failure_summary` inside the child's boundary `process.run_step`), is its whole stdout,
and its stderr is never read; an agent CLI's output is one `result` document or JSON Lines, read
only by `verdict.cli_rows`; and `praxis-run --result-file PATH` writes a probe, canary or worker
pass report as one `records.RunReport` document (`run_report.schema.json`) for the operator's
host, with stdout left for people. `tests/test_simplicity.py` (`text_scavenging`, the rules of the
operator's gate guard) fails on any last-line read, brace search, `raw_decode`, per-line parse
outside `cli_rows`, or regular expression over process output under `src/praxis`.
