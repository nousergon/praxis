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
   the bound the reviewer is held to. Past it, `patch_brief` takes every located hunk, then the
   rest of the located files, then other hunks in patch order, and names what it left out.
4. **Locations are structured data, never read from prose.** See below.

## Locations: SARIF-style structured data

The standard is SARIF 2.1.0 (OASIS), the interchange format static analysers and CI systems use to
report a result's physical location: `artifactLocation.uri` and `region.startLine` /
`region.endLine`. Praxis declares the flattened form `{"path", "startLine", "endLine"}` as a typed
contract (`records.Location`, a frozen Pydantic model that forbids undeclared fields), and the two
verdicts that carry it:

- `records.GateVerdict`: a red landing gate's last stdout line, parsed only by
  `model_validate_json`. The gate fills `locations` from its tools' own JSON: ruff
  `--output-format json` (`filename`, `location.row`, `end_location.row`), basedpyright
  `--outputjson` (`file`, `range.start.line`, `range.end.line`, zero-based), pytest junit XML or
  `--report-log` (`file`, `line`). `properties` is SARIF's property bag for a gate's own extras.
- `records.ReviewVerdict` with `records.Finding` (a SARIF result: `message` and `locations`): a
  reviewer's answer on every transport, parsed only by `model_validate_json`. Its JSON Schema is
  the credit transport's forced tool input and is shipped as `review_verdict.schema.json` for a
  CLI that takes an output schema.

A verdict that fails its contract is refused with the failed fields named (fail closed): a review
is not accepted, and a red gate's refusal records why (`dropped: {"invalid_verdict": 1}`). Nothing
falls back to reading text. `adapters.locate` keeps a location only when its path is byte-equal to
one the draft changed (`git diff --name-only -z`, read as bytes), records it once, caps the record
at 50, and counts each dropped location by reason. With no location, the brief keeps patch order:
nothing is guessed. The daily report (`ledger.refused_drafts`) counts located and unlocated
refusals and dropped locations by reason, so an emitter that gives none, or wrong ones, shows.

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

A location is a fact the tool that found the failure already knows; recovering it from prose that
tool or a model wrote is guessing. The tokenizer, its tests and every text reader of evidence were
deleted.
