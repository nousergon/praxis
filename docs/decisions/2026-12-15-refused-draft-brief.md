# The refused draft in the next brief

- Status: accepted (pending review)
- Date: 2026-12-15
- Scope: how a retry or agent fix job reads the pushed draft that review or the landing gate refused

## Context

A review or checks refusal cites lines of a pushed draft, and the next drafter or agent job starts
at the base. The first fix told it to fetch the draft with Git. A tool-loop lane has only file
tools and the landing gate (`credit_tools.TOOLS`), so it could not read the lines it was asked to
fix.

## Decision

1. **The runner reads the draft, not the model.** The draft step fetches each refused draft and puts
   its diff into the brief for every lane (`GitAdapters.rejected_changes`). A read-only Git tool for
   the tool loop was rejected: it would serve one lane type, and the CLI lanes would still need a
   second way to the same fact.
2. **One record, written once.** The runner writes the refused draft's record
   (`records.RejectedDraft`: head, branch, cites) into the refusal's history evidence
   (`Runner.refuse`, the only writer). The next claim reads it back from history entries whose
   reason leads with `REVIEW_REFUSED` or `CHECKS_REFUSED` (`ledger.REJECTED`). Reason text only
   displays head and branch and is never parsed, because it repeats a reviewer's or gate's words.
3. **Bounded by the review bound, cut only between hunks.** The brief fits `REVIEW_DIFF_BYTES`,
   the bound the reviewer is held to. Past it, `patch_brief` takes every cited hunk, then the rest
   of the cited files, then other hunks, and names what it left out.
4. **Citations read from the raw evidence.** The check and review steps read the decoded gate
   verdict, or the gate's bytes, and the reviewer's findings, never the masked display line. Paths
   come from `git diff --name-only -z`, read as bytes.

## Citation tokenization

`adapters.citations` tokenizes the evidence by the POSIX leftmost-longest rule (POSIX.1-2017, XBD
9.1, as `lex` and POSIX regular expressions apply it). Left to right, at each position whose start
boundary holds, it takes the longest complete location (a changed path, then `:<line>`,
`:<first>-<last>`, or a character that cannot continue a path), and resumes after that whole span.
A position with none advances by one character.

Alternatives, rejected on cases from review:

| Rule | Failure |
|---|---|
| Non-overlapping search per path | `xa.py a.py a.py:7`: the invalid first occurrence consumed the valid one |
| Every candidate, longest overall wins | `a.py:7, b.py:9` with `7, b.py` changed: a false candidate starting inside the first citation's line suffix replaced both true ones |
| Leftmost-first (Perl, Python `re` alternation) | the first listed path wins at a position, so a shorter changed path hides a longer one |

A line number is bounded by `records.LINE_MAX`, the bound the `Cite` record validates, read after
its leading zeros.
