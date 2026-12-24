# Issue admission contract

- Status: accepted (pending review)
- Date: 2026-12-20
- Scope: tracker issues entering Praxis draft lanes

## Context

An issue with unnamed dependencies, an unbounded scope or no proving check can consume a draft
attempt before the problem is visible. The [input validation decision](2026-12-15-input-validation.md)
established Pydantic v2 as the common declaration for records that cross a Praxis boundary.

## Criteria

One contract for human and machine filers. Deterministic refusal before model spend. Each refusal
has a typed reason that the filer's metrics can count.

## Options considered

- Free-text heuristics leave the requirements implicit and give operators no schema to validate
  against before filing.
- LLM spec repair spends before the input is known to be usable and can invent files, checks or
  acceptance criteria the filer did not authorize.
- A Rust rewrite would leave the same input boundary and its missing validation in place. The
  failures arise from underspecified inputs and are independent of the implementation language.

## Decision

Every item Praxis drafts satisfies the Pydantic `IssueContract` at intake. It requires `repo`,
`files`, `checks`, `acceptance` and `size`, and forbids extra fields in the parsed form. The
existing Markdown parser reads one explicit `Repo:` route and the Files, Checks and Acceptance
sections. A new file is declared as, for example, ``- `src/new.py` (create)``. Name each check in
inline code or on its own line in a code block.

Size is an estimate in file units. It uses the number of distinct Files entries and can be raised
with a positive integer `Size:` line in the issue header. Admission uses the greater of the declared
count and the estimate, and also bounds the number of files matched by globs. The default is 10
file units (`DEFAULT_MAX_ISSUE_SIZE`), set per intake lane by `praxis.intake.Config.max_issue_size`.
`Config.base_refs` maps target repos to their local Git draft-base refs and defaults to
`refs/remotes/origin/main`. The operator refreshes those refs before intake.

Admission checks all four conditions before any model call:

- The required fields are present and valid (`issue_required_field`).
- Each named file exists in the Git base or is explicitly marked for creation
  (`issue_file_missing_at_base`).
- At least one check is named (`issue_checks_missing`).
- The estimated size fits the lane's configured bound (`issue_size_exceeded`).

A refused issue never enters ready. Intake withdraws a previously ready item when it refuses it.
The ledger records the typed reason, and the existing sweep-day report exposes refusal counts by
reason under `intake_contract_refusals` for the filer. A filing receipt verifies replacement keys.
Intake resolves those keys to the reviewed records and applies the same gate before enqueueing.

This applies operating-core principle 4 by covering the whole class at the shared input boundary,
principle 6 by making the rule deterministic, and principle 7 by refusing before spend.

## Consequences

- `python -m praxis.issue_spec schema` writes the contract's JSON Schema. Machine filers can import
  `praxis.issue_spec.IssueContract`. `praxis issue form` writes the same contract as a GitHub issue
  form, GitHub's standard format under `.github/ISSUE_TEMPLATE/*.yml` in an operator's repositories.
- Operators must bring existing ready issues through intake when adopting this contract.
- INPUT-2 will make Praxis run the repository's own single check command. The repo owns that
  command. Praxis will stop interpreting CI workflow YAML as part of that follow-up.
