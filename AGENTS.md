# AGENTS.md — praxis

Operating instructions for agents working in this repository. `CLAUDE.md` is a
symlink to this file.

## This repository is public

Everything committed here, and every issue, pull request and comment, is readable
by anyone. Before adding a file, name the outside reader and what they do with it.

Never commit or write in an issue:

- cloud account identifiers, resource names, hostnames, instance ids, bucket names
- secrets, tokens, keys, or the paths where an operator stores them
- text copied from a private repository's issues, plans or rulings
- prices, budgets, vendor terms, or anything naming a customer

Deployment facts belong in the operator's own private configuration. Code here
reads them from config; it never contains them. `scripts/check_publication.py`
runs in CI as a backstop, not as the control.

## What belongs here

Code that carries no private fact: the queue, the pairing table, adapters, pacing,
landing, the ledger, and their tests. A module arrives with its tests, and the
private copy is deleted in the same change that starts using the package.

## Conventions

- Branch and pull request; `main` is protected.
- A change needs a verdict from a different model family than its author at the
  exact head, and green checks, before it merges.
- Deterministic by default: no model call in any path that orders work, gates a
  merge, or computes a reported number. A test fails if such a path calls a model.
- Fail closed: an unknown is a refusal with a recorded reason, never headroom.
- Run before pushing: `ruff check . && pytest -q && python scripts/check_publication.py`
- Run before pushing: `python -m nousergon_lib.principles_review --repo . --base "$(git rev-parse origin/main)" --head "$(git rev-parse HEAD)"`

## Staying small

- `ARCHITECTURE.md` maps each module to the one thing it owns. A new module adds its row.
- Prefer deleting code. The package's size is a recorded metric (`package_lines` in the
  daily report), not a gate.
- No behaviour keyed on a specific repository, issue number or model id: that is config.
- Every fixed failure gets a regression test named for its failure reason, and the fix
  goes in the shared path, never a special case. Ledger reason-code tests use
  `@pytest.mark.reason("<code>")` and assert the code in the ledger's history.
  The full pytest suite requires a collected, non-skipped test for each `ReasonCode`.
- A reviewer checks the four pass conditions: the change fixes the whole class of
  failure and adds the alarm that would have caught it; adds nothing existing code,
  a standard or a tool already does; deletes what it replaces and anything left
  unused; and keeps one home for each fact. A miss is a finding.
