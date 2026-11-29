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
