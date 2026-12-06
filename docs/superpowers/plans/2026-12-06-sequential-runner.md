# Sequential runner implementation plan

**Goal:** Run ready issues through draft, independent review and stage landing using one ledger.
**Architecture:** Reuse the issue ledger with additive columns and an explicit engine discriminator.
Commands supplied by the operator implement bounded draft, review, checks and landing protocols.
No model participates in admission, ordering, transitions, checks or metrics.

- [ ] Replace the unreleased lease package with ledger.py. Test ready validation, atomic claims,
  competing workers, fencing, expiry, transitions and non-destructive schema upgrades on Postgres.
- [ ] Implement run.py and command contracts. Test successful landing, failed review, wrong-head
  verdict, missing checks, timeouts, lost lease, and dry-run absence of mutations.
- [ ] Document schema and operator contracts; run all tests, lint and publication checks.
- [ ] Obtain independent exact-commit review and green CI before integration.
- [ ] Deploy from private configuration; verify dry-run selection and a recorded live outcome.

The public reader is an operator integrating coding tools. Only synthetic configuration belongs here.
Existing rows and legacy stages remain untouched. New rows require Files, Checks and Acceptance.
Only a live claim token can advance a row; terminal outcomes release the lease.
A crash is recovered into needs_fix with a reason, never automatically re-executed.
