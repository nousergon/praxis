# Credit drafter implementation plan

Goal: add a bounded API drafter to the existing claim, review, check and landing chain.
Outside reader: an operator integrating Praxis with their own router and custodial credit proxy.

Design: resolve the named plan with the router; never configure a second model or endpoint.
Use the existing ledger and lease, filter API claims to low/mid complexity, and require an
OpenAI review of Anthropic drafts at the exact head. The operator config supplies reserve,
request bounds, check commands and runtime paths. Unknown credit or telemetry stops work.
The API transport uses non-streaming Messages with bounded read/edit/check tools. A CLI
transport is eligible only after its protected-route probe succeeds.

Alternatives: an independent worker duplicates ownership and landing. An unrestricted shell
tool grants more authority than editing declared files and running configured checks need.

- [x] Add router and credit admission tests, then the bounded Messages transport and tools.
- [x] Add opposite-family, complexity, timeout and telemetry tests, then integrate the lane.
- [ ] Run lint, the full suite with disposable Postgres, and publication checks; cross-review
  the exact commit and deliver through a PR.
- [ ] Apply private wiring from current stage, preserving concurrent install work; run the
  stage precheck, then verify three real terminal issue records on the deployment host.

Review focus: exhausted/expired/unknown credit; redirects or changed served model; same-family
review; tool path escape and response truncation; a failed/timed-out call losing its telemetry.
