# Custodial credit lane

Audience: operators connecting Praxis to a router and a metered credit proxy.

The optional `claude-api` lane claims only low and mid complexity issues. It shares
the default lane's ledger, lease and landing gates. Its Anthropic drafts require
an OpenAI review of the exact commit. The default Codex lane's review also uses
the router, replacing the old `native.review` model and endpoint settings.

Configure `draft_lanes` explicitly; omission enables only `codex`. `--lane` selects
an enabled lane and cannot enable a disabled one. Each invocation attempts one
item per selected lane.

The native adapter requires these operator-owned settings:

| Setting | Contract |
| --- | --- |
| `router_command` | Executable argv for Krepis router, version 0.59.131 or newer |
| `router_context` | Resolver execution context |
| `router_registry` | Local registry path passed only to the resolver |
| `trace_spool` | Durable writable directory shared by adapters and runner |
| `credit.policy_file` | Existing proxy policy containing token bounds and prices |
| `credit.reserve_microusd` | Nonnegative retained credit reserve |
| `credit.max_tokens`, `credit.max_turns` | Positive bounds for each response and draft loop |
| `codex_review_command` | Codex exec argv, JSON event output, stdin prompt, read-only sandbox |
| `check_runtime_paths` | Dependency directories mounted read-only for draft checks |
| `draft_check_commands` | Repository to trusted check argv lists |

Existing repository, worktree, pacing, authority, check and landing configuration
still applies. The resolver alone supplies the deployment model and endpoint.
The custodial proxy keeps authentication and must atomically enforce the reserve,
advertise it in its health response, and prohibit upstream retries. Missing or
stale health, credit exhaustion, redirects and model mismatches stop the lane.

The Messages transport provides bounded file reads, edits and configured checks.
Linux `bwrap` must successfully isolate checks before any draft call: no network,
host home or host configuration; read-only runtimes; only the worktree writable.
There is no unsandboxed or paid-route fallback. A CLI transport is not implemented;
operators must complete their protected-route CLI qualification before selecting
the Messages fallback for deployment.

API attempts emit durable started and final receipts. The runner drains them into
the existing `nousergon.llm_trace_v1` and `praxis.runs` tables. Credit-lane records
use source `praxis-claude-api`; structured step logs carry the run ID. Native CLI
receipts describe sessions, not physical requests, and leave unavailable model or
cost fields unknown. Interrupted calls remain incomplete rather than successful.
An operator's existing run-freshness monitor should treat stale, incomplete or
failed records as unhealthy and direct action to the recorded reason.

Portable tests prove local lifecycle and accounting behavior. Deployment still
requires a protected-route probe, runtime isolation qualification, and real issue
records reaching `landed` or `needs_fix`; passing local tests is not that evidence.

## Ordered drafters and reviewers

`draft` and `review` are ordered lists of model names (`codex`, `claude-api`, `gemini`);
`draft` replaces `draft_lanes`, which is still read when `draft` is absent. Each run takes the
first allowed drafter that has at least one allowed reviewer of a different family, claims one
item, and asks that item's reviewers in order. A reviewer whose call fails (a usage refusal, an
outage) is replaced by the next one; a verdict is never asked of a second reviewer. When nothing
pairs, the item stays ready and `praxis.sweep_day.budget_metrics.selection` records every refusal.
`praxis.runs.reviewer` records who reviewed each item.

Admission per model: `codex` by its pacing meter, `claude-api` by credit admission, `gemini` by a
spend meter (`line_usd`, `reserve_usd`, `spent_usd`, `period_start`, `period_end`, `observed_at`,
`max_age_seconds`) supplied by the budget command; Praxis adds its own recorded Gemini spend and
the next call's bound from the router's prices. Any missing or stale field stops that model.
`gemini` reviews only through a router answer naming a direct loopback egress route with prices;
it has no drafting adapter yet, so as a drafter it is always skipped.
`reviewer_visibility` limits a reviewer to `public` or `private` items; unlisted reviewers see both.

`review_waiver: {"active": true, "until": "<ISO time with zone>"}` lands on checks and the
authority check alone, without review, while switched on and before `until`. Off, expired or
malformed means review first.
