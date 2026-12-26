# Custodial credit lane

Audience: operators connecting Praxis to a router and a metered credit proxy.

A `credit` or `chat` model drafts through the bounded tool loop below and claims only the
complexities its row lists. It shares every other model's ledger, lease and landing gates.

Configure `draft` and `review` explicitly from the model table below; with no table,
no model runs. `--lane` selects an enabled drafter and cannot enable a disabled one.

Praxis runs the Krepis router from its release environment. The native adapter requires these
operator-owned settings:

| Setting | Contract |
| --- | --- |
| `router_context` | Resolver execution context |
| `interfaces.router_registry` | The host configuration's absolute path to the registry file the router itself runs from, passed only to the resolver; qualification refuses a path that is not a file. There is no default |
| `router.base_url`, `router.credential_secret` | Optional, for a routed `chat` target: the router's OpenAI-compatible base address (HTTPS, or HTTP to this host's loopback) and the name of Praxis's own router credential (an identifier). Both are given to the resolver (`KREPIS_LITELLM_PROXY_URL`, `KREPIS_ROUTER_CREDENTIAL_SECRET`), and the key is read by the router's own credential reader when a client is built. The HTTPS edge gets the credential itself; this host's loopback, which has no edge in front, gets the router key made from it (`krepis.edge_keys.key_of`) |
| `trace_spool` | Durable writable directory shared by adapters and runner |
| `credit.reserve_microusd` | Nonnegative retained credit reserve |
| `credit.max_tokens` | The Messages API's required output parameter: the model's own maximum, not a spend line |

There is no turn, token, per-run or per-day spend line: the
only ceiling is the credit tranche, which the custodial proxy reserves against and refuses at, failing
closed. A draft loop ends when the model finishes with the landing gate green, or at the step's
command timeout (`command_timeout_seconds`, less the runner's closing minute), when the needs_fix
reason names the checks that were still red and where the step's time went (`credit_tools.StepTimes`,
also logged as one `draft_step` line). Two runaway backstops also end it, each named in its reason:
`adapters.draft_call_backstop` model calls (default 250), and the same tool call with the same
arguments five times in a row. A landing gate that never starts (its host's permits stay taken)
ends the step at once as `gate_busy`: uncounted, the item back to ready, its draft kept under a
local ref for the next claim to resume. The draft step's kill waits a grace past its end, so a
gate's permit wait is not charged to the drafter.

Existing repository, worktree, pacing, authority, check and landing configuration
still applies. A `credit` model is called only through the router's `messages` command:
the router resolves the plan, shapes each request to the custodial proxy's funded fields,
gates it on the proxy's credit health, makes one attempt, names the proxy's refusals and
prices the answer (`krepis.credit_messages`). Praxis records the call and maps the answer:
the router's refusal (exit 3) is a named needs_fix; any other router failure is a chain error.
The custodial proxy keeps authentication and must atomically enforce the reserve,
advertise it in its health response, and prohibit upstream retries.

The Messages transport provides bounded file reads, edits and `run_checks`, which runs the
repository route's own `check` command, the landing gate, on the draft as it stands: the runner
commits the changes as the one draft commit on the base, then runs the gate there exactly as
the check step will. A finish is never taken on the model's word. Whatever the drafter (an agent
command, a `credit` or a `chat` model), the runner runs that gate itself after the drafter
finishes and before anything is pushed. A drafter that can continue gets the red output back as
its next turn; an agent command cannot, so a red gate is a needs_fix named `draft checks red`.
Gate output shown to a model is masked for credentials first. The gate runs on the host as the
check step does, not in a sandbox, because it is the same command: there is one source for what
a drafter and the landing gate run.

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

## The model table

Every per-model fact is one row of the operator's `models` table; no model name appears in the
code. Adding a model is a row plus its name in an order, and nothing else:

| Field | Contract |
| --- | --- |
| `family` | Review independence: a reviewer is never the drafter's family |
| `transport` | `cli` (a configured agent command), `credit` (Messages wire with custodial credit admission), `chat` (OpenAI chat wire through the route the router resolves: a direct loopback egress route, or a target the router serves itself (`litellm_proxy`), called at `router.base_url` with Praxis's router key; any other route, an address other than the configured router, or no key is refused by name) |
| `draft` | Complexities the model may draft; empty means review only |
| `visibility` | `public`, `private` or both: what the model may see, drafting or reviewing |
| `decline` | Item marks the model never drafts or reviews (e.g. `red_line`); it claims only an item whose `marks` the operator's intake wrote and that names none of them, so an unmarked item is not its work. A reviewer ignores `over_tool_cap`: it reads the diff, not whole files |
| `review_first` | Item marks this model is the first reviewer of (e.g. `red_line`), ahead of the reversed drafting order |
| `meter` | `pace` (usage meter with a daily allowance, read from `meter_key`), `credit` (proxy admission), `spend` (dollar line per period from `meter_key`, spent by every `spend` row with that `meter_key` together, plus `daily_usd`, this model's own daily line; without it the daily line is the period line over the period's days), `prepaid` (no line here: the provider refuses once the balance is spent; `chat` rows only) |
| `draft_argv`, `review_argv`, `prompt`, `output` | `cli`: the commands, the prompt on `stdin` or as the last `arg`, and an `events` stream or one `result` object |
| `router_key_env` | `cli`, optional: an environment variable for the agent command and the router credential whose key it holds (`{ROUTER_KEY: MY_CREDENTIAL}`), for a command that calls the router at `router.base_url` itself; the key is the one that address takes, and a configuration without `router` is refused. The command inherits the variable, so each of its `draft_argv` and `review_argv` must hide it from the commands its model runs by the Codex CLI's own environment policy, stated in its arguments (`-c shell_environment_policy.inherit=core`, or an `exclude` naming it); otherwise the table is refused. A policy only in the agent's config file is not seen and does not count. Without a value the command does not start |
| `target`, `provider`, `max_tokens` | `credit` and `chat`: the router name, the provider the route must name, and the output parameter |
| `uncapped_until` | `spend`, optional: an ISO time with a zone. Before it, neither dollar line (the period line nor `daily_usd`) stops the model and a step holds no headroom; every call is still priced and recorded, and an unknown, stale or malformed meter still stops it. At it, both lines apply again with no edit, so a trial without a cap ends on its own |
| `thinking` | `chat`, optional: a thinking level the target model declares in the router's registry (for example `low`). The router checks it and returns the request fields it sends; a route that does not echo the level refuses the client |

A routed `chat` call is priced from the registry prices the route carries and recorded on its
receipt like any `chat` call: cached prompt tokens (`usage.prompt_tokens_details.cached_tokens`) at
the cache-read price and `usage.cache_creation_input_tokens` at the cache-write price. A model whose
registry row says `supports_prompt_caching` is asked to cache; one whose row says
`capabilities.tool_choice` gives its verdict as a forced tool call, any other as text. The call carries
its receipt's names, so the router's own log row and the receipt count as one call.

What a refusal means:

| Answer | Meaning | What follows |
| --- | --- | --- |
| 402; a 429 with the provider code `credit_balance_exhausted` or `insufficient_quota`; Anthropic's 400 for a spent balance or limit | the balance is spent | at a draft or a review alike, the item returns to ready uncounted (a pushed draft kept for its review), the lane stops at its budget (`budget_stop`) and never counts a review fault, and admission passes the model over for an hour after the refused call, the call's receipt being the record (`Ledger.credit_closed`); the next call after that is the probe |
| 401, 403, any other 429, any 5xx; a refused connection; a route the resolver cannot give | the route is away or not ours | the item returns to ready uncounted and the lane rests on a setup hold |
| a timeout, any other 4xx | the call's own | a counted chain error |

A `spend` row's line (`signals.budget.lines.<meter_key>`) reads a published figure of other
consumers' spend (`provider_billing` or `expense_rollup`), or, with `source: own_receipts`, none: the
reading is zero, observed when the budget step runs, and the row's own receipts in the line's UTC
calendar month (`cost_usd_estimate` in `nousergon.llm_trace_v1`) are its whole spend. Use it only for
an exclusive credential, where nothing but this row can spend on the line: configuration refuses it
unless exactly one model row reads the line and that row is a `chat` row on the configured
`router.credential_secret`. An unreadable trace table stops the row as an unknown meter. Every chat
receipt records its request's admitted bound before the call goes out, and a call whose answer was
lost or could not be priced counts at that bound on every dollar line; on an `own_receipts` line a
receipt with neither a cost nor a bound refuses the row by name. The line,
period, reserve and `daily_usd` are read as for any other line.

A row with a missing or unknown field refuses the whole table; a `spend` row's `daily_usd`, when
present, must be a positive number. Any missing, stale or malformed meter field stops that model, and the reason is
recorded in `praxis.sweep_day.budget_metrics.selection`.

`draft` and `review` are ordered lists of table names. `draft` is the drafting chain: an item
goes to the first model in it whose row may take the item (its complexity, visibility and marks,
with a reviewer of another family that may review it, unless it lands on checks alone), and walks
on to the next when that model declines it, drafted its last counted failure, is stopped by its
budget, or has no worker slot; the claim's history entry names each model it passed (`passed`).
A retry is left for a model other than its last drafter while one may take it now: a model in
tonight's `draft` order (a `draft_until` override's, while it lasts) whose row takes the item and
which has a free worker slot (fewer live claims it drafts than its `slots`). When none has, and the
last drafter's own lane finds nothing else to claim, the last drafter retries it: its claim's history
entry carries `last_drafter_retry`, counted per day as `last_drafter_retries`. The item's draft
attempts (`ATTEMPTS`) bound it exactly as before. A worker started without `slots` counts every such
model as free, so the item waits.
So a later model listing the same complexities takes only what the earlier ones cannot. When review
is required (a complexity the shared policy reviews, or any `red_line` or `unclassified` item),
Praxis asks the reviewers in the chain's reverse order: any model whose `review_first` names one of
the item's marks, then `draft` reversed, then the rest of `review`, skipping the drafter's family,
a model that cannot see the item and a model that declines one of its marks (`run.chains` returns
both chains for an item). Intake refuses an item no model in the chain may ever take
(`no_drafter`) or none may review (`no_reviewer`), counted and paged by the `undraftable` condition. A reviewer whose call fails (a usage refusal, an outage)
is replaced by the next one; a verdict is never asked of a second reviewer.
`praxis.runs.reviewer` records who reviewed each item.

An item eligible to land without review can be claimed even when no eligible reviewer can see it.

`review_waiver: {"active": true, "drafters": ["<model>"], "until": "<ISO time with zone>"}`
adds a temporary waiver for the listed drafters. It ends at `until`. An empty list, unknown
model, missing time zone, or invalid or expired deadline grants no drafter waiver. Remove the
legacy `complexities` setting from operator configuration.

Praxis delegates the complexity decision to `nousergon_lib.review_policy`.
Items classified as review-free can land on passing checks even with prior review failures.
For review-required items, exhausting the review-round limit stops the item for a person under a
drafter waiver as well. Praxis records a waiver as `waived` in `praxis.runs.reviewer` and records the
complexity and drafter in the review evidence. The authority check still holds red-line merges
for owner approval. The release workflow uses the shared policy and the merged PR's complexity label.

## Turning a model on

Prove it before listing it: `praxis-run --config C --probe NAME` reads the model's stop exactly as
the runner does and resolves its route (an agent command must be installed); it claims nothing.
Add `--send` for one tiny verdict round trip, made only while the stop allows, with its receipt
drained to `nousergon.llm_trace_v1`. The command exits 0 only when the stop allows and the route
answered.
