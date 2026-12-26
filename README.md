# Praxis

A deterministic control plane for running coding agents from more than one model
family against a repository's issue backlog: one queue, cross-family review, plain
pull-request landing, and one usage stop per model.

**Status: early.** The sequential runner claims ready issues from Postgres, drafts an isolated
branch, obtains independent exact-head review when required, and lands through the repository's configured route and checks.
See [the operator contract](docs/ledger.md). Deployment configuration is supplied separately.
The optional [custodial credit lane](docs/credit-lane.md) adds bounded API drafting
with durable usage receipts.

## What it is for

A team that uses several coding agents (seat tools and API models) wants them to
draft changes for ready issues, review each other's work, and land what passes,
without a person or a model deciding what runs next. Praxis is the part that
decides, from recorded facts only.

## Design rules

1. **Deterministic control.** Queue order, pairing, stops, gates, landing and every
   reported number are computed by code from recorded facts. No model decides what
   runs, what merges, or what a number is.
2. **Two model families minimum.** A declared pairing table says which family
   reviews which. The reviewer is always a different family from the author.
3. **Reviews before new work.** A model takes no new item while it owes a review.
4. **Verdict at the exact commit.** A review counts only for the commit it read.
5. **Plain landing.** Green repository checks and review when required by
   `nousergon_lib.review_policy` precede handoff to the native merge queue. Red-line
   pull requests wait for owner approval.
6. **One stop per model.** Each model runs to its own usage line or budget, then
   pauses until the next period.
7. **Output per unit of usage is the measure.** Landed changes per usage point or
   per dollar, per model, per day. Never drafts started.
8. **Fail closed, and say why.** When a required meter, record or verdict is missing,
   Praxis records the reason and stops the affected action.
9. **Models are plug and play.** One adapter contract: draft, review, usage, cost.
10. **Deployment facts stay out of the code.** Accounts, hosts, budgets and
    repository lists live in the operator's own configuration.
11. **Contracts are language neutral.** An adapter is a command that reads JSON
    and writes JSON. The pool, the pairing table and every record are plain data
    files with a published schema. The engine is Python today; an adapter can be
    written in any language, and the engine can be ported without breaking an
    installation.

## Layout

| Path | Holds |
|---|---|
| `src/praxis/` | The package |
| `tests/` | Its tests |
| `docs/` | Notes on each part: [the issue ledger lease](docs/ledger.md) |
| `scripts/` | Repository checks run in CI |

## Host requirements

A host runs the release's hash-locked virtualenv (the `host` extra) and, for any route whose
landing gate runs `tests`, the system package **bubblewrap** (`bwrap`; every flag Praxis uses
exists in 0.10) with unprivileged user namespaces available to the worker. Every line a draft
wrote runs inside it, with no network and nothing of the worker's home, state or environment;
`praxis qualify` refuses a host where `bwrap --unshare-all` cannot run.

## Before filing an issue

`praxis issue check` says whether intake would admit an issue, and why not, before anyone files it.
It runs intake's own rules, so a script that files issues and a person get the answer the sweep gives.

```bash
version=$(yq .deploy.release.version praxis/config.yaml)
uvx --from "git+https://github.com/nousergon/praxis@v$version" praxis \
  --config praxis/config.yaml issue check body.md --title "What to change" --label complexity:low
```

It needs the host configuration, `GH_TOKEN`, and Git credentials that can read the target repository,
which it clones into a temporary folder. It writes nothing to GitHub. Exit
status: 0 admitted; 1 refused, with the code and the offending line; 2 it could not be checked, which
says nothing about the text. The version above is the one the host runs, so both give one answer.

`praxis issue form` prints the GitHub issue form for the same rules. `--check FILE` fails when a
repository's copy differs.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest -q
python scripts/check_publication.py
```

## License

Apache-2.0. See `LICENSE`.

Policy snapshots may carry optional display annotations in `work_policy.metadata`:

```json
[{"model": "example", "complexity": "low", "visibility": "public",
  "ruling": "example approval", "ruled_at": "2026-01-02T00:00:00Z",
  "validator_flag": null}]
```

Each cell is unique and names a configured policy lane. `ruled_at` must include a
time zone; annotation values may be absent or null. Annotations do not change
pairing or waivers. They are included in the policy digest and archived in
`praxis.model_policy`, so a changed annotation preserves the previous snapshot.

## Release channel

Hatch derives the package version from the nearest `praxis-version/*` Git anchor.
If CI has no reachable anchor, it recreates the initial `praxis-version/0.0.1`
tag locally at its fixed commit in main's history before building the wheel.
The separate `v<version>` release tags leave version discovery unchanged. Use a
full clone with tags when building from Git. On an untagged clone, run
`python src/praxis/release_channel.py ensure-version-anchor` before building.

The release workflow verifies every change since the last release. It reads the
`Source SHA` of the latest published release, confirms that commit is an ancestor of
the main SHA, and requires each commit on main's first-parent line since then to be a
merged PR. For each PR it uses `nousergon_lib.review_policy` and the PR's complexity
label to determine whether it needs a review record, and refuses the release, naming
each PR, if any lacks one. The first release of a repository with no releases verifies
the PR merged at the main SHA alone. The run log and release notes list each PR's review
URL or waived PR number. Praxis labels the PRs it opens from the work item's complexity.

When review is required, the reviewing agent captures the full PR head SHA and reviews that commit from
a different model family than the author. With the development dependencies
installed, the agent uses its local credential helper to mint a ne-groomer App
installation token scoped to this repository with **Pull requests: write**.
Supply it as `GH_TOKEN` when running the posting command from the checkout root.
The schema-validated policy lists the trusted bot and allowed model families.
[Release policy](.github/release-policy.json)

```sh
python -m praxis.release_review OWNER/REPO FULL_SHA post PR_NUMBER verdict.json \
  --author-family AUTHOR_FAMILY --reviewer-family REVIEWER_FAMILY
```

The command checks the verdict against the shipped schema, checks the current
GitHub PR head, and submits a COMMENT review on that commit. If the landed tree
differs from the reviewed tree, review the exact landed SHA and run the command
with that SHA on the merged PR. The release workflow verifies GitHub's association
between the landed commit and the merged PR. After posting a landed-commit
verdict, rerun the release workflow for that main push.

For one-time owner setup, select **Enable release immutability** in
**Settings → General → Releases**.
[GitHub Docs](https://docs.github.com/en/code-security/how-tos/secure-your-supply-chain/establish-provenance-and-integrity/prevent-release-changes)

The release workflow waits for the required `checks` job on the exact main SHA.
It verifies the tested wheel against CI's manifest, enforces the shared review policy,
attests the wheel, and attaches the wheel and manifest to an immutable GitHub
Release. If GitHub reports the release as mutable, the workflow deletes it and
its tag and fails. The release notes link to the exact CI run and record the review or waiver.
