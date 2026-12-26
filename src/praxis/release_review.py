"""Post and verify the exact-commit review records used by the release workflow."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Collection, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

from jsonschema import Draft202012Validator
from markdown_it import MarkdownIt
from nousergon_lib.review_policy import review_required

from praxis.github import pull_complexity
from praxis.records import SHA, ReviewVerdict

FENCE = "praxis-review-verdict"
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
SCHEMA = Draft202012Validator(json.loads(
    files("praxis").joinpath("review_verdict.schema.json").read_text(encoding="utf-8")
))
SOURCE = re.compile(r"^- Source SHA: ([0-9a-f]{40})$", re.MULTILINE)
POLICY_PATH = Path(".github/release-policy.json")
POLICY_SCHEMA_PATH = POLICY_PATH.with_suffix(".schema.json")


def gh_api(path: str, *, body: dict[str, Any] | None = None, paginate: bool = False) -> Any:  # noqa: ANN401 - GitHub JSON wire result
    args = ["gh", "api", path]
    if body is not None:
        args.extend(["--method", "POST", "--input", "-"])
    if paginate:
        args.extend(["--paginate", "--slurp"])
    result = subprocess.run(args, input=json.dumps(body) if body is not None else None,
                            check=True, stdout=subprocess.PIPE, text=True, timeout=60)
    return json.loads(result.stdout)


def exact_sha(value: object) -> str:
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("a full lowercase commit SHA is required")
    return value


def load_policy(path: Path) -> dict[str, list[str]]:
    policy = json.loads(path.read_text(encoding="utf-8"))
    schema = Draft202012Validator(json.loads(POLICY_SCHEMA_PATH.read_text(encoding="utf-8")))
    if not schema.is_valid(policy):  # pyright: ignore[reportUnknownMemberType]
        raise ValueError(f"{path} does not match the release policy schema")
    return cast(dict[str, list[str]], policy)


def validate_record(record: dict[str, Any], sha: str, families: Collection[str]) -> ReviewVerdict:
    if record.keys() != {"review_verdict", "author_family", "reviewer_family"}:
        raise ValueError("invalid verdict record fields")
    author, reviewer = record["author_family"], record["reviewer_family"]
    if any(not isinstance(name, str) or name not in families for name in (author, reviewer)):
        raise ValueError("unknown author or reviewer family")
    if author == reviewer:
        raise ValueError("same-family verdict")
    # A release review answers no acceptance line (`ReviewVerdict.acceptance`), so a record written
    # before the field existed, which omits it, is read as answering none.
    verdict: Any = record["review_verdict"]
    if isinstance(verdict, dict):
        verdict = dict[str, Any](acceptance=[]) | cast(dict[str, Any], verdict)
    if not SCHEMA.is_valid(verdict):  # pyright: ignore[reportUnknownMemberType]
        raise ValueError("review_verdict does not match the shipped schema")
    if verdict["head"] != exact_sha(sha):
        raise ValueError("stale verdict SHA")
    return ReviewVerdict.model_validate(verdict, context={"head": sha})


def fenced(record: dict[str, Any]) -> str:
    return f"```{FENCE}\n{json.dumps(record, sort_keys=True)}\n```"


def review_record(body: str) -> dict[str, Any] | None:
    parser = MarkdownIt("commonmark")
    blocks = [token for token in parser.parse(body)
              if token.type == "fence" and token.level == 0 and token.info == FENCE]
    if not blocks:
        return None
    lines = body.splitlines()
    block = blocks[0]
    if (len(blocks) != 1 or block.map is None or not block.markup.startswith("`")
            or not re.fullmatch(re.escape(block.markup) + r"`*", lines[block.map[1] - 1].strip())):
        raise ValueError("expected one closed praxis-review-verdict block")
    record = json.loads(block.content)
    if not isinstance(record, dict):
        raise TypeError("expected a JSON object in the verdict block")
    return cast(dict[str, Any], record)


def merged_at(pull: dict[str, Any], repo: str, sha: str) -> bool:
    return bool(pull.get("merged_at") and pull.get("merge_commit_sha") == sha
                and pull["base"]["ref"] == "main" and pull["base"]["repo"]["full_name"] == repo)


def post_record(repo: str, number: int, sha: str, record: dict[str, Any], families: Collection[str]) -> str:
    validate_record(record, sha, families)
    path = f"repos/{repo}/pulls/{number}"
    pull = gh_api(path)
    head = exact_sha(pull["head"]["sha"])
    if pull["state"] == "open":
        if sha != head:
            raise ValueError("stale PR head SHA")
    elif not merged_at(pull, repo, sha):
        raise ValueError("closed PR requires its exact landed main SHA")
    review = gh_api(f"{path}/reviews", body={"commit_id": head, "event": "COMMENT", "body": fenced(record)})
    if review["state"] != "COMMENTED" or review["commit_id"] != head:
        raise ValueError("GitHub did not submit the COMMENT on the specified review commit")
    return str(review["html_url"])


def pass_review(
    reviews: Sequence[dict[str, Any]], *, sha: str, head: str, same_tree: bool,
    publishers: Collection[str], families: Collection[str],
) -> str:
    eligible = {sha, head} if same_tree else {sha}
    passes: dict[tuple[str, str], str] = {}
    for review in reviews:
        user: dict[str, Any] = review.get("user") or {}
        if (review["state"] != "COMMENTED" or not review.get("submitted_at")
                or str(user.get("login", "")).lower() not in publishers):
            continue
        record = review_record(review.get("body") or "")
        if record is None:
            continue
        verdict = record.get("review_verdict")
        reviewed = cast(dict[str, Any], verdict).get("head") if isinstance(verdict, dict) else None
        commit = review.get("commit_id")
        if reviewed not in (sha, head) and commit not in eligible:
            continue  # Earlier reviews do not speak for either release candidate.
        if not same_tree and reviewed == head and commit == head and head != sha:
            continue  # A changed landed tree requires a verdict on the landed SHA itself.
        if not isinstance(reviewed, str) or reviewed not in eligible:
            raise ValueError("stale verdict SHA")
        if commit != reviewed and not (reviewed == sha and commit == head):
            raise ValueError("verdict SHA does not match GitHub's review commit")
        if validate_record(record, reviewed, families).verdict != "pass":
            raise ValueError("non-PASS verdict for the release candidate")
        url = review.get("html_url")
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ValueError("missing GitHub review URL")
        passes[(record["author_family"], record["reviewer_family"])] = url
    if len(passes) > 1:
        raise ValueError("conflicting family attributions")
    if not passes:
        raise ValueError("missing exact-SHA cross-family PASS")
    return next(iter(passes.values()))


def previous_source(root: str) -> str | None:
    """The source SHA of the latest published release, or None when the repository has no release."""
    if not gh_api(f"{root}/releases?per_page=1"):
        return None
    found = SOURCE.search(str(gh_api(f"{root}/releases/latest").get("body") or ""))
    if found is None:
        raise ValueError("latest release names no source SHA")
    return found[1]


def first_parents(root: str, base: str, sha: str) -> list[str]:
    """Main's first-parent commits after ``base`` up to ``sha``, oldest first."""
    pages = gh_api(f"{root}/compare/{base}...{sha}?per_page=100", paginate=True)
    commits = {row["sha"]: row for page in pages for row in page["commits"]}
    if any(page["status"] != "ahead" for page in pages) or len(commits) != pages[0]["total_commits"]:
        raise ValueError("previous release source is not an ancestor of this main SHA")
    line, cursor = list[str](), sha
    while cursor != base:
        if cursor not in commits:
            raise ValueError("main's first-parent line does not reach the previous release source")
        line.append(cursor)
        cursor = commits[cursor]["parents"][0]["sha"]
    return line[::-1]


def merged_pull(root: str, repo: str, sha: str) -> dict[str, Any]:
    associated = gh_api(f"{root}/commits/{sha}/pulls?per_page=100", paginate=True)
    pulls = [gh_api(f"{root}/pulls/{row['number']}") for page in associated for row in page
             if row.get("merge_commit_sha") == sha]
    merged = [pull for pull in pulls if merged_at(pull, repo, sha)]
    if len(merged) != 1:
        raise ValueError(f"expected one GitHub-associated PR merged at main SHA {sha}")
    return merged[0]


def pull_evidence(
    root: str, pull: dict[str, Any], publishers: Collection[str], families: Collection[str],
) -> str:
    """The review URL for one merged PR, or its waiver under the shared review policy."""
    sha = exact_sha(pull["merge_commit_sha"])
    if not review_required(pull_complexity(pull.get("labels"))):
        return f"waived: [{pull['number']}]"
    head = exact_sha(pull["head"]["sha"])
    same_tree = head == sha or (
        gh_api(f"{root}/git/commits/{head}")["tree"]["sha"]
        == gh_api(f"{root}/git/commits/{sha}")["tree"]["sha"]
    )
    pages = gh_api(f"{root}/pulls/{pull['number']}/reviews?per_page=100", paginate=True)
    return pass_review([row for page in pages for row in page], sha=sha, head=head, same_tree=same_tree,
                       publishers=publishers, families=families)


def release_review(repo: str, sha: str, publishers: Collection[str], families: Collection[str]) -> str:
    """One evidence line per PR merged since the previous release, oldest first.

    Every first-parent commit since the previous release's source SHA must be a merged PR, and every
    such PR must be waived by policy or carry an exact-SHA cross-family PASS. A repository with no
    release yet is verified on the PR merged at ``sha`` alone.
    """
    root = f"repos/{repo}"
    base = previous_source(root)
    commits = first_parents(root, base, sha) if base else [sha]
    pulls = [merged_pull(root, repo, commit) for commit in commits]
    lines, refused = list[str](), list[str]()
    for pull in pulls:
        try:
            lines.append(pull_evidence(root, pull, publishers, families))
        except ValueError as exc:
            refused.append(f"#{pull['number']}: {exc}")
    if refused:
        raise ValueError("changes since the last release lack review: " + "; ".join(refused))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="GitHub OWNER/REPO")
    parser.add_argument("sha", help="full reviewed commit SHA (post) or landed main SHA (verify)")
    commands = parser.add_subparsers(dest="command", required=True)
    post = commands.add_parser("post", help="submit a COMMENT review")
    post.add_argument("pull", type=int)
    post.add_argument("verdict", type=Path)
    post.add_argument("--author-family", required=True)
    post.add_argument("--reviewer-family", required=True)
    commands.add_parser("verify", help="print each PR since the last release: its review URL or waiver")
    args = parser.parse_args()
    if not REPOSITORY.fullmatch(args.repo):
        parser.error("expected GitHub OWNER/REPO")
    try:
        sha = exact_sha(args.sha)
        policy = load_policy(POLICY_PATH)
        families = frozenset(policy["families"])
        if args.command == "post":
            record = {"review_verdict": json.loads(args.verdict.read_text(encoding="utf-8")),
                      "author_family": args.author_family, "reviewer_family": args.reviewer_family}
            print(post_record(args.repo, args.pull, sha, record, families))
        else:
            publishers = frozenset(policy["review_publishers"])
            print(release_review(args.repo, sha, publishers, families))
    except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"release review refused: {exc}\n")


if __name__ == "__main__":
    main()
