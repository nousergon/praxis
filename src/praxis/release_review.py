"""Verify that the change landed at a main commit was reviewed at its exact head, by the merge gate's rule.

`verify` finds the one pull request merged at the commit. A change `merge_policy.review_required` waives
releases as it is. Any other needs the landed tree to be the reviewed head's tree, and then
`merge_policy.reviewed_at`: the newest `PASS at head <sha>` or `FAIL at head <sha>` comment at that head,
written by a person who can write to the repository, is a PASS. It prints that comment's URL, or
`waived: [N]`. A refusal prints one fixed reason (`Refusal`) and exits 1.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Callable, Sequence
from functools import cache, partial
from typing import Any, Literal

# One import to change: `nousergon_lib.merge_policy.may_judge` replaces `_may_judge` and `Repository`
# once a nousergon-lib release makes it public (praxis then passes `gh_api` paths to it directly).
from nousergon_lib.agent_pr import Repository, _may_judge  # pyright: ignore[reportPrivateUsage]
from nousergon_lib.merge_policy import VERDICT, review_required, reviewed_at

from praxis.github import pull_complexity
from praxis.records import SHA

REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
#: Why a release is refused. `not_one_merged_pull`: GitHub associates no single pull request merged
#: at this main commit; `landed_tree_differs`: the merge result is not the tree that was reviewed;
#: `no_pass_at_head`: no person who can write gave a verdict at the head; `non_pass_verdict`: the
#: newest such verdict is a FAIL; `permission_unreadable`: GitHub would not say who can write.
Refusal = Literal["not_one_merged_pull", "landed_tree_differs", "no_pass_at_head", "non_pass_verdict",
                  "permission_unreadable"]


class Refused(ValueError):
    """The release may not go out, for one fixed reason."""

    def __init__(self, reason: Refusal) -> None:
        super().__init__(reason)
        self.reason: Refusal = reason


def gh_api(path: str, *, paginate: bool = False) -> Any:  # noqa: ANN401 - GitHub JSON wire result
    args = ["gh", "api", path, *(["--paginate", "--slurp"] if paginate else [])]
    result = subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True, timeout=60)
    return json.loads(result.stdout)


class _Repository(Repository):
    """`agent_pr.Repository` reading through `gh_api`, so `may_judge` uses the job's own GitHub token."""

    def repo(self, path: str) -> object:
        try:
            return gh_api(f"repos/{self.full_name}/{path}")
        except (subprocess.SubprocessError, ValueError):
            raise Refused("permission_unreadable") from None


def judge(repo: str) -> Callable[[str], bool]:
    """Whether a login can write to `repo` (`may_judge`), asked once per login."""
    owner, name = repo.split("/")
    return cache(partial(_may_judge, _Repository(owner, name, "")))


def exact_sha(value: object) -> str:
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("a full lowercase commit SHA is required")
    return value


def merged_at(pull: dict[str, Any], repo: str, sha: str) -> bool:
    return bool(pull.get("merged_at") and pull.get("merge_commit_sha") == sha
                and pull["base"]["ref"] == "main" and pull["base"]["repo"]["full_name"] == repo)


def user_comments(rows: Sequence[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Login, text and URL of every comment a person wrote, oldest first. An App's is left out, as the merge
    gate leaves it out, so the App that writes and merges a change can't clear it."""
    out: list[tuple[str, str, str]] = []
    for row in rows:
        user: dict[str, Any] = row.get("user") or {}
        if user.get("type") == "User":
            out.append((str(user.get("login")), str(row.get("body") or ""), str(row.get("html_url") or "")))
    return out


def passing_comment(head: str, comments: Sequence[tuple[str, str, str]],
                    may_judge: Callable[[str], bool]) -> str:
    """The URL of the newest verdict at `head` when `reviewed_at` says it passed; else the refusal."""
    pairs = [(login, text) for login, text, _ in comments]
    if reviewed_at(head, pairs, may_judge):
        return next(url for login, text, url in reversed(comments)
                    if reviewed_at(head, [(login, text)], may_judge))
    judged = any((found := VERDICT.match(text)) and found[2] == head and may_judge(login)
                 for login, text in pairs)
    raise Refused("non_pass_verdict" if judged else "no_pass_at_head")


def release_review(repo: str, sha: str, may_judge: Callable[[str], bool]) -> str:
    root = f"repos/{repo}"
    associated = gh_api(f"{root}/commits/{sha}/pulls?per_page=100", paginate=True)
    pulls = [gh_api(f"{root}/pulls/{row['number']}") for page in associated for row in page
             if row.get("merge_commit_sha") == sha]
    merged = [pull for pull in pulls if merged_at(pull, repo, sha)]
    if len(merged) != 1:
        raise Refused("not_one_merged_pull")
    pull = merged[0]
    if not review_required(pull_complexity(pull.get("labels")), red_line=False):
        return f"waived: [{pull['number']}]"
    head = exact_sha(pull["head"]["sha"])
    if head != sha and (gh_api(f"{root}/git/commits/{head}")["tree"]["sha"]
                        != gh_api(f"{root}/git/commits/{sha}")["tree"]["sha"]):
        raise Refused("landed_tree_differs")
    pages = gh_api(f"{root}/issues/{pull['number']}/comments?per_page=100", paginate=True)
    return passing_comment(head, user_comments([row for page in pages for row in page]), may_judge)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="GitHub OWNER/REPO")
    parser.add_argument("sha", help="the landed main commit SHA")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="print the passing review comment's URL or the waived PR number")
    args = parser.parse_args()
    if not REPOSITORY.fullmatch(args.repo):
        parser.error("expected GitHub OWNER/REPO")
    try:
        print(release_review(args.repo, exact_sha(args.sha), judge(args.repo)))
    except (ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"release review refused: {exc}\n")


if __name__ == "__main__":
    main()
