"""Verify that the change landed at a main commit was reviewed, by the merge gate's rule.

`verify` finds the one pull request merged at the commit. A change `merge_policy.review_required`
waives releases as it is. Any other needs `merge_policy.reviewed_at`: the newest `PASS at head <sha>`
or `FAIL at head <sha>` comment at a commit, written by a person who can write to the repository, is
a PASS. A verdict on the landed commit itself decides. Otherwise the commit is the PR's head, and the
landed commit must introduce the same change: its diff against its first parent and the head's diff
against its merge base with that parent have one `git patch-id --stable` (the same change applied
to a newer main, as a squash merge makes). It prints the passing comment's URL, or `waived: [N]`.
A refusal prints one fixed reason (`Refusal`) and exits 1.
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
#: at this main commit; `landed_change_differs`: the landed commit's change is not the reviewed
#: head's (a conflict resolved in the merge counts as a difference); `diff_unreadable`: GitHub gave
#: no diff that `git patch-id` could read; `no_pass_at_head`: no person who can write gave a verdict
#: at the head; `non_pass_verdict`: the newest such verdict is a FAIL; `permission_unreadable`:
#: GitHub would not say who can write.
Refusal = Literal["not_one_merged_pull", "landed_change_differs", "diff_unreadable", "no_pass_at_head",
                  "non_pass_verdict", "permission_unreadable"]


class Refused(ValueError):
    """The release may not go out, for one fixed reason."""

    def __init__(self, reason: Refusal) -> None:
        super().__init__(reason)
        self.reason: Refusal = reason


def gh_api(path: str, *, paginate: bool = False) -> Any:  # noqa: ANN401 - GitHub JSON wire result
    args = ["gh", "api", path, *(["--paginate", "--slurp"] if paginate else [])]
    result = subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True, timeout=60)
    return json.loads(result.stdout)


def gh_diff(path: str) -> str:
    """The diff GitHub renders for a commit or a comparison."""
    result = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.diff", path],
                            check=True, stdout=subprocess.PIPE, text=True, timeout=60)
    return result.stdout


def patch_id(diff: str) -> str:
    """`git patch-id --stable` of one diff: the same change gives the same id on any base."""
    result = subprocess.run(["git", "patch-id", "--stable"], input=diff, check=True,
                            stdout=subprocess.PIPE, text=True, timeout=60)
    ids = result.stdout.split()
    if len(ids) != 2:
        raise Refused("diff_unreadable")
    return ids[0]


def same_change(repo: str, sha: str, head: str) -> bool:
    """Whether the landed commit `sha` introduces exactly the change the PR's `head` introduces."""
    root = f"repos/{repo}"
    try:
        parents = gh_api(f"{root}/commits/{sha}")["parents"]
        if not parents:
            raise Refused("diff_unreadable")
        landed = patch_id(gh_diff(f"{root}/commits/{sha}"))
        reviewed = patch_id(gh_diff(f"{root}/compare/{exact_sha(parents[0]['sha'])}...{head}"))
    except (subprocess.SubprocessError, ValueError, KeyError, TypeError):
        raise Refused("diff_unreadable") from None
    return landed == reviewed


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
    raise Refused("non_pass_verdict" if judged(head, pairs, may_judge) else "no_pass_at_head")


def judged(head: str, pairs: Sequence[tuple[str, str]], may_judge: Callable[[str], bool]) -> bool:
    """Whether a person who can write gave any verdict at `head`."""
    return any((found := VERDICT.match(text)) and found[2] == head and may_judge(login)
               for login, text in pairs)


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
    pages = gh_api(f"{root}/issues/{pull['number']}/comments?per_page=100", paginate=True)
    comments = user_comments([row for page in pages for row in page])
    if head == sha or judged(sha, [(login, text) for login, text, _ in comments], may_judge):
        return passing_comment(sha, comments, may_judge)  # A verdict on the landed commit itself decides.
    if not same_change(repo, sha, head):
        raise Refused("landed_change_differs")
    return passing_comment(head, comments, may_judge)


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
