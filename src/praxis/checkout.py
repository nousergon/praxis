"""A routed repository's checkout: provisioning it with its credential helper, verifying it, and
proving a moved head is exactly GitHub's update merge in it."""
from __future__ import annotations

import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, TypeGuard, cast

from praxis.github import Transport as GitHubTransport
from praxis.github import update_parent
from praxis.ledger import SHA
from praxis.process import (
    CommandFailed,
    Refusal,
    helper_program,
    locked,
)
from praxis.records import CommitIdentity


def _is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


#: The first Git whose `merge-tree --write-tree` computes a merge without a work tree.
MERGE_TREE_GIT = (2, 38)


def followed_to(receipt: Mapping[str, Any], head: str) -> bool:
    """Pure. Whether the receipt records `head` as an update merge it followed (`Ledger._follow_head`)."""
    moves = receipt.get("followed")
    return isinstance(moves, list) and any(
        _is_dict(move) and move.get("to") == head for move in cast(list[object], moves))


def follow_update(transport: GitHubTransport, git: Callable[..., str] | None, *, repo: str, pull: int,
                  read: dict[str, Any], head: str) -> tuple[str | None, str]:
    """Whether to follow a Praxis pull request whose head moved from the recorded `head`: (the new
    head, "") only when it is exactly GitHub's update-branch merge of its base, proven twice:
    provenance (`github.update_parent`: two parents, `head` first, then a commit the base
    contains) and content (`update_merge_refusal`: the merge Git computes, in the repository's
    checkout through `git`, is clean and has the new head's tree). (None, why) when the head moved
    and is not followed, so it stays unknown with that reason; (None, "") when it did not move."""
    source, target = read.get("head"), read.get("base")
    moved = source.get("sha") if _is_dict(source) else None
    base = target.get("ref") if _is_dict(target) else None
    if not isinstance(moved, str) or not SHA.fullmatch(moved) or moved == head or not isinstance(base, str):
        return None, ""
    upstream = update_parent(transport, repo=repo, pull=read, head=head)
    if upstream is None:
        return None, "the head moved by a commit that is not GitHub's update merge of its base"
    if git is None:
        return None, "no checkout is configured to prove the update merge"
    why = update_merge_refusal(git, pull=pull, base=base, head=head, upstream=upstream, moved=moved)
    return (None, why) if why else (moved, "")


def checkout_git(root: Path) -> Callable[..., str]:
    """Git in a repository's shared checkout, in turn with the worker slots (`process.locked`)."""
    def git(*args: str) -> str:
        with locked(root / ".git" / "praxis.lock"):
            return _git(*args, cwd=root, seconds=300)
    return git


def update_merge_refusal(git: Callable[..., str], *, pull: int, base: str, head: str, upstream: str,
                         moved: str) -> str:
    """Why `moved` is not exactly the clean merge of `upstream` into `head`, or "" when it is: the
    pull request's head and its base are fetched, `git merge-tree --write-tree` computes the merge,
    and its tree must be clean and equal `moved`'s tree. A path both sides changed and a base change
    dropped from the result both differ from that tree. A Git older than 2.38, which has no
    `--write-tree`, or anything unreadable refuses with its reason."""
    try:
        found = re.search(r"(\d+)\.(\d+)", git("version"))
        if found is None or (int(found[1]), int(found[2])) < MERGE_TREE_GIT:
            return "the box's Git has no merge-tree --write-tree (needs Git 2.38 or later)"
        git("fetch", "--no-tags", "origin", base, f"refs/pull/{pull}/head")
        tree = git("rev-parse", "--verify", f"{moved}^{{tree}}")
    except (OSError, subprocess.SubprocessError, CommandFailed, Refusal) as exc:
        return f"the update merge could not be read ({type(exc).__name__})"
    try:
        merged = git("merge-tree", "--write-tree", head, upstream)
    except (OSError, subprocess.SubprocessError, CommandFailed, Refusal):
        return "the merge of the base into the reviewed head is not clean"
    if merged.split("\n", 1)[0].strip() != tree:
        return "the moved head's tree is not the merge of its base into the reviewed head"
    return ""


def _git(*args: str, cwd: Path, seconds: int = 60) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          timeout=seconds).stdout.removesuffix("\n")


def verify_checkout(root: Path, url: str, *, identity: CommitIdentity | None = None) -> None:
    """Require a work tree rooted at `root` with the given origin and, when supplied, the
    effective commit identity from the host configuration."""
    try:
        top = _git("rev-parse", "--show-toplevel", cwd=root)
        origin = _git("remote", "get-url", "origin", cwd=root)
    except (OSError, subprocess.SubprocessError):
        raise Refusal("configured checkout is not a readable repository") from None
    if Path(top) != root.resolve():
        raise Refusal("configured checkout is not a repository root")
    if origin != url:
        raise Refusal("configured checkout has a different origin")

    if identity is not None:
        for field in ("name", "email"):
            try:
                actual = _git("config", "--get", f"user.{field}", cwd=root)
            except (OSError, subprocess.SubprocessError):
                raise Refusal(f"configured checkout user.{field} is missing or unreadable") from None
            if actual != identity[field]:
                raise Refusal(f"configured checkout user.{field} differs from commit_identity.{field}")


def helpers(root: Path) -> list[str]:
    """The credential helpers Git asks for `root`, in order: every configured value after the last
    empty one (an empty value resets the list, gitcredentials(7))."""
    try:
        values = _git("config", "--get-all", "credential.helper", cwd=root).split("\n")
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 1:  # no value configured
            return []
        raise
    return values[len(values) - values[::-1].index(""):] if "" in values else values


def configure_helper(root: Path, helper: str) -> bool:
    """Make `helper` (a Git `credential.helper` value) the only one that answers `root`; False when
    it already was, so nothing was written. `checkout` and the worker's start (`host.heal_helpers`)
    both write through this."""
    with suppress(subprocess.CalledProcessError):  # an unset key exits 1: write it
        if helpers(root) == [helper] and _git("config", "--local", "--get", "credential.useHttpPath",
                                              cwd=root) == "true":
            return False
    with locked(root / ".git" / "praxis.lock"):  # no slot's Git reads the list half-written
        _git("config", "--local", "--replace-all", "credential.helper", "", cwd=root)
        _git("config", "--local", "--add", "credential.helper", helper, cwd=root)
        _git("config", "--local", "credential.useHttpPath", "true", cwd=root)
    return True


def helper_refusal(root: Path, path: str | None = None) -> str:
    """Why Git could not run the credential helpers `root` is configured with, resolved as Git
    resolves them against `path` (default this process's PATH, which its Git children inherit),
    or "" when every one runs. None configured is not this check's: Git then asks no helper, and
    every checkout Praxis provisions or serve heals has one."""
    try:
        configured = helpers(root)
    except (OSError, subprocess.SubprocessError):
        return "credential.helper is unreadable"
    missing = [value.split(" ", 1)[0] for value in configured if helper_program(value, path) is None]
    return f"credential.helper does not resolve to an executable: {', '.join(missing)}" if missing else ""


def checkout(url: str, root: Path, *, base: str, helper: str, identity: CommitIdentity,
             timeout: int = 300) -> Path:
    """Clone `url` at `base` into `root`, or verify an existing checkout there; then make `helper`
    (a Git `credential.helper` value) the only one that answers it, set the commit identity and
    fetch `base`. A clone is staged beside `root` and renamed into place, so a killed clone never
    leaves a partial repository. A checkout whose root or origin differs is refused."""
    root.parent.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        with tempfile.TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as staging:
            candidate = Path(staging) / "checkout"
            _git("-c", "credential.helper=", "-c", f"credential.helper={helper}",
                 "-c", "credential.useHttpPath=true", "clone", "--single-branch", "--branch", base, url,
                 str(candidate), cwd=root.parent, seconds=timeout)
            verify_checkout(candidate, url)
            candidate.rename(root)
    verify_checkout(root, url)
    configure_helper(root, helper)
    for field in ("name", "email"):
        _git("config", "--local", "--replace-all", f"user.{field}", identity[field], cwd=root)
    _git("remote", "set-branches", "origin", base, cwd=root)
    _git("fetch", "--no-tags", "origin", base, cwd=root, seconds=timeout)
    return root
