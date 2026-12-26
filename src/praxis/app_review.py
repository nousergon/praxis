"""The reviewer App's GitHub review: after Praxis decides a verdict at one exact pull request head,
it asks the reviewer's GitHub App to write that verdict as a GitHub review, through the shared
`nousergon-agent-pr-call review` command (`nousergon_lib.agent_pr_lambda`).

Off unless the operator's `review_app` settings (`records.ReviewAppSettings`) say `enabled: true`.
The call is in addition to whatever Praxis already writes: an answer, a refusal or a failure never
changes a comment or a merge decision. Each attempt is one structured log line naming its outcome:
`written`, or `refused <reason>` with the command's reason code (`head_moved`, a same-family
reviewer, a branch prefix that names another writer), or Praxis's own (`command_missing`,
`timeout`, `exit_<n>` when the command printed no reason).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

from nousergon_lib.agent_heartbeat import log

from praxis.review_request import VERDICT_WORDS

#: The shared command that invokes the agent pull-request function.
COMMAND = "nousergon-agent-pr-call"
#: How long one call may take: the function writes one review and answers.
CALL_SECONDS = 120

Run = Callable[..., "subprocess.CompletedProcess[str]"]


def settings_of(config: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Pure. The runtime document's `review_app` settings when switched on, else None."""
    found: object = config.get("review_app")
    if not isinstance(found, Mapping):
        return None
    settings = cast(Mapping[str, Any], found)
    return settings if settings.get("enabled") is True else None


def argv(settings: Mapping[str, Any], *, repo: str, pull: int, head: str, verdict: str, reviewer: str,
         writer: str, body_file: Path) -> list[str]:
    """Pure. The command line that asks for one review: `verdict` is the review's own verdict
    (`pass`, `findings`, `unclear`), written PASS only for a pass; `repo` loses its owner."""
    role = settings.get("role")
    return [COMMAND, "--function", str(settings["function"]), "--region", str(settings["region"]),
            *(["--role", str(role)] if role else []),
            "review", "--repo", repo.rpartition("/")[2], "--pull", str(pull), "--head", head,
            "--verdict", VERDICT_WORDS.get(verdict, "FAIL"), "--reviewer", reviewer, "--writer", writer,
            "--body-file", str(body_file)]


def outcome(code: int, stdout: str) -> str:
    """Pure. `written`, or why not: the reason code of the command's last JSON line, else its exit."""
    last = next((line for line in reversed(stdout.splitlines()) if line.strip()), "")
    try:
        said: object = json.loads(last)
    except ValueError:
        said = None
    reason = cast(dict[str, object], said).get("reason") if isinstance(said, dict) else None
    if code == 0:
        return "written"
    return str(reason) if isinstance(reason, str) and reason else f"exit_{code}"


def request(settings: Mapping[str, Any] | None, *, repo: str, pull: int, head: str, verdict: str,
            reviewer: str, writer: str, body: str, run_id: str, lane: str,
            run: Run | None = None) -> str | None:
    """Ask the reviewer's App to write one verdict as its GitHub review, and log the outcome once.
    None when switched off (nothing is run or logged); never raises."""
    if settings is None:
        return None
    with tempfile.TemporaryDirectory(prefix="praxis-app-review-") as scratch:
        document = Path(scratch) / "body.md"
        document.write_text(body, encoding="utf-8")
        command = argv(settings, repo=repo, pull=pull, head=head, verdict=verdict, reviewer=reviewer,
                       writer=writer, body_file=document)
        try:
            ran = (run or subprocess.run)(command, capture_output=True, text=True, timeout=CALL_SECONDS,
                                          check=False)
            said = outcome(ran.returncode, ran.stdout or "")
        except FileNotFoundError:
            said = "command_missing"
        except subprocess.TimeoutExpired:
            said = "timeout"
        except Exception as exc:  # noqa: BLE001 - the App review never changes the verdict's path.
            said = f"call_failed_{type(exc).__name__}"
    log(run_id, f"app_review {repo}#{pull}", said if said == "written" else f"refused {said}",
        "praxis-" + lane)
    return said
