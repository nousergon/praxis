"""Review findings rendered for people and drafters, and refused drafts' records."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any, cast

from praxis.guards import is_dict, nonempty_str
from praxis.process import failure_tail, masked
from praxis.records import (
    DONE_REFUSAL,
    INVALID_VERDICTS,
    REJECTED_DRAFT,
    REPLACEMENT_REFUSAL,
    TEST_NAME,
    is_test_module,
    validated,
)

#: The longest review text a stop notice or the console's run row carries (`review_text`): past it,
#: whole findings are dropped, newest round kept first, and the text says how many.
REVIEW_TEXT_CHARS = 4000


def finding_text(finding: object) -> str:
    """Pure. One review finding in its structured form, masked (`process.masked`): each located line
    as `file:line`, its message, then what triggers it and the wrong result; "" for no finding."""
    if not is_dict(finding):
        return ""
    located = finding.get("locations")
    lines = [loc for loc in (cast(list[object], located) if isinstance(located, list) else [])
             if is_dict(loc) and nonempty_str(loc.get("path"))
             and type(loc.get("startLine")) is int and loc["startLine"] >= 1]
    where = ", ".join(f"`{loc['path']}:{loc['startLine']}`" for loc in lines) or "`no line given`"
    parts = [f"- {where}" + (f": {finding['message']}" if nonempty_str(finding.get("message")) else "")]
    parts += [f"  - {label}: {finding[key]}" for key, label in (("trigger", "trigger"),
                                                               ("wrong_result", "wrong result"))
              if nonempty_str(finding.get(key))]
    return masked("\n".join(parts))


def round_units(failure: object) -> list[str]:
    """Pure. A failed review round's evidence (`review_failure`, written by `run.Runner.refuse_review`)
    as whole units an operator reads: each finding (`finding_text`), else the reviewer's reason (an
    unclear issue), else that no reviewer gave a verdict."""
    if not is_dict(failure):
        return []
    findings = failure.get("findings")
    units = [text for f in (cast(list[object], findings) if isinstance(findings, list) else [])
             if (text := finding_text(f))]
    if units:
        return units
    if nonempty_str(failure.get("reviewer_reason")):
        return [masked(f"- {failure['reviewer_reason']}")]
    failed = failure.get("failed_reviewers")
    if not failed:
        return []
    # Each reviewer's own reason, as the runner recorded it (`<reviewer>: <code>: <detail>`), masked
    # and bounded: "no reviewer gave a verdict" alone sent a person to the ledger to learn why.
    reasons = [failure_tail(str(r)) for r in (cast(list[object], failed) if isinstance(failed, list) else [])]
    return ["- no reviewer gave a verdict" + "".join(f"\n  - {r}" for r in reasons if r)]


def bounded_rounds(rounds: list[tuple[str, list[str]]], limit: int = REVIEW_TEXT_CHARS) -> str:
    """Pure. Review rounds as text of at most `limit` characters: whole units only, never one cut,
    filled from the newest round back, and how many units were left out, its note counted within the
    limit. Each round is `(heading, units)`. A unit costs its length and a separator, a heading its
    length and two: never less than the joined text takes."""
    total = sum(len(units) for _, units in rounds)
    cost = sum(len(unit) + 1 for _, units in rounds for unit in units) + sum(
        len(heading) + 2 for heading, units in rounds if heading and units)
    # Room for the note only when something must be left out; its count is at most `total`.
    budget = limit if cost <= limit else limit - len(f"\n\n({total} more findings omitted)")
    kept: list[tuple[str, list[str]]] = []
    size = omitted = 0
    for heading, units in reversed(rounds):
        taken: list[str] = []
        for unit in units:
            step = len(unit) + 1 + (0 if taken or not heading else len(heading) + 2)
            if size + step > budget:
                omitted += 1
                continue
            taken.append(unit)
            size += step
        if taken:
            kept.append((heading, taken))
    text = "\n\n".join("\n".join(([heading] if heading else []) + units) for heading, units in reversed(kept))
    note = f"({omitted} more finding{'s' if omitted != 1 else ''} omitted)" if omitted else ""
    return "\n\n".join(part for part in (text, note) if part)


def review_text(failure: object) -> str:
    """Pure. One failed review round's findings (`round_units`, `bounded_rounds`): the console's run
    row; "" for no evidence."""
    return bounded_rounds([("", round_units(failure))])


def review_rounds(history: object) -> list[dict[str, Any]]:
    """Pure. The evidence of every failed review round of an item's current budget (since its last
    relabel, or a recorded redesign in older history, as `REVIEW_EPOCH` counts them), oldest first:
    each `needs_fix` entry's evidence that carries a `review_failure`."""
    entries = cast(list[object], history) if isinstance(history, list) else []
    epoch = max((n for n, h in enumerate(entries) if is_dict(h) and h.get("stage") == "ready"
                 and ("redesign_issue" in h or "relabelled" in h)), default=-1)
    return [h["evidence"] for h in entries[epoch + 1:]
            if is_dict(h) and h.get("stage") == "needs_fix" and is_dict(h.get("evidence"))
            and is_dict(h["evidence"].get("review_failure"))]


def reviews_text(history: object) -> str:
    """Pure. Every failed review round of an item's current budget (`review_rounds`) with its whole
    findings (`bounded_rounds`): the tracker's stop notice; "" for none."""
    rounds: list[tuple[str, list[str]]] = []
    for evidence in review_rounds(history):
        if units := round_units(evidence["review_failure"]):
            by = f", {evidence['reviewer']}" if nonempty_str(evidence.get("reviewer")) else ""
            rounds.append((f"Round {len(rounds) + 1}{by}:", units))
    return bounded_rounds(rounds)


def finding_test(finding: object, issue: object) -> str | None:
    """Pure. The regression test a review finding of item `issue` requires of the next draft: the
    name the reviewer gave (`records.Finding.test`), else one derived from its reporting identifier
    (`ruleId`), the item and a short hash of the finding itself (rule, locations, message, wrong
    result), as `test_review_<id>_<issue>_<hash>`; None when it has neither. A `ruleId` is a rule,
    not a defect: 2026-12-25 (PR #254 review), a name from it alone was shared by two findings of one
    rule, and the second redraft passed on the first's test. Read from the stored finding, so it is
    the same name in every later round."""
    if not is_dict(finding):
        return None
    if isinstance(given := finding.get("test"), str) and TEST_NAME.fullmatch(given):
        return given
    slug = re.sub(r"[^a-z0-9]+", "_", str(finding.get("ruleId") or "").lower()).strip("_")
    if not slug:
        return None
    instance = json.dumps([finding.get(key) for key in ("ruleId", "locations", "message", "wrong_result")],
                          sort_keys=True, default=str)
    number = re.sub(r"[^0-9]", "", str(issue)) or "0"
    return f"test_review_{slug}_{number}_{hashlib.sha256(instance.encode()).hexdigest()[:8]}"


def finding_tests(failures: object, issue: object) -> tuple[list[str], int]:
    """Pure. The tests item `issue`'s failed review rounds (`Claim.review_failures`, oldest first)
    require of its next draft, in order and distinct (`finding_test`), and how many findings name
    none: those fail open, one finding at a time, and the drafter logs their count."""
    names: list[str] = []
    unnamed = 0
    for failure in cast(list[object], failures) if isinstance(failures, list) else []:
        found = failure.get("findings") if is_dict(failure) else None
        for finding in cast(list[object], found) if isinstance(found, list) else []:
            if (name := finding_test(finding, issue)) is None:
                unnamed += 1
            elif name not in names:
                names.append(name)
    return names, unnamed


def editable(path: str, files: Sequence[str], tests: bool) -> bool:
    """Pure. Whether a draft may change `path`: the one edit surface the draft prompt states, the
    credit write tool enforces and the surface check refuses outside of. No declared files: any path
    (the route's gate is the bound); else each declared file, and, when the item's review findings
    require regression tests (`tests`, `finding_tests`), any test module (`records.is_test_module`),
    never shared test setup such as a `conftest.py` or a fixture. 2026-12-25 (PR #254 review): an
    issue listing only source files left a redraft no file in which to add the test its finding
    required."""
    return not files or path in files or (tests and is_test_module(path))


def repeated_finding(failures: object, issue: object) -> bool:
    """Pure. Whether a later review round of item `issue` failed on a finding whose test an earlier
    round had already named (`finding_test`): the redraft carried that test, and review still found
    the defect."""
    seen: set[str] = set()
    for failure in cast(list[object], failures) if isinstance(failures, list) else []:
        names = set(finding_tests([failure], issue)[0])
        if names & seen:
            return True
        seen |= names
    return False


def rejected(head: str, branch: str) -> str:
    """Pure. The display of a pushed draft that review or checks refused, in its needs_fix reason:
    its exact head on its pushed branch. The record itself is the refusal's history evidence
    (`records.RejectedDraft`, read back as `Claim.rejected`); this text is never parsed. The findings
    cite that draft's lines, and the next drafter or agent job starts at the base, so a reason
    without it asks for a fix to code no one can see."""
    return f" {head} on {branch}"


def refused_drafts(evidence: list[object]) -> dict[str, Any]:
    """Pure. How the refused drafts' records (`records.RejectedDraft`) among one day's history
    `evidence` were located: `located` with at least one structured location, `unlocated` with none
    (their brief keeps patch order, `adapters.patch_brief`), and the given locations not recorded,
    by reason (`adapters.locate`); reviewer contract refusals (`invalid_verdicts`); and done claims
    refused closure (`done_refusals`); and filed proposals whose issues were not admitted from their
    typed records (`replacement_refusals`). A rise in `unlocated` or `dropped` points to a gate or
    reviewer that gave missing or wrong locations. A rise in `invalid_verdicts` points to a reviewer
    emitter. The `done_refusals` codes name the missing or unreadable closure evidence; the
    `replacement_refusals` codes name a failed receipt, key or record."""
    entries = [e for e in evidence if is_dict(e)]
    records = [validated(REJECTED_DRAFT, e["rejected"]) for e in entries if "rejected" in e]
    dropped: dict[str, int] = {}
    for record in records:
        for reason, n in record["dropped"].items():
            dropped[reason] = dropped.get(reason, 0) + n
    invalid: dict[str, int] = {}
    for entry in entries:
        for code, n in validated(INVALID_VERDICTS, entry.get("invalid_verdicts", {})).items():
            invalid[code] = invalid.get(code, 0) + n
    done: dict[str, int] = {}
    for entry in entries:
        if "done_refusal" in entry:
            refused = validated(DONE_REFUSAL, entry["done_refusal"])
            done[refused] = done.get(refused, 0) + 1
    replacements: dict[str, int] = {}
    for entry in entries:
        if "replacement_refusal" in entry:
            why = validated(REPLACEMENT_REFUSAL, entry["replacement_refusal"])
            replacements[why] = replacements.get(why, 0) + 1
    located = sum(bool(record["locations"]) for record in records)
    return {"located": located, "unlocated": len(records) - located, "dropped": dropped,
            "invalid_verdicts": invalid, "done_refusals": done, "replacement_refusals": replacements}
