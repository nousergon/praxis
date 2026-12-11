"""Intake check: design issues must carry a filled 'Standards considered' section.

A design issue whose 'Standards considered' section is absent or empty is
refused at Praxis intake; the refusal is recorded with reason code
MISSING_STANDARDS_CONSIDERED.  A design issue with a filled section is
admitted.  Non-design issues are not affected by this check.
"""

from __future__ import annotations

import re

REASON_CODE = "MISSING_STANDARDS_CONSIDERED"

# Section header pattern (case-insensitive, Markdown heading or bold label)
_SECTION_RE = re.compile(
    r"(?:^|\n)"                        # start of string or newline
    r"(?:#+\s*|[*_]{0,2})"            # optional Markdown heading or emphasis markers
    r"Standards\s+considered"          # the required section title
    r"[*_]{0,2}"                       # closing emphasis markers (if any)
    r"\s*\n"                           # end of heading line
    r"(.*?)(?=\n#+\s|\Z)",             # capture body until next heading or end
    re.IGNORECASE | re.DOTALL,
)


def _is_design_issue(issue: dict) -> bool:
    """Return True when the issue carries the 'design' label."""
    labels = issue.get("labels") or []
    return any(
        (lbl if isinstance(lbl, str) else lbl.get("name", "")).lower() == "design"
        for lbl in labels
    )


def _has_filled_standards_section(body: str) -> bool:
    """Return True when the body contains a non-empty 'Standards considered' section."""
    if not body:
        return False
    match = _SECTION_RE.search(body)
    if not match:
        return False
    content = match.group(1).strip()
    return bool(content)


def check(issue: dict) -> dict:
    """Evaluate *issue* against the Standards-considered rule.

    Returns a result dict::

        {"admitted": True}                            – pass through
        {"admitted": False, "reason": REASON_CODE}   – refused

    Non-design issues always return ``{"admitted": True}``.
    Design issues are refused when the 'Standards considered' section is
    absent or empty.
    """
    if not _is_design_issue(issue):
        return {"admitted": True}

    body = issue.get("body") or ""
    if _has_filled_standards_section(body):
        return {"admitted": True}

    return {"admitted": False, "reason": REASON_CODE}
