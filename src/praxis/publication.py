"""Which items a public-only model may read: the target repository's visibility and the publication
check on the exact issue text the model is sent. Deterministic; no model call.

A tracker that is itself private still carries work for public repositories. Its intake marks every
item private, since the tracker's text is private by default; an item is public only when the
operator lists its target repository as public and its issue text, exactly as the drafting prompt
embeds it, carries no private fact. Anything else, including a check that cannot run, is private.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, TypeGuard


def _is_dict(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, dict)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)

#: Generic deployment-fact shapes. They name no private system; the operator's configured
#: `publication_patterns` add the facts only it knows (its buckets, paths, hosts, rulings).
#: `scripts/check_publication.py` reads these same patterns for the repository's own files.
PATTERNS: dict[str, str] = {
    "cloud resource name": r"arn:aws[a-z-]*:[a-z0-9-]*:[a-z0-9-]*:\d{12}:",
    "cloud account id": r"(?i)account[^\n]{0,20}\b\d{12}\b",
    "access key id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "instance id": r"\bi-[0-9a-f]{17}\b",
}
#: The generic patterns that find a credential rather than a deployment fact: the whole of a
#: private repository's `credentials` landing-gate step, where a deployment fact belongs.
CREDENTIALS: tuple[str, ...] = ("access key id", "private key block")


def findings(text: str, patterns: dict[str, str]) -> list[str]:
    """Pure. The names of the patterns `text` matches. A malformed pattern raises (re.error)."""
    return [name for name, pattern in patterns.items() if re.search(pattern, text)]


def issue_text(specification: dict[str, Any]) -> str:
    """The issue-derived text a drafting prompt embeds, exactly (`json.dumps` of the specification)."""
    return json.dumps(specification)


def operator_patterns(operator: object) -> dict[str, str]:
    """The generic patterns plus the operator's configured ones; a malformed table raises."""
    if not _is_dict(operator) or not all(isinstance(k, str) and isinstance(v, str)
                                         for k, v in operator.items()):
        raise ValueError("publication_patterns must map names to patterns")
    return {**PATTERNS, **{str(k): str(v) for k, v in operator.items()}}


def text_findings(specification: dict[str, Any], operator: object) -> list[str]:
    """The generic and the operator's patterns found in the issue text, read twice: as the prompt
    embeds it, and as each string value's raw text, since JSON escaping (`\\n10.0.0.1`) can hide a
    word boundary a pattern needs. Either reading finding a pattern is a finding."""
    patterns = operator_patterns(operator)
    raw: list[str] = []

    def strings(value: object) -> None:
        if isinstance(value, str):
            raw.append(value)
        elif _is_dict(value):
            for v in value.values():
                strings(v)
        elif _is_list(value):
            for v in value:
                strings(v)
    strings(specification)
    found = set(findings(issue_text(specification), patterns)) | set(findings("\n".join(raw), patterns))
    return sorted(found)


def sent(text: str, config: dict[str, Any]) -> str:
    """Pure. Why `text`, exactly as it would be sent to a public-only model, may not be sent, or "":
    the generic and the operator's patterns over the whole text. A check that cannot run refuses."""
    try:
        found = findings(text, operator_patterns(config.get("publication_patterns", {})))
    except (re.error, ValueError, TypeError) as exc:
        return f"private: publication check could not run: {type(exc).__name__}"
    return "private: publication check found " + ", ".join(found) + " in the prompt" if found else ""


def decide(specification: dict[str, Any], config: dict[str, Any]) -> tuple[str, str]:
    """Pure. An item's visibility and its reason: "public" only when its target repository is in the
    operator's `public_repos` and its issue text passes the publication check; otherwise "private"."""
    try:
        public: object = config.get("public_repos")
        if not _is_list(public) or not all(isinstance(r, str) for r in public):
            return "private", "private: public_repos is not configured"
        target = specification.get("target_repo") or specification.get("repo")
        if not isinstance(target, str) or target not in public:
            return "private", f"private: target repository {target} is not listed public"
        if found := text_findings(specification, config.get("publication_patterns", {})):
            return "private", "private: publication check found " + ", ".join(found)
    except (re.error, ValueError, TypeError) as exc:
        return "private", f"private: publication check could not run: {type(exc).__name__}"
    else:
        return "public", f"public: target repository {target} is public and the issue text passed"
