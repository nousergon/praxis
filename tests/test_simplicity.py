"""Simplicity guards: the module map, no special cases, and a test for every reason code."""
import ast
import re
from pathlib import Path
from typing import get_args

from praxis.ledger import OTHER, REASONS, ReasonCode

ROOT = Path(__file__).resolve().parent.parent
SOURCES = sorted((ROOT / "src" / "praxis").glob("*.py"))
MODEL = re.compile(r"(?i)gpt-|claude-|gemini")
REPO_NAME = re.compile(r"[\w.-]{2,}(/[\w.-]+)?")
EXCEPTION = re.compile(r"(Error|Refusal)$")
ISSUE = re.compile(r"(?i)^(issue|issue_number|number|pr)$")
#: (file, literal) -> reason. Keep it empty; a new entry needs a reason a reviewer accepts.
ALLOWED: dict[tuple[str, str], str] = {}
#: Reason codes with no test naming them yet. This list may only shrink.
UNTESTED = {
    "claim worktree already exists; inspect it before retry",
    "invalid claim token",
    "missing exact head",
    "unknown or invalid usage", "unregistered worktree metadata", "worktree changed after drafting",
    "worktree metadata changed", "ReviewUnavailable",
}


def trees() -> list[tuple[str, ast.AST]]:
    return [(p.name, ast.parse(p.read_text())) for p in SOURCES]


def test_every_module_has_one_row_in_the_architecture_map() -> None:
    rows = set(re.findall(r"^\| `([\w.]+\.py)` \|", (ROOT / "ARCHITECTURE.md").read_text(), re.M))
    assert rows == {p.name for p in SOURCES}


def label(node: ast.AST) -> str:
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return str(node.slice.value)
    return getattr(node, "id", "") or getattr(node, "attr", "") or (label(node.func) if isinstance(
        node, ast.Call) else "")


def special_cases(name: str, tree: ast.AST) -> list[tuple[str, object]]:
    found: list[tuple[str, object]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            operands: list[ast.expr] = [node.left, *node.comparators]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in ("startswith", "endswith")):
            operands = [node.func.value, *node.args]
        else:
            continue
        values = [
            e.value for o in operands
            for e in (o.elts if isinstance(o, (ast.Tuple, ast.List, ast.Set)) else [o])
            if isinstance(e, ast.Constant)
        ]
        names = [label(o) for o in operands]
        strings = [v for v in values if isinstance(v, str)]
        found += [(name, v) for v in strings if MODEL.search(v)]
        if any("repo" in n.lower() for n in names):
            found += [(name, v) for v in strings if REPO_NAME.fullmatch(v)]
        if any(ISSUE.match(n) for n in names):
            found += [(name, v) for v in values if type(v) is int and abs(v) > 1]
    return found


def test_no_behaviour_keys_on_a_specific_repository_issue_or_model() -> None:
    probe = 'if repo == "acme/app" or issue == 1234 or m.startswith("gpt-"): pass'
    assert len(special_cases("x.py", ast.parse(probe))) == 3
    found = {hit for name, tree in trees() for hit in special_cases(name, tree)}
    assert found - ALLOWED.keys() == set(), "move these literals to configuration"
    assert ALLOWED.keys() <= found, "remove allowlist entries that no longer match"


def lead(node: ast.AST | None) -> str:
    """A reason's fixed text: the literal, or the literal prefix of an f-string or concatenation."""
    if isinstance(node, ast.BinOp):
        return lead(node.left)
    if isinstance(node, ast.JoinedStr) and node.values:
        node = node.values[0]
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def reason_codes() -> set[str]:
    codes: set[str] = set()
    for _, tree in trees():
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any(EXCEPTION.search(label(b)) for b in node.bases):
                codes.add(node.name)
            elif isinstance(node, ast.Call) and label(node.func) == "Refusal" and node.args:
                codes.add(lead(node.args[0]))
            elif (isinstance(node, ast.keyword) and node.arg == "reason") or (
                isinstance(node, ast.Assign) and any(label(t) == "reason" for t in node.targets)
            ):
                codes.add(lead(node.value))
            elif isinstance(node, ast.Dict):
                codes |= {lead(v) for k, v in zip(node.keys, node.values, strict=True) if lead(k) == "reason"}
    return codes - {""}


def test_every_reason_code_is_named_by_a_test() -> None:
    others = [p for p in (ROOT / "tests").glob("test_*.py") if p.name != Path(__file__).name]
    tests = "".join(p.read_text() for p in others)
    codes = reason_codes()
    untested = {c for c in codes if c not in tests}
    assert untested <= UNTESTED, "add a regression test named for each new reason"
    assert untested >= UNTESTED, "now tested or gone: remove from UNTESTED"


def suite_function_names() -> set[str]:
    """The name of every test function in the suite: a parametrized id is not a name."""
    return {node.name for p in (ROOT / "tests").glob("test_*.py")
            for node in ast.walk(ast.parse(p.read_text()))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")}


def test_every_ledger_reason_code_is_named_by_a_regression_test_function() -> None:
    """Each needs_fix code in the one table (`ledger.REASONS`, with `OTHER`) has a test function named
    for it, a whole `_`-delimited part of the name, that drives the path recording it. A shared
    parametrized mapping test only proves a pattern matches, so its ids do not count; a new code
    cannot merge without its own regression test, and the operator's alarm declaration reads the
    same table."""
    codes = {*REASONS, OTHER}
    assert codes == set(get_args(ReasonCode)), "ReasonCode and REASONS (with OTHER) must list the same codes"
    names = suite_function_names()
    unnamed = {c for c in codes if not any(re.search(rf"(^|_){c}(_|$)", n) for n in names)}
    assert unnamed == set(), "add a regression test named test_<code>_... for each code"


def test_no_timer_unit_is_shipped() -> None:
    """The sweep is an always-on per-lane worker; a timer would bring back the 20-minute slot."""
    timers = [p for p in ROOT.rglob("*.timer") if ".git" not in p.parts]
    assert timers == []
