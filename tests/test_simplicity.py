"""Simplicity guards: the module map, no special cases, and a test for every reason code."""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = sorted((ROOT / "src" / "praxis").glob("*.py"))
MODEL = re.compile(r"(?i)gpt-|claude|gemini|codex|deepseek|deepinfra|cursor|openai|anthropic")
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
    "unregistered worktree metadata", "worktree changed after drafting",
    "worktree metadata changed",
}
#: Source files still over the tool loop's file cap, which no issue listing them can be drafted
#: against until each is split. This set may only shrink.
OVER_CAP = {"ledger.py"}


def trees() -> list[tuple[str, ast.AST]]:
    return [(p.name, ast.parse(p.read_text())) for p in SOURCES]


def test_every_module_has_one_row_in_the_architecture_map() -> None:
    rows = set(re.findall(r"^\| `([\w.]+\.py)` \|", (ROOT / "ARCHITECTURE.md").read_text(), re.M))
    assert rows == {p.name for p in SOURCES}


def test_no_source_file_exceeds_the_draft_file_cap() -> None:
    """The tool loop refuses a declared file over its cap (`credit_tools.FILE_CAP_BYTES`), so an issue
    that lists a larger file can never be drafted. 2026-12-25: adapters.py at 164,885 B failed four
    items this way. OVER_CAP names the files still over it, exactly."""
    from praxis.credit_tools import FILE_CAP_BYTES
    files = [p for p in (ROOT / "src" / "praxis").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert {p.name for p in files if p.stat().st_size > FILE_CAP_BYTES} == OVER_CAP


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
    for agent in ("Prepared by Codex ", "deepseek", "DeepInfra", "cursor", "openai", "Anthropic", "claude"):
        assert special_cases("x.py", ast.parse(f"if name.startswith({agent!r}): pass")), agent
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


def test_no_timer_unit_is_shipped() -> None:
    """The sweep is an always-on per-lane worker; a timer would bring back the 20-minute slot."""
    timers = [p for p in ROOT.rglob("*.timer") if ".git" not in p.parts]
    assert timers == []


#: The JSON readers: an `events` CLI's stdout and a gate's pytest report-log are JSON Lines, every
#: line a whole document, read strictly (`records.json_lines`); a stored object log written back to
#: back is read by `records.json_sequence`. Any other per-line parse or decoder scan is scavenging.
#: The one reader of a documented stderr event contract: the GitHub App credential helper's single
#: `key=value` line per request (`nousergon_lib.github_app`, "what a host's log alarm keys on"),
#: which Git forwards and which carries no other channel (`process.credential_event`).
JSON_READERS = frozenset({("records.py", "json_lines"), ("records.py", "json_sequence"),
                          ("process.py", "credential_event")})
PARSERS = frozenset({"loads", "model_validate_json", "validate_json"})
OUTPUT = re.compile(r"\b(?:std(?:out|err)|err|errors|output)\b")


def text_scavenging(source: str, module: str = "x.py") -> list[str]:
    """Pure. Each place `source` recovers structure from process output text: a search for an
    opening brace (`find("{")`, `rfind`, `index`, `rindex`), a decoder's `raw_decode`, a document
    parsed per output line (`for line in out.splitlines(): json.loads(line)`, or a comprehension)
    outside the one JSON Lines reader, a document or field read from one line of output
    (`json.loads(lines[-1])`, `splitlines()[-1]`, `lines[-1].partition(":")`), a regular expression
    that matches a brace or runs over a process's stdout, stderr or output. The rules of the
    nous-ergon-ops gate guard, applied to every Praxis module."""
    found: list[str] = []
    tree = ast.parse(source)
    lines_names = {target.id for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and "splitlines(" in ast.unparse(node.value)
                   for target in node.targets if isinstance(target, ast.Name)}
    reader = {id(node) for function in ast.walk(tree) if isinstance(function, ast.FunctionDef)
              and (module, function.name) in JSON_READERS for node in ast.walk(function)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            name = node.func.attr
            first = node.args[0] if node.args else None
            if name in {"find", "rfind", "index", "rindex"} and isinstance(first, ast.Constant) \
                    and first.value in ("{", "["):
                found.append(f"line {node.lineno}: {name}({first.value!r})")
            if name == "raw_decode" and id(node) not in reader:
                found.append(f"line {node.lineno}: raw_decode")
            if name in {"compile", "search", "match", "fullmatch", "findall"} \
                    and isinstance(first, ast.Constant) and isinstance(first.value, str) \
                    and re.search(r"(?<!\$)(?<!\\\{)\\\{|\[\{]", first.value):
                found.append(f"line {node.lineno}: regex over a brace")
            if node.args:
                argument = ast.unparse(node.args[0])
                if name in PARSERS and (isinstance(node.args[0], ast.Subscript)
                                        or "splitlines" in argument or "[-1]" in argument):
                    found.append(f"line {node.lineno}: {name} over one line of output")
                if name in {"search", "match", "fullmatch", "findall", "finditer"} \
                        and id(node) not in reader and any(
                        OUTPUT.search(ast.unparse(arg)) for arg in node.args):
                    found.append(f"line {node.lineno}: regex over process output")
        if isinstance(node, (ast.For, ast.comprehension)) and id(node) not in reader \
                and "splitlines" in ast.unparse(node.iter):
            body = node if isinstance(node, ast.For) else node.iter
            scope = [body] if isinstance(node, ast.For) else [
                n for n in ast.walk(tree) if isinstance(n, (ast.ListComp, ast.GeneratorExp, ast.SetComp))
                and node in n.generators]
            if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and n.func.attr in PARSERS
                   for s in scope for n in ast.walk(s)):
                found.append(f"line {node.iter.lineno}: a document parsed per output line")
        if isinstance(node, ast.Subscript) and ast.unparse(node.slice) == "-1" and (
                (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                 and node.value.func.attr == "splitlines")
                or (isinstance(node.value, ast.Name) and node.value.id in lines_names)):
            found.append(f"line {node.lineno}: last line of output")
    return found


def test_the_text_scavenging_guard_catches_each_pattern_the_reviews_found() -> None:
    assert text_scavenging('start = stdout.find("{")\n')
    assert text_scavenging('start = text.rfind("{")\n')
    assert text_scavenging("import json\nobj, end = json.JSONDecoder().raw_decode(text)\n")
    assert text_scavenging("import json\nfor line in reversed(text.splitlines()):\n    json.loads(line)\n")
    assert text_scavenging("import json\nrows = [json.loads(line) for line in out.splitlines()]\n")
    assert text_scavenging('import re\nre.search(r"\\{.*\\}", out)\n')
    assert not text_scavenging('import re\nre.compile(r"^\\$\\{\\{ x \\}\\}$")\n')
    assert not text_scavenging("import json\njson.loads(path.read_text())\n")
    assert text_scavenging("import json\nlines = out.splitlines()\njson.loads(lines[-1])\n")
    assert text_scavenging("value = proc.stdout.strip().splitlines()[-1]\n")
    assert text_scavenging("M.model_validate_json(lines[-1] if lines else '')\n")
    assert text_scavenging('lines = text.rstrip().splitlines()\n'
                           'name, _, d = (lines[-1] if lines else "").partition(":")\n')
    assert text_scavenging("GATE_STEP.search(stderr)\n")
    assert text_scavenging("PATTERN.search(proc.stdout)\n")
    sequence = "import json\ndef json_sequence(text):\n    return json.JSONDecoder().raw_decode(text)\n"
    assert text_scavenging(sequence) and not text_scavenging(sequence, "records.py")
    reader = "def json_lines(a, out):\n    return [a.validate_json(line) for line in out.splitlines()]\n"
    assert text_scavenging(reader) and not text_scavenging(reader, "records.py")
    assert text_scavenging(reader.replace("json_lines", "cli_rows"), "verdict.py")


def test_no_praxis_module_reads_structure_out_of_process_output_text() -> None:
    """The class two cross-family reviews of praxis#94 failed: a verdict, a failure or a report
    recovered from one line of stdout or stderr. Each must be a whole typed document
    (`GateVerdict`, `StepFailure`, `RunReport`, `CliRow`)."""
    assert {p.name: found for p in SOURCES if (found := text_scavenging(p.read_text(), p.name))} == {}
