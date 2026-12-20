import subprocess
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import pytest

from praxis import gate
from praxis.records import GATE_DOCUMENT, GateNoVerdict


def runner(tmp_path: Path) -> gate.GateRunner:
    def changed(
        base: str,
        head: str,
        *,
        pathspecs: Sequence[str] = (),
        diff_filter: str | None = None,
        no_renames: bool = False,
    ) -> list[str]:
        return []

    return gate.GateRunner(
        tmp_path / "tools", tmp_path / "cache", changed, lambda: nullcontext(0.0), lambda _: ""
    )


def test_touched_file_gate_runs_changed_and_sibling_tests() -> None:
    tools = Path("/toolchain/bin")
    present = {"scripts/test_first.py", "tests/test_second.py"}
    steps = gate.gate_steps(
        ["scripts/first.py", "scripts/second.py", "scripts/test_new.py", "README.md"],
        present.__contains__,
        tools,
    )
    assert steps == [
        (
            "tests",
            [
                "/toolchain/bin/python",
                "-m",
                "pytest",
                "-q",
                "-x",
                "-p",
                "no:cacheprovider",
                "scripts/test_first.py",
                "scripts/test_new.py",
                "tests/test_second.py",
            ],
        )
    ]
    assert gate.gate_steps(["docs/a.md"], present.__contains__, tools) == []


def test_gate_step_could_not_run_on_a_test_outside_the_repos_merge_gate_roots_is_not_selected() -> None:
    tools = Path("/toolchain/bin")
    changed = ["cross-repo-checks/test_contract.py", "scripts/test_x.py", "strategy/arm.yaml"]
    steps = gate.gate_steps(changed, lambda path: False, tools, ("scripts/", "tests/"))
    assert steps == [
        (
            "tests",
            [
                "/toolchain/bin/python",
                "-m",
                "pytest",
                "-q",
                "-x",
                "-p",
                "no:cacheprovider",
                "scripts/test_x.py",
            ],
        )
    ]
    assert gate.gate_steps(changed[:1], lambda path: False, tools, ("scripts/", "tests/")) == []
    assert (
        gate.gate_steps(changed[:1], lambda path: False, tools)[0][1][-1]
        == "cross-repo-checks/test_contract.py"
    )


def test_publication_names_the_file_and_pattern_of_an_added_private_fact_never_the_fact() -> None:
    diff = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1,2 @@\n-BUCKET = 'old-private-marker'\n"
        "+BUCKET = 'private-marker'\n+x = 1\n+++ b/b.md\n+plain text\n"
    )
    patterns = {"credential marker": "private-marker", "instance id": r"\bi-[0-9a-f]{8,17}\b"}
    assert gate.publication_findings(diff, patterns) == ["a.py: credential marker"]
    assert gate.publication_findings("+++ b/a.py\n-removed private-marker\n", patterns) == []


def test_gate_step_could_not_run_names_its_step_status_and_cause_within_the_runners_tail() -> None:
    import subprocess

    trace = "\n".join(f" {n}: 0xee18b5 [/toolchain/nodejs_wheel/bin/node]" for n in range(40))
    result = subprocess.CompletedProcess(
        ["basedpyright"],
        -6,
        "",
        "<--- Last few GCs --->\n"
        "FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory\n" + trace,
    )
    message = str(gate.could_not_run("typing", result))
    kept = message[-600:]
    assert kept.endswith(
        "gate step typing could not run (signal SIGABRT): FATAL ERROR: Reached heap limit "
        "Allocation failed - JavaScript heap out of memory"
    )
    assert "gate_out_of_memory" not in kept
    assert "\n" not in message and len(message) < 1100
    plain = gate.could_not_run("tests", subprocess.CompletedProcess(["pytest"], 4, "no tests ran", ""))
    assert str(plain) == "no tests ran | gate step tests could not run (exit 4)"
    killed = gate.could_not_run("typing", subprocess.CompletedProcess(["basedpyright"], -9, "", ""))
    assert killed.reason_code == "gate_out_of_memory"
    heap_abort = gate.could_not_run("typing", subprocess.CompletedProcess(["basedpyright"], 250, "", ""))
    assert heap_abort.reason_code == "gate_out_of_memory"


def test_memory_killed_classifies_only_by_exit_status_signal_and_cgroup_oom_counter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import subprocess

    assert not hasattr(gate, "MEMORY_CAUSE")
    for code in sorted(gate.MEMORY_EXIT_CODES):
        assert gate.memory_killed(subprocess.CompletedProcess(["step"], code, "", ""))
    text_only = subprocess.CompletedProcess(
        ["step"], 2, "JavaScript heap out of memory", "FATAL ERROR: Reached heap limit MemoryError Killed"
    )
    assert not gate.memory_killed(text_only, 0, 0)
    assert not gate.memory_killed(text_only, 3, 3)
    assert gate.memory_killed(subprocess.CompletedProcess(["step"], 2, "", ""), 3, 4)
    assert not gate.memory_killed(subprocess.CompletedProcess(["step"], 4, "", "Killed"), None, None)

    proc = tmp_path / "cgroup"
    proc.write_text("0::/system.slice/praxis-run.service\n")
    root = tmp_path / "cgroupfs"
    events = root / "system.slice/praxis-run.service/memory.events"
    events.parent.mkdir(parents=True)
    events.write_text("low 0\nhigh 0\nmax 0\noom 0\noom_kill 2\n")
    assert gate.oom_kill_count(proc, root) == 2
    monkeypatch.setattr(gate, "PROC_SELF_CGROUP", proc)
    monkeypatch.setattr(gate, "CGROUP_ROOT", root)
    assert gate.oom_kill_count() == 2
    script = tmp_path / "step.py"
    script.write_text(
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(events)!r})\n"
        "p.write_text(p.read_text().replace('oom_kill 2', 'oom_kill 3'))\n"
        "print('out of memory')\n"
        "sys.exit(4)\n"
    )
    with pytest.raises(gate.GateCouldNotRun) as caught:
        runner(tmp_path).checked([sys.executable, str(script)], "tests")
    assert caught.value.reason_code == "gate_out_of_memory"
    assert gate.oom_kill_count() == 3

    monkeypatch.setattr(gate, "PROC_SELF_CGROUP", tmp_path / "missing-cgroup")
    unknown_before, unknown_after = gate.oom_kill_count(), gate.oom_kill_count()
    assert unknown_before is None and unknown_after is None
    message = str(
        gate.could_not_run(
            "tests",
            subprocess.CompletedProcess(["pytest"], 4, "no tests ran", ""),
            unknown_before,
            unknown_after,
        )
    )
    assert str(message) == "no tests ran | gate step tests could not run (exit 4)"
    assert "oom_kill counter unknown for gate step tests" in capsys.readouterr().err


def test_gate_typing_checks_the_changed_modules_and_everything_that_imports_them() -> None:
    names = {
        path: gate.import_names(path, text)
        for path, text in {
            "scripts/a.py": "import os\n",
            "scripts/b.py": "from a import f\n",
            "scripts/c.py": "import b\n",
            "scripts/d.py": "import json\n",
            "scripts/broken.py": "def (\n",
            "scripts/pkg/__init__.py": "",
            "scripts/pkg/mod.py": "from . import other\n",
            "elsewhere/e.py": "import a\n",
        }.items()
    }
    assert names["scripts/broken.py"] is None
    assert gate.typing_files(["scripts/a.py", "README.md"], names, ("scripts",)) == [
        "scripts/a.py",
        "scripts/b.py",
        "scripts/broken.py",
        "scripts/c.py",
    ]
    # A package's __init__ reaches the modules that import it relatively.
    assert "scripts/pkg/mod.py" in cast(list[str], gate.typing_files(["scripts/pkg/__init__.py"], names, ()))
    # A deleted module's importers are rechecked; the module itself is gone.
    assert gate.typing_files(
        ["scripts/gone.py"], {**names, "scripts/uses_gone.py": frozenset({"gone"})}, ()
    ) == ["scripts/broken.py", "scripts/uses_gone.py"]
    # No include list: the whole project is in scope.
    assert "elsewhere/e.py" in cast(list[str], gate.typing_files(["scripts/a.py"], names, ()))


def test_gate_typing_does_not_run_when_the_change_touches_nothing_basedpyright_reads() -> None:
    assert gate.typing_files(["README.md", "governance/x.yaml"], {"scripts/a.py": None}, ()) == []


def test_gate_typing_include_is_read_as_plain_paths_or_the_whole_project_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert gate.typing_include() == ()
    (tmp_path / "pyproject.toml").write_text('[tool.basedpyright]\ninclude = ["scripts", "infra"]\n')
    assert gate.typing_include() == ("scripts", "infra")
    (tmp_path / "pyproject.toml").write_text('[tool.basedpyright]\ninclude = ["src/**/x"]\n')
    assert gate.typing_include() is None
    (tmp_path / "pyproject.toml").write_text('[tool.basedpyright]\ninclude = ["scripts"]\n')
    (tmp_path / "pyrightconfig.json").write_text("{}")
    assert gate.typing_include() is None


def test_unnamed_ci_step_must_match_exactly_once_and_never_match_a_renamed_step() -> None:
    text = "on: pull_request\njobs:\n  test:\n    steps:\n      - run: ruff check .\n"
    assert gate.ci_step("ci.yml", text, "ruff check .") == "ruff check ."
    for changed in (
        text.replace("ruff check .", "ruff check src"),
        text + "      - run: ruff check .\n",
        text.replace("- run:", "- name: Renamed\n        run:"),
    ):
        with pytest.raises(gate.GateCouldNotRun, match="not exactly one scripted step"):
            gate.ci_step("ci.yml", changed, "ruff check .")


TYPING_GUARD_ACTION = """\
inputs:
  base:
    description: The commit the change is graded against.
    required: false
    default: ""
runs:
  using: composite
  steps:
    - name: Type check (basedpyright strict, baseline may only shrink)
      shell: bash
      env:
        BASE_SHA: ${{ inputs.base }}
        EVENT_NAME: ${{ github.event_name }}
      run: |
        set -euo pipefail
        basedpyright --baselinemode=discard --baselinefile .basedpyright/baseline.json
        if [ -n "$BASE_SHA" ]; then
          git diff --name-only -z --diff-filter=AMR "$BASE_SHA" HEAD -- '*.py' ':!**/tests/**' > "$paths"
          changed=()
          while IFS= read -r -d '' path; do changed+=("$path"); done < "$paths"
          if [ "${#changed[@]}" -gt 0 ]; then
            ruff check --select ANN --ignore ANN401 -- "${changed[@]}"
          fi
        fi
"""


TYPING_GUARD = ".github/actions/typing-guard/action.yml"


TYPING_GUARD_NAME = "Type check (basedpyright strict, baseline may only shrink)"


TYPING_GUARD_CALLER = (
    f"on:\n  merge_group:\njobs:\n  ci:\n    steps:\n      - name: {TYPING_GUARD_NAME}\n"
    "        uses: ./.github/actions/typing-guard\n"
    "        with:\n          base: ${{ github.event.merge_group.base_sha }}\n"
)


def test_ci_step_moved_into_a_local_composite_action_is_read_from_the_action() -> None:
    name, files = TYPING_GUARD_NAME, {TYPING_GUARD: TYPING_GUARD_ACTION}
    lint, pathspecs, typing = gate.ci_commands(
        gate.ci_step("ci.yml", TYPING_GUARD_CALLER, name, files.get), name
    )
    assert lint == [["ruff", "check", "--select", "ANN", "--ignore", "ANN401", "--", "${changed[@]}"]]
    assert pathspecs == ["*.py", ":!**/tests/**"] and typing

    # Each binding keeps its meaning: BASE_SHA is read as the gate's base commit, so
    # only a context that carries a base commit is accepted under that name. The PR base reads the same
    # script as the merge-group base; the event name, a branch name or any other context bound to
    # BASE_SHA refuses, and so does the base commit bound to EVENT_NAME.
    def caller(context: str, events: str = "merge_group") -> str:
        return TYPING_GUARD_CALLER.replace("github.event.merge_group.base_sha", context).replace(
            "on:\n  merge_group:\n", f"on: [{events}, push, schedule]\n"
        )

    assert gate.ci_step(
        "ci.yml", caller("github.event.pull_request.base.sha", "pull_request"), name, files.get
    ) == gate.ci_step("ci.yml", TYPING_GUARD_CALLER, name, files.get)
    for context, match in (
        ("github.event_name", "env 'BASE_SHA': binds github.event_name, which is not what the gate supplies"),
        ("github.base_ref", r"binds github\.base_ref, which is not what the gate supplies"),
    ):
        with pytest.raises(gate.GateCouldNotRun, match=match):
            gate.ci_step("ci.yml", caller(context), name, files.get)
    swapped = {TYPING_GUARD: TYPING_GUARD_ACTION.replace("${{ github.event_name }}", "${{ inputs.base }}")}
    with pytest.raises(
        gate.GateCouldNotRun,
        match=r"env 'EVENT_NAME': binds github\.event\.merge_group\.base_sha",
    ):
        gate.ci_step("ci.yml", TYPING_GUARD_CALLER, name, swapped.get)
    renamed = {TYPING_GUARD: TYPING_GUARD_ACTION.replace("EVENT_NAME:", "OTHER:")}
    with pytest.raises(
        gate.GateCouldNotRun,
        match=r"env 'OTHER': binds github\.event_name",
    ):
        gate.ci_step("ci.yml", TYPING_GUARD_CALLER, name, renamed.get)
    unbound = TYPING_GUARD_CALLER.split("        with:")[0]
    with pytest.raises(gate.GateCouldNotRun, match=r"inputs\.base is not an input the caller binds exactly"):
        gate.ci_step("ci.yml", unbound, name, files.get)
    for other in ("steps.base.outputs.sha", "secrets.BASE"):
        with pytest.raises(
            gate.GateCouldNotRun,
            match=r"not a context the gate stands in for|not an input the caller binds exactly",
        ):
            gate.ci_step(
                "ci.yml",
                TYPING_GUARD_CALLER.replace("github.event.merge_group.base_sha", other),
                name,
                files.get,
            )


def test_a_gate_binding_must_be_defined_on_every_event_that_triggers_the_workflow() -> None:
    name, files = TYPING_GUARD_NAME, {TYPING_GUARD: TYPING_GUARD_ACTION}
    pr_base, mq_base = "github.event.pull_request.base.sha", "github.event.merge_group.base_sha"

    def caller(context: str, on: str) -> str:
        return TYPING_GUARD_CALLER.replace(mq_base, context).replace("on:\n  merge_group:\n", on)

    def refuses(text: str, match: str, read: dict[str, str] = files) -> None:
        with pytest.raises(gate.GateCouldNotRun, match=match):
            gate.ci_step("ci.yml", text, name, read.get)

    for context, on, missing in (
        (mq_base, "on: pull_request\n", "pull_request"),
        (mq_base, "on:\n  pull_request_target:\n", "pull_request_target"),
        (pr_base, "on: [merge_group]\n", "merge_group"),
        (pr_base, "on:\n  pull_request:\n  merge_group:\n", "merge_group"),
        (mq_base, "on: [pull_request, merge_group]\n", "pull_request"),
    ):
        refuses(caller(context, on), f"binds {context}, which Actions leaves empty on {missing}")
    # Both events defined, or extra non-proposed-diff events: accepted.
    for context, on in (
        (pr_base, "on: [pull_request, pull_request_target, push]\n"),
        (mq_base, "on:\n  merge_group:\n  schedule:\n    - cron: '0 0 * * *'\n"),
    ):
        assert gate.ci_step("ci.yml", caller(context, on), name, files.get)
    # A workflow no proposed-diff event triggers, or whose `on:` cannot be read, never grades a draft.
    refuses(caller(mq_base, "on: [push, schedule]\n"), "no proposed-diff event")
    refuses(caller(mq_base, ""), "its `on:` is not a set of event names")
    refuses(caller(mq_base, "on: [1]\n"), "its `on:` is not a set of event names")
    # A scripted step: the nearest `env` (step, then job, then workflow) binds what the script reads.
    script = "        run: git diff --name-only --diff-filter=AMR \"$BASE_SHA\" HEAD -- '*.py'\n"

    def scripted(on: str, step_env: str = "", job_env: str = "", workflow_env: str = "") -> str:
        return (
            f"{on}{workflow_env}jobs:\n  ci:\n{job_env}    steps:\n      - name: {name}\n{step_env}{script}"
        )

    def env(indent: int, context: str) -> str:
        return f"{' ' * indent}env:\n{' ' * (indent + 2)}BASE_SHA: ${{{{ {context} }}}}\n"

    for where in (
        {"step_env": env(8, mq_base)},
        {"job_env": env(4, mq_base)},
        {"workflow_env": env(0, mq_base)},
    ):
        assert gate.ci_step("ci.yml", scripted("on: merge_group\n", **where), name) == script.split("run: ")[
            1
        ].rstrip("\n")
        refuses(scripted("on: pull_request\n", **where), "leaves empty on pull_request", {})
    # The innermost binding wins, as in Actions: a wrong step binding is not rescued by the job's.
    refuses(
        scripted("on: merge_group\n", step_env=env(8, pr_base), job_env=env(4, mq_base)),
        "leaves empty on merge_group",
        {},
    )
    refuses(scripted("on: merge_group\n"), "env 'BASE_SHA': None is not one whole expression", {})
    # A composite child that reads a gate value it does not bind resolves it from the job/workflow env.
    unbound_child = {TYPING_GUARD: TYPING_GUARD_ACTION.replace("        BASE_SHA: ${{ inputs.base }}\n", "")}
    refuses(TYPING_GUARD_CALLER, "env 'BASE_SHA': None is not one whole expression", unbound_child)
    job_bound = TYPING_GUARD_CALLER.replace("  ci:\n", "  ci:\n" + env(4, pr_base))
    refuses(job_bound, "leaves empty on merge_group", unbound_child)
    assert gate.ci_step(
        "ci.yml", TYPING_GUARD_CALLER.replace("  ci:\n", "  ci:\n" + env(4, mq_base)), name, unbound_child.get
    )
    # Actions defines one; a missing event or a foreign alternative still refuses.
    either = f"{mq_base} || {pr_base}"
    for where in ({"step_env": env(8, either)}, {"job_env": env(4, either)}):
        assert gate.ci_step("ci.yml", scripted("on: [pull_request, merge_group]\n", **where), name)
    refuses(
        scripted("on: [pull_request, merge_group]\n", step_env=env(8, f"{mq_base} || {mq_base}")),
        "leaves empty on pull_request",
        {},
    )
    refuses(
        scripted("on: merge_group\n", step_env=env(8, f"{mq_base} || secrets.BASE")),
        r"binds secrets\.base",
        {},
    )
    refuses(
        scripted("on: merge_group\n", step_env=env(8, f"{mq_base} || github.event_name")),
        "binds github.event_name, which is not what the gate supplies",
        {},
    )
    assert gate.ci_step("ci.yml", caller(either, "on: [pull_request, merge_group]\n"), name, files.get)


def test_composite_resolution_refuses_any_child_it_cannot_read_exactly() -> None:
    name = TYPING_GUARD_NAME
    guard = "./.github/actions/typing-guard"

    def refuses(files: dict[str, str], match: str, caller: str = TYPING_GUARD_CALLER) -> None:
        with pytest.raises(gate.GateCouldNotRun, match=match):
            gate.ci_step("ci.yml", caller, name, files.get)

    def with_child(child: str) -> dict[str, str]:  # The guard plus one more child step.
        return {TYPING_GUARD: TYPING_GUARD_ACTION + child}

    # One recognized child plus one the resolver cannot read: the whole step refuses.
    refuses(with_child("    - name: Nested\n      uses: ./.github/actions/gone\n"), "'Nested'.*no action.yml")
    refuses(
        with_child("    - name: Nested\n      uses: ./.github/actions/node\n")
        | {".github/actions/node/action.yml": "runs:\n  using: node20\n  main: x.js\n"},
        "'Nested'.*not a composite action",
    )
    refuses(
        with_child("    - name: Remote\n      uses: actions/setup-python@v5\n"),
        "'Remote'.*not a local composite",
    )
    refuses(
        with_child(
            "    - name: Deep\n      uses: ./.github/actions/typing-guard\n"
            "      with:\n        base: ${{ inputs.base }}\n"
        ),
        "deeper than",
    )
    # Each attribute that changes what runs refuses, naming the child.
    for attribute, match in (
        ("if: always()", "carries if"),
        ("working-directory: sub", "carries working-directory"),
        ("shell: sh", "shell 'sh'"),
        ("with:\n        x: y", "neither a bash"),
    ):
        refuses(
            with_child(
                f"    - name: Extra\n      shell: bash\n      run: ruff check .\n      {attribute}\n".replace(
                    "shell: bash\n      run: ruff check .\n      shell: sh",
                    "run: ruff check .\n      shell: sh",
                )
            ),
            f"'Extra'.*{match}",
        )
    refuses(
        with_child(
            "    - name: Extra\n      shell: bash\n      env:\n        X: literal\n      run: ruff check .\n"
        ),
        "'Extra' env 'X'.*not one whole expression",
    )
    refuses(
        with_child(
            "    - name: Extra\n      shell: bash\n      env:\n"
            "        X: ${{ secrets.T }}\n      run: ruff check .\n"
        ),
        r"binds secrets\.t",
    )
    refuses(
        with_child(
            "    - name: Extra\n      shell: bash\n      env:\n"
            "        X: ${{ inputs.other }}\n      run: ruff check .\n"
        ),
        "inputs.other is not an input",
    )
    refuses(
        with_child("    - name: Extra\n      shell: bash\n      run: ruff check ${{ inputs.base }}\n"),
        "expression",
    )
    # The caller's `with` must bind declared inputs exactly.
    files = {TYPING_GUARD: TYPING_GUARD_ACTION}
    refuses(files, "passes undeclared inputs extra", TYPING_GUARD_CALLER + "          extra: x\n")
    refuses(
        files,
        "not one whole expression",
        TYPING_GUARD_CALLER.replace("${{ github.event.merge_group.base_sha }}", "main-${{ github.sha }}"),
    )
    refuses(
        {
            TYPING_GUARD: TYPING_GUARD_ACTION.replace('    default: ""\n', "").replace(
                "required: false", "required: true"
            )
        },
        "required input 'base'",
        TYPING_GUARD_CALLER.split("        with:")[0],
    )
    refuses(
        files,
        "uses ./.github/actions/typing-guard with env",
        TYPING_GUARD_CALLER.replace("        with:", "        env:\n          A: b\n        with:"),
    )
    refuses(files, "not a local composite", TYPING_GUARD_CALLER.replace(guard, "actions/setup-python@v5"))


SUITE_CALLER = """\
on: pull_request
jobs:
  ci:
    steps:
      - id: setup
        run: echo "python=/toolchain/python" >> "$GITHUB_OUTPUT"
      - id: guard
        name: Typing
        uses: ./.github/actions/typing
        with:
          Python: ${{ steps.setup.outputs.python }}
      - run: echo "${{ steps.guard.outputs.report }}"
"""

SUITE_ACTION = """\
inputs:
  python:
    required: true
runs:
  using: composite
  steps:
    - shell: bash
      env:
        SUITE_PYTHON: ${{ inputs.python }}
      run: basedpyright --pythonpath "$SUITE_PYTHON"
"""


def check_refusal(error: gate.GateCouldNotRun, code: str) -> None:
    result = GATE_DOCUMENT.validate_python(gate.no_verdict(error.step, str(error), error.reason_code))
    assert isinstance(result, GateNoVerdict)
    assert result.reason_code == code


@pytest.mark.parametrize(
    "expression",
    [
        "${{ inputs.python }}",
        "${{ inputs['python'] }}",
        "${{ InPuTs.Python }}",
        "${{ toJSON(inputs.python) }}",
        "${{ format('X {0} }}', inputs.Python) }}",
        "|\n      ${{\n      inputs.python\n      }}",
        "${{ toJSON(inputs) }}",
        "${{ inputs[env.INPUT_KEY] }}",
    ],
)
def test_ci_workflow_unreadable_when_step_output_input_escapes_through_composite_output(
    expression: str,
) -> None:
    action = SUITE_ACTION + f"outputs:\n  report:\n    value: {expression}\n"
    with pytest.raises(gate.GateCouldNotRun, match="output 'report'") as caught:
        gate.ci_step("ci.yml", SUITE_CALLER, "Typing", lambda _: action)
    check_refusal(caught.value, "ci_workflow_unreadable")


@pytest.mark.parametrize(
    "child",
    [
        "    - name: ${{ inputs.python }}\n      shell: bash\n      run: ruff check .\n",
        "    - shell: bash\n      env:\n        OTHER: ${{ inputs.python }}\n      run: ruff check .\n",
        "    - uses: ${{ inputs.python }}\n",
        "    - uses: ./.github/actions/nested\n      with:\n        python: ${{ inputs.python }}\n",
        "    - shell: bash\n      run: echo ${{ inputs.python }}\n",
    ],
)
def test_ci_workflow_unreadable_when_step_output_input_escapes_through_child(child: str) -> None:
    actions = {
        ".github/actions/typing/action.yml": SUITE_ACTION + child,
        ".github/actions/nested/action.yml": SUITE_ACTION,
    }
    with pytest.raises(gate.GateCouldNotRun) as caught:
        gate.ci_step("ci.yml", SUITE_CALLER, "Typing", actions.get)
    check_refusal(caught.value, "ci_workflow_unreadable")


@pytest.mark.parametrize(
    "script",
    [
        'ruff check "$SUITE_PYTHON"',
        'basedpyright --pythonpath "$SUITE_PYTHON" "$SUITE_PYTHON"',
        'basedpyright --pythonpath "$SUITE_PYTHON"/other',
        "basedpyright --pythonpath '$SUITE_PYTHON'",
        'basedpyright --verifytypes project # --pythonpath "$SUITE_PYTHON"',
        'basedpyright --pythonpath "$SUITE_PYTHON" && printenv SUITE_PYTHON',
    ],
)
def test_ci_workflow_unreadable_when_interpreter_is_used_outside_its_argument(script: str) -> None:
    action = SUITE_ACTION.replace('basedpyright --pythonpath "$SUITE_PYTHON"', script)
    with pytest.raises(gate.GateCouldNotRun, match="binding can affect another command") as caught:
        gate.ci_step("ci.yml", SUITE_CALLER, "Typing", lambda _: action)
    check_refusal(caught.value, "ci_workflow_unreadable")


def test_ci_workflow_unreadable_when_a_plain_step_uses_the_interpreter_as_a_launcher() -> None:
    workflow = """\
on: pull_request
jobs:
  ci:
    steps:
      - name: Typing
        env:
          SUITE_PYTHON: ${{ steps.setup.outputs.python }}
        run: |
          "$SUITE_PYTHON" -m ruff check .
          basedpyright --pythonpath /toolchain/python
"""
    with pytest.raises(gate.GateCouldNotRun, match="binding can affect another command") as caught:
        gate.ci_step("ci.yml", workflow, "Typing")
    check_refusal(caught.value, "ci_workflow_unreadable")


def test_ci_workflow_unreadable_when_opaque_input_has_no_gate_binding() -> None:
    action = SUITE_ACTION.replace("      env:\n        SUITE_PYTHON: ${{ inputs.python }}\n", "")
    with pytest.raises(gate.GateCouldNotRun, match="no gate-supplied binding") as caught:
        gate.ci_step("ci.yml", SUITE_CALLER, "Typing", lambda _: action)
    check_refusal(caught.value, "ci_workflow_unreadable")


def test_suite_python_binding_uses_gate_interpreter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The quoted phrase and embedded delimiter are data. The parser must reach the end of the call.
    action = (
        SUITE_ACTION
        + """\
outputs:
  report:
    value: ${{ format('it''s inputs.python }} {0}', steps.report.outputs.label) }}
"""
    )
    gate_runner = runner(tmp_path)
    commands: list[list[str]] = []

    def recorded(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[:2] == ["git", "show"]:
            files = {"base:ci.yml": SUITE_CALLER, "base:.github/actions/typing/action.yml": action}
            if argv[2] in files:
                return subprocess.CompletedProcess(argv, 0, files[argv[2]], "")
            return subprocess.CompletedProcess(argv, 1, "", "")
        commands.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def extracted(_base: str, into: Path) -> Path:
        into.mkdir()
        return into

    monkeypatch.setattr(gate.subprocess, "run", recorded)

    def scope(_base: str) -> None:
        return None

    monkeypatch.setattr(gate_runner, "typing_scope", scope)
    monkeypatch.setattr(gate, "extract", extracted)
    assert gate_runner.ci_red([{"workflow": "ci.yml", "step": "Typing"}], "base") is None
    typing = [argv for argv in commands if "--pythonpath" in argv]
    assert len(typing) == 2
    assert {argv[argv.index("--pythonpath") + 1] for argv in typing} == {str(gate_runner.tools / "python")}


@pytest.mark.parametrize(
    "workflow, message",
    [
        ("on: [pull_request", "malformed YAML"),
        ("on: pull_request\njobs: []", "jobs is not a mapping"),
        ("on: pull_request\njobs:\n  ci:\n    steps:\n      - name: Check\n        run: pytest", "neither"),
        (
            "on: pull_request\njobs:\n  ci:\n    steps:\n      - name: Check\n"
            "        run: |\n          ruff check \\\n            src\n",
            "could not parse shell arguments",
        ),
        (
            "on: pull_request\njobs:\n  ci:\n    steps:\n      - name: Check\n"
            "        env:\n          BASE_SHA: ${{ github.event.merge_group.base_sha }}\n"
            '        run: |\n          echo "$BASE_SHA"\n          ruff check .\n',
            "empty on pull_request",
        ),
    ],
)
def test_ci_workflow_unreadable_on_input_or_command_parser_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow: str,
    message: str,
) -> None:
    def read(_argv: list[str]) -> str:
        return workflow

    monkeypatch.setattr(gate, "command", read)
    with pytest.raises(gate.GateCouldNotRun, match=message) as caught:
        runner(tmp_path).ci_red([{"workflow": "ci.yml", "step": "Check"}], "base")
    check_refusal(caught.value, "ci_workflow_unreadable")


@pytest.mark.parametrize(
    "path", ["pyproject.toml", "sub/pyrightconfig.json", "stubs/__builtins__.pyi", "src/py.typed"]
)
def test_gate_typing_checks_the_whole_project_when_its_configuration_changes(path: str) -> None:
    assert gate.typing_files([path, "src/a.py"], {"src/a.py": frozenset()}, ()) is None


def test_typing_uses_a_larger_node_heap_only_for_typing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NODE_OPTIONS", "--max-old-space-size=256")
    show = [sys.executable, "-c", "import os; print(os.environ['NODE_OPTIONS'])"]
    gate_runner = runner(tmp_path)
    assert (
        gate_runner.checked(show, "typing").stdout.strip() == f"--max-old-space-size={gate.TYPING_HEAP_MIB}"
    )
    assert gate_runner.checked(show, "lint").stdout.strip() == "--max-old-space-size=256"


CI_WORKFLOW = """\
on: pull_request
jobs:
  test:
    steps:
      - name: Lint
        run: uv run --frozen ruff check --select F821 .
      - name: Type check
        env:
          BASE_REF: ${{ github.base_ref }}
        run: |
          set -euo pipefail
          git fetch --quiet origin "${BASE_REF}"
          pip install --quiet basedpyright==1.40.2 ruff==0.14.14
          basedpyright --baselinemode=auto --pythonpath "$(command -v python)"
          mapfile -t changed < <(git diff --name-only --diff-filter=AMR FETCH_HEAD HEAD -- '*.py')
          if [ "${#changed[@]}" -gt 0 ]; then
            ruff check --select ANN --ignore ANN401 "${changed[@]}"
          fi
"""


def test_a_clean_base_whose_basedpyright_writes_no_baseline_is_an_empty_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2026-12-11: basedpyright creates no baseline file when its run finds no errors, so every gate
    whose scoped base files were clean raised "basedpyright wrote no base baseline" (7 chain errors
    that day). Exit 0 with no file is an empty baseline; exit 1 with no file still could not run."""
    import json
    import subprocess
    import sys

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n")
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "base"]):
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.invalid",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=repo,
            check=True,
            capture_output=True,
        )
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    monkeypatch.chdir(repo)
    tools = tmp_path / "tools"
    tools.mkdir()

    def stand_in(code: int) -> None:
        (tools / "basedpyright").write_text(
            f"#!{sys.executable}\nimport sys\nsys.exit(0 if '--version' in sys.argv else {code})\n"
        )
        (tools / "basedpyright").chmod(0o755)

    gate_runner = runner(tmp_path)
    gate_runner.tools = tools
    stand_in(0)
    path = gate_runner.base_typing(base, ["a.py"])
    assert json.loads(path.read_text()) == {"files": {}}
    stand_in(1)
    gate_runner.cache = tmp_path / "cache2"
    with pytest.raises(gate.GateCouldNotRun, match="wrote no base baseline"):
        gate_runner.base_typing(base, ["a.py"])


def test_ci_commands_are_read_from_the_steps_own_script() -> None:
    lint, pathspecs, typing = gate.ci_commands(
        gate.ci_step("ci.yml", CI_WORKFLOW, "Type check"), "Type check"
    )
    assert lint == [["ruff", "check", "--select", "ANN", "--ignore", "ANN401", "${changed[@]}"]]
    assert pathspecs == ["*.py"] and typing
    assert gate.ci_commands("uv run --frozen ruff format --check\n", "Format") == (
        [["ruff", "format", "--check"]],
        [],
        False,
    )
    with pytest.raises(gate.GateCouldNotRun, match="cannot read"):
        gate.ci_commands("ruff check $(git ls-files '*.py')\n", "Lint")
    with pytest.raises(gate.GateCouldNotRun, match="neither ruff nor basedpyright"):
        gate.ci_commands("pip install ruff\npytest -q\n", "Tests")
    with pytest.raises(gate.GateCouldNotRun, match="no one changed-file list"):
        gate.ci_commands('ruff check "${changed[@]}"\n', "Lint")


def test_gate_python_version_mismatch_uses_the_repository_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[tool.basedpyright]\npythonVersion = "3.12"\n')

    def read(argv: list[str]) -> str:
        return (tmp_path / "pyproject.toml").read_text() if argv[0] == "git" else "3.11"

    monkeypatch.setattr(gate, "command", read)
    with pytest.raises(gate.GateCouldNotRun, match=r"expected Python 3\.12.*3\.11") as caught:
        gate.require_gate_python(tmp_path / "bin" / "python", "base")
    check_refusal(caught.value, "gate_python_version_mismatch")


@pytest.mark.parametrize("binding", ["github.base_ref", "github.event.merge_group.base_sha"])
@pytest.mark.parametrize("variable", ["BASE", "PR_BASE"])
def test_ci_workflow_unreadable_when_changed_files_use_another_base(binding: str, variable: str) -> None:
    workflow = (
        "on: pull_request\njobs:\n  ci:\n    steps:\n      - name: Check\n"
        f"        env:\n          {variable}: ${{{{ {binding} }}}}\n"
        f'        run: git diff --name-only "${variable}" HEAD\n'
    )
    with pytest.raises(gate.GateCouldNotRun) as caught:
        gate.ci_step("ci.yml", workflow, "Check")
    check_refusal(caught.value, "ci_workflow_unreadable")


@pytest.mark.parametrize(
    "settings",
    [
        "        shell: python\n",
        "        working-directory: src\n",
        "        continue-on-error: true\n",
    ],
)
def test_ci_workflow_unreadable_when_plain_step_changes_execution(settings: str) -> None:
    workflow = "on: pull_request\njobs:\n  ci:\n    steps:\n      - name: Check\n        run: ruff check .\n"
    with pytest.raises(gate.GateCouldNotRun) as caught:
        gate.ci_step("ci.yml", workflow + settings, "Check")
    check_refusal(caught.value, "ci_workflow_unreadable")


def test_ci_workflow_unreadable_when_fetch_head_has_no_trusted_fetch() -> None:
    workflow = CI_WORKFLOW.replace('git fetch --quiet origin "${BASE_REF}"\n', "")
    with pytest.raises(gate.GateCouldNotRun, match="FETCH_HEAD") as caught:
        gate.ci_step("ci.yml", workflow, "Type check")
    check_refusal(caught.value, "ci_workflow_unreadable")


def test_fetch_head_binding_uses_the_fetch_argument() -> None:
    workflow = CI_WORKFLOW.replace(
        "BASE_REF: ${{ github.base_ref }}",
        "BASE_REF: invalid-ref\n          BASE_SHA: ${{ github.event.pull_request.base.sha }}",
    ).replace(
        'git fetch --quiet origin "${BASE_REF}"',
        'if git fetch --quiet origin "${BASE_REF}"; then echo "$BASE_SHA"; fi',
    )
    with pytest.raises(gate.GateCouldNotRun, match="BASE_REF") as caught:
        gate.ci_step("ci.yml", workflow, "Type check")
    check_refusal(caught.value, "ci_workflow_unreadable")


def test_partial_event_base_ref_requires_a_guard_around_fetch_and_reads() -> None:
    workflow = CI_WORKFLOW.replace("on: pull_request", "on: [pull_request, merge_group]")
    with pytest.raises(gate.GateCouldNotRun, match="empty on merge_group") as caught:
        gate.ci_step("ci.yml", workflow, "Type check")
    check_refusal(caught.value, "ci_workflow_unreadable")

    start = workflow.index('          git fetch')
    end = workflow.index("          if [", start)
    body = workflow[start:end]
    guarded = (
        workflow[:start]
        + '          if [ -n "${BASE_REF}" ]; then\n'
        + "".join(f"  {line}" for line in body.splitlines(keepends=True))
        + "          fi\n"
        + workflow[end:]
    )
    assert gate.ci_step("ci.yml", guarded, "Type check")


def test_local_base_fallback_needs_no_actions_binding() -> None:
    workflow = """\
on: pull_request
jobs:
  ci:
    steps:
      - name: Check
        env:
          BASE_SHA: ${{ github.event.pull_request.base.sha }}
        run: |
          export BASE_SHA="${PR_BASE:-$BASE_SHA}"
          mapfile -t changed < <(git diff --name-only --diff-filter=AMR "$BASE_SHA" HEAD -- '*.py')
          ruff check "${changed[@]}"
"""
    script = gate.ci_step("ci.yml", workflow, "Check")
    assert gate.ci_commands(script, "Check")[1] == ["*.py"]
