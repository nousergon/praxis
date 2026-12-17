"""Require a collected regression for every ledger reason code in a full suite run."""
from collections.abc import Generator
from pathlib import Path
from typing import get_args

import pytest
from _pytest.skipping import evaluate_skip_marks, evaluate_xfail_marks

from praxis.ledger import ReasonCode

REASON_TESTS = pytest.StashKey[dict[str, set[str]]]()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session: pytest.Session, items: list[pytest.Item]) -> None:
    codes: set[str] = set(get_args(ReasonCode))
    candidates: dict[str, set[str]] = {code: set() for code in codes}
    for item in items:
        for mark in item.iter_markers("reason"):
            if (len(mark.args) != 1 or mark.kwargs
                    or not isinstance(mark.args[0], str) or mark.args[0] not in codes):
                raise pytest.UsageError(f"{item.nodeid}: use @pytest.mark.reason with one valid ReasonCode")
            # Use pytest's evaluation of inherited and parametrized skip conditions.
            xfail = evaluate_xfail_marks(item)
            if evaluate_skip_marks(item) is None and (xfail is None or xfail.run):
                candidates[mark.args[0]].add(item.nodeid)

    # The full suite must cover every code. Let explicit file/node selections run on their own.
    selected = {Path(arg).resolve() for arg in session.config.args}
    if session.path not in selected and (session.path / "tests") not in selected:
        return
    missing = sorted(code for code, nodes in candidates.items() if not nodes)
    if missing:
        raise pytest.UsageError(
            "Ledger reason codes without a collected, non-skipped test: " + ", ".join(missing)
        )
    session.stash[REASON_TESTS] = candidates


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.skipped and REASON_TESTS in item.session.stash:
        candidates = item.session.stash[REASON_TESTS]
        for mark in item.iter_markers("reason"):
            candidates[mark.args[0]].discard(item.nodeid)
    return report


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if exitstatus == pytest.ExitCode.OK and REASON_TESTS in session.stash:
        missing = sorted(code for code, nodes in session.stash[REASON_TESTS].items() if not nodes)
        if missing:
            pytest.exit("Ledger reason codes whose regression tests all skipped: " + ", ".join(missing),
                        returncode=int(pytest.ExitCode.TESTS_FAILED))
