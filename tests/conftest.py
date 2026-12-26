"""Give each parallel worker its own database, and require a collected regression for every ledger reason
code in a full suite run."""
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any, get_args

import psycopg2
import pytest
from _pytest.skipping import evaluate_skip_marks, evaluate_xfail_marks

from praxis import metrics
from praxis.reasons import ReasonCode

REASON_TESTS = pytest.StashKey[dict[str, set[str]]]()


def pytest_configure(config: pytest.Config) -> None:
    """Tests drop the praxis schema, so pytest-xdist's workers cannot share PRAXIS_TEST_DSN's database."""
    worker, dsn = os.environ.get("PYTEST_XDIST_WORKER"), os.environ.get("PRAXIS_TEST_DSN")
    if not (worker and dsn):
        return
    name = f"{psycopg2.extensions.parse_dsn(dsn)['dbname']}_{worker}"
    conn = psycopg2.connect(dsn)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f'DROP DATABASE IF EXISTS "{name}"')
        cur.execute(f'CREATE DATABASE "{name}"')
    conn.close()
    os.environ["PRAXIS_TEST_DSN"] = psycopg2.extensions.make_dsn(dsn, dbname=name)


@pytest.fixture(autouse=True)
def fresh_schema() -> None:
    """Each test's ledger is a new schema, so the metrics columns' once-per-process install runs again
    wherever a page is sent (`metrics.hold`), not only in the measurement pass's tests."""
    metrics._INSTALLED.clear()  # pyright: ignore[reportPrivateUsage]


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
    session.config.stash[REASON_TESTS] = candidates


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report = yield
    if report.skipped and REASON_TESTS in item.config.stash:
        candidates = item.config.stash[REASON_TESTS]
        for mark in item.iter_markers("reason"):
            candidates[mark.args[0]].discard(item.nodeid)
    return report


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any, error: object) -> None:
    """A worker sees only the skips of the tests it ran, so what is left is what every worker left."""
    stash = node.config.stash
    for code, nodes in getattr(node, "workeroutput", {}).get("reason_tests", {}).items():
        candidates = stash.setdefault(REASON_TESTS, {})
        candidates[code] = candidates.get(code, set(nodes)) & set(nodes)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    output: dict[str, object] | None = getattr(session.config, "workeroutput", None)
    if output is not None:  # a parallel worker: the controller judges
        if REASON_TESTS in session.config.stash:
            output["reason_tests"] = {c: sorted(n) for c, n in session.config.stash[REASON_TESTS].items()}
        return
    if exitstatus == pytest.ExitCode.OK and REASON_TESTS in session.config.stash:
        missing = sorted(code for code, nodes in session.config.stash[REASON_TESTS].items() if not nodes)
        if missing:
            pytest.exit("Ledger reason codes whose regression tests all skipped: " + ", ".join(missing),
                        returncode=int(pytest.ExitCode.TESTS_FAILED))
