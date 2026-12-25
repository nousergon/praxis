"""Regressions for the records of the landing gate's runs."""
from __future__ import annotations

import json
from pathlib import Path

from praxis import sandbox
from praxis.sandbox import Outcome, RunRecord

DIGEST = "0123456789abcdef" * 4
def test_spool_preserves_exact_wire_keys_and_unknown_counts(tmp_path: Path) -> None:
    out = Outcome(
        code=1, result={"failing": ["test_x.py::test_y"], "tests_collected": 3, "tests_passed": True,
                        "covered_branches": 1, "branches": 2},
        input_digest=DIGEST, image_id="sha256:built", seconds=12.5, engine="podman",
    )
    record = sandbox.row(
        out, repo="example", sha="a", base="b", environment="gate", observed_at="2026-01-01T00:00:00Z",
        run_id="known-id",
    )
    path = sandbox.spool(record, tmp_path)
    expected = {
        "run_id": "known-id", "observed_at": "2026-01-01T00:00:00Z", "repo": "example",
        "commit_sha": "a", "base_sha": "b", "environment": "gate", "image_input_digest": DIGEST,
        "image_id": "sha256:built", "engine": "podman", "verdict": "red", "seconds": 12.5,
        "failing": ["test_x.py::test_y"], "harness": "", "queue_seconds": None, "placement": "",
        "tests_collected": 3, "tests_passed": None, "covered_statements": None, "statements": None,
        "covered_branches": 1, "branches": 2,
    }
    assert path.name == "known-id.json"
    assert path.read_text() == json.dumps(expected, sort_keys=True) + "\n"
    assert list(tmp_path.iterdir()) == [path]
    ordinary = tmp_path / "ordinary"
    ordinary.write_text("use the process umask")
    assert path.stat().st_mode == ordinary.stat().st_mode
    older = {key: value for key, value in expected.items() if key not in ("placement", "tests_collected")}
    restored = RunRecord.model_validate(older)
    assert restored.placement == "" and restored.tests_collected is None
    assert restored.model_dump(exclude_unset=True) == older
