"""Policy rules and legacy config feed the same deterministic pairing path."""
import io
import json
import subprocess
import sys
from argparse import Namespace
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from praxis import records
from praxis.adapters import main as adapter_main
from praxis.models import table
from praxis.records import COMPLEXITIES, VISIBILITIES, StepFailure
from praxis.run import CommandAdapters, runner, select
from praxis.work_policy import load


@pytest.fixture
def config() -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {
        "first": {"family": "one", "draft": ["low", "mid"], "visibility": ["public"],
                  "decline": ["restricted"]},
        "second": {"family": "two", "draft": list(COMPLEXITIES),
                   "visibility": list(VISIBILITIES)},
        "third": {"family": "one", "draft": [], "visibility": list(VISIBILITIES)},
    }
    return {"models": {name: {"transport": "cli", "meter": "pace", "draft_argv": ["draft"],
                              "review_argv": ["review"], **row} for name, row in rows.items()},
            "draft": ["first", "second"], "review": ["third", "second", "first"]}


def policy_config(config: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(config)
    result["work_policy"] = {
        "lanes": [{"lane": name, **{k: v for k, v in row.items()
                                    if k in ("draft", "visibility", "decline")}}
                  for name, row in config["models"].items()],
        "draft": list(config["draft"]), "review": list(config["review"]),
    }
    return result


def test_malformed_work_policy_names_the_field_that_failed(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    supplied["work_policy"]["lanes"][1]["transport"] = "cli"
    with pytest.raises(ValueError, match=r"malformed work policy: lanes\[1\]\.transport: Extra inputs"):
        load(supplied)


def test_policy_metadata_names_an_unknown_lane(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    supplied["work_policy"]["metadata"] = [{"model": "missing", "complexity": "low", "visibility": "public"}]
    with pytest.raises(ValueError, match="policy metadata names an unknown lane"):
        load(supplied)


def test_policy_metadata_needs_an_aware_ruling_time(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    supplied["work_policy"]["metadata"] = [{"model": "first", "complexity": "low", "visibility": "public",
                                            "ruled_at": "2026-01-02"}]
    with pytest.raises(ValueError, match=r"metadata\[0\]\.ruled_at: needs an aware ISO time"):
        load(supplied)


def test_policy_absent_leaves_config_path_unchanged(config: dict[str, Any]) -> None:
    assert load(config) is config


def test_policy_present_owns_rules_but_preserves_execution_settings(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    # Rules may live solely in policy; adapters must receive the resolved table too.
    for row in supplied["models"].values():
        for field in ("draft", "visibility", "decline"):
            row.pop(field, None)
    before = deepcopy(supplied)
    assert load(supplied)["models"] == table(config["models"])
    assert supplied == before


@pytest.mark.parametrize("bad", [None, {}, [], {"lanes": []}])
def test_malformed_policy_refuses_whole_table(config: dict[str, Any], bad: object) -> None:
    with pytest.raises(ValueError, match="malformed work policy"):
        load({**config, "work_policy": bad})


_BAD_LANE_CHANGES: list[dict[str, Any]] = [
    {"visibility": []}, {"draft": ["unknown"]}, {"decline": [{}]}, {"unexpected": True},
]


@pytest.mark.parametrize("change", _BAD_LANE_CHANGES)
def test_malformed_lane_refuses_whole_table(config: dict[str, Any], change: dict[str, Any]) -> None:
    supplied = policy_config(config)
    supplied["work_policy"]["lanes"][-1].update(change)
    with pytest.raises(ValueError, match="malformed work policy"):
        load(supplied)


def test_work_policy_lane_has_no_config_row(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    del supplied["models"]["third"]
    with pytest.raises(ValueError, match="work policy lane has no config row"):
        load(supplied)


def test_duplicate_work_policy_lane(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    supplied["work_policy"]["lanes"].append(supplied["work_policy"]["lanes"][0])
    with pytest.raises(ValueError, match="duplicate work policy lane"):
        load(supplied)


def test_work_policy_order_names_an_unknown_lane(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    supplied["work_policy"]["review"].append("missing")
    with pytest.raises(ValueError, match="work policy order names an unknown lane"):
        load(supplied)


def test_config_row_without_policy_row_is_not_run(
    config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    supplied = policy_config(config)
    supplied["models"]["unused"] = deepcopy(config["models"]["first"])
    supplied.update(draft=["unused"], review=["unused"], agent_lanes=["unused"],
                    draft_until={"order": ["unused"], "until": "2999-01-01T00:00:00+00:00"},
                    command_timeout_seconds=1, lease_seconds=64, native={}, dsn_env="TEST_DSN",
                    sweep_day={"timezone_name": "UTC", "start_hour": 0})
    monkeypatch.setenv("TEST_DSN", "unused")

    def _stub_ledger(*_args: object, **_kwargs: object) -> object:
        return object()

    monkeypatch.setattr("praxis.run.Ledger", _stub_ledger)
    args = Namespace(config=tmp_path / "config.json", lane=None, canary=None, item=None)
    run = runner(supplied, args)
    assert "unused" not in run.models
    assert run.drafters == config["draft"]
    assert run.reviewers == config["review"]
    assert not run.agents
    args.lane = "unused"
    with pytest.raises(ValueError, match="drafting lane is not enabled"):
        runner(supplied, args)


def test_native_adapter_receives_policy_table(
    config: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    supplied = policy_config(config)
    supplied.update(native={}, command_timeout_seconds=1)
    supplied["models"]["first"]["draft"] = []
    path = tmp_path / "config.json"
    path.write_text(json.dumps(supplied))
    received: list[dict[str, dict[str, Any]]] = []

    class Adapter:
        def __init__(self, config: dict[str, Any]) -> None:
            received.append(config["models"])

        def invoke(self, step: str, data: dict[str, Any]) -> dict[str, Any]:
            assert step == "budget" and data == {}
            return {}

    monkeypatch.setattr("praxis.adapters.GitAdapters", Adapter)
    monkeypatch.setattr(sys, "argv", ["adapter", "--config", str(path), "budget"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    assert adapter_main() == 0
    assert received == [table(config["models"])]
    assert json.loads(capsys.readouterr().out) == {}


@pytest.mark.parametrize(("refuse_policy", "expected"), [
    (False, "KeyError: 'lane'"),
    (True, "ValueError: malformed work policy: work policy order names an unknown lane"),
])
def test_work_policy_child_exception_is_a_step_failure(
    config: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    refuse_policy: bool, expected: str,
) -> None:
    supplied = policy_config(config)
    supplied.update(native={"timeout_seconds": 10}, command_timeout_seconds=10, lease_seconds=100,
                    dsn_env="TEST_DSN",
                    sweep_day={"timezone_name": "UTC", "start_hour": 0})
    monkeypatch.setenv("TEST_DSN", "postgres://unused-lazy")
    path = tmp_path / "config.json"
    run = runner(supplied, Namespace(config=path, lane=None, canary=None, item=None))
    assert isinstance(run.adapters, CommandAdapters)
    if refuse_policy:
        # The child reads its own config. A refusal there must cross the same boundary as invoke().
        supplied["work_policy"]["review"].append("missing")
    path.write_text(json.dumps(supplied))

    child = subprocess.run(run.adapters.commands["budget"], input="{}", capture_output=True, text=True)
    assert child.returncode == 1
    assert StepFailure.model_validate_json(child.stdout) == StepFailure(failure=expected)


def test_select_equivalence_for_all_refusals_complexities_and_visibilities(config: dict[str, Any]) -> None:
    legacy, policy = table(config["models"]), load(policy_config(config))
    stop_values: tuple[str | None, ...] = (None, "stopped", "unknown")
    for stops in product(stop_values, repeat=len(legacy)):
        refusals: dict[str, str | None] = dict(zip(legacy, stops, strict=True))
        for complexity, visibility, waived in product(COMPLEXITIES, VISIBILITIES, (False, True)):
            results: list[list[tuple[str, list[str]]]] = []
            for source, models in ((config, legacy), (policy, policy["models"])):
                drafters = [n for n in source["draft"] if complexity in models[n]["draft"]
                            and visibility in models[n]["visibility"]]
                reviewers = [n for n in source["review"] if visibility in models[n]["visibility"]]
                results.append(select(drafters, reviewers, refusals, models, waived))
            assert results[0] == results[1]


def test_policy_metadata_preserves_cell_annotations_without_changing_pairing(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    supplied["work_policy"]["metadata"] = [{
        "model": "first", "complexity": "low", "visibility": "public",
        "ruling": "example approval", "ruled_at": "2026-01-02T00:00:00Z",
        "validator_flag": "example warning"}]
    assert load(supplied)["models"] == load(policy_config(config))["models"]


@pytest.mark.parametrize("change", [
    {"model": "missing"}, {"complexity": "unknown"}, {"visibility": "unknown"},
    {"ruled_at": "2026-01-02"}, {"ruled_at": "invalid"}, {"ruling": 1},
    {"validator_flag": False}, {"unexpected": "ignored"},
])
def test_malformed_policy_metadata_refuses_whole_table(
    config: dict[str, Any], change: dict[str, Any],
) -> None:
    supplied = policy_config(config)
    supplied["work_policy"]["metadata"] = [{
        "model": "first", "complexity": "low", "visibility": "public", **change}]
    with pytest.raises(ValueError):
        load(supplied)


def test_duplicate_policy_metadata_cell_refuses_whole_table(config: dict[str, Any]) -> None:
    supplied = policy_config(config)
    cell = {"model": "first", "complexity": "low", "visibility": "public"}
    supplied["work_policy"]["metadata"] = [cell, {**cell, "ruling": "different"}]
    with pytest.raises(ValueError, match="duplicate policy metadata cell"):
        load(supplied)


def test_the_model_table_accepts_a_tuple_of_decline_marks(config: dict[str, Any]) -> None:
    """Main's Python entry point accepted any sequence of marks for `decline`."""
    config["models"]["first"]["decline"] = ("restricted", "red_line")
    assert tuple(table(config["models"])["first"]["decline"]) == ("restricted", "red_line")


@pytest.mark.parametrize("entry", ["load", "runner", "native adapter"])
def test_each_lane_scope_check_runs_once_on_each_entry_point(
    entry: str, config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The policy validates each lane's scope once; `load`'s model table travels to the runner and
    the native adapter, which reuse it rather than validating it again."""
    checked: list[object] = []
    distinct = records._distinct  # pyright: ignore[reportPrivateUsage]

    def spy(values: Any) -> Any:
        checked.append(values)
        return distinct(values)
    monkeypatch.setattr(records, "_distinct", spy)
    supplied = policy_config(config)
    supplied.update(command_timeout_seconds=1, lease_seconds=64, native={"timeout_seconds": 5},
                    dsn_env="TEST_DSN", sweep_day={"timezone_name": "UTC", "start_hour": 0})
    if entry == "load":
        load(supplied)
    elif entry == "runner":
        monkeypatch.setenv("TEST_DSN", "unused")

        def _stub_ledger(*_args: object, **_kwargs: object) -> object:
            return object()
        monkeypatch.setattr("praxis.run.Ledger", _stub_ledger)
        runner(supplied, Namespace(config=tmp_path / "config.json", lane=None, canary=None, item=None))
    else:
        path = tmp_path / "config.json"
        path.write_text(json.dumps(supplied))

        def _invoke(_self: object, _step: str, _data: object) -> dict[str, Any]:
            return {}
        monkeypatch.setattr("praxis.adapters.GitAdapters.invoke", _invoke)
        monkeypatch.setattr(sys, "argv", ["adapter", "--config", str(path), "budget"])
        monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
        assert adapter_main() == 0
        assert json.loads(capsys.readouterr().out) == {}
    lanes = supplied["work_policy"]["lanes"]
    # Each lane's draft, visibility and any decline, and the two orders: once each.
    assert len(checked) == sum(2 + ("decline" in lane) for lane in lanes) + 2
