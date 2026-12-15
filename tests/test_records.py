"""Typed records: the published schemas are generated from them, and each refusal names its field."""
import re
from dataclasses import replace
from importlib.resources import files
from typing import Any

import pytest

from praxis.records import ISSUE, SCHEMAS, WORK_POLICY, Issue, schema, validated

HEAD = "a" * 40


def item(**changes: Any) -> Issue:
    return replace(Issue("example/project", 1, ["src/example.py"], ["pytest"], ["Works"], "public", "low"),
                   **changes)


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_published_schema_is_generated_from_its_record(name: str) -> None:
    """The alarm for a hand-edited or stale schema: regenerate with `python -m praxis.records`."""
    assert files("praxis").joinpath(name).read_text() == schema(SCHEMAS[name])


def test_a_valid_item_and_policy_pass() -> None:
    item(adopt={"pull": 1, "branch": "work/x", "head": HEAD, "author_family": "one"}).validate()
    policy = {"lanes": [{"lane": "a", "draft": ["low"], "visibility": ["public"]}],
              "draft": ["a"], "review": ["a"]}
    assert validated(WORK_POLICY, policy) == policy


@pytest.mark.parametrize(("changes", "reason"), [
    ({"checks": []}, "checks: List should have at least 1 item"),
    ({"acceptance": [" "]}, "acceptance[0]: String should match pattern"),
    ({"files": ["../x.py"]}, "files[0]: files must be repository-relative"),
    ({"files": ["/x.py"]}, "files[0]: files must be repository-relative"),
    ({"issue": 0}, "issue: Input should be greater than or equal to 1"),
    ({"priority": True}, "priority: Input should be a valid integer"),
    ({"visibility": "secret"}, "visibility: Input should be 'public' or 'private'"),
    ({"repo": "a/b/c"}, "repo: String should match pattern"),
    ({"repo": "tracker"}, "short tracker keys require target_repo"),
    ({"repo": "tracker", "target_repo": "owner"}, "target_repo: String should match pattern"),
    ({"marks": ("Red Line",)}, "marks[0]: String should match pattern"),
    ({"marks": ("red_line", "red_line")}, "marks: marks must be distinct lowercase names"),
    ({"adopt": {"pull": 2, "branch": "b", "head": HEAD, "author_family": "one"}},
     "adoption requires the item's pull number, branch, exact head and author family"),
    ({"adopt": {"pull": 1, "branch": "b", "head": "short", "author_family": "one"}},
     "adopt.head: String should match pattern"),
    ({"adopt": {"pull": 1, "branch": "b", "head": HEAD, "author_family": "one", "note": "x"}},
     "adopt.note: Extra inputs are not permitted"),
])
def test_invalid_item_names_its_field(changes: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValueError, match="^" + re.escape(reason)):
        item(**changes).validate()


def test_refusal_never_echoes_the_input_value() -> None:
    with pytest.raises(ValueError) as refused:
        item(checks=[], acceptance=[" private detail "], priority="private detail").validate()  # pyright: ignore[reportArgumentType]
    assert "private detail" not in str(refused.value)


def test_construction_never_refuses_so_one_bad_item_never_stops_a_batch() -> None:
    bad = item(checks=[])
    with pytest.raises(ValueError, match="checks"):
        validated(ISSUE, bad.specification())
