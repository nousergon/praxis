"""Type guards for decoded JSON, YAML and API values: one definition for every module."""

from typing import Any, TypeGuard


def is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())
