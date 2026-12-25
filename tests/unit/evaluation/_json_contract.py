"""Runtime narrowing for JSON evidence read by evaluation integrity tests."""

from collections.abc import Mapping
from typing import cast


def json_mapping(value: object) -> dict[str, object]:
    """Validate string keys at the JSON object boundary."""
    assert isinstance(value, dict)
    entries = cast(Mapping[object, object], value)
    assert all(isinstance(key, str) for key in entries)
    return {key: item for key, item in entries.items() if isinstance(key, str)}


def json_number(value: object) -> float:
    assert isinstance(value, (int, float))
    return float(value)


def json_integer(value: object) -> int:
    assert isinstance(value, int)
    return value
