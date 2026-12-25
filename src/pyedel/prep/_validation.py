"""Runtime field validation for preparation contracts with untyped callers."""

from __future__ import annotations


def require_type(
    value: object,
    expected: type[object] | tuple[type[object], ...],
    message: str,
) -> None:
    """Preserve the contract's isinstance categories and exact failure message."""
    if not isinstance(value, expected):
        raise ValueError(message)
