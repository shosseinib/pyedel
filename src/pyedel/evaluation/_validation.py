"""Runtime type validation for evaluation contracts."""


def is_of_type(
    value: object,
    expected: type[object] | tuple[type[object], ...],
) -> bool:
    """Preserve runtime type checks without narrowing the static contract."""
    return isinstance(value, expected)
