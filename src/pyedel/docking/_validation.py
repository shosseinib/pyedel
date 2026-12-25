"""Runtime type checks at docking's annotated but unenforced input boundaries."""


def has_runtime_type(
    value: object,
    expected: type[object] | tuple[type[object], ...],
) -> bool:
    """Check actual values supplied by untyped callers, not their annotations.

    This is deliberately not a TypeGuard: existing static contracts already
    specify the type at these call sites. Preserve Python's isinstance behavior
    (including subclasses and tuple alternatives) and let each caller retain
    its own failure message and any stricter value checks.
    """
    return isinstance(value, expected)
