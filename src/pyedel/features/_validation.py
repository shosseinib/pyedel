"""Runtime type checks at annotated feature-contract boundaries."""


def is_of_type(
    value: object,
    expected: type[object] | tuple[type[object], ...],
) -> bool:
    """Validate actual untyped inputs without changing isinstance semantics.

    This is not a TypeGuard: existing static contracts already declare the
    expected type. Callers retain their own failure messages and value checks.
    """
    return isinstance(value, expected)
