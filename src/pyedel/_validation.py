"""Runtime type checks at annotated data and infrastructure boundaries."""


def is_of_type(
    value: object,
    expected: type[object] | tuple[type[object], ...],
) -> bool:
    """Preserve runtime type validation without narrowing static contracts."""
    return isinstance(value, expected)
