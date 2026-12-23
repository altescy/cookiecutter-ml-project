from collections.abc import Sequence

from .data import Observation


def matrix(rows: Sequence[Observation], columns: Sequence[str]) -> list[list[float]]:
    """Use the training order even if the warehouse returns columns in a different order."""
    expected = set(columns)
    if not expected or len(expected) != len(columns):
        raise ValueError("Expected distinct feature names")
    values = []
    for row in rows:
        if row.features.keys() != expected:
            raise ValueError(f"Expected features {columns}, got {list(row.features)}")
        values.append([row.features[name] for name in columns])
    return values
