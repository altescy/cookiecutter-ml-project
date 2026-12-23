"""Read data from external sources.

The starter workflow assumes labeled snapshots. Replace load and its step
registration with task-specific readers for records, aggregates, separate
labels or immutable partition references. Keep split rules in domain/data.py.
"""

from collections.abc import Sequence

from ..domain.data import Sample


def load(snapshot: str) -> Sequence[Sample]:
    """Read a labeled data snapshot."""
    raise NotImplementedError
