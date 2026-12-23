from collections.abc import Sequence

from ..domain.data import Observation, Sample


def load(snapshot: str) -> Sequence[Sample]:
    target = {"training-v1": 4, "validation-v1": 5}[snapshot]
    return [Sample(Observation(x=1), target)]
