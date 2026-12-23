from datetime import date

from bike_demand.application.evaluation import evaluate
from bike_demand.domain.data import Observation, Sample
from bike_demand.domain.features import RollingMean
from bike_demand.domain.model import Reference


def test_reference_needs_no_training() -> None:
    example = Sample("one", Observation(date=date(2024, 1, 3), history=(2, 4)), 5)
    assert evaluate(Reference(RollingMean(2)), [example], ["mae"]) == {"mae": 2}
