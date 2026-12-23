from datetime import date

from bike_demand.domain.data import Observation
from bike_demand.domain.features import Lag, RollingMean


def test_history_ends_yesterday() -> None:
    row = Observation(date=date(2024, 1, 4), history=(1, 2, 4))
    assert Lag(1).extract(row) == 4
    assert RollingMean(2).extract(row) == 3
