import pytest

from bike_demand.domain.data import split as split_data
from bike_demand.domain.features import Lag, RollingMean
from bike_demand.infrastructure import dataset


def test_features_use_only_previous_days() -> None:
    rows = dataset.load(dataset.SNAPSHOT)
    data = split_data(rows, 7, "2011-01-01", "2012-07-01", "2012-10-01", "2013-01-01")
    assert [len(part) for part in (data.train, data.validation, data.test)] == [540, 92, 92]
    first = data.train[0]
    assert first.row_id == "2011-01-08"
    assert Lag(7).extract(first.observation) == 985
    assert Lag(1).extract(first.observation) == 1510
    assert first.target == 959
    with pytest.raises(ValueError, match="30 complete days"):
        RollingMean(30).extract(first.observation)
    for earlier, later in [(data.train, data.validation), (data.validation, data.test)]:
        assert later[0].observation.history == tuple(row.target for row in earlier[-7:])
