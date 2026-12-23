from datetime import date

import pytest

from customer_repurchase.domain.data import split, validate_split


def test_training_targets_must_precede_validation() -> None:
    dates = ["2011-08-01", "2011-08-30"]
    with pytest.raises(ValueError, match="overlap"):
        split({day: {} for day in dates}, {day: set() for day in dates}, horizon_days=30)


def test_label_horizon_controls_every_split() -> None:
    first, following = date(2011, 8, 1), date(2011, 9, 1)
    validate_split(first, following, 31)
    with pytest.raises(ValueError, match="overlap"):
        validate_split(first, following, 60)
    with pytest.raises(ValueError, match="positive"):
        validate_split(first, following, 0)
