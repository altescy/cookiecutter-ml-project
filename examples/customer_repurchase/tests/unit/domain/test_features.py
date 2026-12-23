import pytest
from pydantic import ValidationError

from customer_repurchase.domain.data import Observation
from customer_repurchase.domain.features import matrix


def test_feature_order_and_schema() -> None:
    row = Observation(features={"orders": 2, "spend": 40})
    assert matrix([row], ("spend", "orders")) == [[40, 2]]
    with pytest.raises(ValueError, match="Expected features"):
        matrix([row], ("orders", "recency"))
    with pytest.raises(ValidationError):
        Observation(features={"spend": float("nan")})
