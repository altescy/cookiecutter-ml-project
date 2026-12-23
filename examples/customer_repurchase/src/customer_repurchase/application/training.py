from collections.abc import Sequence

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..domain.data import Sample
from ..domain.features import matrix
from ..domain.model import PurchasePredictor


def fit(samples: Sequence[Sample], estimator: str) -> PurchasePredictor:
    if {s.target for s in samples} != {True, False}:
        raise ValueError("Training requires both classes")
    columns = tuple(samples[0].observation.features)
    if estimator == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression())
    elif estimator == "forest":
        model = make_pipeline(RandomForestClassifier(n_estimators=50, min_samples_leaf=10, random_state=42))
    else:
        raise ValueError(f"Unknown estimator: {estimator}")
    model.fit(matrix([s.observation for s in samples], columns), [s.target for s in samples])
    return PurchasePredictor(columns, model)
