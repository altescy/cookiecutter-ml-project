from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.models import Model, infer_signature
from mlflow.sklearn import load_model, save_model
from sklearn.pipeline import Pipeline

from ..domain.data import Observation
from ..domain.features import FEATURE_TYPES, FEATURE_VERSION, Feature
from ..domain.model import MODEL_VERSION, SklearnPredictor, transform


def save(predictor: SklearnPredictor, example: Observation, path: Path, metadata: dict[str, Any]) -> None:
    features = [{"type": feature.kind, **asdict(feature)} for feature in predictor.features]
    save_model(
        predictor.pipeline,
        str(path),
        signature=infer_signature(
            transform(predictor.features, [example]), [row.expected_rentals for row in predictor.predict([example])]
        ),
        metadata={
            "project": {
                **metadata,
                "feature_version": FEATURE_VERSION,
                "model_version": MODEL_VERSION,
                "features": features,
            }
        },
        serialization_format="skops",
        pip_requirements=[f"{name}=={version(name)}" for name in ("pandas", "scikit-learn", "skops", "numpy")],
    )


def resolve_uri(uri: str) -> str:
    """Pin a registry alias once so that predictions identify the loaded version."""
    if uri.startswith("models:/") and "@" in uri:
        name, alias = uri.removeprefix("models:/").split("@", 1)
        version = MlflowClient().get_model_version_by_alias(name, alias).version
        return f"models:/{name}/{version}"
    return uri


def metadata(uri: str) -> dict[str, Any]:
    return (Model.load(uri).metadata or {})["project"]


def load_predictor(uri: str) -> SklearnPredictor:
    uri = resolve_uri(uri)
    project = metadata(uri)
    if project.get("feature_version") != FEATURE_VERSION or project.get("model_version") != MODEL_VERSION:
        raise ValueError("Incompatible feature or model version. Use the training code revision or retrain.")
    features: list[Feature] = []
    for spec in project["features"]:
        params = dict(spec)
        factory = FEATURE_TYPES[params.pop("type")]
        features.append(factory(**params))
    pipeline = load_model(uri)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected a scikit-learn pipeline")
    return SklearnPredictor(pipeline, features)
