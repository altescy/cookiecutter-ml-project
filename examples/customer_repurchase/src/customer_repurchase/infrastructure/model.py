import hashlib
from importlib.metadata import version
from pathlib import Path

from mlflow import MlflowClient
from mlflow.artifacts import download_artifacts
from mlflow.models import Model
from mlflow.sklearn import load_model, save_model
from pydantic import BaseModel
from sklearn.pipeline import Pipeline

from ..domain.model import PurchasePredictor
from .dataset import SNAPSHOT, Extract, Labels, Query


class ModelSpec(BaseModel):
    snapshot: str
    dates: list[str]
    query: Query
    sql_sha256: str
    label_sql: str
    horizon_days: int
    columns: tuple[str, ...]


def save(model: PurchasePredictor, features: Extract, labels: Labels, path: Path) -> None:
    spec = ModelSpec(
        snapshot=SNAPSHOT,
        dates=sorted(features.rows),
        query=features.query,
        sql_sha256=hashlib.sha256(features.query.sql.encode()).hexdigest(),
        label_sql=labels.sql,
        horizon_days=labels.horizon_days,
        columns=model.columns,
    )
    save_model(
        model.pipeline,
        str(path),
        serialization_format="skops",
        metadata={"project": spec.model_dump(mode="json")},
        pip_requirements=[f"{name}=={version(name)}" for name in ("numpy", "scikit-learn", "skops")],
    )


def resolve_uri(uri: str) -> str:
    """Pin a registry alias once so that predictions identify the loaded version."""
    if uri.startswith("models:/") and "@" in uri:
        name, alias = uri.removeprefix("models:/").split("@", 1)
        version = MlflowClient().get_model_version_by_alias(name, alias).version
        return f"models:/{name}/{version}"
    return uri


def load(uri: str) -> tuple[PurchasePredictor, ModelSpec]:
    """Read the model and its extraction rules from the same artifact directory."""
    path = download_artifacts(artifact_uri=uri)
    project = (Model.load(path).metadata or {})["project"]
    # The first export used a fixed 30-day interval in the label query.
    original = "SELECT DISTINCT customer_id FROM orders\nWHERE ordered_on >= $as_of AND ordered_on < $as_of + 30"
    if "horizon_days" not in project and project["label_sql"].strip() == original:
        project = {**project, "horizon_days": 30, "label_sql": project["label_sql"].replace("$as_of + 30", "$end")}
    spec = ModelSpec.model_validate(project)
    if hashlib.sha256(spec.query.sql.encode()).hexdigest() != spec.sql_sha256:
        raise ValueError("Feature SQL does not match its digest")
    pipeline = load_model(path)
    if not isinstance(pipeline, Pipeline) or pipeline.n_features_in_ != len(spec.columns):
        raise ValueError("Unexpected pipeline or feature count")
    return PurchasePredictor(spec.columns, pipeline), spec
