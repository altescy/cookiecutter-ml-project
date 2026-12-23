import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.artifacts import download_artifacts
from mlflow.models import Model, infer_signature
from safetensors.torch import load_file, save_file

from ..domain.data import LABELS, Observation, Target
from ..domain.features import FEATURE_VERSION
from ..domain.model.network import MODEL_VERSION, Classifier
from ..domain.model.predictor import SentimentPredictor


def save(predictor: SentimentPredictor, example: Observation, path: Path, metadata: dict[str, Any]) -> None:
    path.mkdir()
    save_file(predictor.network.state_dict(), path / "weights.safetensors")
    (path / "vocabulary.json").write_text(json.dumps(predictor.vocabulary))
    model = Model(
        metadata={
            "project": {
                **metadata,
                "feature_version": FEATURE_VERSION,
                "model_version": MODEL_VERSION,
                "features": [{"type": "word_ngrams", "n": n} for n in predictor.ngrams],
            }
        },
        signature=infer_signature([example.model_dump()], [row.model_dump() for row in predictor.predict([example])]),
    )
    model.add_flavor(
        "sentiment",
        torch_version=version("torch"),
        embedding_dim=predictor.network.embedding.embedding_dim,
        labels=list(predictor.labels),
    )
    model.save(str(path / "MLmodel"))


def resolve_uri(uri: str) -> str:
    """Pin a registry alias once so that predictions identify the loaded version."""
    if uri.startswith("models:/") and "@" in uri:
        name, alias = uri.removeprefix("models:/").split("@", 1)
        version = MlflowClient().get_model_version_by_alias(name, alias).version
        return f"models:/{name}/{version}"
    return uri


def metadata(uri: str) -> dict[str, Any]:
    return (Model.load(uri).metadata or {})["project"]


def load_predictor(uri: str) -> SentimentPredictor:
    path = Path(download_artifacts(artifact_uri=uri))
    model = Model.load(str(path))
    config = model.flavors["sentiment"]
    project = (model.metadata or {})["project"]
    if project.get("feature_version") != FEATURE_VERSION or project.get("model_version") != MODEL_VERSION:
        raise ValueError("Incompatible feature or model version. Use the training code revision or retrain.")
    ngrams = [feature["n"] for feature in project["features"]]
    vocabulary = json.loads((path / "vocabulary.json").read_text())
    labels: tuple[Target, ...] = tuple(config.get("labels", ()))
    if sorted(labels) != sorted(LABELS):
        raise ValueError("Unexpected sentiment labels")
    network = Classifier(len(vocabulary), config["embedding_dim"], len(labels))
    network.load_state_dict(load_file(path / "weights.safetensors"))
    return SentimentPredictor(vocabulary, network.eval(), ngrams, labels)
