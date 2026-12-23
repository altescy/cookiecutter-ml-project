from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from colt import register
from formed.integrations.mlflow import use_mlflow_logger
from formed.workflow import WorkflowStepResultFlag, step, use_step_logger

from ...application import evaluation
from ...application.training import fit, prepare
from ...domain.data import Dataset, Sample, split
from ...domain.features import FEATURE_TYPES, FEATURE_VERSION
from ...domain.model import MODEL_VERSION, Predictor, SklearnPredictor
from ...infrastructure import dataset
from ...infrastructure.model import load_predictor, metadata, resolve_uri, save

for name, feature_type in FEATURE_TYPES.items():
    register(name)(feature_type)

step("project::load", tags=[dataset.SOURCE_SHA256])(dataset.load)
# The split is the first cached result containing project types.
step("project::split", tags=[Dataset.__module__])(split)
step("project::prepare", tags=[FEATURE_VERSION])(prepare)
step("project::fit", tags=[MODEL_VERSION])(fit)


@step("project::evaluate", cacheable=False)
def evaluate(
    model: Predictor, samples: Iterable[Sample], names: list[str]
) -> Annotated[dict[str, float], WorkflowStepResultFlag.METRICS]:
    scores = evaluation.evaluate(model, samples, names)
    use_step_logger(__name__).info("Metrics: %s", scores)
    return scores


@step("project::export", cacheable=False)
def export(model: SklearnPredictor, data: Dataset) -> None:
    logger = use_mlflow_logger()
    if logger is None:
        raise RuntimeError("Export requires the MLflow organizer")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "predictor"
        save(model, data.train[0].observation, path, dataset.metadata(data))
        logger.log_artifacts(path, "predictor")
    print(f"MODEL_URI=runs:/{logger.run.info.run_id}/artifacts/predictor")


@step("project::test", cacheable=False)
def heldout(
    model_uri: str, names: list[str], selection: dict[str, str] | None = None
) -> Annotated[dict[str, float], WorkflowStepResultFlag.METRICS]:
    uri = resolve_uri(model_uri)
    logger = use_mlflow_logger()
    if logger is not None:
        logger.mlflow_client.log_param(logger.run.info.run_id, "resolved_model_uri", uri)
    test = dataset.restore_test(metadata(uri))
    return evaluation.evaluate(load_predictor(uri), test, names, **(selection or {}))
