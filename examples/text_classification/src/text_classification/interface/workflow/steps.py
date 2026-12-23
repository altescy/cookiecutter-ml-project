from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from formed.integrations.mlflow import use_mlflow_logger
from formed.workflow import WorkflowStepResultFlag, step, use_step_logger

from ...application import evaluation
from ...application.training.preprocessing import prepare
from ...application.training.trainer import fit
from ...domain.data import Dataset, Sample, split
from ...domain.features import FEATURE_VERSION
from ...domain.model import Predictor
from ...domain.model.network import MODEL_VERSION
from ...domain.model.predictor import SentimentPredictor
from ...infrastructure import dataset
from ...infrastructure.model import load_predictor, metadata, resolve_uri, save

# Cached samples reference the module that defines their type.
step("project::load", tags=[dataset.SOURCE_SHA256, Sample.__module__])(dataset.load)
step("project::split")(split)
step("project::prepare", tags=[FEATURE_VERSION])(prepare)
step("project::fit", tags=[MODEL_VERSION])(fit)


@step("project::evaluate", cacheable=False)
def evaluate(
    model: Predictor, samples: Iterable[Sample]
) -> Annotated[dict[str, float], WorkflowStepResultFlag.METRICS]:
    scores = evaluation.evaluate(model, samples)
    use_step_logger(__name__).info("Metrics: %s", scores)
    return scores


@step("project::export", cacheable=False)
def export(model: SentimentPredictor, data: Dataset) -> None:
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
    model_uri: str, selection: dict[str, int] | None = None
) -> Annotated[dict[str, float], WorkflowStepResultFlag.METRICS]:
    uri = resolve_uri(model_uri)
    logger = use_mlflow_logger()
    if logger is not None:
        logger.mlflow_client.log_param(logger.run.info.run_id, "resolved_model_uri", uri)
    test = dataset.restore_test(metadata(uri))
    return evaluation.evaluate(load_predictor(uri), test, **(selection or {}))
