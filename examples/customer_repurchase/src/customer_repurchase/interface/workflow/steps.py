from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

from formed.integrations.mlflow import use_mlflow_logger
from formed.workflow import WorkflowStepResultFlag, step

from ...application import evaluation, training
from ...domain.data import Sample, split
from ...domain.model import Predictor, PurchasePredictor
from ...infrastructure import dataset
from ...infrastructure.model import load, resolve_uri, save

step("project::features", tags=[dataset.SNAPSHOT, dataset.Extract.__module__, "aggregates-v1"])(dataset.extract)
step("project::labels", tags=[dataset.SNAPSHOT, dataset.Labels.__module__, "labels-v2"])(dataset.labels)
step("project::split")(split)
step("project::fit")(training.fit)


@step("project::evaluate", cacheable=False)
def evaluate(
    model: Predictor, samples: Iterable[Sample]
) -> Annotated[dict[str, float], WorkflowStepResultFlag.METRICS]:
    return evaluation.evaluate(model, samples)


@step("project::export", cacheable=False)
def export(model: PurchasePredictor, features: dataset.Extract, labels: dataset.Labels) -> None:
    logger = use_mlflow_logger()
    if logger is None:
        raise RuntimeError("Export requires the MLflow organizer")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "predictor"
        save(model, features, labels, path)
        logger.log_artifacts(path, "predictor")
    print(f"MODEL_URI=runs:/{logger.run.info.run_id}/artifacts/predictor")


@step("project::test", cacheable=False)
def heldout(model_uri: str, as_of: str) -> Annotated[dict[str, float], WorkflowStepResultFlag.METRICS]:
    uri = resolve_uri(model_uri)
    logger = use_mlflow_logger()
    if logger is not None:
        logger.mlflow_client.log_param(logger.run.info.run_id, "resolved_model_uri", uri)
    model, spec = load(uri)
    return evaluation.evaluate(model, dataset.restore_test(spec, as_of))
