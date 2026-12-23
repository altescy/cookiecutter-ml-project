"""Register task functions and adapt results to formed.

Keep data access in infrastructure and task rules in domain or application.
Importing this module should not read snapshots or load a predictor.
"""

from collections.abc import Iterable
from typing import Annotated

from formed.workflow import WorkflowStepResultFlag, step

from ...application import evaluation, training
from ...domain.data import Sample
from ...domain.model import Predictor
from ...infrastructure import dataset

step("project::load")(dataset.load)
step("project::fit")(training.fit)


@step("project::evaluate", cacheable=False)
def evaluate(
    model: Predictor, samples: Iterable[Sample]
) -> Annotated[dict[str, float], WorkflowStepResultFlag.METRICS]:
    return evaluation.evaluate(model, samples)
