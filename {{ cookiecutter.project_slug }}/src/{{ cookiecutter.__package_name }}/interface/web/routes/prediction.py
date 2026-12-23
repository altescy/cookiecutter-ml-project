from typing import Annotated

from fastapi import APIRouter, Body

from ....application.prediction import predict_batches
from ....domain.data import Observation
from ....domain.model import Prediction
from ..dependencies import PredictorDep

router = APIRouter(prefix="/predict")


@router.post("")
def predict(observation: Observation, model: PredictorDep) -> Prediction:
    (prediction,) = predict_batch([observation], model)
    return prediction


@router.post("/batch")
def predict_batch(
    observations: Annotated[list[Observation], Body(min_length=1, max_length=128)],
    model: PredictorDep,
) -> list[Prediction]:
    return list(predict_batches(model, observations))
