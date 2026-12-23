from typing import Annotated

from fastapi import APIRouter, Body, HTTPException

from ....application.prediction import predict_batches
from ....domain.data import Observation
from ....domain.features import InsufficientHistory
from ....domain.model import Prediction
from ..dependencies import ModelUriDep, PredictorDep

router = APIRouter(prefix="/predict")


class Response(Prediction):
    model_uri: str


@router.post("")
def predict(observation: Observation, model: PredictorDep, uri: ModelUriDep) -> Response:
    (prediction,) = predict_batch([observation], model, uri)
    return prediction


@router.post("/batch")
def predict_batch(
    observations: Annotated[list[Observation], Body(min_length=1, max_length=128)],
    model: PredictorDep,
    uri: ModelUriDep,
) -> list[Response]:
    try:
        return [Response(**value.model_dump(), model_uri=uri) for value in predict_batches(model, observations)]
    except InsufficientHistory as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
