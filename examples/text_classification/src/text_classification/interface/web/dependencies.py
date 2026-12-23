from typing import Annotated

from fastapi import Depends, Request

from ...domain.model import Predictor


def get_predictor(request: Request) -> Predictor:
    return request.app.state.container.predictor


PredictorDep = Annotated[Predictor, Depends(get_predictor)]


def get_model_uri(request: Request) -> str:
    return request.app.state.container.model_uri


ModelUriDep = Annotated[str, Depends(get_model_uri)]
