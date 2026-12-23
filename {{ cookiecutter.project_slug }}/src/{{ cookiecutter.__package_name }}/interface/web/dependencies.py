from typing import Annotated

from fastapi import Depends, Request

from ...domain.model import Predictor


def get_predictor(request: Request) -> Predictor:
    return request.app.state.container.predictor


PredictorDep = Annotated[Predictor, Depends(get_predictor)]
