from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict


class Observation(BaseModel):
    """Define the predictor input for one record, including any source-side aggregates."""

    model_config = ConfigDict(extra="forbid")


Target = object


@dataclass(frozen=True)
class Sample:
    observation: Observation
    target: Target
