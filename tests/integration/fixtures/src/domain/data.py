from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict


class Observation(BaseModel):
    x: int
    model_config = ConfigDict(extra="forbid")


Target = int


@dataclass(frozen=True)
class Sample:
    observation: Observation
    target: Target
