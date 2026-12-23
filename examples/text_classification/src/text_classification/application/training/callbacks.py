from dataclasses import dataclass
from pathlib import Path
from typing import override

import formed.integrations.torch as ft
import torch


@dataclass
class MeanLoss:
    total: float = 0
    count: int = 0

    def update(self, inputs: tuple[torch.Tensor, torch.Tensor], output: dict[str, torch.Tensor]) -> None:
        size = len(inputs[1])
        self.total += float(output["loss"].detach()) * size
        self.count += size

    def compute(self) -> dict[str, float]:
        return {"loss": self.total / self.count}

    def reset(self) -> None:
        self.total = self.count = 0

    def clone(self) -> "MeanLoss":
        return MeanLoss()


class EarlyStopping(ft.EarlyStoppingCallback):
    """Keep direct fits from sharing a checkpoint in the working directory.

    formed 0.0.13 has no public checkpoint path argument on this callback.
    Keep the version-specific override here.
    """

    def __init__(self, directory: str, patience: int) -> None:
        super().__init__(patience=patience, metric="-val/loss")
        self.checkpoint = Path(directory) / "best_state.pth"

    @override
    def _get_checkpoint_path(self) -> Path:
        return self.checkpoint
