import formed.integrations.torch as ft
from torch import Tensor, nn

MODEL_VERSION = "model-v1"


class Classifier(ft.BaseTorchModel[tuple[Tensor, Tensor], dict[str, Tensor]]):
    def __init__(self, size: int, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(size + 1, embedding_dim, mode="mean", padding_idx=0)
        self.output = nn.Linear(embedding_dim, num_classes)

    def logits(self, inputs: Tensor) -> Tensor:
        return self.output(self.embedding(inputs))

    def forward(self, inputs: tuple[Tensor, Tensor], params: None = None) -> dict[str, Tensor]:
        indices, labels = inputs
        return {"loss": nn.functional.cross_entropy(self.logits(indices), labels)}
