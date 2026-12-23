from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from ..data import Observation, Target
from ..features import encode, tokens
from . import Prediction
from .network import Classifier


@dataclass
class SentimentPredictor:
    vocabulary: dict[str, int]
    network: Classifier
    ngrams: list[int]
    labels: tuple[Target, ...]

    @torch.inference_mode()
    def predict(self, observations: Sequence[Observation]) -> list[Prediction]:
        inputs = [encode(tokens(row, self.ngrams), self.vocabulary) for row in observations]
        logits = self.network.logits(pad_sequence(inputs, batch_first=True))
        return [
            Prediction(sentiment=self.labels[index], probabilities=dict(zip(self.labels, scores, strict=True)))
            for index, scores in zip(logits.argmax(dim=1).tolist(), logits.softmax(dim=1).tolist(), strict=True)
        ]
