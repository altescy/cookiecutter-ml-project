from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from ...domain.data import LABELS, Sample, Target
from ...domain.features import encode, tokens


@dataclass
class Prepared:
    vocabulary: dict[str, int]
    samples: Sequence[Sample]
    ngrams: list[int]
    labels: tuple[Target, ...]

    def collate(self, samples: Sequence[Sample]) -> tuple[Tensor, Tensor]:
        """Encode only the current batch, using the training vocabulary."""
        inputs = [encode(tokens(row.observation, self.ngrams), self.vocabulary) for row in samples]
        labels = [self.labels.index(row.target) for row in samples]
        return pad_sequence(inputs, batch_first=True), torch.tensor(labels)


def prepare(samples: Sequence[Sample], ngrams: list[int]) -> Prepared:
    words = {word for row in samples for word in tokens(row.observation, ngrams)}
    if not words:
        raise ValueError("No tokens in the training split")
    vocabulary = {word: i for i, word in enumerate(sorted(words), start=1)}
    return Prepared(vocabulary, samples, ngrams, LABELS)
