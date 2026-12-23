import re

import torch
from torch import Tensor

from .data import Observation

FEATURE_VERSION = "features-v1"


def tokens(row: Observation, ngrams: list[int]) -> list[str]:
    if not ngrams or min(ngrams) < 1:
        raise ValueError("Select positive n-gram sizes")
    words = re.findall(r"\w+(?:'\w+)?", row.text.lower())
    return [" ".join(words[i : i + n]) for n in ngrams for i in range(len(words) - n + 1)]


def encode(words: list[str], vocabulary: dict[str, int]) -> Tensor:
    # Index zero is padding. An all-unknown review uses only the learned bias.
    return torch.tensor([vocabulary.get(word, 0) for word in words] or [0])
