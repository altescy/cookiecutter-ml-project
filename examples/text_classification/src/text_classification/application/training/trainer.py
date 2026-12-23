from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from tempfile import TemporaryDirectory

import formed.integrations.torch as ft
import torch

from ...domain.data import Sample
from ...domain.model.network import Classifier
from ...domain.model.predictor import SentimentPredictor
from .callbacks import EarlyStopping, MeanLoss
from .preprocessing import Prepared


@dataclass(frozen=True)
class Estimator:
    seed: int
    embedding_dim: int
    batch_size: int
    learning_rate: float
    epochs: int
    patience: int | None = None


def fit(prepared: Prepared, estimator: Estimator, validation: Sequence[Sample] | None = None) -> SentimentPredictor:
    torch.manual_seed(estimator.seed)
    network = Classifier(len(prepared.vocabulary), estimator.embedding_dim, len(prepared.labels))
    callbacks: list[ft.TorchTrainingCallback] = []
    held_out = None
    if estimator.patience is not None:
        if not validation or estimator.patience < 1:
            raise ValueError("Early stopping requires validation samples and positive patience")
        held_out = validation
    with TemporaryDirectory() as directory:
        if estimator.patience is not None:
            callbacks = [ft.EvaluationCallback(MeanLoss()), EarlyStopping(directory, estimator.patience)]
        trainer = ft.TorchTrainer(
            callbacks=callbacks,
            val_dataloader=ft.DataLoader(batch_size=estimator.batch_size, collate_fn=prepared.collate),
            train_dataloader=ft.DataLoader(batch_size=estimator.batch_size, shuffle=True, collate_fn=prepared.collate),
            engine=ft.DefaultTorchTrainingEngine(optimizer=partial(torch.optim.Adam, lr=estimator.learning_rate)),
            distributor=ft.SingleDeviceDistributor("cpu"),
            max_epochs=estimator.epochs,
        )
        trainer.train(network, prepared.samples, held_out)
    return SentimentPredictor(prepared.vocabulary, network.eval(), prepared.ngrams, prepared.labels)
