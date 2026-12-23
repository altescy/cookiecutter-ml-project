from pathlib import Path

from ..domain.model import Offset


def load_predictor(uri: str) -> Offset:
    return Offset(int(Path(uri).read_text()))


def save(predictor: Offset) -> None:
    Path("offset.txt").write_text(str(predictor.value))
