import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..domain.data import Dataset, Observation, Sample, Target, split

SOURCE_LABELS: tuple[Target, ...] = ("negative", "positive")
SNAPSHOT = "uci-yelp-v1"
SOURCE_SHA256 = "ad473fd9c7fb33de2957d39ad34529538ca2cedb6a729ec1fd6a239abacb7c7f"
SOURCE = Path(__file__).parents[1] / "yelp_labelled.txt"


def test_digest(samples: Sequence[Sample]) -> str:
    return hashlib.sha256("\n".join(row.row_id for row in samples).encode()).hexdigest()


def load(snapshot: str) -> Sequence[Sample]:
    if snapshot != SNAPSHOT:
        raise ValueError(f"Unknown snapshot: {snapshot}")
    with SOURCE.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Source changed")
    rows = []
    with SOURCE.open(encoding="utf-8") as source:
        for line in source:
            text, score = line.rsplit("\t", 1)
            # Keep identity stable across file reorderings and changes to the label.
            key = " ".join(re.findall(r"\w+(?:'\w+)?", text.lower()))
            rows.append(
                Sample(hashlib.sha256(key.encode()).hexdigest(), Observation(text=text), SOURCE_LABELS[int(score)])
            )
    return rows


def metadata(data: Dataset) -> dict[str, Any]:
    return {
        "snapshot": SNAPSHOT,
        "split": data.split_params,
        "source_sha256": SOURCE_SHA256,
        "test_ids_sha256": test_digest(data.test),
    }


def restore_test(settings: dict[str, Any]) -> Sequence[Sample]:
    if settings["source_sha256"] != SOURCE_SHA256:
        raise ValueError("Source changed")
    data = split(load(settings["snapshot"]), **settings["split"])
    if test_digest(data.test) != settings.get("test_ids_sha256"):
        raise ValueError("Cannot verify the original test split")
    return data.test
