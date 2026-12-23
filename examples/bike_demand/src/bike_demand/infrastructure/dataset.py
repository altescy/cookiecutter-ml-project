import csv
import hashlib
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from ..domain.data import Dataset, Sample, split

SNAPSHOT = "uci-bike-day-v1"
SOURCE_SHA256 = "993f75507ad84be7f9a3af8b365c3458eb28e2f71d36a455ec5e89c7fbf129b8"
SOURCE = Path(__file__).parents[1] / "daily.csv"


def test_digest(samples: Sequence[Sample]) -> str:
    return hashlib.sha256("\n".join(row.row_id for row in samples).encode()).hexdigest()


def load(snapshot: str) -> Sequence[tuple[date, int]]:
    if snapshot != SNAPSHOT:
        raise ValueError(f"Unknown snapshot: {snapshot}")
    with SOURCE.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SOURCE_SHA256:
            raise ValueError("Source changed")
    with SOURCE.open(encoding="utf-8", newline="") as source:
        return [(date.fromisoformat(row["date"]), int(row["rentals"])) for row in csv.DictReader(source)]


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
