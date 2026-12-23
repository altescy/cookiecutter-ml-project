from pathlib import Path

import pytest

from bike_demand.infrastructure import dataset


def test_snapshot_must_match_its_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    changed = tmp_path / "different.csv"
    changed.write_bytes(dataset.SOURCE.read_bytes() + b"\n")
    monkeypatch.setattr(dataset, "SOURCE", changed)
    with pytest.raises(ValueError, match="Source changed"):
        dataset.load(dataset.SNAPSHOT)
