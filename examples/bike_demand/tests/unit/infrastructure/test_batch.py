import csv
from pathlib import Path

import pytest

from bike_demand.infrastructure.batch import open_batch


@pytest.mark.parametrize(
    "content",
    [
        "request_id\n",
        "date,history,date\n",
        "date,history,expected_rentals\n",
        "date,history,model_uri\n",
        "date,history\n2012-12-29\n",
    ],
)
def test_rejects_invalid_csv_before_replacing_output(tmp_path: Path, content: str) -> None:
    source = tmp_path / "input.csv"
    destination = tmp_path / "predictions.csv"
    source.write_text(content)
    destination.write_text("previous")
    with (
        pytest.raises(ValueError, match="CSV"),
        open_batch(str(source), str(destination), "models:/test/1") as (reader, _),
    ):
        list(reader.read())
    assert destination.read_text() == "previous"


def test_rejects_unterminated_csv(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    destination = tmp_path / "predictions.csv"
    source.write_text('date,history\n2012-12-01,"[1,2]\n')
    with pytest.raises(csv.Error), open_batch(str(source), str(destination), "models:/test/1") as (reader, _):
        list(reader.read())
    assert not destination.exists()
