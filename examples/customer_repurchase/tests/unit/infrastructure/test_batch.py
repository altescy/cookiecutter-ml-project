from pathlib import Path

import duckdb
import pytest

from customer_repurchase.domain.model import Prediction
from customer_repurchase.infrastructure.batch import open_batch
from customer_repurchase.infrastructure.dataset import Query


def test_rollback_and_no_op_preserve_previous_results(tmp_path: Path) -> None:
    destination = str(tmp_path / "predictions.duckdb")
    query = Query("unused", 30)
    with duckdb.connect(destination) as db:
        db.execute("CREATE TABLE predictions AS SELECT 42 AS previous")
    with pytest.raises(ValueError, match="No predictions"), open_batch("2011-12-01", destination, query, "model"):
        pass
    with pytest.raises(RuntimeError), open_batch("2011-12-01", destination, query, "model") as (_, writer):
        writer.write("1", Prediction(probability=0.5))
        raise RuntimeError("Failed on a later record")
    with duckdb.connect(destination) as db:
        assert db.execute("SELECT previous FROM predictions").fetchall() == [(42,)]
