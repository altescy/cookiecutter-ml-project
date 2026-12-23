import hashlib
from datetime import date
from pathlib import Path

import duckdb
import pytest

from customer_repurchase.infrastructure import dataset

SQL = Path(__file__).resolve().parents[3] / "configs/sql"


def query(name: str, days: int) -> dataset.Query:
    text = (SQL / "cohort.sql").read_text() + (SQL / f"{name}.sql").read_text()
    return dataset.Query(text, days)


def test_cutoff_and_horizon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "orders.parquet"
    with duckdb.connect() as db:
        db.sql("""
            SELECT * FROM (VALUES
              (1, DATE '2011-07-02', 10, 1),
              (1, DATE '2011-08-01', 50, 2),
              (2, DATE '2011-06-01', 20, 3),
              (2, DATE '2011-08-31', 40, 2),
              (3, DATE '2011-08-02', 60, 4)
            ) AS orders(customer_id, ordered_on, amount, units)
        """).write_parquet(str(source))
    monkeypatch.setattr(dataset, "SOURCE", source)
    cutoff = date(2011, 8, 1)
    rows = dict(dataset.read_features(query("baseline", 30), cutoff))
    assert set(rows) == {"1", "2"}
    assert rows["1"].features == {"order_count": 1, "spend": 10}
    assert rows["2"].features == {"order_count": 0, "spend": 0}
    monkeypatch.setattr(dataset, "SNAPSHOT", hashlib.sha256(source.read_bytes()).hexdigest())
    sql = (SQL / "labels.sql").read_text()
    labels = dataset.labels(sql, [cutoff.isoformat()], 30)
    assert labels.positives[cutoff.isoformat()] == {"1", "3"}
    extended = dataset.labels(sql, [cutoff.isoformat()], 60)
    assert extended.positives[cutoff.isoformat()] == {"1", "2", "3"}


def test_query_variants_keep_the_cohort() -> None:
    cutoff = date(2011, 9, 1)
    baseline = dict(dataset.read_features(query("baseline", 30), cutoff))
    extended = dict(dataset.read_features(query("extended", 30), cutoff))
    longer = dict(dataset.read_features(query("extended", 90), cutoff))
    assert baseline.keys() == extended.keys() == longer.keys()
    assert all(row.features.items() <= extended[k].features.items() for k, row in baseline.items())
    assert any(row.features["order_count"] > extended[k].features["order_count"] for k, row in longer.items())


def test_incomplete_history_and_labels() -> None:
    with pytest.raises(ValueError, match="history"):
        list(dataset.read_features(query("baseline", 30), date(2011, 1, 1)))
    with pytest.raises(ValueError, match="label window"):
        dataset.labels((SQL / "labels.sql").read_text(), ["2011-11-01"], 60)


def test_snapshot_checked_at_read_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dataset, "SNAPSHOT", "unexpected")
    with pytest.raises(ValueError, match="snapshot"):
        dataset.extract(query("baseline", 30).sql, 30, ["2011-08-01"])
    with pytest.raises(ValueError, match="snapshot"):
        dataset.labels((SQL / "labels.sql").read_text(), ["2011-08-01"], 30)
