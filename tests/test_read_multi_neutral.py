"""Cross-key SQL projection with timestamp and identity columns only."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import polars as pl
import pytest

from liq.store.parquet import ParquetStore

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_KEYS = ("unit/U0/bars/1m", "unit/U1/bars/1m")


@pytest.fixture
def identity_store(tmp_path: Path) -> ParquetStore:
    store = ParquetStore(str(tmp_path))
    for index, key in enumerate(_KEYS):
        store.write(
            key,
            pl.DataFrame(
                {
                    "timestamp": [_EPOCH + timedelta(microseconds=i) for i in range(4)],
                    "unit_id": [10 * index + i for i in range(4)],
                    'unit"id': [10 * index + i for i in range(4)],
                }
            ),
        )
    return store


def test_read_multi_quotes_identifiers_and_binds_keys(identity_store: ParquetStore) -> None:
    result = identity_store.read_multi(
        [*_KEYS, "unit/U2/bars/1m"],
        _EPOCH + timedelta(microseconds=1),
        _EPOCH + timedelta(microseconds=3),
        columns=["timestamp", 'unit"id'],
    )
    assert result.missing_keys == ("unit/U2/bars/1m",)
    assert result.data.select("symbol", 'unit"id').rows() == [
        ("U0", 1),
        ("U0", 2),
        ("U1", 11),
        ("U1", 12),
    ]
    assert (
        result.data["timestamp"].to_list()
        == [
            _EPOCH + timedelta(microseconds=1),
            _EPOCH + timedelta(microseconds=2),
        ]
        * 2
    )


def test_read_multi_does_not_interpret_identifier_as_sql(identity_store: ParquetStore) -> None:
    with pytest.raises(duckdb.BinderException):
        identity_store.read_multi(
            [_KEYS[0]],
            _EPOCH,
            _EPOCH + timedelta(seconds=1),
            columns=['unit_id", 1 AS "injected'],
        )


def test_read_multi_empty_window_and_missing_keys(identity_store: ParquetStore) -> None:
    empty = identity_store.read_multi([_KEYS[0]], _EPOCH, _EPOCH)
    assert empty.data.is_empty()
    assert empty.missing_keys == ()
    missing = identity_store.read_multi(["unit/U2/bars/1m"], _EPOCH, _EPOCH)
    assert missing.data.is_empty()
    assert missing.missing_keys == ("unit/U2/bars/1m",)
