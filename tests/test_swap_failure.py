"""A failure at any step of a write's swap leaves one complete tree on disk."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from liq.store import parquet as parquet_module
from liq.store.exceptions import StorageError
from liq.store.parquet import ParquetStore

KEY = "venue/SYM/bars/1m"


def _frame(day: int) -> pl.DataFrame:
    return pl.DataFrame(
        {"timestamp": [datetime(2025, 1, day, tzinfo=UTC)], "close": [float(day)]},
        schema_overrides={"timestamp": pl.Datetime("us", "UTC")},
    )


def _store(tmp_path: Path) -> ParquetStore:
    store = ParquetStore(str(tmp_path))
    store.write(KEY, _frame(1))
    return store


def _days(store: ParquetStore) -> list[int]:
    return [int(v) for v in store.read(KEY).get_column("close").sort()]


def _siblings(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "venue/SYM/bars").iterdir())


_real_rename = Path.rename


def _failing_rename(fail_when):  # noqa: ANN001, ANN202
    def rename(self: Path, target: Path) -> Path:
        if fail_when(self):
            raise OSError("injected rename failure")
        return _real_rename(self, target)

    return rename


def test_old_tree_cannot_be_moved_aside(tmp_path: Path) -> None:
    store = _store(tmp_path)
    fail = _failing_rename(lambda src: src.name == "1m")

    with patch.object(Path, "rename", fail), pytest.raises(StorageError):
        store.write(KEY, _frame(2), mode="append")

    assert _days(store) == [1]
    assert _siblings(tmp_path) == ["1m"]


def test_new_tree_cannot_be_moved_in_restores_the_old_tree(tmp_path: Path) -> None:
    store = _store(tmp_path)
    fail = _failing_rename(lambda src: ".tmp." in src.name)

    with patch.object(Path, "rename", fail), pytest.raises(StorageError):
        store.write(KEY, _frame(2), mode="append")

    assert _days(store) == [1]
    assert _siblings(tmp_path) == ["1m"]


def test_swap_and_restore_both_fail_keeps_both_trees(tmp_path: Path) -> None:
    store = _store(tmp_path)
    fail = _failing_rename(lambda src: ".tmp." in src.name or ".old." in src.name)

    with patch.object(Path, "rename", fail), pytest.raises(StorageError):
        store.write(KEY, _frame(2), mode="append")

    names = _siblings(tmp_path)
    assert "1m" not in names
    assert sum(".old." in n for n in names) == 1
    assert sum(".tmp." in n for n in names) == 1


def test_old_tree_removal_failure_still_serves_the_new_tree(tmp_path: Path) -> None:
    store = _store(tmp_path)
    real_rmtree = parquet_module.shutil.rmtree

    def rmtree(path: Path, *args: object, **kwargs: object) -> None:
        if ".old." in Path(path).name:
            raise OSError("injected rmtree failure")
        real_rmtree(path, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(parquet_module.shutil, "rmtree", rmtree):
        store.write(KEY, _frame(2), mode="append")

    assert _days(store) == [1, 2]


def test_success_leaves_no_sibling(tmp_path: Path) -> None:
    store = _store(tmp_path)

    store.write(KEY, _frame(2), mode="append")

    assert _days(store) == [1, 2]
    assert _siblings(tmp_path) == ["1m"]
