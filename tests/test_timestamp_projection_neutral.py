"""Verify pinned timestamp projection on a neutral UNIT source.

UNIT: one UTC timestamp column of identity values 0..5 ns from the epoch, in two row groups.
No session or minute cadence, symbols, or price/volume columns; nothing derives from a real source.
"""

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from liq.store import timestamp_projection
from liq.store.timestamp_metadata import (
    PinnedParquetFile,
    TimestampFileMetadata,
    TimestampMetadataRefused,
    inspect_timestamp_metadata,
)
from liq.store.timestamp_projection import (
    TimestampProjectionLimits,
    TimestampProjectionRefused,
    iter_pinned_timestamps,
)

_VALUES = tuple(range(6))
_LIMITS = TimestampProjectionLimits(
    max_file_bytes=65536, max_rows=6, max_row_groups=2, batch_rows=2
)


@pytest.fixture
def neutral_source(tmp_path: Path) -> tuple[Path, TimestampFileMetadata]:
    path = tmp_path / "unit-identity.parquet"
    column = pa.array(_VALUES, type=pa.timestamp("ns", tz="UTC"))
    pq.write_table(pa.table({"timestamp": column}), path, row_group_size=3)
    identity = PinnedParquetFile(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    expected = inspect_timestamp_metadata(
        tmp_path, (identity,), max_files=1, max_file_bytes=65536, max_row_groups=2
    )[0]
    assert [
        (group.row_count, group.minimum_ns, group.maximum_ns) for group in expected.row_groups
    ] == [
        (3, 0, 2),
        (3, 3, 5),
    ]
    return tmp_path, expected


def _forbid(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail(f"{name} reached")

    monkeypatch.setattr(timestamp_projection, name, forbidden)


def test_identity_values_order_offsets_and_reader_options(
    neutral_source: tuple[Path, TimestampFileMetadata], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, expected = neutral_source
    original = pq.ParquetFile.iter_batches
    requests: list[dict[str, object]] = []

    def observe(source: pq.ParquetFile, **options: object):
        requests.append(options)
        return original(source, **options)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", observe)
    batches = tuple(iter_pinned_timestamps(root, expected, _LIMITS))

    assert tuple(value for batch in batches for value in batch.timestamps_ns) == _VALUES
    assert [(batch.group, batch.row_offset) for batch in batches] == [
        (0, 0),
        (0, 2),
        (1, 0),
        (1, 2),
    ]
    assert requests == [
        {
            "batch_size": 2,
            "row_groups": [group],
            "columns": ["timestamp"],
            "use_threads": False,
            "use_pandas_metadata": False,
        }
        for group in (0, 1)
    ]


def test_projection_decodes_the_verified_buffer_after_path_changes(
    neutral_source: tuple[Path, TimestampFileMetadata], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, expected = neutral_source
    read = timestamp_projection._pinned_bytes

    def replace_after_read(root: Path, identity: PinnedParquetFile, maximum: int) -> bytes:
        payload = read(root, identity, maximum)
        (root / identity.path).write_bytes(b"UNIT replacement sentinel")
        return payload

    monkeypatch.setattr(timestamp_projection, "_pinned_bytes", replace_after_read)
    batches = tuple(iter_pinned_timestamps(root, expected, _LIMITS))

    assert tuple(value for batch in batches for value in batch.timestamps_ns) == _VALUES


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("relative_root", "root path must be absolute"),
        ("dotted_root", "root path must be absolute"),
        ("digest", "invalid digest"),
        ("rows", "declared row budget"),
        ("no_groups", "declared row-group budget"),
        ("excess_groups", "declared row-group budget"),
    ],
)
def test_invalid_requests_refuse_before_bytes(
    neutral_source: tuple[Path, TimestampFileMetadata],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    reason: str,
) -> None:
    root, expected = neutral_source
    limits = _LIMITS
    match fault:
        case "relative_root":
            root = Path("relative")
        case "dotted_root":
            root = root / ".." / root.name
        case "digest":
            expected = replace(expected, identity=replace(expected.identity, sha256="invalid"))
        case "rows":
            limits = replace(_LIMITS, max_rows=5)
        case "no_groups":
            expected = replace(expected, row_groups=())
        case "excess_groups":
            limits = replace(_LIMITS, max_row_groups=1)
        case _:
            pytest.fail("unknown request fault")
    _forbid(monkeypatch, "_pinned_bytes")

    with pytest.raises(TimestampProjectionRefused, match=reason) as caught:
        tuple(iter_pinned_timestamps(root, expected, limits))
    assert (caught.value.group, caught.value.row_offset) == (None, 0)


def test_pinned_byte_refusal_is_wrapped_before_footer_parse(
    neutral_source: tuple[Path, TimestampFileMetadata], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, expected = neutral_source
    expected = replace(expected, identity=replace(expected.identity, sha256="0" * 64))
    _forbid(monkeypatch, "_inspect_file")

    with pytest.raises(TimestampProjectionRefused, match="file digest mismatch") as caught:
        tuple(iter_pinned_timestamps(root, expected, _LIMITS))
    assert isinstance(caught.value.__cause__, TimestampMetadataRefused)


def test_changed_admitted_footer_refuses_before_pages(
    neutral_source: tuple[Path, TimestampFileMetadata], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, expected = neutral_source
    monkeypatch.setattr(
        pq.ParquetFile, "iter_batches", lambda *_a, **_k: pytest.fail("pages reached")
    )

    with pytest.raises(TimestampProjectionRefused, match="footer differs"):
        tuple(iter_pinned_timestamps(root, replace(expected, row_count=5), _LIMITS))


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("schema", "projected timestamp schema mismatch"),
        ("batch_rows", "physical batch row budget"),
        ("group_rows", "physical row budget"),
        ("nulls", "null physical timestamp"),
        ("empty", "physical row-group declaration mismatch"),
        ("arrow_error", "unreadable timestamp pages"),
    ],
)
def test_physical_batch_faults_refuse(
    neutral_source: tuple[Path, TimestampFileMetadata],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    reason: str,
) -> None:
    root, expected = neutral_source
    original = pq.ParquetFile.iter_batches
    if mode == "group_rows":
        first = replace(expected.row_groups[0], row_count=1)
        expected = replace(expected, row_groups=(first, expected.row_groups[1]))
        monkeypatch.setattr(timestamp_projection, "_inspect_file", lambda *_: expected)

    def faulty(source: pq.ParquetFile, **options: object):
        batch = next(original(source, **options))
        match mode:
            case "schema":
                yield SimpleNamespace(schema=pa.schema([]))
            case "batch_rows":
                yield SimpleNamespace(schema=batch.schema, column=batch.column, num_rows=3)
            case "group_rows":
                yield batch
            case "nulls":
                column = SimpleNamespace(type=batch.column(0).type, null_count=1)
                yield SimpleNamespace(schema=batch.schema, column=lambda _: column, num_rows=2)
            case "empty":
                return
            case "arrow_error":
                raise pa.ArrowInvalid("UNIT decoder-failure sentinel")
            case _:
                pytest.fail("unknown batch fault")

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", faulty)
    with pytest.raises(TimestampProjectionRefused, match=reason) as caught:
        tuple(iter_pinned_timestamps(root, expected, _LIMITS))
    assert caught.value.group == 0


@pytest.mark.parametrize(
    ("bound", "delta", "reason", "row_offset", "timestamp_ns"),
    [
        ("minimum_ns", 1, "physical timestamp outside declared bounds", 0, 0),
        ("maximum_ns", -2, "physical timestamp outside declared bounds", 1, 1),
        ("minimum_ns", -1, "physical row-group declaration mismatch", 3, None),
    ],
    ids=["narrowed-minimum", "narrowed-maximum", "widened-minimum"],
)
def test_physical_extrema_must_equal_declared_metadata(
    neutral_source: tuple[Path, TimestampFileMetadata],
    monkeypatch: pytest.MonkeyPatch,
    bound: str,
    delta: int,
    reason: str,
    row_offset: int,
    timestamp_ns: int | None,
) -> None:
    root, expected = neutral_source
    first = expected.row_groups[0]
    first = replace(first, **{bound: getattr(first, bound) + delta})
    expected = replace(expected, row_groups=(first, expected.row_groups[1]))
    monkeypatch.setattr(timestamp_projection, "_inspect_file", lambda *_: expected)

    with pytest.raises(TimestampProjectionRefused, match=reason) as caught:
        tuple(iter_pinned_timestamps(root, expected, _LIMITS))
    assert (caught.value.group, caught.value.row_offset) == (0, row_offset)
    assert caught.value.timestamp_ns == timestamp_ns


def test_file_level_row_declaration_mismatch_refuses_after_groups(
    neutral_source: tuple[Path, TimestampFileMetadata], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, expected = neutral_source
    expected = replace(expected, row_count=5)
    monkeypatch.setattr(timestamp_projection, "_inspect_file", lambda *_: expected)
    yielded: list[int] = []

    with pytest.raises(TimestampProjectionRefused, match="physical file declaration mismatch"):
        for batch in iter_pinned_timestamps(root, expected, _LIMITS):
            yielded.extend(batch.timestamps_ns)
    assert tuple(yielded) == _VALUES
