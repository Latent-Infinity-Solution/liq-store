"""Immutable contracts for pinned reads whose bounds must be enforceable."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from dataclasses import field as _footer_record_field
from datetime import UTC, datetime, timedelta
from struct import unpack_from
from typing import TYPE_CHECKING, Literal

from liq.store.exceptions import DataCorruptionError, StorageError

if TYPE_CHECKING:
    from pathlib import Path

    import polars as pl
    import pyarrow as pa

    from liq.store.timestamp_metadata import (
        PinnedParquetFile,
        TimestampFileMetadata,
        TimestampRowGroupMetadata,
        _PinnedSource,
        _PinnedSourceIdentity,
    )


class PinnedReadRefused(StorageError):
    """A requested read contract is invalid or cannot currently be enforced."""

    def __init__(
        self,
        reason_code: Literal[
            "invalid_contract", "unsupported_mode", "resource_limit", "deadline_exceeded"
        ],
    ) -> None:
        if reason_code not in (
            "invalid_contract",
            "unsupported_mode",
            "resource_limit",
            "deadline_exceeded",
        ):
            reason_code = "invalid_contract"
        self.reason_code = reason_code
        super().__init__(reason_code)


@dataclass(frozen=True, slots=True)
class ParquetProjection:
    """Half-open UTC projection. Supplying exact_types requires the entire ordered schema."""

    columns: tuple[str, ...]
    start_inclusive: datetime
    end_exclusive: datetime
    exact_types: tuple[pa.DataType, ...] | None = None

    def __post_init__(self) -> None:
        if (
            type(self.columns) is not tuple
            or not self.columns
            or any(type(column) is not str or not column for column in self.columns)
            or len(set(self.columns)) != len(self.columns)
            or "timestamp" not in self.columns
        ):
            raise PinnedReadRefused("invalid_contract")
        for bound in (self.start_inclusive, self.end_exclusive):
            if not isinstance(bound, datetime) or bound.utcoffset() != timedelta(0):
                raise PinnedReadRefused("invalid_contract")
        if self.start_inclusive >= self.end_exclusive:
            raise PinnedReadRefused("invalid_contract")
        if self.exact_types is not None:
            import pyarrow as pa

            if (
                type(self.exact_types) is not tuple
                or len(self.exact_types) != len(self.columns)
                or any(not isinstance(item, pa.DataType) for item in self.exact_types)
            ):
                raise PinnedReadRefused("invalid_contract")


@dataclass(frozen=True, slots=True)
class PinnedReadLimits:
    """Required positive integer bounds in the caller's monotonic clock domain."""

    max_source_size_bytes: int
    max_total_read_bytes: int
    max_source_opens: int
    max_decoded_rows: int
    max_output_rows: int
    max_row_groups: int
    max_row_group_uncompressed_bytes: int
    max_total_uncompressed_bytes: int
    batch_rows: int
    deadline_ns: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value <= 0:
                raise PinnedReadRefused("invalid_contract")


_PINNED_READ_CHUNK_BYTES = 1024 * 1024


class _PinnedReadBudget:
    """Per-invocation mutable accounting alongside immutable read limits."""

    def __init__(self, limits: PinnedReadLimits, *, clock_ns: Callable[[], int]) -> None:
        if type(limits) is not PinnedReadLimits or not callable(clock_ns):
            raise PinnedReadRefused("invalid_contract")
        limits.__post_init__()
        self.limits = limits
        self.clock_ns = clock_ns
        self.source_opens = 0
        self.total_read_bytes = 0

    def before_open(self) -> None:
        self.check_deadline()
        if self.source_opens >= self.limits.max_source_opens:
            raise PinnedReadRefused("resource_limit")
        self.source_opens += 1

    def before_read(self, remaining_bytes: int) -> int:
        if type(remaining_bytes) is not int or remaining_bytes <= 0:
            raise PinnedReadRefused("invalid_contract")
        self.check_deadline()
        available = self.limits.max_total_read_bytes - self.total_read_bytes
        if available <= 0:
            raise PinnedReadRefused("resource_limit")
        return min(remaining_bytes, available, _PINNED_READ_CHUNK_BYTES)

    def record_read(self, actual_bytes: int) -> None:
        if type(actual_bytes) is not int or actual_bytes < 0:
            raise PinnedReadRefused("invalid_contract")
        self.total_read_bytes += actual_bytes
        if self.total_read_bytes > self.limits.max_total_read_bytes:
            raise PinnedReadRefused("resource_limit")
        self.check_deadline()

    def check_deadline(self) -> None:
        self.now()

    def now(self) -> int:
        """Return one checked clock reading strictly before the deadline."""
        now = self.clock_ns()
        if type(now) is not int or now < 0:
            raise PinnedReadRefused("invalid_contract")
        if now >= self.limits.deadline_ns:
            raise PinnedReadRefused("deadline_exceeded")
        return now


@dataclass(frozen=True, slots=True)
class _CompactWireLimits:
    """Caller-declared logical wire, structural and payload-copy allowances."""

    max_input_bytes: int
    max_object_bytes: int
    max_header_bytes: int
    max_depth: int
    max_fields_per_struct: int
    max_total_fields: int
    max_items_per_container: int
    max_total_items: int
    max_string_bytes: int
    max_total_string_bytes: int
    max_varint_bytes: int
    max_total_wire_bytes: int
    max_work_units: int
    max_copied_payload_bytes: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value <= 0:
                raise PinnedReadRefused("invalid_contract")
        if self.max_varint_bytes > 10:
            raise PinnedReadRefused("invalid_contract")


class _CompactWireBudget:
    """Shared mutable accounting for cursors in one invocation."""

    def __init__(self, limits: _CompactWireLimits) -> None:
        if type(limits) is not _CompactWireLimits:
            raise PinnedReadRefused("invalid_contract")
        limits.__post_init__()
        self.limits = limits
        self.total_wire_bytes = 0
        self.work_units = 0
        self.total_fields = 0
        self.total_items = 0
        self.total_string_bytes = 0
        self.copied_payload_bytes = 0

    def _reserve(
        self,
        *,
        wire_bytes: int = 0,
        work_units: int = 0,
        field_count: int = 0,
        items: int = 0,
        string_bytes: int = 0,
        copied_bytes: int = 0,
    ) -> None:
        """Reserve all counters together before an internal bounded operation."""
        changes = (
            (self.total_wire_bytes, wire_bytes, self.limits.max_total_wire_bytes),
            (self.work_units, work_units, self.limits.max_work_units),
            (self.total_fields, field_count, self.limits.max_total_fields),
            (self.total_items, items, self.limits.max_total_items),
            (self.total_string_bytes, string_bytes, self.limits.max_total_string_bytes),
            (self.copied_payload_bytes, copied_bytes, self.limits.max_copied_payload_bytes),
        )
        if any(increment > maximum - current for current, increment, maximum in changes):
            raise PinnedReadRefused("resource_limit")
        self.total_wire_bytes += wire_bytes
        self.work_units += work_units
        self.total_fields += field_count
        self.total_items += items
        self.total_string_bytes += string_bytes
        self.copied_payload_bytes += copied_bytes


class _CompactWireMalformed(DataCorruptionError):
    """Wire refusal with a bounded message that contains no source values."""

    def __init__(self, reason_code: str) -> None:
        if reason_code not in (
            "truncated_wire",
            "noncanonical_wire",
            "invalid_wire",
            "schema_mismatch",
        ):
            reason_code = "invalid_wire"
        self.reason_code = reason_code
        super().__init__(reason_code)


@dataclass(frozen=True, slots=True)
class _CompactWireField:
    """One field identity, logical wire type and optional embedded boolean."""

    field_id: int
    wire_type: str
    boolean: bool | None


class _CompactWireStruct:
    """Mutable field identity and termination state for one bounded frame."""

    def __init__(self) -> None:
        self.last_id = 0
        self.seen_ids: set[int] = set()
        self.stopped = False


def _compact_wire_type(tag: int) -> str:
    match tag:
        case 1 | 2:
            return "bool"
        case 3:
            return "byte"
        case 4:
            return "i16"
        case 5:
            return "i32"
        case 6:
            return "i64"
        case 7:
            return "double"
        case 8:
            return "binary"
        case 9:
            return "list"
        case 12:
            return "struct"
        case _:
            raise _CompactWireMalformed("invalid_wire")


def _validate_compact_wire_type(wire_type: str) -> None:
    if type(wire_type) is not str or wire_type not in (
        "bool",
        "byte",
        "i16",
        "i32",
        "i64",
        "double",
        "binary",
        "list",
        "struct",
    ):
        raise PinnedReadRefused("invalid_contract")


class _CompactWireCursor:
    """Mutable cursor and structural state over one retained immutable buffer."""

    def __init__(
        self,
        payload: bytes,
        start: int,
        stop: int,
        budget: _CompactWireBudget,
        *,
        kind: str,
        fetch: Callable[[int, int], bytes] | None = None,
        page_budget: _PageBudget | None = None,
    ) -> None:
        if (
            type(payload) is not bytes
            or type(start) is not int
            or type(stop) is not int
            or type(budget) is not _CompactWireBudget
            or type(kind) is not str
            or kind not in ("footer", "page_header")
        ):
            raise PinnedReadRefused("invalid_contract")
        demand = fetch is not None or page_budget is not None
        if demand:
            if (
                kind != "page_header"
                or not callable(fetch)
                or type(page_budget) is not _PageBudget
                or getattr(page_budget, "wire_budget", None) is not budget
                or type(getattr(page_budget, "read_budget", None)) is not _PinnedReadBudget
                or payload != b""
                or start != 0
                or stop < 0
            ):
                raise PinnedReadRefused("invalid_contract")
        elif not 0 <= start <= stop <= len(payload):
            raise PinnedReadRefused("invalid_contract")
        if len(payload) > budget.limits.max_input_bytes:
            raise PinnedReadRefused("resource_limit")
        self.payload = payload
        self.start = start
        self.position = start
        self.stop = stop
        self.budget = budget
        self.kind = kind
        self._structs: list[_CompactWireStruct] = []
        self._pending_bool: bool | None = None
        self._fetch = fetch
        self._page_budget = page_budget

    def _ensure_available(self, size: int) -> None:
        if size > self.stop - self.position:
            raise _CompactWireMalformed("truncated_wire")

    def _consume(self, size: int, *, binary: bool = False, copy_binary: bool = True) -> int:
        """Reserve an entire read before advancing or copying any payload bytes."""
        self._ensure_available(size)
        consumed = self.position - self.start
        limits = self.budget.limits
        if (
            size > limits.max_object_bytes - consumed
            or (self.kind == "page_header" and size > limits.max_header_bytes - consumed)
            or (binary and size > limits.max_string_bytes)
            or (self._fetch is not None and size > limits.max_input_bytes - self.position)
        ):
            raise PinnedReadRefused("resource_limit")
        self.budget._reserve(
            wire_bytes=size,
            work_units=size,
            string_bytes=size if binary else 0,
            copied_bytes=size if binary and copy_binary else 0,
        )
        if self._fetch is not None:
            self._refill_demand(size, copy_bytes=size if binary and copy_binary else 0)
        previous = self.position
        self.position += size
        return previous

    def _refill_demand(self, size: int, *, copy_bytes: int) -> None:
        pages = self._page_budget
        fetch = self._fetch
        if type(pages) is not _PageBudget or fetch is None:
            raise PinnedReadRefused("invalid_contract")
        pages.reserve(_PageCharge(allocation_bytes=copy_bytes, work_units=1))
        required = self.position + size
        read = pages.read_budget
        if required - len(self.payload) > read.limits.max_total_read_bytes - read.total_read_bytes:
            raise PinnedReadRefused("resource_limit")
        while len(self.payload) < required:
            start = len(self.payload)
            length = read.before_read(required - start)
            replacement = start + length
            self.budget._reserve(copied_bytes=replacement, work_units=replacement)
            pages.reserve(_PageCharge(allocation_bytes=length + replacement, work_units=1))
            segment = fetch(start, length)
            if type(segment) is not bytes or len(segment) != length:
                raise PinnedReadRefused("invalid_contract")
            pages.reserve(_PageCharge(work_units=1))
            self.payload = self.payload + segment
        read.check_deadline()

    def _unsigned_byte(self) -> int:
        position = self._consume(1)
        return self.payload[position]

    def _varint(self, width: int) -> int:
        value = 0
        for index in range((width + 6) // 7):
            if index >= self.budget.limits.max_varint_bytes:
                raise PinnedReadRefused("resource_limit")
            byte = self._unsigned_byte()
            payload = byte & 0x7F
            remaining = width - index * 7
            if remaining < 7 and (payload >= 1 << remaining or byte & 0x80):
                raise _CompactWireMalformed("invalid_wire")
            value |= payload << (index * 7)
            if not byte & 0x80:
                if index and payload == 0:
                    raise _CompactWireMalformed("noncanonical_wire")
                return value
        raise _CompactWireMalformed("invalid_wire")

    def _signed_integer(self, width: int) -> int:
        value = self._varint(width)
        return (value >> 1) ^ -(value & 1)

    def begin_struct(self) -> None:
        if self._pending_bool is not None or self._structs and self._structs[-1].stopped:
            raise _CompactWireMalformed("invalid_wire")
        self.budget._reserve(work_units=1)
        if len(self._structs) >= self.budget.limits.max_depth:
            raise PinnedReadRefused("resource_limit")
        self._structs.append(_CompactWireStruct())

    def read_field(self, allowed_fields: dict[int, str]) -> _CompactWireField | None:
        if type(allowed_fields) is not dict:
            raise PinnedReadRefused("invalid_contract")
        if len(allowed_fields) > self.budget.limits.max_fields_per_struct:
            raise PinnedReadRefused("resource_limit")
        self.budget._reserve(work_units=len(allowed_fields))
        for field_id, wire_type in allowed_fields.items():
            if type(field_id) is not int or not 0 < field_id <= 32767:
                raise PinnedReadRefused("invalid_contract")
            _validate_compact_wire_type(wire_type)
        if not self._structs or self._pending_bool is not None or self._structs[-1].stopped:
            raise _CompactWireMalformed("invalid_wire")
        self.budget._reserve(work_units=1)
        header = self._unsigned_byte()
        tag = header & 0x0F
        frame = self._structs[-1]
        if tag == 0:
            if header != 0:
                raise _CompactWireMalformed("noncanonical_wire")
            frame.stopped = True
            return None
        if len(frame.seen_ids) >= self.budget.limits.max_fields_per_struct:
            raise PinnedReadRefused("resource_limit")
        self.budget._reserve(field_count=1)
        wire_type = _compact_wire_type(tag)
        delta = header >> 4
        if delta:
            field_id = frame.last_id + delta
        else:
            field_id = self.read_i16()
            if 1 <= field_id - frame.last_id <= 15:
                raise _CompactWireMalformed("noncanonical_wire")
        if not 0 < field_id <= 32767:
            raise _CompactWireMalformed("invalid_wire")
        if field_id in frame.seen_ids or allowed_fields.get(field_id) != wire_type:
            raise _CompactWireMalformed("schema_mismatch")
        frame.last_id = field_id
        frame.seen_ids.add(field_id)
        boolean = tag == 1 if wire_type == "bool" else None
        self._pending_bool = boolean
        return _CompactWireField(field_id, wire_type, boolean)

    def end_struct(self) -> None:
        if not self._structs or not self._structs[-1].stopped or self._pending_bool is not None:
            raise _CompactWireMalformed("invalid_wire")
        self._structs.pop()

    def read_bool(self) -> bool:
        if self._pending_bool is not None:
            value = self._pending_bool
            self._pending_bool = None
            return value
        match self._unsigned_byte():
            case 1:
                return True
            case 2:
                return False
            case _:
                raise _CompactWireMalformed("invalid_wire")

    def read_byte(self) -> int:
        value = self._unsigned_byte()
        return value - 256 if value >= 128 else value

    def read_i16(self) -> int:
        return self._signed_integer(16)

    def read_i32(self) -> int:
        return self._signed_integer(32)

    def read_i64(self) -> int:
        return self._signed_integer(64)

    def read_double(self) -> float:
        position = self._consume(8)
        return unpack_from("<d", self.payload, position)[0]

    def read_binary(self) -> bytes:
        length = self._varint(31)
        start = self._consume(length, binary=True)
        return self.payload[start : self.position]

    def read_binary_span(self) -> tuple[int, int]:
        """Return the retained binary body interval without copying its bytes."""
        length = self._varint(31)
        start = self._consume(length, binary=True, copy_binary=False)
        return start, self.position

    def read_list_header(self, expected_element_type: str) -> tuple[str, int]:
        _validate_compact_wire_type(expected_element_type)
        header = self._unsigned_byte()
        if header & 0x0F == 2:
            raise _CompactWireMalformed("noncanonical_wire")
        wire_type = _compact_wire_type(header & 0x0F)
        if wire_type != expected_element_type:
            raise _CompactWireMalformed("schema_mismatch")
        count = header >> 4
        if count == 15:
            count = self._varint(31)
            if count < 15:
                raise _CompactWireMalformed("noncanonical_wire")
        if count > self.budget.limits.max_items_per_container:
            raise PinnedReadRefused("resource_limit")
        self.budget._reserve(items=count, work_units=count)
        return wire_type, count

    def finish(self, *, require_exhausted: bool) -> None:
        if type(require_exhausted) is not bool:
            raise PinnedReadRefused("invalid_contract")
        if self._structs or self._pending_bool is not None:
            raise _CompactWireMalformed("invalid_wire")
        if require_exhausted and self.position != self.stop:
            raise _CompactWireMalformed("invalid_wire")


@dataclass(frozen=True, slots=True)
class PinnedReadReceipt:
    """Completed I/O and decode counters; no live accumulator is returned.

    ``memory_basis`` records that decode memory rests on the pinned input, not on enforcement.
    """

    source_size_bytes: int
    total_read_bytes: int
    source_opens: int
    decoded_rows: int
    output_rows: int
    row_groups: int
    total_uncompressed_bytes: int
    completed_ns: int
    decoder: str
    memory_basis: Literal["UNENFORCED_PINNED_INPUT"]


@dataclass(frozen=True, slots=True)
class PinnedParquetRead:
    """Completed read envelope, published only after source-wide verification.

    The envelope and receipt are immutable; the frame remains a Polars value.
    The reader constructs this result last, only after every gate has passed.
    """

    frame: pl.DataFrame
    identity: PinnedParquetFile
    receipt: PinnedReadReceipt
    projection: ParquetProjection
    complete: Literal[True]


def read_pinned_parquet(
    root: Path,
    expected: TimestampFileMetadata,
    projection: ParquetProjection,
    limits: PinnedReadLimits,
    *,
    clock_ns: Callable[[], int],
) -> PinnedParquetRead:
    """Read one pinned whole buffer; every gate precedes decode, then publication.

    Recorded residuals, never enforcement: native decode and output-conversion allocation is
    not bounded by this code or an OS cap; the deadline cannot interrupt a native call; and the
    footer is parsed natively, after the whole-source digest is verified.
    """
    from liq.store.timestamp_metadata import TimestampMetadataRefused, _pinned_bytes

    # (1) Contract and caller declarations, before any clock or filesystem callback.
    budget = _PinnedReadBudget(limits, clock_ns=clock_ns)
    interval = _pinned_declaration(root, expected, projection, budget)
    # (2) Budgeted whole read: size is refused before reading, SHA-256 before any parser.
    payload = _pinned_bytes(root, expected.identity, limits.max_source_size_bytes, budget=budget)
    # (3) Declaration gates on the verified buffer, before any decoder call.
    types, scale, projected_bytes = _pinned_footer_gate(payload, expected, projection, limits)

    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq

    # (4) Projected decode of that one buffer; (5) value gates before publication.
    tables: list[pa.Table] = []
    try:
        with pq.ParquetFile(pa.BufferReader(payload)) as source:
            for group in expected.row_groups:
                budget.check_deadline()
                table = source.read_row_group(
                    group.index, columns=list(projection.columns), use_threads=False
                )
                _pinned_value_gate(table, group, projection.columns, types, scale, interval)
                tables.append(table)
    except (pa.ArrowInvalid, pa.ArrowIOError, NotImplementedError) as exc:
        raise TimestampMetadataRefused("unreadable timestamp pages") from exc
    table = pa.concat_tables(tables)
    frame = pl.DataFrame(table)
    # (6) Final deadline check; the result is constructed last.
    completed = budget.now()
    receipt = PinnedReadReceipt(
        len(payload),
        budget.total_read_bytes,
        budget.source_opens,
        table.num_rows,
        frame.height,
        len(tables),
        projected_bytes,
        completed,
        "pyarrow==" + pa.__version__,
        "UNENFORCED_PINNED_INPUT",
    )
    return PinnedParquetRead(frame, expected.identity, receipt, projection, True)


_UNIX_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_TIMESTAMP_SCALE = {"ms": 1_000_000, "us": 1_000, "ns": 1}


def _utc_ns(value: datetime) -> int:
    delta = value - _UNIX_EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _pinned_declaration(
    root: Path,
    expected: TimestampFileMetadata,
    projection: ParquetProjection,
    budget: _PinnedReadBudget,
) -> tuple[int, int]:
    """Check every input-decidable contract; no clock or filesystem callback runs."""
    from liq.store.timestamp_metadata import (
        TimestampFileMetadata,
        TimestampRowGroupMetadata,
        _validate_pinned_source,
    )

    limits = budget.limits
    if type(projection) is not ParquetProjection or type(expected) is not TimestampFileMetadata:
        raise PinnedReadRefused("invalid_contract")
    projection.__post_init__()
    _validate_pinned_source(root, expected.identity, limits.max_source_size_bytes, budget)
    groups = expected.row_groups
    if type(groups) is not tuple or type(expected.row_count) is not int:
        raise PinnedReadRefused("invalid_contract")
    if not 0 < len(groups) <= limits.max_row_groups or expected.row_count > min(
        limits.max_decoded_rows, limits.max_output_rows
    ):
        raise PinnedReadRefused("resource_limit")
    for position, group in enumerate(groups):
        if (
            type(group) is not TimestampRowGroupMetadata
            or any(
                type(value) is not int
                for value in (group.index, group.row_count, group.minimum_ns, group.maximum_ns)
            )
            or group.index != position
            or group.row_count <= 0
            or group.minimum_ns > group.maximum_ns
        ):
            raise PinnedReadRefused("invalid_contract")
    if sum(group.row_count for group in groups) != expected.row_count:
        raise PinnedReadRefused("invalid_contract")
    start, end = _utc_ns(projection.start_inclusive), _utc_ns(projection.end_exclusive)
    # A projection narrower than the declared extent would need a row filter: unsupported.
    if any(group.minimum_ns < start or group.maximum_ns >= end for group in groups):
        raise PinnedReadRefused("unsupported_mode")
    return start, end


def _pinned_footer_gate(
    payload: bytes,
    expected: TimestampFileMetadata,
    projection: ParquetProjection,
    limits: PinnedReadLimits,
) -> tuple[list[pa.DataType], int, int]:
    """Gate the verified footer against the declaration and projection before any decode."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from liq.store.timestamp_metadata import TimestampMetadataRefused, _inspect_file

    try:
        metadata = pq.read_metadata(pa.BufferReader(payload))
        arrow = metadata.schema.to_arrow_schema()
    except (pa.ArrowInvalid, pa.ArrowIOError, NotImplementedError) as exc:
        raise TimestampMetadataRefused("unreadable timestamp footer") from exc
    paths = [metadata.schema.column(index).path for index in range(metadata.num_columns)]
    if projection.exact_types is not None and (
        tuple(arrow.names) != projection.columns
        or tuple(paths) != projection.columns
        or tuple(arrow.types) != projection.exact_types
    ):
        raise PinnedReadRefused("invalid_contract")
    leaves: list[int] = []
    for name in projection.columns:
        if len(arrow.get_all_field_indices(name)) != 1:
            raise PinnedReadRefused("invalid_contract")
        if pa.types.is_nested(arrow.field(name).type) or paths.count(name) != 1:
            raise PinnedReadRefused("unsupported_mode")
        leaves.append(paths.index(name))
    if metadata.num_row_groups != len(expected.row_groups):
        raise TimestampMetadataRefused("footer differs from admitted declaration")
    groups = [metadata.row_group(index) for index in range(metadata.num_row_groups)]
    if any(group.column(leaf).file_path for group in groups for leaf in leaves):
        raise PinnedReadRefused("unsupported_mode")
    if _inspect_file(payload, expected.identity, limits.max_row_groups) != expected:
        raise TimestampMetadataRefused("footer differs from admitted declaration")
    sizes = [sum(group.column(leaf).total_uncompressed_size for leaf in leaves) for group in groups]
    if (
        max(sizes) > limits.max_row_group_uncompressed_bytes
        or sum(sizes) > limits.max_total_uncompressed_bytes
    ):
        raise PinnedReadRefused("resource_limit")
    types = [arrow.field(name).type for name in projection.columns]
    return types, _TIMESTAMP_SCALE[arrow.field("timestamp").type.unit], sum(sizes)


def _pinned_value_gate(
    table: pa.Table,
    group: TimestampRowGroupMetadata,
    columns: tuple[str, ...],
    types: list[pa.DataType],
    scale: int,
    interval: tuple[int, int],
) -> None:
    """Refuse a decoded group that differs from its declaration; rows are never filtered."""
    import pyarrow as pa

    from liq.store.timestamp_metadata import TimestampMetadataRefused

    if table.num_rows != group.row_count:
        raise TimestampMetadataRefused("decoded rows differ from declaration")
    if table.column_names != list(columns) or table.schema.types != types:
        raise TimestampMetadataRefused("decoded schema differs from declaration")
    stamps = table.column("timestamp")
    if stamps.null_count:
        raise TimestampMetadataRefused("null physical timestamp")
    # Stored values compare exactly; the row count is already bounded by the declaration.
    stored = stamps.cast(pa.int64()).to_pylist()
    low, high = min(stored) * scale, max(stored) * scale
    start, end = interval
    if low < max(group.minimum_ns, start) or high > group.maximum_ns or high >= end:
        raise TimestampMetadataRefused("decoded timestamp outside declaration")


_FooterKind = Literal[
    "FileMetaData",
    "SchemaElement",
    "RowGroup",
    "ColumnChunk",
    "ColumnMetaData",
    "KeyValue",
    "SortingColumn",
    "PageEncodingStats",
    "ColumnOrder",
    "TypeDefinedOrder",
    "LogicalType",
    "DecimalType",
    "TimeType",
    "TimestampType",
    "TimeUnit",
    "IntType",
    "VariantType",
    "GeometryType",
    "GeographyType",
    "StringType",
    "MapType",
    "ListType",
    "EnumType",
    "DateType",
    "NullType",
    "JsonType",
    "BsonType",
    "UUIDType",
    "Float16Type",
    "MilliSeconds",
    "MicroSeconds",
    "NanoSeconds",
    "ColumnCryptoMetaData",
    "EncryptionWithFooterKey",
    "EncryptionWithColumnKey",
    "EncryptionAlgorithm",
    "AesGcmV1",
    "AesGcmCtrV1",
    "FileCryptoMetaData",
    "Statistics",
    "SizeStatistics",
    "GeospatialStatistics",
    "BoundingBox",
]
_FooterWireType = Literal["bool", "byte", "i16", "i32", "i64", "double", "binary", "struct", "list"]


@dataclass(frozen=True, slots=True, repr=False)
class _FooterLimits:
    max_schema_nodes: int
    max_schema_depth: int
    max_leaf_columns: int
    max_row_groups: int
    max_total_column_chunks: int
    max_total_containers: int
    max_total_metadata_entries: int
    max_total_retained_records: int
    max_semantic_work_units: int
    max_span_comparison_bytes: int

    def __post_init__(self) -> None:
        for declaration in fields(self):
            value = getattr(self, declaration.name)
            if type(value) is not int or value <= 0:
                raise PinnedReadRefused("invalid_contract")


@dataclass(frozen=True, slots=True, repr=False)
class _FooterCharge:
    schema_nodes: int = 0
    leaf_columns: int = 0
    row_groups: int = 0
    total_column_chunks: int = 0
    total_containers: int = 0
    total_metadata_entries: int = 0
    total_retained_records: int = 0
    semantic_work_units: int = 0
    span_comparison_bytes: int = 0

    def __post_init__(self) -> None:
        for declaration in fields(self):
            value = getattr(self, declaration.name)
            if type(value) is not int or value < 0:
                raise PinnedReadRefused("invalid_contract")


class _FooterBudget:
    """Invocation-owned mutable footer accounting."""

    def __init__(self, *, wire_budget: _CompactWireBudget, limits: _FooterLimits) -> None:
        if type(wire_budget) is not _CompactWireBudget or type(limits) is not _FooterLimits:
            raise PinnedReadRefused("invalid_contract")
        limits.__post_init__()
        self.wire_budget = wire_budget
        self.limits = limits
        self.schema_nodes = 0
        self.leaf_columns = 0
        self.row_groups = 0
        self.total_column_chunks = 0
        self.total_containers = 0
        self.total_metadata_entries = 0
        self.total_retained_records = 0
        self.semantic_work_units = 0
        self.span_comparison_bytes = 0
        self.schema_depth_peak = 0
        self.active_schema_depth = 0

    def reserve(self, charge: _FooterCharge) -> None:
        if type(charge) is not _FooterCharge:
            raise PinnedReadRefused("invalid_contract")
        charge.__post_init__()
        for axis in fields(charge):
            current = getattr(self, axis.name)
            increment = getattr(charge, axis.name)
            limit = getattr(self.limits, "max_" + axis.name)
            if increment > limit - current:
                raise PinnedReadRefused("resource_limit")
        for axis in fields(charge):
            setattr(self, axis.name, getattr(self, axis.name) + getattr(charge, axis.name))

    def push_schema(self) -> None:
        if self.active_schema_depth >= self.limits.max_schema_depth:
            raise PinnedReadRefused("resource_limit")
        self.reserve(_FooterCharge(total_retained_records=1, semantic_work_units=1))
        self.active_schema_depth += 1
        self.schema_depth_peak = max(self.schema_depth_peak, self.active_schema_depth)

    def pop_schema(self) -> None:
        if self.active_schema_depth == 0:
            raise PinnedReadRefused("invalid_contract")
        self.reserve(_FooterCharge(semantic_work_units=1))
        self.active_schema_depth -= 1


@dataclass(frozen=True, slots=True, repr=False)
class _FooterExtent:
    source_size: int
    footer_start: int
    footer_end: int

    def __post_init__(self) -> None:
        if (
            type(self.source_size) is not int
            or type(self.footer_start) is not int
            or type(self.footer_end) is not int
            or not 0 <= self.footer_start < self.footer_end <= self.source_size
        ):
            raise PinnedReadRefused("invalid_contract")


@dataclass(frozen=True, slots=True, repr=False)
class _FooterSpan:
    start: int
    end: int


@dataclass(frozen=True, slots=True, repr=False)
class _FooterField:
    field_id: int
    value: _FooterValue


@dataclass(frozen=True, slots=True, repr=False)
class _FooterNode:
    kind: _FooterKind
    fields: tuple[_FooterField, ...]


@dataclass(frozen=True, slots=True, repr=False)
class _FooterList:
    element_type: _FooterWireType
    values: tuple[_FooterValue, ...]


_FooterValue = bool | int | _FooterSpan | _FooterNode | _FooterList | Literal["opaque"]


@dataclass(frozen=True, slots=True, repr=False)
class _FooterDocument:
    root: _FooterNode
    payload: bytes
    extent: _FooterExtent
    budget: _FooterBudget = _footer_record_field(repr=False, compare=False)
    read_eligible: Literal[False] = False


@dataclass(frozen=True, slots=True)
class _FooterFieldSpec:
    field_id: int
    wire_type: _FooterWireType
    required: bool
    element_type: _FooterWireType | None
    child_kind: _FooterKind | None
    enum_domain: tuple[int, ...] | None
    opaque: bool


@dataclass(frozen=True, slots=True)
class _FooterStructSpec:
    kind: _FooterKind
    fields: tuple[_FooterFieldSpec, ...]
    union: bool = False


def _footer_field(
    field_id: int,
    wire_type: _FooterWireType,
    *,
    required: bool = False,
    element_type: _FooterWireType | None = None,
    child_kind: _FooterKind | None = None,
    enum_domain: tuple[int, ...] | None = None,
    opaque: bool = False,
) -> _FooterFieldSpec:
    return _FooterFieldSpec(
        field_id, wire_type, required, element_type, child_kind, enum_domain, opaque
    )


_FOOTER_TYPES = tuple(range(8))
_FOOTER_ENCODINGS = (0, 2, 3, 4, 5, 6, 7, 8, 9)
_FOOTER_SPECS = (
    _FooterStructSpec(
        "FileMetaData",
        (
            _footer_field(1, "i32", required=True),
            _footer_field(
                2, "list", required=True, element_type="struct", child_kind="SchemaElement"
            ),
            _footer_field(3, "i64", required=True),
            _footer_field(4, "list", required=True, element_type="struct", child_kind="RowGroup"),
            _footer_field(5, "list", element_type="struct", child_kind="KeyValue"),
            _footer_field(6, "binary", opaque=True),
            _footer_field(7, "list", element_type="struct", child_kind="ColumnOrder"),
            _footer_field(8, "struct", child_kind="EncryptionAlgorithm"),
            _footer_field(9, "binary", opaque=True),
        ),
    ),
    _FooterStructSpec(
        "SchemaElement",
        (
            _footer_field(1, "i32", enum_domain=_FOOTER_TYPES),
            _footer_field(2, "i32"),
            _footer_field(3, "i32", enum_domain=(0, 1, 2)),
            _footer_field(4, "binary", required=True),
            _footer_field(5, "i32"),
            _footer_field(6, "i32", enum_domain=tuple(range(22))),
            _footer_field(7, "i32"),
            _footer_field(8, "i32"),
            _footer_field(9, "i32"),
            _footer_field(10, "struct", child_kind="LogicalType"),
        ),
    ),
    _FooterStructSpec(
        "RowGroup",
        (
            _footer_field(
                1, "list", required=True, element_type="struct", child_kind="ColumnChunk"
            ),
            _footer_field(2, "i64", required=True),
            _footer_field(3, "i64", required=True),
            _footer_field(4, "list", element_type="struct", child_kind="SortingColumn"),
            _footer_field(5, "i64"),
            _footer_field(6, "i64"),
            _footer_field(7, "i16"),
        ),
    ),
    _FooterStructSpec(
        "ColumnChunk",
        (
            _footer_field(1, "binary"),
            _footer_field(2, "i64", required=True),
            _footer_field(3, "struct", child_kind="ColumnMetaData"),
            _footer_field(4, "i64"),
            _footer_field(5, "i32"),
            _footer_field(6, "i64"),
            _footer_field(7, "i32"),
            _footer_field(8, "struct", child_kind="ColumnCryptoMetaData"),
            _footer_field(9, "binary", opaque=True),
        ),
    ),
    _FooterStructSpec(
        "ColumnMetaData",
        (
            _footer_field(1, "i32", required=True, enum_domain=_FOOTER_TYPES),
            _footer_field(
                2, "list", required=True, element_type="i32", enum_domain=_FOOTER_ENCODINGS
            ),
            _footer_field(3, "list", required=True, element_type="binary"),
            _footer_field(4, "i32", required=True, enum_domain=tuple(range(8))),
            _footer_field(5, "i64", required=True),
            _footer_field(6, "i64", required=True),
            _footer_field(7, "i64", required=True),
            _footer_field(8, "list", element_type="struct", child_kind="KeyValue"),
            _footer_field(9, "i64", required=True),
            _footer_field(10, "i64"),
            _footer_field(11, "i64"),
            _footer_field(12, "struct", child_kind="Statistics", opaque=True),
            _footer_field(13, "list", element_type="struct", child_kind="PageEncodingStats"),
            _footer_field(14, "i64"),
            _footer_field(15, "i32"),
            _footer_field(16, "struct", child_kind="SizeStatistics", opaque=True),
            _footer_field(17, "struct", child_kind="GeospatialStatistics", opaque=True),
        ),
    ),
    _FooterStructSpec(
        "KeyValue",
        (
            _footer_field(1, "binary", required=True),
            _footer_field(2, "binary", opaque=True),
        ),
    ),
    _FooterStructSpec(
        "SortingColumn",
        (
            _footer_field(1, "i32", required=True),
            _footer_field(2, "bool", required=True),
            _footer_field(3, "bool", required=True),
        ),
    ),
    _FooterStructSpec(
        "PageEncodingStats",
        (
            _footer_field(1, "i32", required=True, enum_domain=(0, 1, 2, 3)),
            _footer_field(2, "i32", required=True, enum_domain=_FOOTER_ENCODINGS),
            _footer_field(3, "i32", required=True),
        ),
    ),
    _FooterStructSpec(
        "ColumnOrder", (_footer_field(1, "struct", child_kind="TypeDefinedOrder"),), union=True
    ),
    _FooterStructSpec(
        "LogicalType",
        (
            _footer_field(1, "struct", child_kind="StringType"),
            _footer_field(2, "struct", child_kind="MapType"),
            _footer_field(3, "struct", child_kind="ListType"),
            _footer_field(4, "struct", child_kind="EnumType"),
            _footer_field(5, "struct", child_kind="DecimalType"),
            _footer_field(6, "struct", child_kind="DateType"),
            _footer_field(7, "struct", child_kind="TimeType"),
            _footer_field(8, "struct", child_kind="TimestampType"),
            _footer_field(10, "struct", child_kind="IntType"),
            _footer_field(11, "struct", child_kind="NullType"),
            _footer_field(12, "struct", child_kind="JsonType"),
            _footer_field(13, "struct", child_kind="BsonType"),
            _footer_field(14, "struct", child_kind="UUIDType"),
            _footer_field(15, "struct", child_kind="Float16Type"),
            _footer_field(16, "struct", child_kind="VariantType"),
            _footer_field(17, "struct", child_kind="GeometryType"),
            _footer_field(18, "struct", child_kind="GeographyType"),
        ),
        union=True,
    ),
    _FooterStructSpec(
        "DecimalType",
        (
            _footer_field(1, "i32", required=True),
            _footer_field(2, "i32", required=True),
        ),
    ),
    _FooterStructSpec(
        "TimeType",
        (
            _footer_field(1, "bool", required=True),
            _footer_field(2, "struct", required=True, child_kind="TimeUnit"),
        ),
    ),
    _FooterStructSpec(
        "TimestampType",
        (
            _footer_field(1, "bool", required=True),
            _footer_field(2, "struct", required=True, child_kind="TimeUnit"),
        ),
    ),
    _FooterStructSpec(
        "TimeUnit",
        (
            _footer_field(1, "struct", child_kind="MilliSeconds"),
            _footer_field(2, "struct", child_kind="MicroSeconds"),
            _footer_field(3, "struct", child_kind="NanoSeconds"),
        ),
        union=True,
    ),
    _FooterStructSpec(
        "IntType",
        (
            _footer_field(1, "byte", required=True),
            _footer_field(2, "bool", required=True),
        ),
    ),
    _FooterStructSpec("VariantType", (_footer_field(1, "byte"),)),
    _FooterStructSpec("GeometryType", (_footer_field(1, "binary", opaque=True),)),
    _FooterStructSpec(
        "GeographyType",
        (
            _footer_field(1, "binary", opaque=True),
            _footer_field(2, "i32", enum_domain=(0, 1, 2, 3, 4)),
        ),
    ),
    _FooterStructSpec(
        "ColumnCryptoMetaData",
        (
            _footer_field(1, "struct", child_kind="EncryptionWithFooterKey"),
            _footer_field(2, "struct", child_kind="EncryptionWithColumnKey"),
        ),
        union=True,
    ),
    _FooterStructSpec(
        "EncryptionWithColumnKey",
        (
            _footer_field(1, "list", required=True, element_type="binary"),
            _footer_field(2, "binary", opaque=True),
        ),
    ),
    _FooterStructSpec(
        "EncryptionAlgorithm",
        (
            _footer_field(1, "struct", child_kind="AesGcmV1"),
            _footer_field(2, "struct", child_kind="AesGcmCtrV1"),
        ),
        union=True,
    ),
    _FooterStructSpec(
        "AesGcmV1",
        (
            _footer_field(1, "binary", opaque=True),
            _footer_field(2, "binary", opaque=True),
            _footer_field(3, "bool"),
        ),
    ),
    _FooterStructSpec(
        "AesGcmCtrV1",
        (
            _footer_field(1, "binary", opaque=True),
            _footer_field(2, "binary", opaque=True),
            _footer_field(3, "bool"),
        ),
    ),
    _FooterStructSpec(
        "Statistics",
        (
            _footer_field(1, "binary", opaque=True),
            _footer_field(2, "binary", opaque=True),
            _footer_field(3, "i64", opaque=True),
            _footer_field(4, "i64", opaque=True),
            _footer_field(5, "binary", opaque=True),
            _footer_field(6, "binary", opaque=True),
            _footer_field(7, "bool", opaque=True),
            _footer_field(8, "bool", opaque=True),
        ),
    ),
    _FooterStructSpec(
        "SizeStatistics",
        (
            _footer_field(1, "i64", opaque=True),
            _footer_field(2, "list", element_type="i64", opaque=True),
            _footer_field(3, "list", element_type="i64", opaque=True),
        ),
    ),
    _FooterStructSpec(
        "GeospatialStatistics",
        (
            _footer_field(1, "struct", child_kind="BoundingBox", opaque=True),
            _footer_field(2, "list", element_type="i32", opaque=True),
        ),
    ),
    _FooterStructSpec(
        "BoundingBox",
        (
            _footer_field(1, "double", required=True, opaque=True),
            _footer_field(2, "double", required=True, opaque=True),
            _footer_field(3, "double", required=True, opaque=True),
            _footer_field(4, "double", required=True, opaque=True),
            _footer_field(5, "double", opaque=True),
            _footer_field(6, "double", opaque=True),
            _footer_field(7, "double", opaque=True),
            _footer_field(8, "double", opaque=True),
        ),
    ),
    _FooterStructSpec("TypeDefinedOrder", ()),
    _FooterStructSpec("StringType", ()),
    _FooterStructSpec("MapType", ()),
    _FooterStructSpec("ListType", ()),
    _FooterStructSpec("EnumType", ()),
    _FooterStructSpec("DateType", ()),
    _FooterStructSpec("NullType", ()),
    _FooterStructSpec("JsonType", ()),
    _FooterStructSpec("BsonType", ()),
    _FooterStructSpec("UUIDType", ()),
    _FooterStructSpec("Float16Type", ()),
    _FooterStructSpec("MilliSeconds", ()),
    _FooterStructSpec("MicroSeconds", ()),
    _FooterStructSpec("NanoSeconds", ()),
    _FooterStructSpec("EncryptionWithFooterKey", ()),
)
_FOOTER_BY_KIND = {spec.kind: spec for spec in _FOOTER_SPECS}
_FOOTER_FIELD_BY_ID = {
    spec.kind: {item.field_id: item for item in spec.fields} for spec in _FOOTER_SPECS
}
_FOOTER_ALLOWED_FIELDS: dict[_FooterKind, dict[int, str]] = {
    spec.kind: {item.field_id: item.wire_type for item in spec.fields} for spec in _FOOTER_SPECS
}
_FOOTER_REQUIRED = {
    spec.kind: sum(1 << item.field_id for item in spec.fields if item.required)
    for spec in _FOOTER_SPECS
}


@dataclass(slots=True, repr=False)
class _FooterStructFrame:
    """Mutable structural bookkeeping and bounded retained fields."""

    spec: _FooterStructSpec
    field_id: int
    opaque: bool
    retained: list[_FooterField] | None
    seen: int = 0
    members: int = 0


@dataclass(slots=True, repr=False)
class _FooterListFrame:
    """Mutable count and bounded retained items for one declared list."""

    spec: _FooterFieldSpec
    field_id: int
    opaque: bool
    remaining: int
    element_type: _FooterWireType
    retained: list[_FooterValue] | None


_FooterFrame = _FooterStructFrame | _FooterListFrame


def _footer_push_struct(
    stack: list[_FooterFrame],
    cursor: _CompactWireCursor,
    budget: _FooterBudget,
    kind: _FooterKind | None,
    field_id: int,
    opaque: bool,
) -> None:
    if kind is None:
        raise _CompactWireMalformed("schema_mismatch")
    budget.reserve(
        _FooterCharge(
            total_retained_records=2 if opaque else 3,
            semantic_work_units=1,
        )
    )
    cursor.begin_struct()
    stack.append(
        _FooterStructFrame(_FOOTER_BY_KIND[kind], field_id, opaque, None if opaque else [])
    )


def _footer_push_list(
    stack: list[_FooterFrame],
    cursor: _CompactWireCursor,
    budget: _FooterBudget,
    parent_kind: _FooterKind,
    spec: _FooterFieldSpec,
    opaque: bool,
) -> None:
    element_type = spec.element_type
    if element_type is None:
        raise _CompactWireMalformed("schema_mismatch")
    budget.reserve(_FooterCharge(semantic_work_units=1))
    _, count = cursor.read_list_header(element_type)
    budget.reserve(
        _FooterCharge(
            schema_nodes=count if parent_kind == "FileMetaData" and spec.field_id == 2 else 0,
            row_groups=count if parent_kind == "FileMetaData" and spec.field_id == 4 else 0,
            total_column_chunks=count if parent_kind == "RowGroup" and spec.field_id == 1 else 0,
            total_metadata_entries=count
            if (
                parent_kind == "FileMetaData"
                and spec.field_id == 5
                or parent_kind == "ColumnMetaData"
                and spec.field_id == 8
            )
            else 0,
            total_containers=1,
            total_retained_records=2 if opaque else 3,
            semantic_work_units=count + 1,
        )
    )
    stack.append(
        _FooterListFrame(spec, spec.field_id, opaque, count, element_type, None if opaque else [])
    )


def _footer_scalar(
    cursor: _CompactWireCursor,
    budget: _FooterBudget,
    wire_type: _FooterWireType,
    enum_domain: tuple[int, ...] | None,
    opaque: bool,
) -> _FooterValue:
    value: bool | int
    match wire_type:
        case "bool":
            value = cursor.read_bool()
        case "byte":
            value = cursor.read_byte()
        case "i16":
            value = cursor.read_i16()
        case "i32":
            value = cursor.read_i32()
        case "i64":
            value = cursor.read_i64()
        case "binary":
            start, end = cursor.read_binary_span()
            if opaque:
                return "opaque"
            budget.reserve(_FooterCharge(total_retained_records=1, semantic_work_units=1))
            return _FooterSpan(start, end)
        case "double":
            cursor._consume(8)
            return "opaque"
        case "struct" | "list":
            raise _CompactWireMalformed("invalid_wire")
    if enum_domain is not None and value not in enum_domain:
        raise _CompactWireMalformed("schema_mismatch")
    return "opaque" if opaque else value


def _footer_append(
    frame: _FooterFrame,
    field_id: int,
    value: _FooterValue,
    budget: _FooterBudget,
) -> None:
    match frame:
        case _FooterStructFrame():
            if frame.retained is not None:
                budget.reserve(_FooterCharge(total_retained_records=2, semantic_work_units=1))
                frame.retained.append(_FooterField(field_id, value))
        case _FooterListFrame():
            if frame.retained is not None:
                budget.reserve(_FooterCharge(total_retained_records=1))
                frame.retained.append(value)
            frame.remaining -= 1


def _footer_finish_struct(
    frame: _FooterStructFrame,
    cursor: _CompactWireCursor,
    budget: _FooterBudget,
) -> _FooterValue:
    required = _FOOTER_REQUIRED[frame.spec.kind]
    if frame.seen & required != required or frame.spec.union and frame.members != 1:
        raise _CompactWireMalformed("schema_mismatch")
    budget.reserve(_FooterCharge(semantic_work_units=1))
    cursor.end_struct()
    leaf_count = int(frame.spec.kind == "SchemaElement" and bool(frame.seen & 2))
    if frame.retained is None:
        budget.reserve(_FooterCharge(leaf_columns=leaf_count))
        return "opaque"
    budget.reserve(
        _FooterCharge(
            leaf_columns=leaf_count,
            total_retained_records=len(frame.retained) + 2,
            semantic_work_units=2,
        )
    )
    return _FooterNode(frame.spec.kind, tuple(frame.retained))


def _footer_finish_list(frame: _FooterListFrame, budget: _FooterBudget) -> _FooterValue:
    budget.reserve(_FooterCharge(semantic_work_units=1))
    if frame.retained is None:
        return "opaque"
    budget.reserve(
        _FooterCharge(
            total_retained_records=len(frame.retained) + 2,
            semantic_work_units=2,
        )
    )
    return _FooterList(frame.element_type, tuple(frame.retained))


def _parse_footer(
    cursor: _CompactWireCursor, extent: _FooterExtent, budget: _FooterBudget
) -> _FooterDocument:
    if (
        type(cursor) is not _CompactWireCursor
        or type(extent) is not _FooterExtent
        or type(budget) is not _FooterBudget
    ):
        raise PinnedReadRefused("invalid_contract")
    extent.__post_init__()
    budget.limits.__post_init__()
    if (
        cursor.kind != "footer"
        or cursor.position != cursor.start
        or cursor.stop - cursor.start != extent.footer_end - extent.footer_start
        or cursor.budget is not budget.wire_budget
        or cursor._structs
        or cursor._pending_bool is not None
    ):
        raise PinnedReadRefused("invalid_contract")
    budget.reserve(_FooterCharge(total_retained_records=4, semantic_work_units=1))
    cursor.begin_struct()
    stack: list[_FooterFrame] = [_FooterStructFrame(_FOOTER_BY_KIND["FileMetaData"], 0, False, [])]
    while stack:
        frame = stack[-1]
        match frame:
            case _FooterStructFrame():
                budget.reserve(_FooterCharge(semantic_work_units=1))
                header = cursor.read_field(_FOOTER_ALLOWED_FIELDS[frame.spec.kind])
                if header is None:
                    completed = _footer_finish_struct(frame, cursor, budget)
                    stack.pop()
                    if not stack:
                        cursor.finish(require_exhausted=True)
                        if not isinstance(completed, _FooterNode):
                            raise _CompactWireMalformed("schema_mismatch")
                        budget.reserve(
                            _FooterCharge(total_retained_records=1, semantic_work_units=1)
                        )
                        return _FooterDocument(completed, cursor.payload, extent, budget)
                    _footer_append(stack[-1], frame.field_id, completed, budget)
                    continue
                spec = _FOOTER_FIELD_BY_ID[frame.spec.kind][header.field_id]
                frame.seen |= 1 << header.field_id
                frame.members += 1
                opaque = frame.opaque or spec.opaque
                match spec.wire_type:
                    case "struct":
                        _footer_push_struct(
                            stack, cursor, budget, spec.child_kind, spec.field_id, opaque
                        )
                    case "list":
                        _footer_push_list(stack, cursor, budget, frame.spec.kind, spec, opaque)
                    case "bool" | "byte" | "i16" | "i32" | "i64" | "binary" | "double":
                        value = _footer_scalar(
                            cursor, budget, spec.wire_type, spec.enum_domain, opaque
                        )
                        _footer_append(frame, spec.field_id, value, budget)
            case _FooterListFrame():
                if frame.remaining == 0:
                    completed = _footer_finish_list(frame, budget)
                    stack.pop()
                    _footer_append(stack[-1], frame.field_id, completed, budget)
                elif frame.element_type == "struct":
                    _footer_push_struct(
                        stack, cursor, budget, frame.spec.child_kind, 0, frame.opaque
                    )
                else:
                    value = _footer_scalar(
                        cursor,
                        budget,
                        frame.element_type,
                        frame.spec.enum_domain,
                        frame.opaque,
                    )
                    _footer_append(frame, 0, value, budget)
    raise _CompactWireMalformed("invalid_wire")


_FooterCapability = Literal[
    "root_repetition_present",
    "primitive_child_count_present",
    "row_group_ordinal_interpretation_unresolved",
    "unresolved_schema_tree",
    "ambiguous_projection_name",
    "unresolved_logical_compatibility",
    "external_column_reference",
    "plaintext_column_metadata_absent",
    "encrypted_column_metadata_present",
    "column_encryption_present",
    "footer_encryption_present",
    "footer_signing_metadata_present",
    "arrow_schema_metadata_present",
    "arrow_extension_metadata_present",
    "opaque_metadata_present",
    "unbounded_bloom_extent",
    "legacy_index_page_reference",
    "unrecognized_file_version",
    "unresolved_extent_interpretation",
    "page_profile_unverified",
    "native_conversion_unproved",
    "source_binding_unproved",
    "utc_value_gate_unproved",
]


@dataclass(frozen=True, slots=True, repr=False)
class _FooterLeafProfile:
    schema_index: int
    leaf_ordinal: int | None
    ancestor_indices: tuple[int, ...] | None
    path: tuple[_FooterSpan, ...] | None
    physical_type: int
    repetition: int | None
    type_length: int | None
    converted_type: int | None
    scale: int | None
    precision: int | None
    field_id: int | None
    logical_type: _FooterNode | None
    definition_depth: int | None
    repetition_depth: int | None
    flags: frozenset[_FooterCapability]


@dataclass(frozen=True, slots=True, repr=False)
class _FooterChunkProfile:
    row_group_index: int
    column_index: int
    schema_index: int | None
    physical_type: int | None
    codec: int | None
    encodings: tuple[int, ...] | None
    num_values: int | None
    row_group_rows: int
    compressed_size: int | None
    uncompressed_size: int | None
    data_page_offset: int | None
    dictionary_page_offset: int | None
    index_page_offset: int | None
    legacy_file_offset: int
    candidate_extent: tuple[int, int] | None
    flags: frozenset[_FooterCapability]


@dataclass(frozen=True, slots=True, repr=False)
class _FooterProfile:
    document: _FooterDocument
    leaves: tuple[_FooterLeafProfile, ...]
    chunks: tuple[_FooterChunkProfile, ...]
    flags: frozenset[_FooterCapability]
    read_eligible: Literal[False]


def _footer_fixed_decimal_capacity(
    *, byte_width: int, precision: int, budget: _FooterBudget
) -> bool:
    if (
        type(byte_width) is not int
        or type(precision) is not int
        or not 0 < byte_width <= 2147483647
        or not 0 < precision <= 2147483647
        or type(budget) is not _FooterBudget
        or type(budget.limits) is not _FooterLimits
        or type(budget.wire_budget) is not _CompactWireBudget
    ):
        raise PinnedReadRefused("invalid_contract")
    budget.limits.__post_init__()
    budget.reserve(_FooterCharge(semantic_work_units=2))
    bits = 8 * byte_width - 1
    if 4 * precision <= bits:
        return True
    if 3 * precision >= bits:
        return False
    work = precision * (precision + 1) // 2 + 2 * precision + 2
    budget.reserve(_FooterCharge(semantic_work_units=work))
    value = 1
    for _ in range(precision):
        value *= 10
    return value.bit_length() <= bits


def _complete_footer_profile(document: _FooterDocument) -> _FooterProfile:
    if (
        type(document) is not _FooterDocument
        or type(document.root) is not _FooterNode
        or document.root.kind != "FileMetaData"
        or type(document.payload) is not bytes
        or type(document.extent) is not _FooterExtent
        or type(document.budget) is not _FooterBudget
        or type(document.budget.limits) is not _FooterLimits
        or type(document.budget.wire_budget) is not _CompactWireBudget
        or document.read_eligible is not False
        or document.budget.active_schema_depth != 0
    ):
        raise PinnedReadRefused("invalid_contract")
    document.extent.__post_init__()
    document.budget.limits.__post_init__()
    budget = document.budget
    flags = _footer_profile_new_flags(budget)
    for flag in _FOOTER_PROFILE_MANDATORY:
        _footer_profile_work(budget)
        _footer_profile_flag(flags, flag, budget)
    version = _footer_profile_required_integer(document.root, 1, budget)
    _footer_profile_work(budget)
    if version not in (1, 2):
        _footer_profile_flag(flags, "unrecognized_file_version", budget)
    encryption = _footer_profile_value(document.root, 8, budget)
    _footer_profile_work(budget)
    if encryption is not None:
        _footer_profile_flag(flags, "footer_encryption_present", budget)
    signing = _footer_profile_value(document.root, 9, budget)
    _footer_profile_work(budget)
    if signing is not None:
        _footer_profile_flag(flags, "footer_signing_metadata_present", budget)
    if _footer_profile_has_opaque(document.root, budget):
        _footer_profile_flag(flags, "opaque_metadata_present", budget)
    _footer_profile_metadata(document, document.root, 5, flags)
    leaves, resolved = _footer_profile_schema(document, flags)
    chunks = _footer_profile_groups(document, leaves, resolved, flags)
    _footer_profile_allocate(budget, len(leaves) + 1)
    frozen_leaves = tuple(leaves)
    _footer_profile_allocate(budget, len(chunks) + 1)
    frozen_chunks = tuple(chunks)
    frozen_flags = _footer_profile_freeze_flags(flags, budget)
    if budget.active_schema_depth != 0:
        raise PinnedReadRefused("invalid_contract")
    _footer_profile_allocate(budget, 1)
    return _FooterProfile(document, frozen_leaves, frozen_chunks, frozen_flags, False)


_FOOTER_PROFILE_MANDATORY: tuple[_FooterCapability, ...] = (
    "page_profile_unverified",
    "native_conversion_unproved",
    "source_binding_unproved",
    "utc_value_gate_unproved",
)


def _footer_profile_work(budget: _FooterBudget, units: int = 1) -> None:
    budget.reserve(_FooterCharge(semantic_work_units=units))


def _footer_profile_allocate(budget: _FooterBudget, records: int, work: int = 1) -> None:
    budget.reserve(_FooterCharge(total_retained_records=records, semantic_work_units=work))


def _footer_profile_value(
    node: _FooterNode, field_id: int, budget: _FooterBudget
) -> _FooterValue | None:
    for item in node.fields:
        _footer_profile_work(budget)
        if item.field_id == field_id:
            return item.value
    return None


def _footer_profile_integer(node: _FooterNode, field_id: int, budget: _FooterBudget) -> int | None:
    value = _footer_profile_value(node, field_id, budget)
    return value if type(value) is int else None


def _footer_profile_required_integer(
    node: _FooterNode, field_id: int, budget: _FooterBudget
) -> int:
    value = _footer_profile_integer(node, field_id, budget)
    if value is None:
        raise PinnedReadRefused("invalid_contract")
    return value


def _footer_profile_node(
    node: _FooterNode, field_id: int, budget: _FooterBudget
) -> _FooterNode | None:
    value = _footer_profile_value(node, field_id, budget)
    return value if isinstance(value, _FooterNode) else None


def _footer_profile_values(
    node: _FooterNode, field_id: int, budget: _FooterBudget
) -> tuple[_FooterValue, ...]:
    value = _footer_profile_value(node, field_id, budget)
    return value.values if isinstance(value, _FooterList) else ()


def _footer_profile_span(node: _FooterNode, field_id: int, budget: _FooterBudget) -> _FooterSpan:
    value = _footer_profile_value(node, field_id, budget)
    if not isinstance(value, _FooterSpan):
        raise PinnedReadRefused("invalid_contract")
    return value


def _footer_profile_as_node(value: _FooterValue | str) -> _FooterNode:
    if not isinstance(value, _FooterNode):
        raise PinnedReadRefused("invalid_contract")
    return value


def _footer_profile_new_flags(budget: _FooterBudget) -> set[_FooterCapability]:
    _footer_profile_allocate(budget, 1)
    return set()


def _footer_profile_flag(
    flags: set[_FooterCapability], flag: _FooterCapability, budget: _FooterBudget
) -> None:
    _footer_profile_work(budget)
    if flag not in flags:
        _footer_profile_allocate(budget, 1)
        flags.add(flag)


def _footer_profile_merge(
    flags: set[_FooterCapability],
    other: set[_FooterCapability] | frozenset[_FooterCapability],
    budget: _FooterBudget,
) -> None:
    for flag in other:
        _footer_profile_work(budget)
        _footer_profile_flag(flags, flag, budget)


def _footer_profile_freeze_flags(
    flags: set[_FooterCapability], budget: _FooterBudget
) -> frozenset[_FooterCapability]:
    _footer_profile_allocate(budget, len(flags) + 1)
    return frozenset(flags)


def _footer_profile_equal(
    document: _FooterDocument, left: _FooterSpan, right: _FooterSpan | bytes
) -> bool:
    left_size = left.end - left.start
    right_size = right.end - right.start if isinstance(right, _FooterSpan) else len(right)
    document.budget.reserve(
        _FooterCharge(semantic_work_units=1, span_comparison_bytes=left_size + right_size)
    )
    if left_size != right_size:
        return False
    for index in range(left_size):
        other = (
            document.payload[right.start + index]
            if isinstance(right, _FooterSpan)
            else right[index]
        )
        if document.payload[left.start + index] != other:
            return False
    return True


def _footer_profile_has_opaque(node: _FooterNode, budget: _FooterBudget) -> bool:
    _footer_profile_allocate(budget, 2)
    pending: list[_FooterNode | _FooterList] = [node]
    while pending:
        _footer_profile_work(budget)
        current = pending.pop()
        length = len(current.fields) if isinstance(current, _FooterNode) else len(current.values)
        for index in range(length):
            _footer_profile_work(budget)
            value = (
                current.fields[index].value
                if isinstance(current, _FooterNode)
                else current.values[index]
            )
            if type(value) is str:
                return True
            if isinstance(value, (_FooterNode, _FooterList)):
                _footer_profile_allocate(budget, 1)
                pending.append(value)
    return False


@dataclass(slots=True, repr=False)
class _FooterSchemaState:
    index: int
    node: _FooterNode
    name: _FooterSpan
    physical: int | None
    repetition: int | None
    children: int | None
    width: int | None
    converted: int | None
    scale: int | None
    precision: int | None
    field_id: int | None
    logical: _FooterNode | None
    flags: set[_FooterCapability]
    parent: int | None = None
    definition_depth: int = 0
    repetition_depth: int = 0


@dataclass(slots=True, repr=False)
class _FooterSchemaFrame:
    index: int
    remaining: int
    parent: _FooterSchemaFrame | None


_FOOTER_CONVERTED_PHYSICAL = (
    (6,),
    (),
    (),
    (),
    (6,),
    (1, 2, 6, 7),
    (1,),
    (1,),
    (2,),
    (2,),
    (2,),
    (1,),
    (1,),
    (1,),
    (2,),
    (1,),
    (1,),
    (1,),
    (2,),
    (6,),
    (6,),
    (7,),
)


def _footer_profile_decimal(
    state: _FooterSchemaState, precision: int, scale: int, budget: _FooterBudget
) -> None:
    if precision <= 0 or scale < 0 or scale > precision:
        raise _CompactWireMalformed("schema_mismatch")
    if state.physical == 1 and precision > 9 or state.physical == 2 and precision > 18:
        raise _CompactWireMalformed("schema_mismatch")
    if state.physical == 7 and (
        state.width is None
        or not _footer_fixed_decimal_capacity(
            byte_width=state.width, precision=precision, budget=budget
        )
    ):
        raise _CompactWireMalformed("schema_mismatch")


def _footer_profile_annotations(state: _FooterSchemaState, budget: _FooterBudget) -> None:
    _footer_profile_work(budget)
    physical = state.physical
    converted = state.converted
    logical = state.logical
    if physical == 7 and (state.width is None or state.width <= 0):
        raise _CompactWireMalformed("schema_mismatch")
    _footer_profile_work(budget)
    if converted is not None:
        permitted = _FOOTER_CONVERTED_PHYSICAL[converted]
        paired_integer = False
        if logical is not None:
            _footer_profile_work(budget)
            paired_integer = (
                logical.fields[0].field_id == 10 and 11 <= converted <= 18 and physical in (1, 2)
            )
        if converted in (1, 2, 3):
            if physical is not None:
                raise _CompactWireMalformed("schema_mismatch")
            _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
        elif physical not in permitted and not paired_integer:
            raise _CompactWireMalformed("schema_mismatch")
        if converted == 21 and state.width != 12:
            raise _CompactWireMalformed("schema_mismatch")
    mapped: int | None = None
    tag: int | None = None
    _footer_profile_work(budget)
    if logical is not None:
        _footer_profile_work(budget)
        tag = logical.fields[0].field_id
        body = _footer_profile_as_node(logical.fields[0].value)
        if tag in (2, 3):
            if physical is not None:
                raise _CompactWireMalformed("schema_mismatch")
            mapped = 1 if tag == 2 else 3
            _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
        elif tag in (1, 4, 12, 13, 17, 18):
            if physical != 6:
                raise _CompactWireMalformed("schema_mismatch")
            if tag in (1, 4, 12, 13):
                mapped = 0 if tag == 1 else 4 if tag == 4 else 19 if tag == 12 else 20
        elif tag == 5:
            if physical not in (1, 2, 6, 7):
                raise _CompactWireMalformed("schema_mismatch")
            precision = _footer_profile_required_integer(body, 2, budget)
            scale = _footer_profile_required_integer(body, 1, budget)
            _footer_profile_decimal(state, precision, scale, budget)
            if (
                state.precision is not None
                and state.precision != precision
                or state.scale is not None
                and state.scale != scale
            ):
                raise _CompactWireMalformed("schema_mismatch")
            if converted == 5 and (state.precision is None or state.scale is None):
                _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
            mapped = 5
        elif tag == 6:
            if physical != 1:
                raise _CompactWireMalformed("schema_mismatch")
            mapped = 6
        elif tag in (7, 8):
            unit_node = _footer_profile_node(body, 2, budget)
            if unit_node is None:
                raise PinnedReadRefused("invalid_contract")
            _footer_profile_work(budget)
            unit = unit_node.fields[0].field_id
            if physical != (1 if tag == 7 and unit == 1 else 2):
                raise _CompactWireMalformed("schema_mismatch")
            if unit != 3:
                mapped = (6 if tag == 7 else 8) + unit
            _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
        elif tag == 10:
            width = _footer_profile_required_integer(body, 1, budget)
            signed = _footer_profile_value(body, 2, budget)
            if width not in (8, 16, 32, 64) or physical not in (1, 2):
                raise _CompactWireMalformed("schema_mismatch")
            ordinal = 0 if width == 8 else 1 if width == 16 else 2 if width == 32 else 3
            mapped = 11 + ordinal + (4 if signed is True else 0)
            if physical != (2 if width == 64 else 1):
                _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
        elif tag in (14, 15):
            if physical != 7 or state.width != (16 if tag == 14 else 2):
                raise _CompactWireMalformed("schema_mismatch")
        elif tag == 16:
            _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
        elif physical is None:
            raise _CompactWireMalformed("schema_mismatch")
        _footer_profile_work(budget)
        if mapped is not None:
            if converted is None:
                _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
            elif converted != mapped:
                raise _CompactWireMalformed("schema_mismatch")
        elif converted is not None:
            _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
    _footer_profile_work(budget)
    if converted == 5 and tag != 5:
        if state.precision is None or state.scale is None:
            raise _CompactWireMalformed("schema_mismatch")
        _footer_profile_decimal(state, state.precision, state.scale, budget)
    elif tag != 5 and converted != 5 and (state.precision is not None or state.scale is not None):
        _footer_profile_flag(state.flags, "unresolved_logical_compatibility", budget)
    if _footer_profile_has_opaque(state.node, budget):
        _footer_profile_flag(state.flags, "opaque_metadata_present", budget)


def _footer_profile_schema(
    document: _FooterDocument, flags: set[_FooterCapability]
) -> tuple[list[_FooterLeafProfile], bool]:
    budget = document.budget
    declarations = _footer_profile_values(document.root, 2, budget)
    if not declarations:
        raise _CompactWireMalformed("schema_mismatch")
    _footer_profile_allocate(budget, 1)
    states: list[_FooterSchemaState] = []
    ambiguous = False
    for index, declaration in enumerate(declarations):
        _footer_profile_work(budget)
        node = _footer_profile_as_node(declaration)
        name = _footer_profile_span(node, 4, budget)
        physical = _footer_profile_integer(node, 1, budget)
        repetition = _footer_profile_integer(node, 3, budget)
        children = _footer_profile_integer(node, 5, budget)
        width = _footer_profile_integer(node, 2, budget)
        converted = _footer_profile_integer(node, 6, budget)
        scale = _footer_profile_integer(node, 7, budget)
        precision = _footer_profile_integer(node, 8, budget)
        field_id = _footer_profile_integer(node, 9, budget)
        logical = _footer_profile_node(node, 10, budget)
        own_flags = _footer_profile_new_flags(budget)
        if children is not None and children < 0:
            raise _CompactWireMalformed("schema_mismatch")
        _footer_profile_work(budget)
        if index == 0:
            if physical is not None or children is None:
                raise _CompactWireMalformed("schema_mismatch")
            if repetition is not None:
                _footer_profile_flag(flags, "root_repetition_present", budget)
        else:
            if repetition is None or physical is None and children is None:
                raise _CompactWireMalformed("schema_mismatch")
            if physical is not None and children is not None:
                ambiguous = True
                _footer_profile_flag(own_flags, "primitive_child_count_present", budget)
        _footer_profile_allocate(budget, 2)
        state = _FooterSchemaState(
            index,
            node,
            name,
            physical,
            repetition,
            children,
            width,
            converted,
            scale,
            precision,
            field_id,
            logical,
            own_flags,
        )
        states.append(state)
        _footer_profile_annotations(state, budget)
    if ambiguous:
        _footer_profile_flag(flags, "unresolved_schema_tree", budget)
    else:
        root_children = states[0].children
        if root_children is None:
            raise PinnedReadRefused("invalid_contract")
        budget.push_schema()
        frame: _FooterSchemaFrame | None = _FooterSchemaFrame(0, root_children, None)
        for index in range(1, len(states)):
            _footer_profile_work(budget)
            while frame is not None and frame.remaining == 0:
                budget.pop_schema()
                frame = frame.parent
            if frame is None:
                raise _CompactWireMalformed("schema_mismatch")
            state = states[index]
            _footer_profile_allocate(budget, 1, 0)
            budget.push_schema()
            child = _FooterSchemaFrame(index, state.children or 0, frame)
            frame.remaining -= 1
            state.parent = frame.index
            parent = states[frame.index]
            state.definition_depth = parent.definition_depth + (state.repetition in (1, 2))
            state.repetition_depth = parent.repetition_depth + (state.repetition == 2)
            frame = child
        while frame is not None:
            if frame.remaining:
                raise _CompactWireMalformed("schema_mismatch")
            budget.pop_schema()
            frame = frame.parent
        for index in range(1, len(states)):
            _footer_profile_work(budget)
            current = states[index]
            for other_index in range(index + 1, len(states)):
                _footer_profile_work(budget)
                other = states[other_index]
                if current.parent == other.parent and _footer_profile_equal(
                    document, current.name, other.name
                ):
                    _footer_profile_flag(current.flags, "ambiguous_projection_name", budget)
                    _footer_profile_flag(other.flags, "ambiguous_projection_name", budget)
    _footer_profile_allocate(budget, 1)
    leaves: list[_FooterLeafProfile] = []
    for state in states:
        _footer_profile_work(budget)
        _footer_profile_merge(flags, state.flags, budget)
        if state.physical is None:
            continue
        ancestor_indices: tuple[int, ...] | None = None
        path: tuple[_FooterSpan, ...] | None = None
        ordinal: int | None = None
        definition_depth: int | None = None
        repetition_depth: int | None = None
        if ambiguous:
            _footer_profile_flag(state.flags, "unresolved_schema_tree", budget)
        else:
            _footer_profile_allocate(budget, 2, 2)
            ancestors: list[int] = []
            components: list[_FooterSpan] = []
            _footer_profile_allocate(budget, 1, 0)
            components.append(state.name)
            parent_index = state.parent
            while parent_index is not None:
                _footer_profile_work(budget)
                parent = states[parent_index]
                _footer_profile_allocate(budget, 1, 0)
                ancestors.append(parent_index)
                if parent_index != 0:
                    _footer_profile_allocate(budget, 1, 0)
                    components.append(parent.name)
                _footer_profile_merge(state.flags, parent.flags, budget)
                parent_index = parent.parent
            _footer_profile_work(budget, len(ancestors) + len(components))
            ancestors.reverse()
            components.reverse()
            _footer_profile_allocate(budget, len(ancestors) + 1)
            ancestor_indices = tuple(ancestors)
            _footer_profile_allocate(budget, len(components) + 1)
            path = tuple(components)
            ordinal = len(leaves)
            definition_depth = state.definition_depth
            repetition_depth = state.repetition_depth
        frozen_flags = _footer_profile_freeze_flags(state.flags, budget)
        _footer_profile_allocate(budget, 2)
        leaves.append(
            _FooterLeafProfile(
                state.index,
                ordinal,
                ancestor_indices,
                path,
                state.physical,
                state.repetition,
                state.width,
                state.converted,
                state.scale,
                state.precision,
                state.field_id,
                state.logical,
                definition_depth,
                repetition_depth,
                frozen_flags,
            )
        )
        _footer_profile_merge(flags, state.flags, budget)
    _footer_profile_allocate(budget, 3)
    return leaves, not ambiguous


@dataclass(slots=True, repr=False)
class _FooterChunkState:
    row_group_index: int
    column_index: int
    schema_index: int | None
    physical_type: int | None
    codec: int | None
    encodings: tuple[int, ...] | None
    num_values: int | None
    row_group_rows: int
    compressed_size: int | None
    uncompressed_size: int | None
    data_page_offset: int | None
    dictionary_page_offset: int | None
    index_page_offset: int | None
    legacy_file_offset: int
    candidate_extent: tuple[int, int] | None
    flags: set[_FooterCapability]


@dataclass(frozen=True, slots=True, repr=False)
class _FooterProfileInterval:
    start: int
    end: int
    chunk_index: int
    page: bool


def _footer_profile_nonnegative(value: int | None) -> None:
    if value is not None and value < 0:
        raise _CompactWireMalformed("schema_mismatch")


def _footer_profile_metadata(
    document: _FooterDocument, node: _FooterNode, field_id: int, flags: set[_FooterCapability]
) -> None:
    budget = document.budget
    entries = _footer_profile_values(node, field_id, budget)
    _footer_profile_work(budget)
    if entries:
        _footer_profile_flag(flags, "opaque_metadata_present", budget)
    for index, value in enumerate(entries):
        _footer_profile_work(budget)
        entry = _footer_profile_as_node(value)
        key = _footer_profile_span(entry, 1, budget)
        for previous_index in range(index):
            _footer_profile_work(budget)
            previous = _footer_profile_as_node(entries[previous_index])
            previous_key = _footer_profile_span(previous, 1, budget)
            if _footer_profile_equal(document, key, previous_key):
                raise _CompactWireMalformed("schema_mismatch")
        if _footer_profile_equal(document, key, b"ARROW:schema"):
            _footer_profile_flag(flags, "arrow_schema_metadata_present", budget)
        if _footer_profile_equal(document, key, b"ARROW:extension:name"):
            _footer_profile_flag(flags, "arrow_extension_metadata_present", budget)
        if _footer_profile_equal(document, key, b"ARROW:extension:metadata"):
            _footer_profile_flag(flags, "arrow_extension_metadata_present", budget)


def _footer_profile_encodings(metadata: _FooterNode, budget: _FooterBudget) -> tuple[int, ...]:
    values = _footer_profile_values(metadata, 2, budget)
    _footer_profile_allocate(budget, 1)
    encodings: list[int] = []
    for value in values:
        _footer_profile_work(budget)
        if type(value) is not int:
            raise PinnedReadRefused("invalid_contract")
        _footer_profile_allocate(budget, 1, 0)
        encodings.append(value)
    _footer_profile_allocate(budget, len(encodings) + 1)
    return tuple(encodings)


def _footer_profile_encoding_stats(
    metadata: _FooterNode, encodings: tuple[int, ...], budget: _FooterBudget
) -> None:
    for value in _footer_profile_values(metadata, 13, budget):
        _footer_profile_work(budget)
        node = _footer_profile_as_node(value)
        count = _footer_profile_required_integer(node, 3, budget)
        _footer_profile_nonnegative(count)
        if count > 0:
            declared = _footer_profile_required_integer(node, 2, budget)
            found = False
            for encoding in encodings:
                _footer_profile_work(budget)
                if encoding == declared:
                    found = True
                    break
            if not found:
                raise _CompactWireMalformed("schema_mismatch")


def _footer_profile_interval(
    intervals: list[_FooterProfileInterval],
    start: int,
    end: int,
    chunk_index: int,
    page: bool,
    budget: _FooterBudget,
) -> None:
    if start < end:
        _footer_profile_allocate(budget, 2)
        intervals.append(_FooterProfileInterval(start, end, chunk_index, page))


def _footer_profile_sidecar(
    document: _FooterDocument,
    intervals: list[_FooterProfileInterval],
    offset: int | None,
    length: int | None,
    chunk_index: int,
    external: bool,
) -> None:
    _footer_profile_nonnegative(offset)
    _footer_profile_nonnegative(length)
    if (offset is None) != (length is None):
        raise _CompactWireMalformed("schema_mismatch")
    if offset is not None and length is not None and not external:
        if offset > document.extent.footer_start or offset + length > document.extent.footer_start:
            raise _CompactWireMalformed("schema_mismatch")
        _footer_profile_interval(
            intervals, offset, offset + length, chunk_index, False, document.budget
        )


def _footer_profile_candidate(
    document: _FooterDocument,
    data: int,
    dictionary: int | None,
    compressed: int,
    values: int,
    external: bool,
    flags: set[_FooterCapability],
) -> tuple[int, int] | None:
    budget = document.budget
    _footer_profile_nonnegative(data)
    _footer_profile_nonnegative(dictionary)
    if external:
        return None
    footer = document.extent.footer_start
    if data > footer or dictionary is not None and dictionary > footer:
        raise _CompactWireMalformed("schema_mismatch")
    if values > 0 and compressed == 0:
        raise _CompactWireMalformed("schema_mismatch")
    _footer_profile_work(budget)
    if dictionary is not None:
        if dictionary > 0 and dictionary >= data:
            raise _CompactWireMalformed("schema_mismatch")
        if dictionary == 0 or compressed == 0:
            _footer_profile_flag(flags, "unresolved_extent_interpretation", budget)
            return None
        start = dictionary
        end = start + compressed
        if data >= end:
            raise _CompactWireMalformed("schema_mismatch")
    else:
        start = data
        end = start + compressed
    if end > footer:
        raise _CompactWireMalformed("schema_mismatch")
    _footer_profile_allocate(budget, 3)
    return start, end


def _footer_profile_chunk(
    document: _FooterDocument,
    chunk: _FooterNode,
    row_group_index: int,
    column_index: int,
    group_rows: int,
    leaf: _FooterLeafProfile | None,
    intervals: list[_FooterProfileInterval],
    chunk_index: int,
    ordinal_present: bool,
) -> _FooterChunkState:
    budget = document.budget
    flags = _footer_profile_new_flags(budget)
    _footer_profile_work(budget)
    if leaf is not None:
        _footer_profile_merge(flags, leaf.flags, budget)
    schema_index = leaf.schema_index if leaf is not None else None
    legacy = _footer_profile_required_integer(chunk, 2, budget)
    _footer_profile_nonnegative(legacy)
    external_value = _footer_profile_value(chunk, 1, budget)
    _footer_profile_work(budget)
    external = external_value is not None
    if external:
        _footer_profile_flag(flags, "external_column_reference", budget)
    crypto = _footer_profile_value(chunk, 8, budget)
    _footer_profile_work(budget)
    if crypto is not None:
        _footer_profile_flag(flags, "column_encryption_present", budget)
    encrypted = _footer_profile_value(chunk, 9, budget)
    _footer_profile_work(budget)
    if encrypted is not None:
        _footer_profile_flag(flags, "encrypted_column_metadata_present", budget)
    _footer_profile_work(budget)
    if ordinal_present:
        _footer_profile_flag(flags, "row_group_ordinal_interpretation_unresolved", budget)
    if _footer_profile_has_opaque(chunk, budget):
        _footer_profile_flag(flags, "opaque_metadata_present", budget)
    for offset_field in (4, 6):
        _footer_profile_work(budget)
        offset = _footer_profile_integer(chunk, offset_field, budget)
        length = _footer_profile_integer(chunk, offset_field + 1, budget)
        _footer_profile_sidecar(document, intervals, offset, length, chunk_index, external)
    metadata = _footer_profile_node(chunk, 3, budget)
    physical: int | None = None
    codec: int | None = None
    encodings: tuple[int, ...] | None = None
    values: int | None = None
    compressed: int | None = None
    uncompressed: int | None = None
    data: int | None = None
    dictionary: int | None = None
    index: int | None = None
    candidate: tuple[int, int] | None = None
    _footer_profile_work(budget)
    if metadata is None:
        _footer_profile_flag(flags, "plaintext_column_metadata_absent", budget)
    else:
        physical = _footer_profile_required_integer(metadata, 1, budget)
        codec = _footer_profile_required_integer(metadata, 4, budget)
        values = _footer_profile_required_integer(metadata, 5, budget)
        uncompressed = _footer_profile_required_integer(metadata, 6, budget)
        compressed = _footer_profile_required_integer(metadata, 7, budget)
        data = _footer_profile_required_integer(metadata, 9, budget)
        index = _footer_profile_integer(metadata, 10, budget)
        dictionary = _footer_profile_integer(metadata, 11, budget)
        _footer_profile_nonnegative(values)
        _footer_profile_nonnegative(uncompressed)
        _footer_profile_nonnegative(compressed)
        encodings = _footer_profile_encodings(metadata, budget)
        _footer_profile_encoding_stats(metadata, encodings, budget)
        if leaf is not None:
            if physical != leaf.physical_type:
                raise _CompactWireMalformed("schema_mismatch")
            path = _footer_profile_values(metadata, 3, budget)
            if leaf.path is None or len(path) != len(leaf.path):
                raise _CompactWireMalformed("schema_mismatch")
            for component_index in range(len(path)):
                _footer_profile_work(budget)
                component = path[component_index]
                if not isinstance(component, _FooterSpan):
                    raise PinnedReadRefused("invalid_contract")
                if not _footer_profile_equal(document, component, leaf.path[component_index]):
                    raise _CompactWireMalformed("schema_mismatch")
            if leaf.repetition_depth == 0 and values != group_rows:
                raise _CompactWireMalformed("schema_mismatch")
        candidate = _footer_profile_candidate(
            document, data, dictionary, compressed, values, external, flags
        )
        if candidate is not None:
            _footer_profile_interval(
                intervals, candidate[0], candidate[1], chunk_index, True, budget
            )
        _footer_profile_nonnegative(index)
        _footer_profile_work(budget)
        if index is not None:
            if not external and index >= document.extent.footer_start:
                raise _CompactWireMalformed("schema_mismatch")
            _footer_profile_flag(flags, "legacy_index_page_reference", budget)
        bloom_offset = _footer_profile_integer(metadata, 14, budget)
        bloom_length = _footer_profile_integer(metadata, 15, budget)
        _footer_profile_nonnegative(bloom_offset)
        _footer_profile_nonnegative(bloom_length)
        if bloom_offset is None and bloom_length is not None:
            raise _CompactWireMalformed("schema_mismatch")
        _footer_profile_work(budget)
        if bloom_offset is not None:
            if external or bloom_length is None:
                if not external and bloom_offset >= document.extent.footer_start:
                    raise _CompactWireMalformed("schema_mismatch")
                _footer_profile_flag(flags, "unbounded_bloom_extent", budget)
            else:
                _footer_profile_sidecar(
                    document, intervals, bloom_offset, bloom_length, chunk_index, False
                )
        _footer_profile_metadata(document, metadata, 8, flags)
    _footer_profile_allocate(budget, 2)
    return _FooterChunkState(
        row_group_index,
        column_index,
        schema_index,
        physical,
        codec,
        encodings,
        values,
        group_rows,
        compressed,
        uncompressed,
        data,
        dictionary,
        index,
        legacy,
        candidate,
        flags,
    )


def _footer_profile_groups(
    document: _FooterDocument,
    leaves: list[_FooterLeafProfile],
    resolved: bool,
    flags: set[_FooterCapability],
) -> list[_FooterChunkProfile]:
    budget = document.budget
    file_rows = _footer_profile_required_integer(document.root, 3, budget)
    _footer_profile_nonnegative(file_rows)
    column_orders = _footer_profile_value(document.root, 7, budget)
    if (
        resolved
        and isinstance(column_orders, _FooterList)
        and len(column_orders.values) != len(leaves)
    ):
        raise _CompactWireMalformed("schema_mismatch")
    _footer_profile_allocate(budget, 2, 2)
    states: list[_FooterChunkState] = []
    intervals: list[_FooterProfileInterval] = []
    total_rows = 0
    for group_index, value in enumerate(_footer_profile_values(document.root, 4, budget)):
        _footer_profile_work(budget)
        group = _footer_profile_as_node(value)
        rows = _footer_profile_required_integer(group, 3, budget)
        uncompressed = _footer_profile_required_integer(group, 2, budget)
        compressed = _footer_profile_integer(group, 6, budget)
        hint = _footer_profile_integer(group, 5, budget)
        ordinal = _footer_profile_integer(group, 7, budget)
        _footer_profile_nonnegative(rows)
        _footer_profile_nonnegative(uncompressed)
        _footer_profile_nonnegative(compressed)
        _footer_profile_nonnegative(hint)
        total_rows += rows
        _footer_profile_work(budget)
        if ordinal is not None:
            _footer_profile_flag(flags, "row_group_ordinal_interpretation_unresolved", budget)
        declarations = _footer_profile_values(group, 1, budget)
        if resolved and len(declarations) != len(leaves):
            raise _CompactWireMalformed("schema_mismatch")
        for sorting_value in _footer_profile_values(group, 4, budget):
            _footer_profile_work(budget)
            sorting = _footer_profile_as_node(sorting_value)
            sorting_index = _footer_profile_required_integer(sorting, 1, budget)
            if not 0 <= sorting_index < len(declarations):
                raise _CompactWireMalformed("schema_mismatch")
        first_chunk = len(states)
        complete_sizes = True
        compressed_sum = 0
        uncompressed_sum = 0
        for column_index, declaration in enumerate(declarations):
            _footer_profile_work(budget)
            chunk = _footer_profile_as_node(declaration)
            leaf = leaves[column_index] if resolved else None
            state = _footer_profile_chunk(
                document,
                chunk,
                group_index,
                column_index,
                rows,
                leaf,
                intervals,
                len(states),
                ordinal is not None,
            )
            states.append(state)
            _footer_profile_work(budget)
            if not resolved:
                _footer_profile_flag(state.flags, "unresolved_schema_tree", budget)
            if state.compressed_size is None or state.uncompressed_size is None:
                complete_sizes = False
            else:
                compressed_sum += state.compressed_size
                uncompressed_sum += state.uncompressed_size
        if complete_sizes and (
            uncompressed_sum != uncompressed
            or compressed is not None
            and compressed_sum != compressed
        ):
            raise _CompactWireMalformed("schema_mismatch")
        _footer_profile_work(budget)
        if hint is not None:
            minimum: int | None = None
            complete_candidates = first_chunk < len(states)
            for chunk_index in range(first_chunk, len(states)):
                _footer_profile_work(budget)
                candidate = states[chunk_index].candidate_extent
                if candidate is None or candidate[0] == candidate[1]:
                    complete_candidates = False
                elif minimum is None or candidate[0] < minimum:
                    minimum = candidate[0]
            if complete_candidates:
                if hint != minimum:
                    raise _CompactWireMalformed("schema_mismatch")
            else:
                _footer_profile_flag(flags, "unresolved_extent_interpretation", budget)
                for chunk_index in range(first_chunk, len(states)):
                    _footer_profile_work(budget)
                    _footer_profile_flag(
                        states[chunk_index].flags, "unresolved_extent_interpretation", budget
                    )
    if total_rows != file_rows:
        raise _CompactWireMalformed("schema_mismatch")
    for index, interval in enumerate(intervals):
        _footer_profile_work(budget)
        for other_index in range(index + 1, len(intervals)):
            _footer_profile_work(budget)
            other = intervals[other_index]
            if interval.start < other.end and other.start < interval.end:
                if (
                    interval.page
                    or other.page
                    or interval.start != other.start
                    or interval.end != other.end
                ):
                    raise _CompactWireMalformed("schema_mismatch")
                _footer_profile_flag(
                    states[interval.chunk_index].flags, "unresolved_extent_interpretation", budget
                )
                _footer_profile_flag(
                    states[other.chunk_index].flags, "unresolved_extent_interpretation", budget
                )
    _footer_profile_allocate(budget, 1)
    chunks: list[_FooterChunkProfile] = []
    for state in states:
        _footer_profile_work(budget)
        _footer_profile_merge(flags, state.flags, budget)
        frozen_flags = _footer_profile_freeze_flags(state.flags, budget)
        _footer_profile_allocate(budget, 2)
        chunks.append(
            _FooterChunkProfile(
                state.row_group_index,
                state.column_index,
                state.schema_index,
                state.physical_type,
                state.codec,
                state.encodings,
                state.num_values,
                state.row_group_rows,
                state.compressed_size,
                state.uncompressed_size,
                state.data_page_offset,
                state.dictionary_page_offset,
                state.index_page_offset,
                state.legacy_file_offset,
                state.candidate_extent,
                frozen_flags,
            )
        )
    return chunks


@dataclass(frozen=True, slots=True, repr=False)
class _FooterEnvelopeReceipt:
    source_opens_before: int
    source_opens_after: int
    total_read_bytes_before: int
    total_read_bytes_after: int
    ranges: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    whole_source_digest_verified: Literal[False]


@dataclass(frozen=True, slots=True, repr=False)
class _FooterEnvelope:
    payload: bytes
    extent: _FooterExtent
    source_identity: tuple[int, int, int, int, int]
    receipt: _FooterEnvelopeReceipt
    read_budget: _PinnedReadBudget = _footer_record_field(repr=False, compare=False)


def _read_footer_envelope(
    root: Path,
    identity: PinnedParquetFile,
    *,
    maximum: int,
    max_footer_bytes: int,
    max_retained_payload_bytes: int,
    budget: _PinnedReadBudget,
) -> _FooterEnvelope:
    from liq.store.timestamp_metadata import _pinned_source

    if (
        type(maximum) is not int
        or maximum <= 0
        or type(max_footer_bytes) is not int
        or max_footer_bytes <= 0
        or type(max_retained_payload_bytes) is not int
        or max_retained_payload_bytes <= 0
        or type(budget) is not _PinnedReadBudget
    ):
        raise PinnedReadRefused("invalid_contract")
    before = (budget.source_opens, budget.total_read_bytes)
    with _pinned_source(root, identity, maximum, budget=budget) as source:
        acquisition = _read_footer_from_source(
            source,
            max_footer_bytes=max_footer_bytes,
            max_retained_payload_bytes=max_retained_payload_bytes,
            budget=budget,
            receipt_before=before,
        )
    return _footer_envelope_from_acquisition(acquisition)


def _profile_footer_envelope(envelope: _FooterEnvelope, *, budget: _FooterBudget) -> _FooterProfile:
    if (
        type(envelope) is not _FooterEnvelope
        or type(envelope.payload) is not bytes
        or type(envelope.extent) is not _FooterExtent
        or type(envelope.receipt) is not _FooterEnvelopeReceipt
        or envelope.receipt.whole_source_digest_verified is not False
        or type(envelope.read_budget) is not _PinnedReadBudget
        or type(budget) is not _FooterBudget
        or type(budget.wire_budget) is not _CompactWireBudget
    ):
        raise PinnedReadRefused("invalid_contract")
    envelope.extent.__post_init__()
    if len(envelope.payload) != envelope.extent.footer_end - envelope.extent.footer_start:
        raise PinnedReadRefused("invalid_contract")
    budget.limits.__post_init__()
    budget.wire_budget.limits.__post_init__()
    envelope.read_budget.check_deadline()
    cursor = _CompactWireCursor(
        envelope.payload, 0, len(envelope.payload), budget.wire_budget, kind="footer"
    )
    document = _parse_footer(cursor, envelope.extent, budget)
    envelope.read_budget.check_deadline()
    profile = _complete_footer_profile(document)
    envelope.read_budget.check_deadline()
    return profile


@dataclass(frozen=True, slots=True)
class _PageLimits:
    max_pages: int
    max_compressed_bytes: int
    max_uncompressed_bytes: int
    max_values: int
    max_levels: int
    max_dictionary_entries: int
    max_dictionary_payload_bytes: int
    max_codec_scratch_bytes: int
    max_output_rows: int
    max_output_bytes: int
    max_allocation_bytes: int
    max_work_units: int

    def __post_init__(self) -> None:
        for declaration in fields(self):
            value = getattr(self, declaration.name)
            if type(value) is not int or value <= 0:
                raise PinnedReadRefused("invalid_contract")


@dataclass(frozen=True, slots=True)
class _PageCharge:
    pages: int = 0
    compressed_bytes: int = 0
    uncompressed_bytes: int = 0
    values: int = 0
    levels: int = 0
    dictionary_entries: int = 0
    dictionary_payload_bytes: int = 0
    codec_scratch_bytes: int = 0
    output_rows: int = 0
    output_bytes: int = 0
    allocation_bytes: int = 0
    work_units: int = 0

    def __post_init__(self) -> None:
        for declaration in fields(self):
            value = getattr(self, declaration.name)
            if type(value) is not int or value < 0:
                raise PinnedReadRefused("invalid_contract")


class _PageBudget:
    """Mutable cumulative reservations sharing the invocation's I/O deadline."""

    def __init__(
        self,
        *,
        read_budget: _PinnedReadBudget,
        wire_budget: _CompactWireBudget,
        limits: _PageLimits,
    ) -> None:
        if (
            type(read_budget) is not _PinnedReadBudget
            or type(wire_budget) is not _CompactWireBudget
            or type(limits) is not _PageLimits
        ):
            raise PinnedReadRefused("invalid_contract")
        limits.__post_init__()
        self.read_budget = read_budget
        self.wire_budget = wire_budget
        self.limits = limits
        self.pages = 0
        self.compressed_bytes = 0
        self.uncompressed_bytes = 0
        self.values = 0
        self.levels = 0
        self.dictionary_entries = 0
        self.dictionary_payload_bytes = 0
        self.codec_scratch_bytes = 0
        self.output_rows = 0
        self.output_bytes = 0
        self.allocation_bytes = 0
        self.work_units = 0

    def reserve(self, charge: _PageCharge) -> None:
        if type(charge) is not _PageCharge:
            raise PinnedReadRefused("invalid_contract")
        charge.__post_init__()
        self.read_budget.check_deadline()
        for declaration in fields(charge):
            current = getattr(self, declaration.name)
            increment = getattr(charge, declaration.name)
            maximum = getattr(self.limits, "max_" + declaration.name)
            if increment > maximum - current:
                raise PinnedReadRefused("resource_limit")
        for declaration in fields(charge):
            setattr(
                self,
                declaration.name,
                getattr(self, declaration.name) + getattr(charge, declaration.name),
            )


@dataclass(frozen=True, slots=True)
class _PageHeaderAdmission:
    header_start: int
    header_end: int
    body_start: int
    body_end: int
    compressed_page_size: int
    uncompressed_page_size: int
    page_type: int
    crc: int | None
    detail: _PageDataV1Header | _PageIndexHeader | _PageDictionaryHeader | _PageDataV2Header
    payload: bytes | None
    decode_eligible: bool


@dataclass(frozen=True, slots=True)
class _PageDataV1Header:
    num_values: int
    encoding: int
    definition_level_encoding: int
    repetition_level_encoding: int
    statistics: _PageStatistics | None


@dataclass(frozen=True, slots=True)
class _PageIndexHeader:
    pass


@dataclass(frozen=True, slots=True)
class _PageDictionaryHeader:
    num_values: int
    encoding: int
    is_sorted: bool | None


@dataclass(frozen=True, slots=True)
class _PageDataV2Header:
    num_values: int
    num_nulls: int
    num_rows: int
    encoding: int
    definition_levels_byte_length: int
    repetition_levels_byte_length: int
    is_compressed: bool | None
    effective_is_compressed: bool
    statistics: _PageStatistics | None


@dataclass(frozen=True, slots=True)
class _PageStatistics:
    max: tuple[int, int] | None
    min: tuple[int, int] | None
    null_count: int | None
    distinct_count: int | None
    max_value: tuple[int, int] | None
    min_value: tuple[int, int] | None
    is_max_value_exact: bool | None
    is_min_value_exact: bool | None


def _page_work(budget: _PageBudget) -> None:
    budget.reserve(_PageCharge(work_units=1))


def _page_required(value: int | None) -> int:
    if value is None:
        raise _CompactWireMalformed("schema_mismatch")
    return value


def _page_count(value: int | None) -> int:
    count = _page_required(value)
    if count < 0:
        raise _CompactWireMalformed("schema_mismatch")
    return count


def _page_encoding(value: int | None) -> int:
    encoding = _page_required(value)
    if encoding not in (0, 2, 3, 4, 5, 6, 7, 8, 9):
        raise PinnedReadRefused("unsupported_mode")
    return encoding


def _read_page_statistics(cursor: _CompactWireCursor, budget: _PageBudget) -> _PageStatistics:
    maximum: tuple[int, int] | None = None
    minimum: tuple[int, int] | None = None
    null_count: int | None = None
    distinct_count: int | None = None
    max_value: tuple[int, int] | None = None
    min_value: tuple[int, int] | None = None
    max_exact: bool | None = None
    min_exact: bool | None = None
    grammar = {
        1: "binary",
        2: "binary",
        3: "i64",
        4: "i64",
        5: "binary",
        6: "binary",
        7: "bool",
        8: "bool",
    }
    _page_work(budget)
    cursor.begin_struct()
    while True:
        _page_work(budget)
        field = cursor.read_field(grammar)
        if field is None:
            break
        _page_work(budget)
        match field.field_id:
            case 1:
                maximum = cursor.read_binary_span()
            case 2:
                minimum = cursor.read_binary_span()
            case 3:
                null_count = _page_count(cursor.read_i64())
            case 4:
                distinct_count = _page_count(cursor.read_i64())
            case 5:
                max_value = cursor.read_binary_span()
            case 6:
                min_value = cursor.read_binary_span()
            case 7:
                max_exact = cursor.read_bool()
            case 8:
                min_exact = cursor.read_bool()
            case _:
                raise _CompactWireMalformed("schema_mismatch")
    _page_work(budget)
    cursor.end_struct()
    _page_work(budget)
    return _PageStatistics(
        maximum, minimum, null_count, distinct_count, max_value, min_value, max_exact, min_exact
    )


def _read_page_data_v1(cursor: _CompactWireCursor, budget: _PageBudget) -> _PageDataV1Header:
    num_values: int | None = None
    encoding: int | None = None
    definition: int | None = None
    repetition: int | None = None
    statistics: _PageStatistics | None = None
    grammar = {1: "i32", 2: "i32", 3: "i32", 4: "i32", 5: "struct"}
    _page_work(budget)
    cursor.begin_struct()
    while True:
        _page_work(budget)
        field = cursor.read_field(grammar)
        if field is None:
            break
        match field.field_id:
            case 1 | 2 | 3 | 4:
                _page_work(budget)
                value = cursor.read_i32()
                match field.field_id:
                    case 1:
                        num_values = value
                    case 2:
                        encoding = value
                    case 3:
                        definition = value
                    case 4:
                        repetition = value
                    case _:
                        raise _CompactWireMalformed("schema_mismatch")
            case 5:
                statistics = _read_page_statistics(cursor, budget)
            case _:
                raise _CompactWireMalformed("schema_mismatch")
    _page_work(budget)
    cursor.end_struct()
    values = _page_count(num_values)
    value_encoding = _page_encoding(encoding)
    definition_encoding = _page_encoding(definition)
    repetition_encoding = _page_encoding(repetition)
    _page_work(budget)
    return _PageDataV1Header(
        values, value_encoding, definition_encoding, repetition_encoding, statistics
    )


def _read_page_index(cursor: _CompactWireCursor, budget: _PageBudget) -> _PageIndexHeader:
    _page_work(budget)
    cursor.begin_struct()
    _page_work(budget)
    if cursor.read_field({}) is not None:
        raise _CompactWireMalformed("schema_mismatch")
    _page_work(budget)
    cursor.end_struct()
    _page_work(budget)
    return _PageIndexHeader()


def _read_page_dictionary(cursor: _CompactWireCursor, budget: _PageBudget) -> _PageDictionaryHeader:
    num_values: int | None = None
    encoding: int | None = None
    is_sorted: bool | None = None
    grammar = {1: "i32", 2: "i32", 3: "bool"}
    _page_work(budget)
    cursor.begin_struct()
    while True:
        _page_work(budget)
        field = cursor.read_field(grammar)
        if field is None:
            break
        _page_work(budget)
        match field.field_id:
            case 1:
                num_values = cursor.read_i32()
            case 2:
                encoding = cursor.read_i32()
            case 3:
                is_sorted = cursor.read_bool()
            case _:
                raise _CompactWireMalformed("schema_mismatch")
    _page_work(budget)
    cursor.end_struct()
    values = _page_count(num_values)
    value_encoding = _page_encoding(encoding)
    _page_work(budget)
    return _PageDictionaryHeader(values, value_encoding, is_sorted)


def _read_page_data_v2(cursor: _CompactWireCursor, budget: _PageBudget) -> _PageDataV2Header:
    num_values: int | None = None
    num_nulls: int | None = None
    num_rows: int | None = None
    encoding: int | None = None
    definition: int | None = None
    repetition: int | None = None
    is_compressed: bool | None = None
    statistics: _PageStatistics | None = None
    grammar = {
        1: "i32",
        2: "i32",
        3: "i32",
        4: "i32",
        5: "i32",
        6: "i32",
        7: "bool",
        8: "struct",
    }
    _page_work(budget)
    cursor.begin_struct()
    while True:
        _page_work(budget)
        field = cursor.read_field(grammar)
        if field is None:
            break
        match field.field_id:
            case 1 | 2 | 3 | 4 | 5 | 6:
                _page_work(budget)
                value = cursor.read_i32()
                match field.field_id:
                    case 1:
                        num_values = value
                    case 2:
                        num_nulls = value
                    case 3:
                        num_rows = value
                    case 4:
                        encoding = value
                    case 5:
                        definition = value
                    case 6:
                        repetition = value
                    case _:
                        raise _CompactWireMalformed("schema_mismatch")
            case 7:
                _page_work(budget)
                is_compressed = cursor.read_bool()
            case 8:
                statistics = _read_page_statistics(cursor, budget)
            case _:
                raise _CompactWireMalformed("schema_mismatch")
    _page_work(budget)
    cursor.end_struct()
    values = _page_count(num_values)
    nulls = _page_count(num_nulls)
    rows = _page_count(num_rows)
    value_encoding = _page_encoding(encoding)
    definition_length = _page_count(definition)
    repetition_length = _page_count(repetition)
    if nulls > values or rows > values:
        raise _CompactWireMalformed("schema_mismatch")
    _page_work(budget)
    return _PageDataV2Header(
        values,
        nulls,
        rows,
        value_encoding,
        definition_length,
        repetition_length,
        is_compressed,
        is_compressed is not False,
        statistics,
    )


def _admit_page_header(
    cursor: _CompactWireCursor, *, chunk_remaining_bytes: int, budget: _PageBudget
) -> _PageHeaderAdmission:
    """Admit one bounded header and declared workload, without admitting body decoding."""
    if (
        type(cursor) is not _CompactWireCursor
        or type(budget) is not _PageBudget
        or type(chunk_remaining_bytes) is not int
        or chunk_remaining_bytes < 0
        or cursor.kind != "page_header"
        or cursor.position != cursor.start
        or cursor._structs
        or cursor._pending_bool is not None
        or cursor.budget is not budget.wire_budget
        or cursor.stop - cursor.start > chunk_remaining_bytes
    ):
        raise PinnedReadRefused("invalid_contract")
    budget.reserve(_PageCharge(pages=1))
    page_type: int | None = None
    uncompressed: int | None = None
    compressed: int | None = None
    crc: int | None = None
    detail: (
        _PageDataV1Header | _PageIndexHeader | _PageDictionaryHeader | _PageDataV2Header | None
    ) = None
    detail_type: int | None = None
    data_v1: _PageDataV1Header | None = None
    dictionary: _PageDictionaryHeader | None = None
    data_v2: _PageDataV2Header | None = None
    grammar = {
        1: "i32",
        2: "i32",
        3: "i32",
        4: "i32",
        5: "struct",
        6: "struct",
        7: "struct",
        8: "struct",
    }
    _page_work(budget)
    cursor.begin_struct()
    while True:
        _page_work(budget)
        field = cursor.read_field(grammar)
        if field is None:
            break
        if field.field_id >= 5 and detail is not None:
            raise _CompactWireMalformed("schema_mismatch")
        match field.field_id:
            case 1 | 2 | 3 | 4:
                _page_work(budget)
                value = cursor.read_i32()
                match field.field_id:
                    case 1:
                        page_type = value
                    case 2:
                        uncompressed = value
                    case 3:
                        compressed = value
                    case 4:
                        crc = value
                    case _:
                        raise _CompactWireMalformed("schema_mismatch")
            case 5:
                data_v1 = _read_page_data_v1(cursor, budget)
                detail, detail_type = data_v1, 0
            case 6:
                detail, detail_type = _read_page_index(cursor, budget), 1
            case 7:
                dictionary = _read_page_dictionary(cursor, budget)
                detail, detail_type = dictionary, 2
            case 8:
                data_v2 = _read_page_data_v2(cursor, budget)
                detail, detail_type = data_v2, 3
            case _:
                raise _CompactWireMalformed("schema_mismatch")
    _page_work(budget)
    cursor.end_struct()
    _page_work(budget)
    cursor.finish(require_exhausted=False)
    kind = _page_required(page_type)
    if kind not in (0, 1, 2, 3):
        raise PinnedReadRefused("unsupported_mode")
    uncompressed_size = _page_count(uncompressed)
    compressed_size = _page_count(compressed)
    if detail is None or detail_type != kind:
        raise _CompactWireMalformed("schema_mismatch")
    values = 0
    dictionary_entries = 0
    dictionary_payload_bytes = 0
    statistics: _PageStatistics | None = None
    if data_v1 is not None:
        values, statistics = data_v1.num_values, data_v1.statistics
    if dictionary is not None:
        dictionary_entries = dictionary.num_values
        dictionary_payload_bytes = uncompressed_size
    if data_v2 is not None:
        for size in (compressed_size, uncompressed_size):
            if (
                data_v2.definition_levels_byte_length > size
                or data_v2.repetition_levels_byte_length
                > size - data_v2.definition_levels_byte_length
            ):
                raise _CompactWireMalformed("schema_mismatch")
        if not data_v2.effective_is_compressed and compressed_size != uncompressed_size:
            raise _CompactWireMalformed("schema_mismatch")
        values, statistics = data_v2.num_values, data_v2.statistics
    header_bytes = cursor.position - cursor.start
    if (
        header_bytes > chunk_remaining_bytes
        or compressed_size > chunk_remaining_bytes - header_bytes
    ):
        raise _CompactWireMalformed("truncated_wire")
    payload = None
    if statistics is not None and any(
        span is not None
        for span in (statistics.max, statistics.min, statistics.max_value, statistics.min_value)
    ):
        payload = cursor.payload
    _page_work(budget)
    body_end = cursor.position + compressed_size
    budget.reserve(
        _PageCharge(
            compressed_bytes=compressed_size,
            uncompressed_bytes=uncompressed_size,
            values=values,
            dictionary_entries=dictionary_entries,
            dictionary_payload_bytes=dictionary_payload_bytes,
        )
    )
    _page_work(budget)
    return _PageHeaderAdmission(
        header_start=cursor.start,
        header_end=cursor.position,
        body_start=cursor.position,
        body_end=body_end,
        compressed_page_size=compressed_size,
        uncompressed_page_size=uncompressed_size,
        page_type=kind,
        crc=crc,
        detail=detail,
        payload=payload,
        decode_eligible=False,
    )


@dataclass(frozen=True, slots=True)
class _PageLevelInput:
    payload: bytes
    start: int
    stop: int
    header: _PageDataV1Header | _PageDataV2Header
    max_definition_level: int
    max_repetition_level: int


@dataclass(frozen=True, slots=True)
class _PageLevelSummary:
    repetition_span: tuple[int, int]
    definition_span: tuple[int, int]
    values_span: tuple[int, int]
    positions: int
    non_nulls: int
    row_starts: int
    first_repetition_level: int | None


_LEVEL_MAX_RUN = (1 << 31) - 1
_LEVEL_MAX_VALUE = (1 << 64) - 1


def _validate_level_input(section: _PageLevelInput, budget: _PageBudget) -> None:
    if type(section) is not _PageLevelInput or type(budget) is not _PageBudget:
        raise PinnedReadRefused("invalid_contract")
    if type(section.payload) is not bytes or any(
        type(value) is not int
        for value in (
            section.start,
            section.stop,
            section.max_definition_level,
            section.max_repetition_level,
        )
    ):
        raise PinnedReadRefused("invalid_contract")
    if (
        section.start < 0
        or section.stop < section.start
        or section.stop > len(section.payload)
        or section.max_definition_level < 0
        or section.max_repetition_level < 0
        or section.max_repetition_level > section.max_definition_level
    ):
        raise PinnedReadRefused("invalid_contract")
    header = section.header
    if type(header) not in (_PageDataV1Header, _PageDataV2Header):
        raise PinnedReadRefused("invalid_contract")
    if (
        type(header.num_values) is not int
        or header.num_values < 0
        or header.num_values > _LEVEL_MAX_RUN
    ):
        raise PinnedReadRefused("invalid_contract")
    if isinstance(header, _PageDataV1Header):
        if (
            type(header.definition_level_encoding) is not int
            or type(header.repetition_level_encoding) is not int
        ):
            raise PinnedReadRefused("invalid_contract")
        if (
            section.max_definition_level > 0 and header.definition_level_encoding not in (3, 4)
        ) or (section.max_repetition_level > 0 and header.repetition_level_encoding not in (3, 4)):
            raise PinnedReadRefused("unsupported_mode")
    else:
        if any(
            type(value) is not int or value < 0 or value > _LEVEL_MAX_RUN
            for value in (
                header.num_nulls,
                header.num_rows,
                header.definition_levels_byte_length,
                header.repetition_levels_byte_length,
            )
        ):
            raise PinnedReadRefused("invalid_contract")
        if (
            header.num_nulls > header.num_values
            or header.num_rows > header.num_values
            or (header.is_compressed is not None and type(header.is_compressed) is not bool)
            or type(header.effective_is_compressed) is not bool
            or header.effective_is_compressed is not (header.is_compressed is not False)
        ):
            raise PinnedReadRefused("invalid_contract")
        if (section.max_definition_level == 0 and header.definition_levels_byte_length != 0) or (
            section.max_repetition_level == 0 and header.repetition_levels_byte_length != 0
        ):
            raise PinnedReadRefused("unsupported_mode")
    if section.max_definition_level > _LEVEL_MAX_VALUE:
        raise PinnedReadRefused("unsupported_mode")


class _PageLevelStream:
    def __init__(self, section: _PageLevelInput, budget: _PageBudget, repetition: bool) -> None:
        self.payload = section.payload
        self.budget = budget
        self.maximum = section.max_repetition_level if repetition else section.max_definition_level
        self.width = self.maximum.bit_length()
        self.positions = section.header.num_values
        self.v2_length: int | None = None
        if isinstance(section.header, _PageDataV1Header):
            self.encoding = (
                section.header.repetition_level_encoding
                if repetition
                else section.header.definition_level_encoding
            )
        else:
            self.encoding = 3
            self.v2_length = (
                section.header.repetition_levels_byte_length
                if repetition
                else section.header.definition_levels_byte_length
            )
        self.start = section.start
        self.end = section.start
        self.stop = section.stop
        self.position = section.start
        self.remaining = 0
        self.literal = False
        self.value = 0
        self.bit_base = section.start
        self.bit_position = 0

    def _admit_bytes(self, count: int) -> int:
        if count > self.stop - self.position:
            raise _CompactWireMalformed("truncated_wire")
        if count:
            self.budget.reserve(_PageCharge(work_units=count))
        start = self.position
        self.position += count
        return start

    def initialize(self, start: int) -> int:
        self.start = self.position = start
        if self.maximum == 0:
            self.end = start
            return start
        _page_work(self.budget)
        if self.v2_length is not None:
            length = self.v2_length
            if length > self.stop - start:
                raise _CompactWireMalformed("truncated_wire")
            self.end = self.stop = start + length
        elif self.encoding == 3:
            offset = self._admit_bytes(4)
            length = 0
            for index in range(4):
                length |= self.payload[offset + index] << (index * 8)
            if length > self.stop - self.position:
                raise _CompactWireMalformed("truncated_wire")
            self.end = self.stop = self.position + length
        else:
            groups, tail = divmod(self.positions, 8)
            available = self.stop - start
            if groups > available // self.width:
                raise _CompactWireMalformed("truncated_wire")
            length = groups * self.width
            tail_bytes = (tail * self.width + 7) // 8
            if tail_bytes > available - length:
                raise _CompactWireMalformed("truncated_wire")
            length += tail_bytes
            self.bit_base = self._admit_bytes(length)
            self.end = self.stop = self.position
            self.remaining = self.positions
        return self.end

    def prepare(self, positions_left: int) -> None:
        if self.maximum == 0 or self.encoding == 4 or self.remaining:
            return
        _page_work(self.budget)
        header = 0
        for index in range(5):
            offset = self._admit_bytes(1)
            byte = self.payload[offset]
            if index == 4 and byte & 0xF0:
                raise _CompactWireMalformed("schema_mismatch")
            header |= (byte & 0x7F) << (7 * index)
            if not byte & 0x80:
                break
        else:
            raise _CompactWireMalformed("schema_mismatch")
        count = header >> 1
        if count == 0:
            raise _CompactWireMalformed("schema_mismatch")
        self.literal = bool(header & 1)
        self.bit_position = 0
        if self.literal:
            if count > _LEVEL_MAX_RUN // 8:
                raise _CompactWireMalformed("schema_mismatch")
            if count > (self.stop - self.position) // self.width:
                raise _CompactWireMalformed("truncated_wire")
            self.bit_base = self._admit_bytes(count * self.width)
            self.remaining = count * 8
            if self.remaining > positions_left + 7:
                raise PinnedReadRefused("unsupported_mode")
        else:
            offset = self._admit_bytes((self.width + 7) // 8)
            self.value = 0
            for index in range((self.width + 7) // 8):
                self.value |= self.payload[offset + index] << (index * 8)
            if self.value > self.maximum:
                raise _CompactWireMalformed("schema_mismatch")
            if count > positions_left:
                raise PinnedReadRefused("unsupported_mode")
            self.remaining = count

    def take(self) -> int:
        _page_work(self.budget)
        if self.maximum == 0:
            return 0
        if self.encoding == 3 and not self.literal:
            value = self.value
        else:
            value = 0
            for index in range(self.width):
                bit = self.bit_position + index
                byte = self.payload[self.bit_base + bit // 8]
                if self.encoding == 4:
                    value = (value << 1) | ((byte >> (7 - bit % 8)) & 1)
                else:
                    value |= ((byte >> (bit % 8)) & 1) << index
            self.bit_position += self.width
        self.remaining -= 1
        if value > self.maximum:
            raise _CompactWireMalformed("schema_mismatch")
        return value

    def finish(self) -> None:
        if self.maximum == 0:
            return
        if self.position != self.end:
            raise PinnedReadRefused("unsupported_mode")
        if self.encoding == 4:
            padding = (-self.bit_position) % 8
            if padding and self.payload[self.end - 1] & ((1 << padding) - 1):
                raise _CompactWireMalformed("schema_mismatch")
        elif self.remaining and not (self.literal and self.remaining <= 7):
            raise PinnedReadRefused("unsupported_mode")


def _scan_page_levels(section: _PageLevelInput, *, budget: _PageBudget) -> _PageLevelSummary:
    _validate_level_input(section, budget)
    count = section.header.num_values
    budget.reserve(_PageCharge(levels=2 * count, work_units=1))
    if section.max_definition_level == 0 and section.max_repetition_level == 0:
        _page_work(budget)
        non_nulls = rows = count
        first = 0 if count else None
        repetition_span = definition_span = (section.start, section.start)
        values_start = section.start
        _page_work(budget)
    else:
        repetition = _PageLevelStream(section, budget, True)
        definition = _PageLevelStream(section, budget, False)
        definition_start = repetition.initialize(section.start)
        values_start = definition.initialize(definition_start)
        non_nulls = rows = 0
        first = None
        for index in range(count):
            repetition.prepare(count - index)
            definition.prepare(count - index)
            rep = repetition.take()
            defined = definition.take()
            _page_work(budget)
            if first is None:
                first = rep
            if rep == 0:
                rows += 1
            if defined == section.max_definition_level:
                non_nulls += 1
        _page_work(budget)
        repetition.finish()
        definition.finish()
        repetition_span = (repetition.start, repetition.end)
        definition_span = (definition.start, definition.end)
    header = section.header
    if isinstance(header, _PageDataV2Header) and (
        non_nulls != count - header.num_nulls
        or rows != header.num_rows
        or (count > 0 and first != 0)
    ):
        raise _CompactWireMalformed("schema_mismatch")
    return _PageLevelSummary(
        repetition_span=repetition_span,
        definition_span=definition_span,
        values_span=(values_start, section.stop),
        positions=count,
        non_nulls=non_nulls,
        row_starts=rows,
        first_repetition_level=first,
    )


def _verify_page_crc(
    payload: bytes,
    *,
    start: int,
    stop: int,
    crc: int | None,
    budget: _PageBudget,
) -> None:
    if (
        type(payload) is not bytes
        or type(start) is not int
        or type(stop) is not int
        or type(budget) is not _PageBudget
        or (crc is not None and (type(crc) is not int or not -(1 << 31) <= crc < (1 << 31)))
        or not 0 <= start <= stop <= len(payload)
    ):
        raise PinnedReadRefused("invalid_contract")
    _page_work(budget)
    if crc is None:
        _page_work(budget)
        return
    register = 0xFFFFFFFF
    # Scalar updates keep checksum work interruptible by the shared deadline.
    for position in range(start, stop):
        _page_work(budget)
        register ^= payload[position]
        for _ in range(8):
            _page_work(budget)
            register = (register >> 1) ^ (0xEDB88320 if register & 1 else 0)
    _page_work(budget)
    if (register ^ 0xFFFFFFFF) != (crc & 0xFFFFFFFF):
        raise _CompactWireMalformed("invalid_wire")


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _LiveFooterAcquisition:
    source: _PinnedSource
    read_budget: _PinnedReadBudget
    page_budget: _PageBudget | None
    wire_budget: _CompactWireBudget | None
    source_identity: _PinnedSourceIdentity
    source_size: int
    footer_start: int
    footer_end: int
    payload: bytes
    receipt_before: tuple[int, int]
    receipt_after: tuple[int, int]


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _OwnedPageHeaderAdmission:
    acquisition: _LiveFooterAcquisition
    envelope: _FooterEnvelope
    profile: _FooterProfile
    chunk: _FooterChunkProfile
    leaf: _FooterLeafProfile
    page_origin: int
    admission: _PageHeaderAdmission
    body_entry_work_units: int

    @property
    def absolute_header_span(self) -> tuple[int, int]:
        return (
            self.page_origin + self.admission.header_start,
            self.page_origin + self.admission.header_end,
        )

    @property
    def absolute_body_span(self) -> tuple[int, int]:
        return (
            self.page_origin + self.admission.body_start,
            self.page_origin + self.admission.body_end,
        )


def _live_footer_snapshot(value: tuple[int, int]) -> bool:
    return (
        type(value) is tuple
        and len(value) == 2
        and all(type(item) is int and item >= 0 for item in value)
    )


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _OwnedPageBody:
    header: _OwnedPageHeaderAdmission
    payload: bytes
    receipt_after: tuple[int, int]
    crc_verified: bool


def _read_owned_initial_page_body(
    header: _OwnedPageHeaderAdmission, *, budget: _PageBudget
) -> _OwnedPageBody:
    return _read_owned_page_body(header, budget=budget)


def _read_owned_page_body(
    header: _OwnedPageHeaderAdmission,
    *,
    budget: _PageBudget,
    owner: _OwnedColumnChunk | None = None,
) -> _OwnedPageBody:
    from liq.store.timestamp_metadata import _read_pinned_range

    if (
        type(header) is not _OwnedPageHeaderAdmission
        or type(header.acquisition) is not _LiveFooterAcquisition
        or type(header.admission) is not _PageHeaderAdmission
        or (type(budget) is not _PageBudget)
        or (budget is not header.acquisition.page_budget)
        or (not _live_footer_snapshot(header.acquisition.receipt_after))
    ):
        raise PinnedReadRefused("invalid_contract")
    if owner is not None:
        if type(owner) is not _OwnedColumnChunk:
            raise PinnedReadRefused("invalid_contract")
        if (
            owner._phase != "attempted"
            or owner._body is not None
            or header.acquisition is not owner.acquisition
            or (header.envelope is not owner.envelope)
            or (header.profile is not owner.profile)
            or (header.chunk is not owner._chunk)
            or (header.leaf is not owner._leaf)
            or (budget is not owner.budget)
        ):
            raise PinnedReadRefused("invalid_contract")
    acquisition = header.acquisition
    admission = header.admission
    if (
        any(
            type(value) is not int
            for value in (
                header.page_origin,
                header.body_entry_work_units,
                admission.header_start,
                admission.header_end,
                admission.body_start,
                admission.body_end,
                admission.compressed_page_size,
            )
        )
        or header.body_entry_work_units < 0
        or header.body_entry_work_units != budget.work_units
        or (admission.header_start != 0)
        or (not 0 < admission.header_end == admission.body_start)
        or (admission.compressed_page_size < 0)
        or (admission.body_end - admission.body_start != admission.compressed_page_size)
        or (admission.decode_eligible is not False)
        or (
            admission.crc is not None
            and (type(admission.crc) is not int or not -(1 << 31) <= admission.crc < 1 << 31)
        )
    ):
        raise PinnedReadRefused("invalid_contract")
    before_header = acquisition.receipt_after if owner is None else owner._receipt
    expected = (before_header[0], before_header[1] + admission.header_end - admission.header_start)
    _live_footer_validate(acquisition, expected_current_receipt=expected)
    envelope = header.envelope
    profile = header.profile
    chunk = header.chunk
    leaf = header.leaf
    if (
        acquisition.source._closed
        or type(envelope) is not _FooterEnvelope
        or type(envelope.extent) is not _FooterExtent
        or (type(envelope.receipt) is not _FooterEnvelopeReceipt)
        or (envelope.payload is not acquisition.payload)
        or (envelope.source_identity is not acquisition.source_identity)
        or (envelope.read_budget is not acquisition.read_budget)
        or (envelope.extent.source_size != acquisition.source_size)
        or (envelope.extent.footer_start != acquisition.footer_start)
        or (envelope.extent.footer_end != acquisition.footer_end)
        or (envelope.receipt.whole_source_digest_verified is not False)
        or (
            (envelope.receipt.source_opens_before, envelope.receipt.total_read_bytes_before)
            != acquisition.receipt_before
        )
        or (
            (envelope.receipt.source_opens_after, envelope.receipt.total_read_bytes_after)
            != acquisition.receipt_after
        )
        or (
            envelope.receipt.ranges
            != (
                (0, 4),
                (acquisition.footer_end, acquisition.source_size),
                (acquisition.footer_start, acquisition.footer_end),
            )
        )
        or (type(profile) is not _FooterProfile)
        or (type(profile.document) is not _FooterDocument)
        or (profile.document.payload is not envelope.payload)
        or (profile.document.extent is not envelope.extent)
        or (type(profile.document.budget) is not _FooterBudget)
        or (profile.document.budget.wire_budget is not acquisition.wire_budget)
        or (profile.read_eligible is not False)
        or (type(profile.chunks) is not tuple)
        or (type(profile.leaves) is not tuple)
        or (not profile.chunks)
        or (len(profile.chunks) > profile.document.budget.limits.max_total_column_chunks)
        or (len(profile.leaves) > profile.document.budget.limits.max_leaf_columns)
        or (type(chunk) is not _FooterChunkProfile)
        or (type(leaf) is not _FooterLeafProfile)
        or (type(leaf.leaf_ordinal) is not int)
        or (not 0 <= leaf.leaf_ordinal < len(profile.leaves))
        or (profile.leaves[leaf.leaf_ordinal] is not leaf)
        or (chunk.schema_index != leaf.schema_index)
        or (chunk.physical_type != leaf.physical_type)
        or (type(chunk.candidate_extent) is not tuple)
        or (len(chunk.candidate_extent) != 2)
        or any(type(value) is not int for value in chunk.candidate_extent)
        or (
            not 4
            <= header.page_origin
            == (chunk.candidate_extent[0] if owner is None else owner._next)
        )
        or (
            not header.page_origin + admission.body_end
            <= chunk.candidate_extent[1]
            <= acquisition.footer_start
        )
    ):
        raise PinnedReadRefused("invalid_contract")
    read = acquisition.read_budget
    size = admission.compressed_page_size
    if size > read.limits.max_total_read_bytes - read.total_read_bytes:
        raise PinnedReadRefused("resource_limit")
    budget.reserve(_PageCharge(allocation_bytes=2 * size, work_units=1))
    parts: list[bytes] = []
    start, stop = header.absolute_body_span
    position = start
    while position < stop:
        length = min(stop - position, _PINNED_READ_CHUNK_BYTES)
        _page_work(budget)
        parts.append(_read_pinned_range(acquisition.source, offset=position, length=length))
        position += length
    _page_work(budget)
    payload = b"".join(parts)
    _verify_page_crc(payload, start=0, stop=size, crc=admission.crc, budget=budget)
    _page_work(budget)
    receipt = (read.source_opens, read.total_read_bytes)
    if receipt != (expected[0], expected[1] + size):
        raise PinnedReadRefused("invalid_contract")
    return _OwnedPageBody(header, payload, receipt, admission.crc is not None)


def _live_footer_validate(
    acquisition: _LiveFooterAcquisition,
    *,
    expected_current_receipt: tuple[int, int] | None = None,
) -> None:
    from liq.store.timestamp_metadata import _PinnedSource

    if type(acquisition) is not _LiveFooterAcquisition or (
        expected_current_receipt is not None and not _live_footer_snapshot(expected_current_receipt)
    ):
        raise PinnedReadRefused("invalid_contract")
    source = acquisition.source
    read = acquisition.read_budget
    if (
        type(source) is not _PinnedSource
        or type(read) is not _PinnedReadBudget
        or source.budget is not read
        or type(source.identity) is not tuple
        or len(source.identity) != 5
        or any(type(value) is not int for value in source.identity)
        or acquisition.source_identity is not source.identity
        or type(acquisition.source_size) is not int
        or acquisition.source_size != source.size
        or type(acquisition.footer_start) is not int
        or type(acquisition.footer_end) is not int
        or not 4 <= acquisition.footer_start < acquisition.footer_end == source.size - 8
        or type(acquisition.payload) is not bytes
        or len(acquisition.payload) != acquisition.footer_end - acquisition.footer_start
        or not _live_footer_snapshot(acquisition.receipt_before)
        or not _live_footer_snapshot(acquisition.receipt_after)
        or not _live_footer_snapshot((read.source_opens, read.total_read_bytes))
        or acquisition.receipt_before[0] >= acquisition.receipt_after[0]
        or acquisition.receipt_after[1] - acquisition.receipt_before[1]
        != 12 + len(acquisition.payload)
        or (read.source_opens, read.total_read_bytes)
        != (
            acquisition.receipt_after
            if expected_current_receipt is None
            else expected_current_receipt
        )
    ):
        raise PinnedReadRefused("invalid_contract")
    pages = acquisition.page_budget
    if pages is None:
        if acquisition.wire_budget is not None:
            raise PinnedReadRefused("invalid_contract")
    elif (
        type(pages) is not _PageBudget
        or pages.read_budget is not read
        or type(acquisition.wire_budget) is not _CompactWireBudget
        or pages.wire_budget is not acquisition.wire_budget
    ):
        raise PinnedReadRefused("invalid_contract")


def _live_footer_read(
    source: _PinnedSource, offset: int, length: int, pages: _PageBudget | None
) -> bytes:
    from liq.store.timestamp_metadata import _PinnedSource, _read_pinned_range

    if (
        type(source) is not _PinnedSource
        or source._closed
        or type(source.budget) is not _PinnedReadBudget
        or type(offset) is not int
        or type(length) is not int
        or offset < 0
        or length <= 0
        or offset + length > source.size
    ):
        raise PinnedReadRefused("invalid_contract")
    if length > source.budget.limits.max_total_read_bytes - source.budget.total_read_bytes:
        raise PinnedReadRefused("resource_limit")
    if pages is not None:
        pages.reserve(_PageCharge(allocation_bytes=length, work_units=1))
    return _read_pinned_range(source, offset=offset, length=length)


def _read_footer_from_source(
    source: _PinnedSource,
    *,
    max_footer_bytes: int,
    max_retained_payload_bytes: int,
    budget: _PinnedReadBudget,
    receipt_before: tuple[int, int],
    page_budget: _PageBudget | None = None,
) -> _LiveFooterAcquisition:
    from liq.store.timestamp_metadata import TimestampMetadataRefused, _PinnedSource

    if (
        type(source) is not _PinnedSource
        or source._closed
        or type(budget) is not _PinnedReadBudget
        or source.budget is not budget
        or type(source.identity) is not tuple
        or len(source.identity) != 5
        or any(type(value) is not int for value in source.identity)
        or not _live_footer_snapshot((budget.source_opens, budget.total_read_bytes))
        or type(max_footer_bytes) is not int
        or max_footer_bytes <= 0
        or type(max_retained_payload_bytes) is not int
        or max_retained_payload_bytes <= 0
        or not _live_footer_snapshot(receipt_before)
        or receipt_before[0] >= budget.source_opens
        or receipt_before[1] > budget.total_read_bytes
        or (
            page_budget is not None
            and (
                type(page_budget) is not _PageBudget
                or page_budget.read_budget is not budget
                or type(page_budget.wire_budget) is not _CompactWireBudget
            )
        )
    ):
        raise PinnedReadRefused("invalid_contract")
    size = source.size
    if size < 12:
        raise TimestampMetadataRefused("footer envelope length")
    if (
        max_retained_payload_bytes < 12
        or budget.limits.max_total_read_bytes - budget.total_read_bytes < 12
    ):
        raise PinnedReadRefused("resource_limit")
    leading = _live_footer_read(source, 0, 4, page_budget)
    if leading != b"PAR1":
        if leading == b"PARE":
            raise PinnedReadRefused("unsupported_mode")
        raise TimestampMetadataRefused("footer envelope magic")
    trailer_start = size - 8
    trailing = _live_footer_read(source, trailer_start, 8, page_budget)
    if not (trailing[4] == 80 and trailing[5] == 65 and trailing[6] == 82 and trailing[7] == 49):
        if trailing[4] == 80 and trailing[5] == 65 and trailing[6] == 82 and trailing[7] == 69:
            raise PinnedReadRefused("unsupported_mode")
        raise TimestampMetadataRefused("footer envelope magic")
    length = trailing[0] | (trailing[1] << 8) | (trailing[2] << 16) | (trailing[3] << 24)
    start = trailer_start - length
    if length == 0 or start < 4:
        raise TimestampMetadataRefused("footer envelope length")
    if (
        length > max_footer_bytes
        or length + 12 > max_retained_payload_bytes
        or length > budget.limits.max_total_read_bytes - budget.total_read_bytes
    ):
        raise PinnedReadRefused("resource_limit")
    payload = _live_footer_read(source, start, length, page_budget)
    return _LiveFooterAcquisition(
        source,
        budget,
        page_budget,
        None if page_budget is None else page_budget.wire_budget,
        source.identity,
        size,
        start,
        trailer_start,
        payload,
        receipt_before,
        (budget.source_opens, budget.total_read_bytes),
    )


def _footer_envelope_from_acquisition(acquisition: _LiveFooterAcquisition) -> _FooterEnvelope:
    _live_footer_validate(acquisition)
    extent = _FooterExtent(
        acquisition.source_size, acquisition.footer_start, acquisition.footer_end
    )
    receipt = _FooterEnvelopeReceipt(
        acquisition.receipt_before[0],
        acquisition.receipt_after[0],
        acquisition.receipt_before[1],
        acquisition.receipt_after[1],
        (
            (0, 4),
            (acquisition.footer_end, acquisition.source_size),
            (acquisition.footer_start, acquisition.footer_end),
        ),
        False,
    )
    return _FooterEnvelope(
        acquisition.payload, extent, acquisition.source_identity, receipt, acquisition.read_budget
    )


def _validate_owned_header_inputs(
    acquisition: _LiveFooterAcquisition,
    envelope: _FooterEnvelope,
    profile: _FooterProfile,
    *,
    row_group_index: int,
    column_index: int,
    budget: _PageBudget,
    expected_current_receipt: tuple[int, int] | None = None,
) -> None:
    _live_footer_validate(acquisition, expected_current_receipt=expected_current_receipt)
    if (
        acquisition.source._closed
        or type(envelope) is not _FooterEnvelope
        or type(envelope.extent) is not _FooterExtent
        or (type(envelope.receipt) is not _FooterEnvelopeReceipt)
        or (envelope.payload is not acquisition.payload)
        or (envelope.source_identity is not acquisition.source_identity)
        or (envelope.read_budget is not acquisition.read_budget)
        or (type(profile) is not _FooterProfile)
        or (type(profile.document) is not _FooterDocument)
        or (profile.document.payload is not envelope.payload)
        or (profile.document.extent is not envelope.extent)
        or (type(profile.document.budget) is not _FooterBudget)
        or (type(budget) is not _PageBudget)
        or (budget is not acquisition.page_budget)
        or (budget.read_budget is not acquisition.read_budget)
        or (budget.wire_budget is not acquisition.wire_budget)
        or (profile.document.budget.wire_budget is not acquisition.wire_budget)
        or (type(row_group_index) is not int)
        or (row_group_index < 0)
        or (type(column_index) is not int)
        or (column_index < 0)
        or (type(profile.chunks) is not tuple)
        or (type(profile.leaves) is not tuple)
        or (len(profile.chunks) > profile.document.budget.limits.max_total_column_chunks)
        or (len(profile.leaves) > profile.document.budget.limits.max_leaf_columns)
        or (envelope.extent.source_size != acquisition.source_size)
        or (envelope.extent.footer_start != acquisition.footer_start)
        or (envelope.extent.footer_end != acquisition.footer_end)
        or (envelope.receipt.whole_source_digest_verified is not False)
        or (
            (envelope.receipt.source_opens_before, envelope.receipt.total_read_bytes_before)
            != acquisition.receipt_before
        )
        or (
            (envelope.receipt.source_opens_after, envelope.receipt.total_read_bytes_after)
            != acquisition.receipt_after
        )
        or (
            envelope.receipt.ranges
            != (
                (0, 4),
                (acquisition.footer_end, acquisition.source_size),
                (acquisition.footer_start, acquisition.footer_end),
            )
        )
    ):
        raise PinnedReadRefused("invalid_contract")


def _admit_owned_initial_page_header(
    acquisition: _LiveFooterAcquisition,
    envelope: _FooterEnvelope,
    profile: _FooterProfile,
    *,
    row_group_index: int,
    column_index: int,
    budget: _PageBudget,
) -> _OwnedPageHeaderAdmission:
    return _admit_owned_page_header(
        acquisition,
        envelope,
        profile,
        row_group_index=row_group_index,
        column_index=column_index,
        budget=budget,
    )


def _admit_owned_page_header(
    acquisition: _LiveFooterAcquisition,
    envelope: _FooterEnvelope,
    profile: _FooterProfile,
    *,
    row_group_index: int,
    column_index: int,
    budget: _PageBudget,
    owner: _OwnedColumnChunk | None = None,
) -> _OwnedPageHeaderAdmission:
    from liq.store.timestamp_metadata import _read_pinned_range

    if owner is not None:
        if type(owner) is not _OwnedColumnChunk:
            raise PinnedReadRefused("invalid_contract")
        if (
            owner._phase != "attempted"
            or owner._body is not None
            or owner.acquisition is not acquisition
            or (owner.envelope is not envelope)
            or (owner.profile is not profile)
            or (owner.budget is not budget)
            or (owner.row_group_index != row_group_index)
            or (owner.column_index != column_index)
        ):
            raise PinnedReadRefused("invalid_contract")
    _validate_owned_header_inputs(
        acquisition,
        envelope,
        profile,
        row_group_index=row_group_index,
        column_index=column_index,
        budget=budget,
        expected_current_receipt=None if owner is None else owner._receipt,
    )
    if owner is not None and owner._page_count > 0:
        chunk, leaf = owner._selected()
        origin = owner._next
        stop = owner._extent[1]
        dictionary = chunk.dictionary_page_offset
    else:
        _owned_header_flags(profile.flags)
        _page_work(budget)
        chunk: _FooterChunkProfile | None = None
        for candidate in profile.chunks:
            _page_work(budget)
            if (
                type(candidate) is not _FooterChunkProfile
                or type(candidate.row_group_index) is not int
                or candidate.row_group_index < 0
                or (type(candidate.column_index) is not int)
                or (candidate.column_index < 0)
            ):
                raise PinnedReadRefused("invalid_contract")
            if (
                candidate.row_group_index == row_group_index
                and candidate.column_index == column_index
            ):
                if chunk is not None:
                    raise PinnedReadRefused("invalid_contract")
                chunk = candidate
        if chunk is None:
            raise PinnedReadRefused("invalid_contract")
        if chunk.schema_index is None:
            raise PinnedReadRefused("unsupported_mode")
        if type(chunk.schema_index) is not int or chunk.schema_index < 0:
            raise PinnedReadRefused("invalid_contract")
        leaf: _FooterLeafProfile | None = None
        for candidate_leaf in profile.leaves:
            _page_work(budget)
            if (
                type(candidate_leaf) is not _FooterLeafProfile
                or type(candidate_leaf.schema_index) is not int
                or candidate_leaf.schema_index < 0
            ):
                raise PinnedReadRefused("invalid_contract")
            if candidate_leaf.schema_index == chunk.schema_index:
                if leaf is not None:
                    raise PinnedReadRefused("invalid_contract")
                leaf = candidate_leaf
        if leaf is None:
            raise PinnedReadRefused("invalid_contract")
        _owned_header_flags(chunk.flags)
        _owned_header_flags(leaf.flags)
        _page_work(budget)
        _owned_header_policy(profile, chunk, leaf)
        extent = chunk.candidate_extent
        if extent is None:
            raise PinnedReadRefused("unsupported_mode")
        if (
            type(extent) is not tuple
            or len(extent) != 2
            or any(type(value) is not int for value in extent)
        ):
            raise PinnedReadRefused("invalid_contract")
        origin, stop = extent
        if origin == stop:
            raise PinnedReadRefused("invalid_contract")
        if not 4 <= origin < stop <= acquisition.footer_start:
            raise PinnedReadRefused("unsupported_mode")
        dictionary = chunk.dictionary_page_offset
        if dictionary is not None:
            if (
                type(dictionary) is not int
                or dictionary != origin
                or chunk.data_page_offset is None
                or (not dictionary < chunk.data_page_offset < stop)
            ):
                raise PinnedReadRefused("unsupported_mode")
        elif chunk.data_page_offset != origin:
            raise PinnedReadRefused("unsupported_mode")
        if owner is not None:
            owner._chunk, owner._leaf = (chunk, leaf)
            owner._extent = (origin, stop)
            owner._next = origin

    def fetch(offset: int, length: int) -> bytes:
        if (
            type(offset) is not int
            or type(length) is not int
            or offset < 0
            or (length <= 0)
            or (offset + length > stop - origin)
        ):
            raise PinnedReadRefused("invalid_contract")
        return _read_pinned_range(acquisition.source, offset=origin + offset, length=length)

    cursor = _CompactWireCursor(
        b"",
        0,
        stop - origin,
        budget.wire_budget,
        kind="page_header",
        fetch=fetch,
        page_budget=budget,
    )
    admission = _admit_page_header(cursor, chunk_remaining_bytes=stop - origin, budget=budget)
    if (
        admission.header_start != 0
        or not 0
        < admission.header_end
        == admission.body_start
        <= admission.body_end
        <= stop - origin
        or (
            owner is None
            and (
                admission.page_type != 2
                if dictionary is not None
                else admission.page_type not in (0, 3)
            )
        )
    ):
        raise _CompactWireMalformed("schema_mismatch")
    if owner is not None:
        owner._check_header(admission, origin)
    _page_work(budget)
    return _OwnedPageHeaderAdmission(
        acquisition, envelope, profile, chunk, leaf, origin, admission, budget.work_units
    )


def _owned_header_flags(value: frozenset[_FooterCapability]) -> None:
    known = (
        "root_repetition_present",
        "primitive_child_count_present",
        "row_group_ordinal_interpretation_unresolved",
        "unresolved_schema_tree",
        "ambiguous_projection_name",
        "unresolved_logical_compatibility",
        "external_column_reference",
        "plaintext_column_metadata_absent",
        "encrypted_column_metadata_present",
        "column_encryption_present",
        "footer_encryption_present",
        "footer_signing_metadata_present",
        "arrow_schema_metadata_present",
        "arrow_extension_metadata_present",
        "opaque_metadata_present",
        "unbounded_bloom_extent",
        "legacy_index_page_reference",
        "unrecognized_file_version",
        "unresolved_extent_interpretation",
        "page_profile_unverified",
        "native_conversion_unproved",
        "source_binding_unproved",
        "utc_value_gate_unproved",
    )
    if (
        type(value) is not frozenset
        or len(value) > len(known)
        or any(type(flag) is not str or flag not in known for flag in value)
    ):
        raise PinnedReadRefused("invalid_contract")


def _owned_header_policy(
    profile: _FooterProfile, chunk: _FooterChunkProfile, leaf: _FooterLeafProfile
) -> None:
    global_blockers = (
        "unresolved_schema_tree",
        "footer_encryption_present",
        "footer_signing_metadata_present",
        "unrecognized_file_version",
        "unresolved_extent_interpretation",
    )
    selected_blockers = (
        "primitive_child_count_present",
        "unresolved_schema_tree",
        "ambiguous_projection_name",
        "external_column_reference",
        "plaintext_column_metadata_absent",
        "encrypted_column_metadata_present",
        "column_encryption_present",
        "unbounded_bloom_extent",
        "legacy_index_page_reference",
        "unresolved_extent_interpretation",
    )
    if any(flag in profile.flags for flag in global_blockers) or any(
        flag in chunk.flags or flag in leaf.flags for flag in selected_blockers
    ):
        raise PinnedReadRefused("unsupported_mode")
    if (
        type(chunk.physical_type) is not int
        or type(leaf.physical_type) is not int
        or chunk.physical_type != leaf.physical_type
        or type(chunk.codec) is not int
        or chunk.codec < 0
        or type(chunk.num_values) is not int
        or chunk.num_values < 0
        or type(chunk.compressed_size) is not int
        or chunk.compressed_size < 0
        or type(chunk.uncompressed_size) is not int
        or chunk.uncompressed_size < 0
        or type(chunk.row_group_rows) is not int
        or chunk.row_group_rows < 0
        or type(chunk.data_page_offset) is not int
        or chunk.data_page_offset < 4
        or type(leaf.definition_depth) is not int
        or type(leaf.repetition_depth) is not int
        or not 0 <= leaf.repetition_depth <= leaf.definition_depth
        or type(leaf.path) is not tuple
        or not leaf.path
        or type(chunk.encodings) is not tuple
        or not chunk.encodings
    ):
        raise PinnedReadRefused("unsupported_mode")
    if (
        len(leaf.path) > profile.document.budget.limits.max_schema_depth
        or len(chunk.encodings) > profile.document.budget.wire_budget.limits.max_items_per_container
    ):
        raise PinnedReadRefused("invalid_contract")
    if any(type(value) is not int or value < 0 for value in chunk.encodings):
        raise PinnedReadRefused("unsupported_mode")
    for span in leaf.path:
        if (
            type(span) is not _FooterSpan
            or type(span.start) is not int
            or type(span.end) is not int
            or not 0 <= span.start <= span.end <= len(profile.document.payload)
        ):
            raise PinnedReadRefused("unsupported_mode")


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _OwnedChunkFramingReceipt:
    row_group_index: int
    column_index: int
    byte_extent: tuple[int, int]
    page_count: int
    data_page_count: int
    dictionary_page_count: int
    first_dictionary_offset: int | None
    first_data_offset: int | None
    compressed_total: int
    declared_uncompressed_total: int
    data_positions: int
    receipt_after: tuple[int, int]
    status: Literal["opaque_framing_provisional"]
    whole_source_digest_verified: Literal[False]


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _OwnedPageLevels:
    body: _OwnedPageBody
    summary: _PageLevelSummary
    receipt_after: tuple[int, int]
    work_before: int
    work_after: int


@dataclass(slots=True, repr=False, eq=False)
class _OwnedColumnChunk:
    """Mutable single-use progress for one live source-owned opaque column chunk."""

    acquisition: _LiveFooterAcquisition
    envelope: _FooterEnvelope
    profile: _FooterProfile
    row_group_index: int
    column_index: int
    budget: _PageBudget
    _phase: Literal["ready", "attempted", "poisoned", "completed"] = _footer_record_field(
        init=False, default="attempted"
    )
    _chunk: _FooterChunkProfile | None = _footer_record_field(init=False, default=None)
    _leaf: _FooterLeafProfile | None = _footer_record_field(init=False, default=None)
    _extent: tuple[int, int] = _footer_record_field(init=False, default=(0, 0))
    _body: _OwnedPageBody | None = _footer_record_field(init=False, default=None)
    _levels: _OwnedPageLevels | None = _footer_record_field(init=False, default=None)
    _receipt: tuple[int, int] = _footer_record_field(init=False, default=(0, 0))
    _work: int = _footer_record_field(init=False, default=0)
    _next: int = _footer_record_field(init=False, default=0)
    _page_count: int = _footer_record_field(init=False, default=0)
    _data_page_count: int = _footer_record_field(init=False, default=0)
    _dictionary_page_count: int = _footer_record_field(init=False, default=0)
    _first_dictionary_offset: int | None = _footer_record_field(init=False, default=None)
    _first_data_offset: int | None = _footer_record_field(init=False, default=None)
    _compressed_total: int = _footer_record_field(init=False, default=0)
    _declared_uncompressed_total: int = _footer_record_field(init=False, default=0)
    _data_positions: int = _footer_record_field(init=False, default=0)

    @property
    def current_body(self) -> _OwnedPageBody:
        if type(self) is not _OwnedColumnChunk or self._phase != "ready":
            raise PinnedReadRefused("invalid_contract")
        body = self._body
        if type(body) is not _OwnedPageBody:
            raise PinnedReadRefused("invalid_contract")
        return body

    def _selected(self) -> tuple[_FooterChunkProfile, _FooterLeafProfile]:
        chunk, leaf = self._chunk, self._leaf
        if type(chunk) is not _FooterChunkProfile or type(leaf) is not _FooterLeafProfile:
            raise PinnedReadRefused("invalid_contract")
        return chunk, leaf

    def _check_ready(self, body: _OwnedPageBody, *, finishing: bool) -> None:
        if self._phase != "ready" or type(body) is not _OwnedPageBody or body is not self._body:
            raise PinnedReadRefused("invalid_contract")
        _validate_owned_header_inputs(
            self.acquisition,
            self.envelope,
            self.profile,
            row_group_index=self.row_group_index,
            column_index=self.column_index,
            budget=self.budget,
            expected_current_receipt=self._receipt,
        )
        chunk, leaf = self._selected()
        header = body.header
        if (
            type(header) is not _OwnedPageHeaderAdmission
            or header.acquisition is not self.acquisition
            or header.envelope is not self.envelope
            or header.profile is not self.profile
            or header.chunk is not chunk
            or header.leaf is not leaf
            or chunk.row_group_index != self.row_group_index
            or chunk.column_index != self.column_index
            or body.receipt_after != self._receipt
            or self.budget.work_units != self._work
            or self.acquisition.source._closed
            or not self._extent[0] <= self._next <= self._extent[1]
            or (self._next != self._extent[1] if finishing else self._next == self._extent[1])
        ):
            raise PinnedReadRefused("invalid_contract")

    def _check_header(self, admission: _PageHeaderAdmission, origin: int) -> None:
        chunk, _ = self._selected()
        _page_work(self.budget)
        match admission.page_type:
            case 1:
                raise PinnedReadRefused("unsupported_mode")
            case 2:
                if (
                    self._page_count != 0
                    or self._dictionary_page_count != 0
                    or chunk.dictionary_page_offset is None
                    or origin != chunk.dictionary_page_offset
                    or type(admission.detail) is not _PageDictionaryHeader
                ):
                    raise _CompactWireMalformed("schema_mismatch")
                declared = (admission.detail.encoding,)
            case 0 | 3:
                if (self._page_count == 0 and chunk.dictionary_page_offset is not None) or (
                    self._first_data_offset is None and origin != chunk.data_page_offset
                ):
                    raise _CompactWireMalformed("schema_mismatch")
                match admission.detail:
                    case _PageDataV1Header() as detail:
                        declared = (
                            detail.encoding,
                            detail.definition_level_encoding,
                            detail.repetition_level_encoding,
                        )
                    case _PageDataV2Header() as detail:
                        declared = (detail.encoding,)
                    case _:
                        raise _CompactWireMalformed("schema_mismatch")
                if declared[0] in (2, 8) and self._dictionary_page_count == 0:
                    raise _CompactWireMalformed("schema_mismatch")
            case _:
                raise PinnedReadRefused("unsupported_mode")
        encodings = chunk.encodings
        if type(encodings) is not tuple:
            raise PinnedReadRefused("invalid_contract")
        for encoding in declared:
            for candidate in encodings:
                _page_work(self.budget)
                if type(candidate) is not int:
                    raise PinnedReadRefused("invalid_contract")
                if candidate == encoding:
                    break
            else:
                raise _CompactWireMalformed("schema_mismatch")

    def _publish(self, body: _OwnedPageBody) -> None:
        header = body.header
        admission = header.admission
        read = self.acquisition.read_budget
        receipt = (read.source_opens, read.total_read_bytes)
        if self.acquisition.source._closed or receipt != body.receipt_after:
            raise PinnedReadRefused("invalid_contract")
        self._page_count += 1
        self._next = header.page_origin + admission.body_end
        self._compressed_total += admission.header_end - admission.header_start + len(body.payload)
        self._declared_uncompressed_total += (
            admission.header_end - admission.header_start + admission.uncompressed_page_size
        )
        detail = admission.detail
        match detail:
            case _PageDictionaryHeader():
                self._dictionary_page_count += 1
                self._first_dictionary_offset = header.page_origin
            case _PageDataV1Header() | _PageDataV2Header():
                self._data_page_count += 1
                self._data_positions += detail.num_values
                if self._first_data_offset is None:
                    self._first_data_offset = header.page_origin
            case _:
                raise PinnedReadRefused("invalid_contract")
        self._body = body
        self._receipt = receipt
        self._work = self.budget.work_units
        self._phase = "ready"

    def _poison_attempt(self) -> None:
        if self._phase == "attempted":
            self._phase = "poisoned"
            self._body = None
            self._levels = None

    def consume_levels(self, body: _OwnedPageBody) -> _OwnedPageLevels:
        """Scan one current uncompressed data page within the owner's shared work budget."""
        if type(self) is not _OwnedColumnChunk:
            raise PinnedReadRefused("invalid_contract")
        self._check_ready(body, finishing=self._next == self._extent[1])
        if self._levels is not None:
            raise PinnedReadRefused("invalid_contract")
        header = body.header
        if header.chunk.codec != 0:
            raise PinnedReadRefused("unsupported_mode")
        match header.admission.detail:
            case _PageDataV1Header() | _PageDataV2Header() as detail:
                pass
            case _:
                raise PinnedReadRefused("unsupported_mode")
        definition_depth = header.leaf.definition_depth
        repetition_depth = header.leaf.repetition_depth
        if definition_depth is None or repetition_depth is None:
            raise PinnedReadRefused("invalid_contract")
        section = _PageLevelInput(
            body.payload, 0, len(body.payload), detail, definition_depth, repetition_depth
        )
        _validate_level_input(section, self.budget)
        work_before = self.budget.work_units
        self._phase, self._body = "attempted", None
        try:
            _page_work(self.budget)
            if len(body.payload) != header.admission.uncompressed_page_size:
                raise _CompactWireMalformed("schema_mismatch")
            summary = _scan_page_levels(section, budget=self.budget)
            _page_work(self.budget)
            read = self.acquisition.read_budget
            receipt_after = (read.source_opens, read.total_read_bytes)
            if self.acquisition.source._closed or receipt_after != self._receipt:
                raise PinnedReadRefused("invalid_contract")
            result = _OwnedPageLevels(
                body, summary, receipt_after, work_before, self.budget.work_units
            )
            self._body, self._levels = body, result
            self._work = self.budget.work_units
            self._phase = "ready"
            return result
        finally:
            self._poison_attempt()

    def advance(self, body: _OwnedPageBody) -> _OwnedPageBody:
        if type(self) is not _OwnedColumnChunk:
            raise PinnedReadRefused("invalid_contract")
        self._check_ready(body, finishing=False)
        self._phase, self._body = "attempted", None
        self._levels = None
        try:
            _page_work(self.budget)
            header = _admit_owned_page_header(
                self.acquisition,
                self.envelope,
                self.profile,
                row_group_index=self.row_group_index,
                column_index=self.column_index,
                budget=self.budget,
                owner=self,
            )
            acquired = _read_owned_page_body(header, budget=self.budget, owner=self)
            _page_work(self.budget)
            self._publish(acquired)
            return acquired
        finally:
            self._poison_attempt()

    def finish(self, body: _OwnedPageBody) -> _OwnedChunkFramingReceipt:
        if type(self) is not _OwnedColumnChunk:
            raise PinnedReadRefused("invalid_contract")
        self._check_ready(body, finishing=True)
        self._phase, self._body = "attempted", None
        self._levels = None
        try:
            _page_work(self.budget)
            chunk, _ = self._selected()
            if (
                self._compressed_total != self._extent[1] - self._extent[0]
                or self._compressed_total != chunk.compressed_size
                or self._declared_uncompressed_total != chunk.uncompressed_size
                or self._data_positions != chunk.num_values
                or self._first_dictionary_offset != chunk.dictionary_page_offset
                or self._first_data_offset != chunk.data_page_offset
            ):
                raise _CompactWireMalformed("schema_mismatch")
            _page_work(self.budget)
            read = self.acquisition.read_budget
            receipt_after = (read.source_opens, read.total_read_bytes)
            if self.acquisition.source._closed or receipt_after != self._receipt:
                raise PinnedReadRefused("invalid_contract")
            receipt = _OwnedChunkFramingReceipt(
                row_group_index=self.row_group_index,
                column_index=self.column_index,
                byte_extent=self._extent,
                page_count=self._page_count,
                data_page_count=self._data_page_count,
                dictionary_page_count=self._dictionary_page_count,
                first_dictionary_offset=self._first_dictionary_offset,
                first_data_offset=self._first_data_offset,
                compressed_total=self._compressed_total,
                declared_uncompressed_total=self._declared_uncompressed_total,
                data_positions=self._data_positions,
                receipt_after=receipt_after,
                status="opaque_framing_provisional",
                whole_source_digest_verified=False,
            )
            self._work = self.budget.work_units
            self._phase = "completed"
            return receipt
        finally:
            self._poison_attempt()


def _start_owned_column_chunk(
    acquisition: _LiveFooterAcquisition,
    envelope: _FooterEnvelope,
    profile: _FooterProfile,
    *,
    row_group_index: int,
    column_index: int,
    budget: _PageBudget,
) -> _OwnedColumnChunk:
    _validate_owned_header_inputs(
        acquisition,
        envelope,
        profile,
        row_group_index=row_group_index,
        column_index=column_index,
        budget=budget,
    )
    owner = _OwnedColumnChunk(acquisition, envelope, profile, row_group_index, column_index, budget)
    owner._receipt = acquisition.receipt_after
    try:
        _page_work(budget)
        header = _admit_owned_page_header(
            acquisition,
            envelope,
            profile,
            row_group_index=row_group_index,
            column_index=column_index,
            budget=budget,
            owner=owner,
        )
        body = _read_owned_page_body(header, budget=budget, owner=owner)
        _page_work(budget)
        owner._publish(body)
        return owner
    finally:
        owner._poison_attempt()
