"""Bounded P2 -> P1 dual-ring waveform snapshots (EmgWaveformShm v3).

P1 owns the segment and unlink, attached writers/readers only close. Both sides
try the shared lock without waiting: GUI contention never holds up acquisition
or P4 recording. Unlike a Python seqlock this also supplies synchronization on
ARM/macOS.

Version 3 splits the single SHM block into two independent fixed-capacity rings
with independent cursors, floors, publication counters, and identities:
- `raw_ring`: real arrived raw samples (`EmgBatch`, slot/device timeline).
- `std_ring`: standardized grid + filtered rows (`EmgStandardizedBatch`).

Returned arrays own their memory and cannot alias reused SHM buffers.
"""

from __future__ import annotations

import json
import mmap
import multiprocessing as mp
import os
import struct
import sys
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any

import numpy as np

from emg_client.emg.contracts import EmgBatch, EmgStandardizedBatch
from emg_client.emg.quality_status import BIT_FILTER_WARMUP

# magic, version, raw_cap, std_cap,
# raw_total, raw_floor, raw_pub, raw_id_size,
# std_total, std_floor, std_pub, std_id_size
_HEADER = struct.Struct("<8sIIIQQQIQQQI")
_MAGIC = b"EMGWAVE3"
_VERSION = 3
_HEADER_BYTES = 4096
_RAW_ID_OFFSET = 128
_RAW_ID_MAX = 1920
_STD_ID_OFFSET = 2048
_STD_ID_MAX = 2048

_OUTPUT_UNIT_UV = 0
_OUTPUT_UNIT_DIMENSIONLESS = 1

_RAW_ROW = np.dtype([
    ("seq", "<u8"),
    ("host", "<i8"),
    ("device", "<f8"),
    ("tick_ms", "<f8"),
    ("tick_raw", "<u8"),
    ("stream", "<f8"),
    ("slot", "<u4"),
    ("sample_rate_hz", "<u4"),
    ("epoch", "<u8"),
    ("publication", "<u8"),
    ("sample_flags", "u1"),
    ("has_slot", "u1"),
    ("has_flags", "u1"),
    ("status_mask", "u1"),
    ("has_filtered", "u1"),
    ("raw", "<f4", (16,)),
    ("filtered", "<f4", (16,)),
])

_STD_ROW = np.dtype([
    ("seq", "<u8"),
    ("stream", "<f8"),
    ("epoch", "<u8"),
    ("publication", "<u8"),
    ("sample_rate_hz", "<u4"),
    ("status_mask", "u1"),
    ("has_filtered", "u1"),
    ("output_unit_code", "u1"),
    ("resampled", "<f4", (16,)),
    ("filtered", "<f4", (16,)),
])


class _PosixAttachment:
    """Python 3.12 attach without touching the owner's resource-tracker entry."""

    def __init__(self, name: str, *, readonly: bool) -> None:
        import _posixshmem

        fd = _posixshmem.shm_open(
            "/" + name.lstrip("/"),
            os.O_RDONLY if readonly else os.O_RDWR,
            mode=0o600,
        )
        try:
            self._mapping = mmap.mmap(
                fd,
                os.fstat(fd).st_size,
                access=mmap.ACCESS_READ if readonly else mmap.ACCESS_WRITE,
            )
        finally:
            os.close(fd)
        self.buf = memoryview(self._mapping)

    def close(self) -> None:
        self.buf.release()
        self._mapping.close()


def _attach(name: str, *, readonly: bool):
    if os.name == "nt":
        return shared_memory.SharedMemory(name=name, create=False)
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, create=False, track=False)
    return _PosixAttachment(name, readonly=readonly)


@dataclass(frozen=True)
class EmgWaveformShmSpec:
    """Small spawn argument; the name identifies one producer generation."""

    name: str
    capacity: int
    lock: Any
    raw_capacity: int | None = None
    std_capacity: int | None = None

    @property
    def effective_raw_capacity(self) -> int:
        return self.capacity if self.raw_capacity is None else self.raw_capacity

    @property
    def effective_std_capacity(self) -> int:
        return self.capacity if self.std_capacity is None else self.std_capacity


@dataclass(frozen=True, slots=True)
class EmgWaveformDualSnapshot:
    """Atomic read snapshot of both raw_ring and std_ring with explicit overwrite deltas."""

    raw_batches: list[tuple[EmgBatch, int]]
    std_batches: list[tuple[EmgStandardizedBatch, int]]
    raw_overwritten_delta: int = 0
    std_overwritten_delta: int = 0
    raw_ring_overflow: bool = False
    std_ring_overflow: bool = False
    raw_backlog_samples: int = 0
    std_backlog_samples: int = 0
    raw_sample_rate_hz: int = 0
    busy: bool = False

    @property
    def has_data(self) -> bool:
        return bool(self.raw_batches or self.std_batches)

    @property
    def overwritten_delta(self) -> int:
        return self.raw_overwritten_delta + self.std_overwritten_delta

    @property
    def has_catchup_pressure(self) -> bool:
        return bool(
            self.raw_ring_overflow
            or self.std_ring_overflow
            or self.raw_backlog_samples > 0
            or self.std_backlog_samples > 0
        )


def _segment_size_bytes(raw_capacity: int, std_capacity: int) -> int:
    return (
        _HEADER_BYTES
        + raw_capacity * _RAW_ROW.itemsize
        + std_capacity * _STD_ROW.itemsize
    )


class EmgWaveformShmWriter:
    """Single publisher for v3 dual-ring SHM. Create in P1, then attach the spec in P2."""

    @classmethod
    def create(
        cls,
        capacity: int = 16384,
        *,
        raw_capacity: int | None = None,
        std_capacity: int | None = None,
    ) -> EmgWaveformShmWriter:
        raw_cap = capacity if raw_capacity is None else int(raw_capacity)
        std_cap = capacity if std_capacity is None else int(std_capacity)
        if capacity < 1 or raw_cap < 1 or std_cap < 1:
            raise ValueError("waveform capacity must be positive")
        lock = mp.get_context("spawn").Lock()
        size = _segment_size_bytes(raw_cap, std_cap)
        shm = shared_memory.SharedMemory(create=True, size=size)
        try:
            _HEADER.pack_into(
                shm.buf, 0,
                _MAGIC, _VERSION, raw_cap, std_cap,
                0, 0, 0, 0,
                0, 0, 0, 0,
            )
            spec = EmgWaveformShmSpec(
                shm.name,
                capacity=std_cap,
                lock=lock,
                raw_capacity=raw_cap,
                std_capacity=std_cap,
            )
            return cls(spec, _owner=shm)
        except BaseException:
            shm.close()
            shm.unlink()
            raise

    def __init__(self, spec: EmgWaveformShmSpec, *, _owner=None) -> None:
        self.spec = spec
        self._raw_cap = spec.effective_raw_capacity
        self._std_cap = spec.effective_std_capacity
        self._owner = _owner is not None
        self._shm = _owner if _owner is not None else _attach(spec.name, readonly=False)

        raw_offset = _HEADER_BYTES
        std_offset = raw_offset + self._raw_cap * _RAW_ROW.itemsize
        self._raw_rows = np.ndarray(
            (self._raw_cap,), dtype=_RAW_ROW, buffer=self._shm.buf, offset=raw_offset,
        )
        self._raw_row_bytes = self._raw_rows.view(np.uint8).reshape(
            self._raw_cap, _RAW_ROW.itemsize,
        )
        self._std_rows = np.ndarray(
            (self._std_cap,), dtype=_STD_ROW, buffer=self._shm.buf, offset=std_offset,
        )
        self._std_row_bytes = self._std_rows.view(np.uint8).reshape(
            self._std_cap, _STD_ROW.itemsize,
        )

        self._raw_pending = np.empty(0, dtype=_RAW_ROW)
        self._raw_pending_bytes = self._raw_pending.view(np.uint8).reshape(0, _RAW_ROW.itemsize)
        self._std_pending = np.empty(0, dtype=_STD_ROW)
        self._std_pending_bytes = self._std_pending.view(np.uint8).reshape(0, _STD_ROW.itemsize)

        self._closed = False
        self._raw_identity: tuple | None = None
        self._raw_identity_bytes = b""
        self._committed_raw_identity: bytes | None = None
        self._std_identity: tuple | None = None
        self._std_identity_bytes = b""
        self._committed_std_identity: bytes | None = None

        self._raw_reset_pending = False
        self._std_reset_pending = False
        self._pending_raw_rate_hz = 0

        self.raw_produced_samples = 0
        self.raw_published_samples = 0
        self.raw_contention_dropped_samples = 0
        self.std_produced_samples = 0
        self.std_published_samples = 0
        self.std_contention_dropped_samples = 0

    @property
    def produced_samples(self) -> int:
        return self.raw_produced_samples + self.std_produced_samples

    @property
    def published_samples(self) -> int:
        return self.raw_published_samples + self.std_published_samples

    @property
    def contention_dropped_samples(self) -> int:
        return self.raw_contention_dropped_samples + self.std_contention_dropped_samples

    @property
    def size_bytes(self) -> int:
        return _segment_size_bytes(self._raw_cap, self._std_cap)

    def reset(self, *, raw: bool = True, std: bool = True) -> None:
        """Drop previous display history on selected ring(s) without delaying acquisition."""
        if self._closed:
            raise RuntimeError("waveform writer is closed")
        if raw:
            self._raw_reset_pending = True
        if std:
            self._std_reset_pending = True
        if self.spec.lock.acquire(False):
            try:
                (
                    magic, version, raw_cap, std_cap,
                    raw_total, raw_floor, raw_pub, raw_id_size,
                    std_total, std_floor, std_pub, std_id_size,
                ) = _HEADER.unpack_from(self._shm.buf)
                if self._raw_reset_pending:
                    raw_floor = raw_total
                    self._raw_reset_pending = False
                if self._std_reset_pending:
                    std_floor = std_total
                    self._std_reset_pending = False
                _HEADER.pack_into(
                    self._shm.buf, 0,
                    magic, version, raw_cap, std_cap,
                    raw_total, raw_floor, raw_pub, raw_id_size,
                    std_total, std_floor, std_pub, std_id_size,
                )
            finally:
                self.spec.lock.release()

    def _prepare_rows(
        self, batch: EmgBatch | EmgStandardizedBatch, skip: int, warmup_samples: int,
    ) -> int:
        """Prepare only the retained tail, privately and without holding the shared lock."""
        kept = batch.sample_count - skip
        if isinstance(batch, EmgStandardizedBatch):
            if len(self._std_pending) < kept:
                self._std_pending = np.empty(kept, dtype=_STD_ROW)
                self._std_pending_bytes = self._std_pending.view(np.uint8).reshape(
                    kept, _STD_ROW.itemsize,
                )
            rows = self._std_pending[:kept]
            rows["seq"] = np.arange(batch.seq_start + skip, batch.seq_start + batch.sample_count)
            rows["stream"] = batch.t_stream_s[skip:]
            rows["epoch"] = batch.clock_epoch_id
            rows["publication"] = 0
            rows["sample_rate_hz"] = batch.sample_rate_hz
            rows["status_mask"] = batch.sample_status[skip:]
            rows["has_filtered"] = 1 if batch.filtered_uv is not None else 0
            rows["output_unit_code"] = (
                _OUTPUT_UNIT_DIMENSIONLESS
                if batch.output_unit == "dimensionless"
                else _OUTPUT_UNIT_UV
            )
            rows["resampled"] = batch.resampled_uv[skip:]
            rows["filtered"] = 0.0 if batch.filtered_uv is None else batch.filtered_uv[skip:]
            return kept

        if len(self._raw_pending) < kept:
            self._raw_pending = np.empty(kept, dtype=_RAW_ROW)
            self._raw_pending_bytes = self._raw_pending.view(np.uint8).reshape(
                kept, _RAW_ROW.itemsize,
            )
        rows = self._raw_pending[:kept]
        rows["seq"] = np.arange(batch.seq_start + skip, batch.seq_start + batch.sample_count)
        rows["host"] = batch.t_host_mono_ns[skip:]
        rows["device"] = batch.t_device_s[skip:]
        rows["tick_ms"] = (
            batch.t_device_s[skip:] * 1000.0
            if batch.tick_ms is None
            else batch.tick_ms[skip:]
        )
        rows["tick_raw"] = (
            np.rint(rows["tick_ms"] * 1000.0).astype(np.uint64)
            if batch.tick_raw is None
            else batch.tick_raw[skip:]
        )
        rows["stream"] = (
            batch.t_device_s[skip:] if batch.t_stream_s is None else batch.t_stream_s[skip:]
        )
        if batch.slot_nums is not None:
            rows["has_slot"] = 1
            rows["slot"] = batch.slot_nums[skip:]
        else:
            rows["has_slot"] = 0
            rows["slot"] = 0
        if batch.frame_flags is not None:
            rows["has_flags"] = 1
            rows["sample_flags"] = batch.frame_flags[skip:]
        else:
            rows["has_flags"] = 0
            rows["sample_flags"] = 0
        rows["sample_rate_hz"] = int(self._pending_raw_rate_hz)
        rows["epoch"] = batch.clock_epoch_id
        rows["publication"] = 0
        rows["status_mask"] = 0
        warm_kept = max(0, int(warmup_samples) - skip)
        if warm_kept:
            rows["status_mask"][:warm_kept] = BIT_FILTER_WARMUP
        rows["has_filtered"] = 1 if batch.filtered_uv is not None else 0
        rows["raw"] = batch.raw_uv[skip:]
        rows["filtered"] = 0.0 if batch.filtered_uv is None else batch.filtered_uv[skip:]
        return kept

    def publish_raw(
        self,
        batch: EmgBatch,
        warmup_samples: int = 0,
        *,
        sample_rate_hz: int = 0,
    ) -> bool:
        """Publish real arrived raw samples to `raw_ring` without blocking."""
        if self._closed:
            raise RuntimeError("waveform writer is closed")
        count = batch.sample_count
        if not count:
            return True
        identity = (batch.source_kind, batch.device_id, batch.tick_unit)
        if identity != self._raw_identity:
            encoded = json.dumps(identity, ensure_ascii=False).encode("utf-8")
            if len(encoded) > _RAW_ID_MAX:
                raise ValueError("waveform raw identity exceeds header capacity")
            self._raw_identity, self._raw_identity_bytes = identity, encoded

        skip = max(0, count - self._raw_cap)
        self._pending_raw_rate_hz = max(0, int(sample_rate_hz))
        kept = self._prepare_rows(batch, skip, warmup_samples)
        self.raw_produced_samples += count

        if not self.spec.lock.acquire(False):
            self.raw_contention_dropped_samples += count
            return False
        try:
            (
                _, _, _, _,
                raw_total, raw_floor, raw_pub, raw_id_size,
                std_total, std_floor, std_pub, std_id_size,
            ) = _HEADER.unpack_from(self._shm.buf)
            old_id = self._committed_raw_identity
            if old_id is None:
                old_id = bytes(
                    self._shm.buf[_RAW_ID_OFFSET:_RAW_ID_OFFSET + raw_id_size]
                )
            if self._raw_reset_pending or old_id != self._raw_identity_bytes:
                raw_floor = raw_total
            if old_id != self._raw_identity_bytes:
                end = _RAW_ID_OFFSET + len(self._raw_identity_bytes)
                self._shm.buf[_RAW_ID_OFFSET:end] = self._raw_identity_bytes
            if self._std_reset_pending:
                std_floor = std_total
                self._std_reset_pending = False

            position = (raw_total + skip) % self._raw_cap
            first = min(kept, self._raw_cap - position)
            next_pub = raw_pub + 1
            for offset, dest, length in ((0, position, first), (first, 0, kept - first)):
                if not length:
                    continue
                self._raw_row_bytes[dest:dest + length] = (
                    self._raw_pending_bytes[offset:offset + length]
                )
                self._raw_rows["publication"][dest:dest + length] = next_pub

            _HEADER.pack_into(
                self._shm.buf, 0,
                _MAGIC, _VERSION, self._raw_cap, self._std_cap,
                raw_total + count, raw_floor, next_pub, len(self._raw_identity_bytes),
                std_total, std_floor, std_pub, std_id_size,
            )
            self._raw_reset_pending = False
            self._committed_raw_identity = self._raw_identity_bytes
            self.raw_published_samples += count
            return True
        finally:
            self.spec.lock.release()

    def publish_std(self, batch: EmgStandardizedBatch, warmup_samples: int = 0) -> bool:
        """Publish standardized grid & filtered rows to `std_ring` without blocking."""
        if self._closed:
            raise RuntimeError("waveform writer is closed")
        count = batch.sample_count
        if not count:
            return True
        identity = (batch.source_kind, batch.device_id)
        if identity != self._std_identity:
            encoded = json.dumps(identity, ensure_ascii=False).encode("utf-8")
            if len(encoded) > _STD_ID_MAX:
                raise ValueError("waveform std identity exceeds header capacity")
            self._std_identity, self._std_identity_bytes = identity, encoded

        skip = max(0, count - self._std_cap)
        kept = self._prepare_rows(batch, skip, warmup_samples)
        self.std_produced_samples += count

        if not self.spec.lock.acquire(False):
            self.std_contention_dropped_samples += count
            return False
        try:
            (
                _, _, _, _,
                raw_total, raw_floor, raw_pub, raw_id_size,
                std_total, std_floor, std_pub, std_id_size,
            ) = _HEADER.unpack_from(self._shm.buf)
            old_id = self._committed_std_identity
            if old_id is None:
                old_id = bytes(
                    self._shm.buf[_STD_ID_OFFSET:_STD_ID_OFFSET + std_id_size]
                )
            if self._std_reset_pending or old_id != self._std_identity_bytes:
                std_floor = std_total
            if old_id != self._std_identity_bytes:
                end = _STD_ID_OFFSET + len(self._std_identity_bytes)
                self._shm.buf[_STD_ID_OFFSET:end] = self._std_identity_bytes
            if self._raw_reset_pending:
                raw_floor = raw_total
                self._raw_reset_pending = False

            position = (std_total + skip) % self._std_cap
            first = min(kept, self._std_cap - position)
            next_pub = std_pub + 1
            for offset, dest, length in ((0, position, first), (first, 0, kept - first)):
                if not length:
                    continue
                self._std_row_bytes[dest:dest + length] = (
                    self._std_pending_bytes[offset:offset + length]
                )
                self._std_rows["publication"][dest:dest + length] = next_pub

            _HEADER.pack_into(
                self._shm.buf, 0,
                _MAGIC, _VERSION, self._raw_cap, self._std_cap,
                raw_total, raw_floor, raw_pub, raw_id_size,
                std_total + count, std_floor, next_pub, len(self._std_identity_bytes),
            )
            self._std_reset_pending = False
            self._committed_std_identity = self._std_identity_bytes
            self.std_published_samples += count
            return True
        finally:
            self.spec.lock.release()

    def publish(
        self,
        batch: EmgBatch | EmgStandardizedBatch,
        warmup_samples: int = 0,
        *,
        sample_rate_hz: int = 0,
    ) -> bool:
        """Route EmgBatch -> raw_ring and EmgStandardizedBatch -> std_ring."""
        if isinstance(batch, EmgStandardizedBatch):
            return self.publish_std(batch, warmup_samples=warmup_samples)
        if isinstance(batch, EmgBatch):
            return self.publish_raw(
                batch, warmup_samples=warmup_samples, sample_rate_hz=sample_rate_hz,
            )
        raise TypeError("batch must be an EmgBatch or EmgStandardizedBatch")

    def close(self) -> None:
        if self._closed:
            return
        self._raw_row_bytes = self._raw_rows = None
        self._std_row_bytes = self._std_rows = None
        self._raw_pending_bytes = self._raw_pending = None
        self._std_pending_bytes = self._std_pending = None
        self._shm.close()
        if self._owner:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
        self._closed = True


class EmgWaveformShmReader:
    """Single consumer for v3 dual-ring SHM with independent cursors and overwrite counters."""

    def __init__(self, spec: EmgWaveformShmSpec) -> None:
        self.spec = spec
        self._raw_cap = spec.effective_raw_capacity
        self._std_cap = spec.effective_std_capacity
        self._shm = _attach(spec.name, readonly=True)

        raw_offset = _HEADER_BYTES
        std_offset = raw_offset + self._raw_cap * _RAW_ROW.itemsize
        self._raw_rows = np.ndarray(
            (self._raw_cap,), dtype=_RAW_ROW, buffer=self._shm.buf, offset=raw_offset,
        )
        self._raw_row_bytes = self._raw_rows.view(np.uint8).reshape(
            self._raw_cap, _RAW_ROW.itemsize,
        )
        self._std_rows = np.ndarray(
            (self._std_cap,), dtype=_STD_ROW, buffer=self._shm.buf, offset=std_offset,
        )
        self._std_row_bytes = self._std_rows.view(np.uint8).reshape(
            self._std_cap, _STD_ROW.itemsize,
        )

        # Preallocate private snapshot buffers at attachment (never under lock).
        self._raw_snapshot = np.empty(self._raw_cap, dtype=_RAW_ROW)
        self._raw_snapshot_bytes = self._raw_snapshot.view(np.uint8).reshape(
            self._raw_cap, _RAW_ROW.itemsize,
        )
        self._raw_snapshot_bytes.fill(0)

        self._std_snapshot = np.empty(self._std_cap, dtype=_STD_ROW)
        self._std_snapshot_bytes = self._std_snapshot.view(np.uint8).reshape(
            self._std_cap, _STD_ROW.itemsize,
        )
        self._std_snapshot_bytes.fill(0)

        self._closed = False
        self.raw_cursor = 0
        self.raw_consumed_samples = 0
        self.raw_overwritten_samples = 0
        self.std_cursor = 0
        self.std_consumed_samples = 0
        self.std_overwritten_samples = 0
        self.busy_reads = 0

    @property
    def cursor(self) -> int:
        return self.raw_cursor + self.std_cursor

    @property
    def consumed_samples(self) -> int:
        return self.raw_consumed_samples + self.std_consumed_samples

    @property
    def overwritten_samples(self) -> int:
        return self.raw_overwritten_samples + self.std_overwritten_samples

    def _materialize_raw(
        self, count: int, identity: bytes, max_batches: int,
    ) -> tuple[list[tuple[EmgBatch, int]], int, int]:
        if count <= 0:
            return [], 0, 0
        snapshot = self._raw_snapshot[:count]
        source, device, tick_unit = json.loads(identity)
        ends = np.r_[np.flatnonzero(np.diff(snapshot["publication"])) + 1, count]
        result: list[tuple[EmgBatch, int]] = []
        begin = 0
        last_rate_hz = 0
        for end in ends[:max_batches]:
            rows = snapshot[begin:end]
            seq_start = int(rows["seq"][0])
            epoch = int(rows["epoch"][0])
            raw_uv = rows["raw"].astype(np.float64, copy=True)
            filtered = (
                rows["filtered"].astype(np.float64, copy=True)
                if rows["has_filtered"][0]
                else None
            )
            slot_nums = rows["slot"].copy() if rows["has_slot"][0] else None
            frame_flags = rows["sample_flags"].copy() if rows["has_flags"][0] else None
            rate_hz = int(rows["sample_rate_hz"][-1])
            if rate_hz > 0:
                last_rate_hz = rate_hz
            batch = EmgBatch(
                source_kind=source,
                device_id=device,
                seq_start=seq_start,
                t_host_mono_ns=rows["host"].copy(),
                t_device_s=rows["device"].copy(),
                raw_uv=raw_uv,
                tick_ms=rows["tick_ms"].copy(),
                filtered_uv=filtered,
                tick_raw=rows["tick_raw"].copy(),
                tick_unit=tick_unit,
                clock_epoch_id=epoch,
                t_stream_s=rows["stream"].copy(),
                slot_nums=slot_nums,
                frame_flags=frame_flags,
                _trusted=True,
            )
            warmup = int(np.count_nonzero(rows["status_mask"] & BIT_FILTER_WARMUP))
            result.append((batch, warmup))
            begin = int(end)
        return result, begin, last_rate_hz

    def _materialize_std(
        self, count: int, identity: bytes, max_batches: int,
    ) -> tuple[list[tuple[EmgStandardizedBatch, int]], int]:
        if count <= 0:
            return [], 0
        snapshot = self._std_snapshot[:count]
        source, device = json.loads(identity)
        ends = np.r_[np.flatnonzero(np.diff(snapshot["publication"])) + 1, count]
        result: list[tuple[EmgStandardizedBatch, int]] = []
        begin = 0
        for end in ends[:max_batches]:
            rows = snapshot[begin:end]
            seq_start = int(rows["seq"][0])
            epoch = int(rows["epoch"][0])
            resampled = rows["resampled"].astype(np.float64, copy=True)
            filtered = (
                rows["filtered"].astype(np.float64, copy=True)
                if rows["has_filtered"][0]
                else None
            )
            is_dimless = int(rows["output_unit_code"][0]) == _OUTPUT_UNIT_DIMENSIONLESS
            batch = EmgStandardizedBatch(
                source_kind=source,
                device_id=device,
                seq_start=seq_start,
                clock_epoch_id=epoch,
                sample_rate_hz=int(rows["sample_rate_hz"][0]),
                t_stream_s=rows["stream"].copy(),
                resampled_uv=resampled,
                filtered_uv=filtered,
                sample_status=rows["status_mask"].copy(),
                output_unit="dimensionless" if is_dimless else "uV",
                voltage_scale_to_v=None if is_dimless else 1e-6,
            )
            warmup = int(np.count_nonzero(rows["status_mask"] & BIT_FILTER_WARMUP))
            result.append((batch, warmup))
            begin = int(end)
        return result, begin

    def read_dual(
        self,
        max_batches: int = 500,
        *,
        include_raw: bool = True,
        include_std: bool = True,
    ) -> EmgWaveformDualSnapshot:
        """Snapshot both rings under a single non-blocking lock acquisition."""
        if self._closed:
            raise RuntimeError("waveform reader is closed")
        if max_batches <= 0 or (not include_raw and not include_std):
            return EmgWaveformDualSnapshot([], [])
        if not self.spec.lock.acquire(False):
            self.busy_reads += 1
            return EmgWaveformDualSnapshot([], [], busy=True)

        raw_count = 0
        raw_start = self.raw_cursor
        raw_identity = b""
        raw_ring_overflow = False
        std_count = 0
        std_start = self.std_cursor
        std_identity = b""
        std_ring_overflow = False
        try:
            (
                magic, version, raw_cap, std_cap,
                raw_total, raw_floor, _, raw_id_size,
                std_total, std_floor, _, std_id_size,
            ) = _HEADER.unpack_from(self._shm.buf)
            if (magic, version, raw_cap, std_cap) != (
                _MAGIC, _VERSION, self._raw_cap, self._std_cap,
            ):
                raise ValueError("invalid waveform v3 header")

            if include_raw:
                raw_ring_overflow = (raw_total - raw_cap) > max(self.raw_cursor, raw_floor)
                raw_start = max(self.raw_cursor, raw_floor, raw_total - raw_cap)
                raw_count = raw_total - raw_start
                if raw_count > 0:
                    pos = raw_start % raw_cap
                    first = min(raw_count, raw_cap - pos)
                    self._raw_snapshot_bytes[:first] = self._raw_row_bytes[pos:pos + first]
                    self._raw_snapshot_bytes[first:raw_count] = (
                        self._raw_row_bytes[:raw_count - first]
                    )
                    raw_identity = bytes(
                        self._shm.buf[_RAW_ID_OFFSET:_RAW_ID_OFFSET + raw_id_size]
                    )

            if include_std:
                std_ring_overflow = (std_total - std_cap) > max(self.std_cursor, std_floor)
                std_start = max(self.std_cursor, std_floor, std_total - std_cap)
                std_count = std_total - std_start
                if std_count > 0:
                    pos = std_start % std_cap
                    first = min(std_count, std_cap - pos)
                    self._std_snapshot_bytes[:first] = self._std_row_bytes[pos:pos + first]
                    self._std_snapshot_bytes[first:std_count] = (
                        self._std_row_bytes[:std_count - first]
                    )
                    std_identity = bytes(
                        self._shm.buf[_STD_ID_OFFSET:_STD_ID_OFFSET + std_id_size]
                    )
        finally:
            self.spec.lock.release()

        raw_overwritten_delta = 0
        raw_backlog = 0
        raw_batches: list[tuple[EmgBatch, int]] = []
        raw_rate_hz = 0
        if include_raw:
            raw_overwritten_delta = raw_start - self.raw_cursor
            self.raw_overwritten_samples += raw_overwritten_delta
            if raw_count > 0:
                raw_batches, raw_consumed, raw_rate_hz = self._materialize_raw(
                    raw_count, raw_identity, max_batches,
                )
                self.raw_consumed_samples += raw_consumed
                self.raw_cursor = raw_start + raw_consumed
                raw_backlog = max(0, raw_count - raw_consumed)
            else:
                self.raw_cursor = raw_start

        std_overwritten_delta = 0
        std_backlog = 0
        std_batches: list[tuple[EmgStandardizedBatch, int]] = []
        if include_std:
            std_overwritten_delta = std_start - self.std_cursor
            self.std_overwritten_samples += std_overwritten_delta
            if std_count > 0:
                std_batches, std_consumed = self._materialize_std(
                    std_count, std_identity, max_batches,
                )
                self.std_consumed_samples += std_consumed
                self.std_cursor = std_start + std_consumed
                std_backlog = max(0, std_count - std_consumed)
            else:
                self.std_cursor = std_start

        return EmgWaveformDualSnapshot(
            raw_batches=raw_batches,
            std_batches=std_batches,
            raw_overwritten_delta=raw_overwritten_delta,
            std_overwritten_delta=std_overwritten_delta,
            raw_ring_overflow=raw_ring_overflow,
            std_ring_overflow=std_ring_overflow,
            raw_backlog_samples=raw_backlog,
            std_backlog_samples=std_backlog,
            raw_sample_rate_hz=raw_rate_hz,
            busy=False,
        )

    def read_raw(self, max_batches: int = 500) -> list[tuple[EmgBatch, int]]:
        """Read only from `raw_ring` without advancing `std_cursor`."""
        return self.read_dual(max_batches, include_raw=True, include_std=False).raw_batches

    def read_std(self, max_batches: int = 500) -> list[tuple[EmgStandardizedBatch, int]]:
        """Read only from `std_ring` without advancing `raw_cursor`."""
        return self.read_dual(max_batches, include_raw=False, include_std=True).std_batches

    def read(
        self, max_batches: int = 500,
    ) -> list[tuple[EmgBatch | EmgStandardizedBatch, int]]:
        """Compatibility reader returning unread raw and standardized batches."""
        snap = self.read_dual(max_batches)
        if not snap.raw_batches:
            return list(snap.std_batches)
        if not snap.std_batches:
            return list(snap.raw_batches)
        return [*snap.raw_batches, *snap.std_batches]

    def close(self) -> None:
        if not self._closed:
            self._raw_row_bytes = self._raw_rows = None
            self._std_row_bytes = self._std_rows = None
            self._raw_snapshot_bytes = self._raw_snapshot = None
            self._std_snapshot_bytes = self._std_snapshot = None
            self._shm.close()
            self._closed = True


__all__ = [
    "EmgWaveformDualSnapshot",
    "EmgWaveformShmReader",
    "EmgWaveformShmSpec",
    "EmgWaveformShmWriter",
]
