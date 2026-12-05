"""Bounded P2 -> P1 waveform snapshots; the P4 recording queue is independent.

P1 owns the segment and unlink, attached writers/readers only close. Both sides
try the shared lock without waiting: GUI contention never holds up acquisition.
Unlike a Python seqlock this also supplies synchronization on ARM/macOS. Returned
arrays own their memory and cannot change when the producer wraps the ring.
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

_HEADER = struct.Struct("<8sIIQQQI")
_MAGIC = b"EMGWAVE1"
_VERSION = 2
_HEADER_BYTES = 2048
_ROW = np.dtype([
    ("seq", "<u8"), ("host", "<i8"), ("device", "<f8"), ("tick_ms", "<f8"),
    ("tick_raw", "<u8"), ("stream", "<f8"), ("raw", "<f8", (16,)),
    ("filtered", "<f8", (16,)), ("epoch", "<u8"), ("publication", "<u8"),
    ("status_mask", "u1"), ("sample_rate_hz", "<u4"), ("has_filtered", "u1"),
])


class _PosixAttachment:
    """Python 3.12 attach without touching the owner's resource-tracker entry."""

    def __init__(self, name: str, *, readonly: bool) -> None:
        import _posixshmem

        fd = _posixshmem.shm_open("/" + name.lstrip("/"),
                                 os.O_RDONLY if readonly else os.O_RDWR, mode=0o600)
        try:
            self._mapping = mmap.mmap(fd, os.fstat(fd).st_size,
                                      access=mmap.ACCESS_READ if readonly else mmap.ACCESS_WRITE)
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


class EmgWaveformShmWriter:
    """Single publisher. Use create in P1, then attach the spec in P2."""

    @classmethod
    def create(cls, capacity: int = 16384) -> EmgWaveformShmWriter:
        if capacity < 1:
            raise ValueError("waveform capacity must be positive")
        lock = mp.get_context("spawn").Lock()
        shm = shared_memory.SharedMemory(create=True, size=_HEADER_BYTES + capacity * _ROW.itemsize)
        try:
            _HEADER.pack_into(shm.buf, 0, _MAGIC, _VERSION, capacity, 0, 0, 0, 0)
            return cls(EmgWaveformShmSpec(shm.name, capacity, lock), _owner=shm)
        except BaseException:
            shm.close()
            shm.unlink()
            raise

    def __init__(self, spec: EmgWaveformShmSpec, *, _owner=None) -> None:
        self.spec = spec
        self._owner = _owner is not None
        self._shm = _owner if _owner is not None else _attach(spec.name, readonly=False)
        self._rows = np.ndarray((spec.capacity,), dtype=_ROW, buffer=self._shm.buf,
                                offset=_HEADER_BYTES)
        self._row_bytes = self._rows.view(np.uint8).reshape(spec.capacity, _ROW.itemsize)
        self._pending = np.empty(0, dtype=_ROW)
        self._pending_bytes = self._pending.view(np.uint8).reshape(0, _ROW.itemsize)
        self._closed = False
        self._identity: tuple | None = None
        self._identity_bytes = b""
        self._committed_identity: bytes | None = None
        self._reset_pending = False
        self.produced_samples = 0
        self.published_samples = 0
        self.contention_dropped_samples = 0

    @property
    def size_bytes(self) -> int:
        return _HEADER_BYTES + self.spec.capacity * _ROW.itemsize

    def reset(self) -> None:
        """Drop previous-session display history without delaying acquisition."""
        if self._closed:
            raise RuntimeError("waveform writer is closed")
        self._reset_pending = True
        if self.spec.lock.acquire(False):
            try:
                magic, version, capacity, total, _, publication, size = _HEADER.unpack_from(
                    self._shm.buf,
                )
                _HEADER.pack_into(self._shm.buf, 0, magic, version, capacity, total, total,
                                  publication, size)
                self._reset_pending = False
            finally:
                self.spec.lock.release()

    def _prepare_rows(
        self, batch: EmgBatch | EmgStandardizedBatch, skip: int, warmup_samples: int,
    ) -> int:
        """Prepare only the retained tail, privately and without the shared lock."""
        kept = batch.sample_count - skip
        if len(self._pending) < kept:
            self._pending = np.empty(kept, dtype=_ROW)
            self._pending_bytes = self._pending.view(np.uint8).reshape(kept, _ROW.itemsize)
        rows = self._pending[:kept]
        rows["seq"] = np.arange(batch.seq_start + skip, batch.seq_start + batch.sample_count)
        rows["stream"] = batch.t_stream_s[skip:]
        if isinstance(batch, EmgStandardizedBatch):
            rows["sample_rate_hz"] = batch.sample_rate_hz
            rows["raw"] = batch.resampled_uv[skip:]
            rows["status_mask"] = batch.sample_status[skip:]
            for field in ("host", "device", "tick_ms", "tick_raw"):
                rows[field] = 0
        else:
            rows["sample_rate_hz"] = 0
            rows["raw"] = batch.raw_uv[skip:]
            for field, attr in (("host", "t_host_mono_ns"), ("device", "t_device_s"),
                                ("tick_ms", "tick_ms"), ("tick_raw", "tick_raw")):
                rows[field] = getattr(batch, attr)[skip:]
            rows["status_mask"] = 0
            rows["status_mask"][:max(0, warmup_samples - skip)] = BIT_FILTER_WARMUP
        rows["has_filtered"] = batch.filtered_uv is not None
        rows["filtered"] = 0 if batch.filtered_uv is None else batch.filtered_uv[skip:]
        rows["epoch"] = batch.clock_epoch_id
        rows["publication"] = 0  # the shared publication number is assigned under the lock
        return kept

    def publish(self, batch: EmgBatch | EmgStandardizedBatch, warmup_samples: int = 0) -> bool:
        if self._closed:
            raise RuntimeError("waveform writer is closed")
        count = batch.sample_count
        if not count:
            return True
        tick_unit = batch.tick_unit if isinstance(batch, EmgBatch) else None
        identity = (batch.source_kind, batch.device_id, tick_unit)
        if identity != self._identity:
            encoded = json.dumps(identity, ensure_ascii=False).encode("utf-8")
            if len(encoded) > _HEADER_BYTES - _HEADER.size:
                raise ValueError("waveform source identity exceeds header capacity")
            self._identity, self._identity_bytes = identity, encoded
        # Oversized batches retain their tail; counters still include the prefix.
        skip = max(0, count - self.spec.capacity)
        kept = self._prepare_rows(batch, skip, warmup_samples)
        self.produced_samples += count
        if not self.spec.lock.acquire(False):
            self.contention_dropped_samples += count
            return False
        try:
            _, _, _, total, floor, publication, size = _HEADER.unpack_from(self._shm.buf)
            old_identity = self._committed_identity
            if old_identity is None:
                old_identity = bytes(self._shm.buf[_HEADER.size:_HEADER.size + size])
            if self._reset_pending or old_identity != self._identity_bytes:
                floor = total
            if old_identity != self._identity_bytes:
                identity_end = _HEADER.size + len(self._identity_bytes)
                self._shm.buf[_HEADER.size:identity_end] = self._identity_bytes
            position = (total + skip) % self.spec.capacity
            first = min(kept, self.spec.capacity - position)
            for offset, dest, length in ((0, position, first), (first, 0, kept - first)):
                if not length:
                    continue
                self._row_bytes[dest:dest + length] = self._pending_bytes[offset:offset + length]
                self._rows["publication"][dest:dest + length] = publication + 1
            _HEADER.pack_into(self._shm.buf, 0, _MAGIC, _VERSION, self.spec.capacity, total + count,
                              floor, publication + 1, len(self._identity_bytes))
            self._reset_pending = False
            self._committed_identity = self._identity_bytes
            self.published_samples += count
            return True
        finally:
            self.spec.lock.release()

    def close(self) -> None:
        if self._closed:
            return
        self._row_bytes = self._rows = None
        self._pending_bytes = self._pending = None
        self._shm.close()
        if self._owner:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
        self._closed = True


class EmgWaveformShmReader:
    """Single consumer with explicit overwritten-sample and contention counters."""

    def __init__(self, spec: EmgWaveformShmSpec) -> None:
        self.spec = spec
        self._shm = _attach(spec.name, readonly=True)
        self._rows = np.ndarray((spec.capacity,), dtype=_ROW, buffer=self._shm.buf,
                                offset=_HEADER_BYTES)
        self._row_bytes = self._rows.view(np.uint8).reshape(spec.capacity, _ROW.itemsize)
        # One consumer per instance. Returned batches copy out of this private,
        # bounded snapshot before the next read can reuse it.
        self._snapshot = np.empty(spec.capacity, dtype=_ROW)
        self._snapshot_bytes = self._snapshot.view(np.uint8).reshape(spec.capacity, _ROW.itemsize)
        # Pay first-touch page allocation at attachment, never while holding the
        # producer's lock on the first large backlog.
        self._snapshot_bytes.fill(0)
        self._closed = False
        self.cursor = 0
        self.consumed_samples = 0
        self.overwritten_samples = 0
        self.busy_reads = 0

    def read(self, max_batches: int = 500) -> list[tuple[EmgBatch | EmgStandardizedBatch, int]]:
        if self._closed:
            raise RuntimeError("waveform reader is closed")
        if max_batches <= 0:
            return []
        if not self.spec.lock.acquire(False):
            self.busy_reads += 1
            return []
        try:
            magic, version, capacity, total, floor, _, size = _HEADER.unpack_from(self._shm.buf)
            if (magic, version, capacity) != (_MAGIC, _VERSION, self.spec.capacity):
                raise ValueError("invalid waveform header")
            start = max(self.cursor, floor, total - capacity)
            if start == total:
                self.overwritten_samples += start - self.cursor
                self.cursor = start
                return []
            count = total - start
            position = start % capacity
            first = min(count, capacity - position)
            self._snapshot_bytes[:first] = self._row_bytes[position:position + first]
            self._snapshot_bytes[first:count] = self._row_bytes[:count - first]
            identity = bytes(self._shm.buf[_HEADER.size:_HEADER.size + size])
        finally:
            self.spec.lock.release()

        # Materialization happens outside the critical section. Publication
        # boundaries preserve warmup prefixes, clock epochs and sequence gaps.
        snapshot = self._snapshot[:count]
        source, device, tick_unit = json.loads(identity)
        ends = np.r_[np.flatnonzero(np.diff(snapshot["publication"])) + 1, count]
        result: list[tuple[EmgBatch | EmgStandardizedBatch, int]] = []
        begin = 0
        for end in ends[:max_batches]:
            rows = snapshot[begin:end]
            seq_start = int(rows["seq"][0])
            epoch = int(rows["epoch"][0])
            values = rows["raw"].copy()
            filtered = rows["filtered"].copy() if rows["has_filtered"][0] else None
            times = rows["stream"].copy()
            if tick_unit is None:
                batch = EmgStandardizedBatch(
                    source, device, seq_start, epoch, int(rows["sample_rate_hz"][0]),
                    times, values, filtered, rows["status_mask"].copy(),
                )
            else:
                batch = EmgBatch(
                    source_kind=source, device_id=device, seq_start=seq_start,
                    t_host_mono_ns=rows["host"].copy(), t_device_s=rows["device"].copy(),
                    raw_uv=values, tick_ms=rows["tick_ms"].copy(), filtered_uv=filtered,
                    tick_raw=rows["tick_raw"].copy(), tick_unit=tick_unit,
                    clock_epoch_id=epoch, t_stream_s=times, _trusted=True,
                )
            warmup = int(np.count_nonzero(rows["status_mask"] & BIT_FILTER_WARMUP))
            result.append((batch, warmup))
            begin = int(end)
        self.overwritten_samples += start - self.cursor
        self.consumed_samples += begin
        self.cursor = start + begin
        return result

    def close(self) -> None:
        if not self._closed:
            self._row_bytes = self._rows = None
            self._snapshot_bytes = self._snapshot = None
            self._shm.close()
            self._closed = True
