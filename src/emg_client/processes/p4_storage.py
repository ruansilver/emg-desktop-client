"""Independent P4 output merger, constant-memory bundle writer, and GC runtime (REQ-006).

Consumes dual-stream EMG packets from P2 (`emg_data_queue`) and `HandLandmarkFrame` /
`DiscreteGestureEvent` items from P3 (`vision_data_queue` / `discrete_event_queue`),
registers `(t_host_mono_ns, t_device_s)` time anchors into `EmgTimeAnchorBuffer`,
streams dual-EMG (`emg.csv` filtered + `emg_raw.csv` raw µV) and aligned vision/event rows
into `<session_id>.partial/`, atomically finalizes flat `emg_session_bundle_v1` ZIPs on
`STOP_SESSION`, and enforces DEC-009 local garbage collection rules.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import time
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from emg_client.config.models import AppConfig, GarbageCollectionConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    QueueAccounting,
    SessionParticipants,
    StatusEvent,
    StatusEventType,
)
from emg_client.emg.contracts import EmgBatch, EmgRecordedPacket
from emg_client.logging_setup import configure_process_logging
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.storage.bundle_writer import (
    DEFAULT_PRODUCER,
    DEFAULT_SOURCE,
    BundleFinalizeSummary,
    InsufficientDiskSpaceError,
    SessionBundleWriter,
)
from emg_client.storage.garbage_collector import (
    GcSweepResult,
    StorageGarbageCollector,
    StorageUsageReport,
)
from emg_client.storage.sqlite_repo import SessionLedger
from emg_client.vision.backfill_results import iter_backfill_results, read_result_manifest
from emg_client.vision.contracts import HandLandmarkFrame
from emg_client.vision.discrete_gesture import DiscreteGestureEvent
from emg_client.vision.quality import CaptureQuality, CaptureQualityState
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer

_LOGGER = logging.getLogger(__name__)


def _iter_backfilled_frames(path: Path) -> Iterator[HandLandmarkFrame]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = json.loads(line)
            for key in ("world_landmarks_m", "norm_landmarks_xy"):
                if fields[key] is not None:
                    fields[key] = np.asarray(fields[key], dtype=np.float64)
            quality = fields["quality"]
            quality["state"] = CaptureQualityState(quality["state"])
            fields["quality"] = CaptureQuality(**quality)
            yield HandLandmarkFrame(**fields)


class P4StorageRuntime:
    """Core runtime for P4 output merging, constant-memory streaming disk I/O, and GC.

    Can be driven directly in-process for deterministic 5-minute stress tests or executed
    inside the spawned `P4-STORAGE` worker process.
    """

    def __init__(
        self,
        config: AppConfig,
        cmd_queue: Any,
        status_queue: Any,
        *,
        emg_data_queue: Any | None = None,
        vision_data_queue: Any | None = None,
        discrete_event_queue: Any | None = None,
        garbage_collector: StorageGarbageCollector | None = None,
        time_aligner: EmgTimeAnchorBuffer | None = None,
        heartbeat_interval_sec: float = 0.5,
        idle_cmd_timeout_sec: float = 0.02,
        active_drain_batch_limit: int = 256,
        buffer_rows: int = 2000,
        vision_buffer_rows: int = 256,
        flush_interval_sec: float = 0.5,
        run_gc_on_startup: bool = True,
        pid: int | None = None,
    ) -> None:
        self._config = config
        self._config.validate()
        self._cmd_queue = cmd_queue
        self._status_queue = status_queue
        self._emg_data_queue = emg_data_queue
        self._vision_data_queue = vision_data_queue
        self._discrete_event_queue = discrete_event_queue
        self._heartbeat_interval_sec = float(heartbeat_interval_sec)
        self._idle_cmd_timeout_sec = float(idle_cmd_timeout_sec)
        self._active_drain_batch_limit = max(1, int(active_drain_batch_limit))
        self._buffer_rows = max(1, int(buffer_rows))
        self._vision_buffer_rows = max(1, int(vision_buffer_rows))
        self._flush_interval_sec = float(flush_interval_sec)
        self._run_gc_on_startup = bool(run_gc_on_startup)
        self._pid = os.getpid() if pid is None else int(pid)
        self._role = ProcessRole.P4_STORAGE
        self._bundle = get_platform_bundle()

        self._time_aligner: EmgTimeAnchorBuffer = (
            time_aligner
            if time_aligner is not None
            else EmgTimeAnchorBuffer(max_anchors=65536)
        )
        data_root_dir = (
            garbage_collector.data_root_dir
            if garbage_collector is not None
            else Path(self._config.data_root_dir)
        )
        self._ledger = SessionLedger(data_root_dir)
        self._gc = (
            garbage_collector
            if garbage_collector is not None
            else StorageGarbageCollector(
                data_root_dir=data_root_dir,
                config=self._config.gc,
                is_uploaded_fn=self._ledger.is_uploaded,
                delete_uploaded_fn=self._ledger.delete_uploaded_bundle,
            )
        )

        self.status_accounting = QueueAccounting(queue_name="P4-STORAGE->P1.status")
        self.emg_batch_accounting = QueueAccounting(queue_name="P4.emg_batches")
        self.emg_sample_accounting = QueueAccounting(queue_name="P4.emg_samples")
        self.standardized_accounting = QueueAccounting(queue_name="P4.standardized_rows")
        self.vision_frame_accounting = QueueAccounting(queue_name="P4.vision_frames")
        self.vision_tracked_accounting = QueueAccounting(queue_name="P4.tracked_landmarks")
        self.discrete_event_accounting = QueueAccounting(queue_name="P4.discrete_events")

        self._writer: SessionBundleWriter | None = None
        self._session_active = False
        self._session_id: str | None = None
        self._collection_mode: str = "continuous"
        self._participants: SessionParticipants = SessionParticipants.for_mode("continuous")
        self._session_discrete_consumed_base: int = 0
        self._last_finalize_summary: BundleFinalizeSummary | None = None
        self._last_gc_result: GcSweepResult | None = None
        self._last_usage_report: StorageUsageReport = self._gc.inspect_usage()
        self._last_heartbeat_mono = time.monotonic()
        self._require_stop_proof = False
        self._require_resampling_audit = False
        self._write_error: str | None = None
        self._required_backfill = False
        self._expected_camera_id = self._config.vision.camera_id
        self._last_recovery_path: str | None = None
        self._last_partial_dir: str | None = None

        if self._run_gc_on_startup:
            self.run_startup_gc()

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def session_active(self) -> bool:
        return self._session_active

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def collection_mode(self) -> str:
        return self._collection_mode

    @property
    def participants(self) -> SessionParticipants:
        return self._participants

    @property
    def writer(self) -> SessionBundleWriter | None:
        return self._writer

    @property
    def garbage_collector(self) -> StorageGarbageCollector:
        return self._gc

    @property
    def time_aligner(self) -> EmgTimeAnchorBuffer:
        return self._time_aligner

    @property
    def last_finalize_summary(self) -> BundleFinalizeSummary | None:
        return self._last_finalize_summary

    @property
    def last_gc_result(self) -> GcSweepResult | None:
        return self._last_gc_result

    @property
    def last_usage_report(self) -> StorageUsageReport:
        return self._last_usage_report

    def run_startup_gc(self) -> GcSweepResult:
        """Execute startup garbage collection sweep and refresh storage usage snapshot."""
        active_ids = self._protected_session_ids()
        res = self._gc.run_startup_sweep(active_session_ids=active_ids)
        self._last_gc_result = res
        if res.usage_after is not None:
            self._last_usage_report = res.usage_after
        else:
            self._last_usage_report = self._gc.inspect_usage()
        return res

    def _protected_session_ids(self) -> tuple[str, ...]:
        protected = [p.name.removesuffix(".recovery")
                     for p in self._gc.data_root_dir.glob("*.recovery") if p.is_dir()]
        protected.extend(note.parent.name.removesuffix(".partial")
                         for note in self._gc.data_root_dir.glob("*.partial/recovery.json"))
        if self._session_id and self._writer is not None:
            protected.append(self._session_id)
        return tuple(protected)

    def _preserve_failed_session(self, payload: dict[str, Any], error: str) -> str:
        writer = self._writer
        if writer is None or writer.is_finalized:
            return error
        directory = writer.partial_dir
        try:
            writer.preserve_partial()
        except (OSError, sqlite3.Error) as exc:
            error += f". Recovery prefix unsealed: {exc}"
        try:
            recovery = directory.with_suffix(".recovery")
            if recovery.exists():
                raise FileExistsError(f"Recovery path already exists: {recovery}")
            directory.rename(recovery)
            directory = recovery
        except OSError as exc:
            error += f". Recovery directory rename failed: {exc}"
        self._last_recovery_path = str(directory)
        metadata = {"session_id": self._session_id, "camera_id": self._expected_camera_id,
                    "error": error, "required_backfill": self._required_backfill,
                    "stop_payload": payload, "mode": self._collection_mode}
        try:
            (directory / "recovery.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        except OSError as exc:
            error += f". Could not write recovery.json in {directory}: {exc}"
        self._writer = None
        self._session_active = False
        return error

    def _build_queue_accounting_snapshot(self) -> dict[str, dict[str, Any]]:
        return {
            "status_accounting": asdict(self.status_accounting),
            "emg_batch_accounting": asdict(self.emg_batch_accounting),
            "emg_sample_accounting": asdict(self.emg_sample_accounting),
            "standardized_accounting": asdict(self.standardized_accounting),
            "vision_frame_accounting": asdict(self.vision_frame_accounting),
            "vision_tracked_accounting": asdict(self.vision_tracked_accounting),
            "discrete_event_accounting": asdict(self.discrete_event_accounting),
        }

    def build_telemetry_payload(self, **extra: Any) -> dict[str, Any]:
        writer = self._writer
        payload: dict[str, Any] = {
            "platform": self._bundle.platform.value,
            "session_active": self._session_active,
            "session_id": self._session_id,
            "collection_mode": self._collection_mode,
            "participants": self._participants.to_dict(),
            "vision_status": self._participants.vision_status,
            "data_root_dir": str(self._gc.data_root_dir),
            "emg_rows_written": writer.emg_rows_written if writer is not None else 0,
            "emg_raw_rows_written": writer.emg_raw_rows_written if writer is not None else 0,
            "hand_landmark_rows_written": (
                writer.hand_landmark_rows_written if writer is not None else 0
            ),
            "event_rows_written": writer.event_rows_written if writer is not None else 0,
            "events_received": writer.events_received if writer is not None else 0,
            "time_anchor_count": self._time_aligner.anchor_count,
            "queue_accounting": self._build_queue_accounting_snapshot(),
            "storage_usage": self._last_usage_report.to_dict(),
            "last_gc_result": (
                self._last_gc_result.to_dict() if self._last_gc_result is not None else None
            ),
            "last_finalize_summary": (
                self._last_finalize_summary.to_dict()
                if self._last_finalize_summary is not None
                else None
            ),
        }
        payload.update(extra)
        return payload

    def emit_status(
        self,
        event_type: StatusEventType,
        *,
        correlation_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> StatusEvent:
        """Emit a StatusEvent to P1 while maintaining strict status_accounting conservation."""
        self.status_accounting.record_put_success(1)
        snapshot = QueueAccounting(
            queue_name=self.status_accounting.queue_name,
            produced=self.status_accounting.produced,
            enqueued=self.status_accounting.enqueued,
            consumed=self.status_accounting.consumed,
            drop_overflow=self.status_accounting.drop_overflow,
        )
        event = StatusEvent(
            event_type=event_type,
            source_role=self._role,
            pid=self._pid,
            correlation_id=correlation_id,
            accounting=snapshot,
            payload=payload if payload is not None else {},
        )
        try:
            self._status_queue.put_nowait(event)
        except queue.Full:
            self.status_accounting.enqueued -= 1
            self.status_accounting.drop_overflow += 1
        return event

    def ingest_emg_batch(self, batch: EmgBatch | EmgRecordedPacket) -> int:
        """Account independently for arrivals and standardized rows on the P2 queue."""
        if isinstance(batch, EmgRecordedPacket):
            raw, standardized = batch.raw_batch, batch.standardized_batch
            output_count = standardized.sample_count if standardized is not None else 0
        else:
            raw = batch
            output_count = batch.sample_count
        raw_count = raw.sample_count if raw is not None else 0
        self.emg_batch_accounting.record_put_success(1)
        self.emg_batch_accounting.record_get(1)
        self.emg_sample_accounting.record_put_success(raw_count)
        self.emg_sample_accounting.record_get(raw_count)
        self.standardized_accounting.record_put_success(output_count)
        self.standardized_accounting.record_get(output_count)

        if self._session_active and self._writer is not None and not self._writer.is_finalized:
            # The writer updates both the shared live aligner and its on-disk anchor spool.
            return self._writer.write_emg_batch(batch)
        if raw is not None and raw_count:
            indices = (range(raw_count) if raw.anchor_eligible is None else
                       (i for i, eligible in enumerate(raw.anchor_eligible) if eligible))
            first = last = None
            for index in indices:
                if first is None:
                    first = index
                last = index
            if first is not None:
                self._time_aligner.record_anchor(
                    int(raw.t_host_mono_ns[first]), float(raw.t_stream_s[first]))
                if raw.t_host_mono_ns[last] != raw.t_host_mono_ns[first]:
                    self._time_aligner.record_anchor(
                        int(raw.t_host_mono_ns[last]), float(raw.t_stream_s[last]))
        return 0

    def ingest_vision_item(self, item: Any) -> bool:
        """Consume a `HandLandmarkFrame` or `DiscreteGestureEvent` and write to active bundle."""
        if isinstance(item, HandLandmarkFrame):
            self.vision_frame_accounting.record_put_success(1)
            self.vision_frame_accounting.record_get(1)
            if item.should_write_csv_row():
                self.vision_tracked_accounting.record_put_success(1)
                self.vision_tracked_accounting.record_get(1)
            if (
                self._session_active
                and self._writer is not None
                and not self._writer.is_finalized
            ):
                return self._writer.write_hand_landmark_frame(item)
            return False

        if isinstance(item, DiscreteGestureEvent):
            self.discrete_event_accounting.record_put_success(1)
            self.discrete_event_accounting.record_get(1)
            if (
                self._session_active
                and self._writer is not None
                and not self._writer.is_finalized
            ):
                return self._writer.write_discrete_event(item)
            return False

        return False

    def drain_and_write_once(
        self,
        *,
        max_emg_batches: int | None = None,
        max_vision_items: int | None = None,
    ) -> tuple[int, int]:
        """Drain bounded batches from EMG and vision/discrete queues and stream to disk."""
        emg_limit = (
            self._active_drain_batch_limit
            if max_emg_batches is None
            else max(1, int(max_emg_batches))
        )
        vis_limit = (
            self._active_drain_batch_limit
            if max_vision_items is None
            else max(1, int(max_vision_items))
        )

        emg_drained = 0
        if self._emg_data_queue is not None:
            for _ in range(emg_limit):
                try:
                    batch = self._emg_data_queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(batch, (EmgBatch, EmgRecordedPacket)):
                    self.ingest_emg_batch(batch)
                    emg_drained += 1

        vis_drained = 0
        if self._vision_data_queue is not None:
            for _ in range(vis_limit):
                try:
                    item = self._vision_data_queue.get_nowait()
                except queue.Empty:
                    break
                self.ingest_vision_item(item)
                vis_drained += 1

        if self._discrete_event_queue is not None:
            for _ in range(vis_limit):
                try:
                    ev_item = self._discrete_event_queue.get_nowait()
                except queue.Empty:
                    break
                self.ingest_vision_item(ev_item)
                vis_drained += 1

        if self._session_active and self._writer is not None and not self._writer.is_finalized:
            self._writer.maybe_flush()

        return emg_drained, vis_drained

    def drain_all_queues(self, *, max_items_per_queue: int = 100_000) -> tuple[int, int]:
        """Drain all queued EMG batches first (populating anchors), then all vision/event items."""
        emg_drained = 0
        if self._emg_data_queue is not None:
            for _ in range(max_items_per_queue):
                try:
                    batch = self._emg_data_queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(batch, (EmgBatch, EmgRecordedPacket)):
                    self.ingest_emg_batch(batch)
                    emg_drained += 1

        vis_drained = 0
        if self._vision_data_queue is not None:
            for _ in range(max_items_per_queue):
                try:
                    item = self._vision_data_queue.get_nowait()
                except queue.Empty:
                    break
                self.ingest_vision_item(item)
                vis_drained += 1

        if self._discrete_event_queue is not None:
            for _ in range(max_items_per_queue):
                try:
                    ev_item = self._discrete_event_queue.get_nowait()
                except queue.Empty:
                    break
                self.ingest_vision_item(ev_item)
                vis_drained += 1

        return emg_drained, vis_drained

    def _set_data_root(self, data_root_dir: Path, config: GarbageCollectionConfig) -> None:
        if data_root_dir == self._gc.data_root_dir:
            self._gc.update_config(config)
            return
        ledger = SessionLedger(data_root_dir)
        collector = StorageGarbageCollector(
            data_root_dir, config, is_uploaded_fn=ledger.is_uploaded,
            delete_uploaded_fn=ledger.delete_uploaded_bundle,
        )
        self._ledger.close()
        self._ledger = ledger
        self._gc = collector

    def _start_new_session(self, payload: dict[str, Any]) -> None:
        if self._writer is not None and not self._writer.is_finalized:
            raise RuntimeError("Previous session still owns unsaved data; stop it before starting")

        session_id = str(payload.get("session_id", "default")).strip() or "default"
        data_root_dir = Path(str(payload.get("data_root_dir", self._config.data_root_dir)))
        if ((data_root_dir / f"{session_id}.recovery").exists()
                or (data_root_dir / f"{session_id}.partial/recovery.json").exists()):
            raise FileExistsError("Recovery material already exists for this session")
        raw_mode = str(
            payload.get("mode", payload.get("collection_mode", self._config.collection_mode))
        ).strip().lower()
        participants = SessionParticipants.for_mode(raw_mode)
        mode = participants.mode
        session_cfg: AppConfig | None = None
        if "config" in payload:
            session_cfg = AppConfig.from_dict(payload["config"])
            capture = session_cfg.emg
            if payload.get("sample_rate_hz", capture.sample_rate_hz) != capture.sample_rate_hz:
                raise ValueError("Hardware sample rate disagrees with session configuration")
        else:
            # Older IPC callers can override the worker's hardware rate on START.
            capture = replace(self._config.emg, sample_rate_hz=int(
                payload.get("sample_rate_hz", self._config.emg.sample_rate_hz)
            ))
            capture.validate()
        rate_hint_fps: int | None = (
            None
            if not participants.includes_vision
            else int(payload.get("rate_hint_fps", self._config.vision.target_fps))
        )
        vision_source_kind: str = (
            "disabled"
            if not participants.includes_vision
            else str(
                payload.get(
                    "vision_source_kind",
                    session_cfg.vision.source_kind
                    if session_cfg is not None
                    else self._config.vision.source_kind,
                )
            )
        )
        self._set_data_root(data_root_dir, self._config.gc)

        start_ns = payload.get("start_host_mono_ns")
        self._time_aligner.clear(
            session_start_host_mono_ns=int(start_ns) if start_ns is not None else None
        )
        if participants.includes_vision and "emg_anchors" in payload:
            for t_ns, emg_s in payload["emg_anchors"]:
                self._time_aligner.record_anchor(int(t_ns), float(emg_s))

        self._writer = SessionBundleWriter(
            data_root_dir=data_root_dir,
            session_id=session_id,
            mode=mode,
            sample_rate_hz=capture.sample_rate_hz,
            emg_config=capture,
            rate_hint_fps=rate_hint_fps,
            producer=str(payload.get("producer", DEFAULT_PRODUCER)),
            source=str(payload.get("source", self._config.cloud.source or DEFAULT_SOURCE)),
            vision_source_kind=vision_source_kind,
            subject_id=payload.get("subject_id"),
            default_hand_side=str(payload.get("hand_side", "right")),
            infer_hand_side=bool(payload.get("infer_hand_side", True)),
            task=payload.get("task"),
            notes=payload.get("notes"),
            zip_filename=payload.get("zip_filename"),
            buffer_rows=self._buffer_rows,
            vision_buffer_rows=self._vision_buffer_rows,
            flush_interval_s=self._flush_interval_sec,
            time_aligner=self._time_aligner,
        )
        self._writer.start()
        self._session_id = session_id
        self._collection_mode = mode
        self._participants = participants
        self._session_discrete_consumed_base = self.discrete_event_accounting.consumed
        self._session_active = True
        self._write_error = None
        self._last_recovery_path = None
        self._last_partial_dir = None
        self._require_stop_proof = bool(payload.get("require_stop_proof", False))
        self._require_resampling_audit = self._require_stop_proof and "config" in payload
        self._required_backfill = bool(
            participants.includes_vision
            and payload.get("record_raw_video", self._config.vision.record_raw_video)
            and payload.get("offline_full_frame_backfill",
                            self._config.vision.offline_full_frame_backfill)
        )
        self._expected_camera_id = str(payload.get("camera_id", self._config.vision.camera_id))

    def _stop_and_finalize_session(self, payload: dict[str, Any]) -> BundleFinalizeSummary | None:
        if payload.get("session_id") not in (None, self._session_id):
            raise ValueError("Storage stop refers to another session")
        includes_vision = self._participants.includes_vision
        self.drain_all_queues()
        expected = [
            ("emg_batches_enqueued", self.emg_batch_accounting, self._emg_data_queue),
            ("emg_samples_enqueued", self.emg_sample_accounting, self._emg_data_queue),
            ("standardized_rows", self.standardized_accounting, self._emg_data_queue),
        ]
        if includes_vision:
            expected.append(
                ("vision_frames_enqueued", self.vision_frame_accounting, self._vision_data_queue)
            )
        deadline = time.monotonic() + 3.0
        # Status and data use separate Queue feeders. An empty get_nowait is
        # not a producer barrier; wait for the exact cumulative terminal counts.
        while any(channel is not None and payload.get(key) is not None
                  and account.consumed < int(payload[key]) for key, account, channel in expected):
            if time.monotonic() >= deadline:
                raise TimeoutError("Producer tail did not reach storage before its deadline")
            self.drain_all_queues()
            time.sleep(.002)
        discrete_channel = (
            self._discrete_event_queue
            if self._discrete_event_queue is not None
            else self._vision_data_queue
        )
        if (includes_vision
                and discrete_channel is not None
                and payload.get("discrete_events_enqueued") is not None):
            expected_discrete_enq = int(payload["discrete_events_enqueued"])
            while self.discrete_event_accounting.consumed < expected_discrete_enq:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Discrete event tail did not reach storage")
                self.drain_all_queues()
                time.sleep(.002)
            if self.discrete_event_accounting.consumed != expected_discrete_enq:
                raise ValueError(
                    f"Discrete event terminal queue counts do not match storage: "
                    f"expected={expected_discrete_enq}, consumed="
                    f"{self.discrete_event_accounting.consumed}"
                )
        if any(channel is not None and payload.get(key) is not None
               and account.consumed != int(payload[key]) for key, account, channel in expected):
            raise ValueError("Producer terminal queue counts do not match storage")
        summary: BundleFinalizeSummary | None = None
        if self._writer is not None and not self._writer.is_finalized:
            if self._write_error is not None:
                raise OSError(self._write_error)
            if payload.get("abort_session"):
                reason = "Session aborted; received data retained"
                recovery = self._preserve_failed_session(payload, reason)
                if recovery != reason:
                    raise OSError(recovery)
                return None
            if includes_vision and payload.get("vision_stop_success") is False:
                raise ValueError("Vision producer failed or was cancelled")
            if payload.get("producers_complete") is False:
                raise ValueError("Producer exit or drain was incomplete")
            if self._require_stop_proof and (
                payload.get("session_id") != self._session_id
                or (includes_vision and payload.get("vision_stop_success") is not True)
                or payload.get("producers_complete") is not True
                or (self._emg_data_queue is not None and (
                    payload.get("emg_samples_enqueued") is None
                    or payload.get("standardized_rows") is None
                ))
            ):
                raise ValueError("Complete producer stop proof is required")
            if self._require_resampling_audit and not isinstance(
                payload.get("resampling_quality"), dict
            ):
                raise ValueError("Missing terminal EMG resampling audit")
            if self._require_resampling_audit and not isinstance(
                payload.get("reorder_quality"), dict
            ):
                raise ValueError("Missing terminal EMG reorder audit")

            # Verify P3 -> P4 discrete event terminal closure (P0-3: zero silent event loss)
            discrete_closure: dict[str, Any] | None = None
            if self._collection_mode == "discrete":
                vision_diag = payload.get("vision_diagnostics")
                if not isinstance(vision_diag, dict):
                    vision_diag = {}
                p4_received = self._writer.events_received
                gen = payload.get("session_discrete_events_generated")
                enq = payload.get("session_discrete_events_enqueued")
                drop = payload.get("session_discrete_event_drop_overflow")
                if gen is None and "generated_events" in vision_diag:
                    gen = vision_diag.get("generated_events")
                if enq is None and "enqueued_events" in vision_diag:
                    enq = vision_diag.get("enqueued_events")
                if drop is None and "event_queue_drop_overflow" in vision_diag:
                    drop = vision_diag.get("event_queue_drop_overflow")
                if gen is None and payload.get("discrete_events_generated") is not None:
                    gen = payload.get("discrete_events_generated")
                if enq is None and payload.get("discrete_events_enqueued") is not None:
                    enq = (
                        int(payload["discrete_events_enqueued"])
                        - self._session_discrete_consumed_base
                    )
                if drop is None and payload.get("discrete_event_drop_overflow") is not None:
                    drop = payload.get("discrete_event_drop_overflow")
                drop_int = int(drop) if drop is not None else 0
                if gen is not None and enq is not None and int(gen) != int(enq) + drop_int:
                    raise ValueError(
                        f"Discrete event conservation mismatch: P3.generated_events ({gen}) != "
                        f"P3.enqueued_events ({enq}) + drop_overflow ({drop_int})"
                    )
                if enq is not None and int(enq) != p4_received:
                    raise ValueError(
                        f"Discrete event transfer mismatch: P4.events_received ({p4_received}) != "
                        f"P3.enqueued_events ({enq})"
                    )
                if drop_int > 0:
                    raise ValueError(
                        f"Discrete event queue overflow: dropped {drop_int} of "
                        f"{gen if gen is not None else '?'} generated events; session incomplete"
                    )
                discrete_closure = {
                    "p4_events_received": p4_received,
                    "event_queue_drop_overflow": drop_int,
                }
                if gen is not None:
                    discrete_closure["generated_events"] = int(gen)
                if enq is not None:
                    discrete_closure["enqueued_events"] = int(enq)

            result_dir = payload.get("backfill_results_dir") if includes_vision else None
            recording = (payload.get("video_recording") or {}) if includes_vision else {}
            backfill = (payload.get("offline_backfill") or {}) if includes_vision else {}
            required = includes_vision and (
                self._required_backfill or payload.get("backfill_required", False)
            )
            if required and (
                recording.get("session_id") != self._session_id
                or recording.get("camera_id") != self._expected_camera_id
                or recording.get("finalized") is not True
                or recording.get("write_errors", 0) != 0
                or recording.get("dropped_frames", 0) != 0
                or recording.get("submitted_frames") != recording.get("written_frames")
            ):
                raise ValueError("Finalized recording identity/conservation proof is missing")
            if required and int(recording.get("written_frames", -1)) != 0:
                if (not result_dir or backfill.get("completed") is not True
                        or recording.get("finalized") is not True):
                    raise ValueError("Required full-frame backfill is incomplete")
                manifest = read_result_manifest(
                    result_dir, session_id=str(self._session_id),
                    camera_id=self._expected_camera_id,
                )
                if (manifest["frame_count"] != recording.get("written_frames")
                        or manifest["frame_count"] != backfill.get("inferred_frames")):
                    raise ValueError("Backfill result/recording frame count mismatch")
            backfill_path = payload.get("backfill_frames_path") if includes_vision else None
            if self._collection_mode == "continuous":
                if result_dir:
                    self._writer.replace_hand_landmarks(iter_backfill_results(
                        result_dir, session_id=str(self._session_id),
                        camera_id=self._expected_camera_id,
                    ))
                elif backfill_path:
                    self._writer.replace_hand_landmarks(_iter_backfilled_frames(Path(backfill_path)))
                elif payload.get("backfilled_frames") is not None:
                    self._writer.replace_hand_landmarks(payload["backfilled_frames"])
            elif result_dir:
                for _ in iter_backfill_results(
                    result_dir, session_id=str(self._session_id),
                    camera_id=self._expected_camera_id,
                ):
                    pass

            summary = self._writer.finalize(
                emg_quality_metrics=payload.get("emg_quality_metrics"),
                resampling_quality=payload.get("resampling_quality"),
                reorder_quality=payload.get("reorder_quality"),
                filter_epochs=payload.get("filter_epochs"),
                vision_diagnostics=(payload.get("vision_diagnostics") if includes_vision else None),
                queue_accounting=self._build_queue_accounting_snapshot(),
                video_recording=(payload.get("video_recording") if includes_vision else None),
                offline_backfill=(payload.get("offline_backfill") if includes_vision else None),
                tail_integrity=payload.get("tail_integrity"),
                vision_source_kind=(
                    "disabled" if not includes_vision else payload.get("vision_source_kind")
                ),
                recording_duration_sec=payload.get("recording_duration_sec"),
                raw_slot_segments=payload.get("raw_slot_segments"),
                disconnect_count=int(payload.get("disconnect_count", 0) or 0),
                discrete_event_closure=discrete_closure,
                clock_probes=(payload.get("clock_probes") if includes_vision else None),
            )
            self._last_finalize_summary = summary
            try:
                self._ledger.register_bundle_from_summary(summary)
            except (OSError, ValueError, sqlite3.Error) as exc:
                # A scan can register the published archive even if indexing failed here.
                _LOGGER.warning("Could not index finalized bundle %s: %s", summary.zip_path, exc)
            if backfill_path:
                try:
                    Path(backfill_path).unlink(missing_ok=True)
                except OSError:
                    pass
            if result_dir:
                # P4 owns the reference after P3's complete event. Only after
                # the final ZIP is durable may canonical result files be removed.
                try:
                    directory = Path(result_dir)
                    for name in ("manifest.json", "frames.npy"):
                        (directory / name).unlink(missing_ok=True)
                    directory.rmdir()
                except OSError:
                    # ZIP is durable; leftovers remain attributable via quality.json.
                    pass

        self._session_active = False
        self._writer = None
        self._last_usage_report = self._gc.inspect_usage()
        return summary

    def handle_command(self, cmd: ControlCommand) -> bool:
        """Process a single ControlCommand. Returns False when SHUTDOWN is processed."""
        if cmd.command_type == ControlCommandType.PING:
            self.emit_status(
                StatusEventType.PONG,
                correlation_id=cmd.command_id,
                payload={
                    "echo": cmd.payload,
                    "session_active": self._session_active,
                    "session_id": self._session_id,
                    "data_root_dir": str(self._gc.data_root_dir),
                },
            )
            return True

        if cmd.command_type == ControlCommandType.START_SESSION:
            try:
                self._start_new_session(cmd.payload)
                self.emit_status(
                    StatusEventType.SESSION_STARTED,
                    correlation_id=cmd.command_id,
                    payload=self.build_telemetry_payload(),
                )
            except Exception as exc:
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={"error": f"Failed to start P4 storage session: {exc}"},
                )
            return True

        if cmd.command_type == ControlCommandType.STOP_SESSION:
            try:
                summary = self._stop_and_finalize_session(cmd.payload)
                self.emit_status(
                    StatusEventType.SESSION_STOPPED,
                    correlation_id=cmd.command_id,
                    payload=self.build_telemetry_payload(
                        bundle_summary=summary.to_dict() if summary is not None else None,
                    ),
                )
            except InsufficientDiskSpaceError as exc:
                # DEC-030 & 08 §1.7: preserve .partial directory completely intact for user recovery
                self._last_partial_dir = str(exc.partial_dir)
                self._writer = None
                self._session_active = False
                self._last_usage_report = self._gc.inspect_usage()
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={
                        "error": str(exc),
                        "error_code": "insufficient_disk_space",
                        "session_id": self._session_id,
                        "partial_dir": str(exc.partial_dir),
                        "free_bytes": exc.free_bytes,
                        "required_bytes": exc.required_bytes,
                        "staging_bytes": exc.staging_bytes,
                    },
                )
            except Exception as exc:
                error = str(exc)
                if cmd.payload.get("session_id") in (None, self._session_id):
                    error = self._preserve_failed_session(cmd.payload, error)
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={"error": f"Failed to finalize P4 storage session: {error}",
                             "session_id": self._session_id,
                             "recovery_path": self._last_recovery_path},
                )
            return True

        if cmd.command_type == ControlCommandType.UPDATE_CONFIG:
            try:
                if "config" in cmd.payload:
                    new_cfg = AppConfig.from_dict(cmd.payload["config"])
                    # The current writer and its recoverable material stay at their original root.
                    data_root_dir = (
                        self._gc.data_root_dir if self._writer is not None
                        else Path(new_cfg.data_root_dir)
                    )
                    self._set_data_root(data_root_dir, new_cfg.gc)
                    self._config = new_cfg
                elif "gc_config" in cmd.payload:
                    raw_gc = cmd.payload["gc_config"]
                    gc_cfg = (
                        raw_gc
                        if isinstance(raw_gc, GarbageCollectionConfig)
                        else GarbageCollectionConfig(**raw_gc)
                    )
                    gc_cfg.validate()
                    self._config.gc = gc_cfg
                    self._gc.update_config(gc_cfg)

                if "mark_uploaded_session_ids" in cmd.payload:
                    for sid in cmd.payload["mark_uploaded_session_ids"]:
                        self._ledger.set_uploaded(str(sid), uploaded=True)
                        self._gc.mark_session_uploaded(str(sid), uploaded=True)

                if cmd.payload.get("run_gc_sweep"):
                    active_ids = self._protected_session_ids()
                    self._last_gc_result = self._gc.run_policy_sweep(
                        active_session_ids=active_ids,
                        clean_partials=bool(cmd.payload.get("clean_partials", True)),
                        clean_expired_logs=bool(cmd.payload.get("clean_expired_logs", True)),
                        clean_uploaded_cache=cmd.payload.get("clean_uploaded_cache"),
                        clean_raw_videos_older_than_days=cmd.payload.get(
                            "clean_raw_videos_older_than_days"
                        ),
                        clean_all_raw_videos=bool(cmd.payload.get("clean_all_raw_videos", False)),
                    )

                self._last_usage_report = self._gc.inspect_usage()
                self.emit_status(
                    StatusEventType.CONFIG_UPDATED,
                    correlation_id=cmd.command_id,
                    payload=self.build_telemetry_payload(),
                )
            except (ValueError, TypeError, KeyError, OSError, sqlite3.Error) as exc:
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={"error": str(exc)},
                )
            return True

        if cmd.command_type == ControlCommandType.SHUTDOWN:
            try:
                if self._writer is not None:
                    self._stop_and_finalize_session(cmd.payload)
            except InsufficientDiskSpaceError as exc:
                self._last_partial_dir = str(exc.partial_dir)
                self._writer = None
                self._session_active = False
                self.emit_status(
                    StatusEventType.ERROR,
                    correlation_id=cmd.command_id,
                    payload={
                        "error": f"Shutdown save failed (insufficient disk space): {exc}",
                        "error_code": "insufficient_disk_space",
                        "session_id": self._session_id,
                        "partial_dir": str(exc.partial_dir),
                        "free_bytes": exc.free_bytes,
                        "required_bytes": exc.required_bytes,
                        "staging_bytes": exc.staging_bytes,
                    },
                )
            except Exception as exc:
                error = self._preserve_failed_session(cmd.payload, str(exc))
                self.emit_status(
                    StatusEventType.ERROR, correlation_id=cmd.command_id,
                    payload={"error": f"Shutdown save failed: {error}",
                             "session_id": self._session_id,
                             "recovery_path": self._last_recovery_path},
                )
            self._session_active = False
            self.emit_status(
                StatusEventType.SHUTTING_DOWN,
                correlation_id=cmd.command_id,
                payload=self.build_telemetry_payload(),
            )
            self._ledger.close()
            return False

        return True

    def process_pending_commands(self, wait_timeout_s: float = 0.0) -> bool:
        """Drain and handle pending control commands. Returns False if SHUTDOWN received."""
        first = True
        while True:
            try:
                if first and wait_timeout_s > 0.0:
                    cmd = self._cmd_queue.get(timeout=wait_timeout_s)
                else:
                    cmd = self._cmd_queue.get_nowait()
                first = False
            except queue.Empty:
                break

            if isinstance(cmd, ControlCommand):
                keep_running = self.handle_command(cmd)
                if not keep_running:
                    return False
        return True

    def maybe_emit_heartbeat(self, now_mono: float | None = None) -> bool:
        """Emit periodic HEARTBEAT status event if heartbeat_interval_sec has elapsed."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        if (now - self._last_heartbeat_mono) >= self._heartbeat_interval_sec:
            self.emit_status(
                StatusEventType.HEARTBEAT,
                payload=self.build_telemetry_payload(),
            )
            self._last_heartbeat_mono = now
            return True
        return False

    def run_forever(self) -> None:
        """Execute the main P4 storage worker event loop until SHUTDOWN command."""
        logger = configure_process_logging(process_role=self._role.value)
        with self._bundle.timer:
            logger.info(
                "P4 storage worker started on platform=%s data_root_dir=%s",
                self._bundle.platform.value,
                self._gc.data_root_dir,
            )
            self.emit_status(
                StatusEventType.READY,
                payload=self.build_telemetry_payload(),
            )
            self._last_heartbeat_mono = time.monotonic()

            while True:
                self.maybe_emit_heartbeat()

                if self._writer is not None:
                    if not self.process_pending_commands(wait_timeout_s=0.0):
                        logger.info("P4 storage worker shutting down cleanly from active session")
                        break
                    if self._writer is not None:
                        try:
                            emg_n, vis_n = self.drain_and_write_once()
                        except (OSError, sqlite3.Error, ValueError) as exc:
                            # Keep consuming the producer queues until STOP supplies the
                            # terminal audit. The staged prefix belongs to recovery.
                            self._session_active = False
                            self._write_error = str(exc)
                            self.emit_status(StatusEventType.ERROR, payload={
                                "session_id": self._session_id, "session_terminal": True,
                                "error": f"Storage write failed: {exc}",
                            })
                            continue
                        if emg_n == 0 and vis_n == 0:
                            time.sleep(0.002)
                else:
                    if not self.process_pending_commands(
                        wait_timeout_s=self._idle_cmd_timeout_sec
                    ):
                        logger.info("P4 storage worker shutting down cleanly from idle state")
                        break


def run_p4_storage_worker(
    cmd_queue: Any,
    status_queue: Any,
    config_dict: dict[str, Any],
    heartbeat_interval_sec: float = 0.5,
    emg_data_queue: Any | None = None,
    vision_data_queue: Any | None = None,
    discrete_event_queue: Any | None = None,
) -> None:
    """Top-level picklable entrypoint for the spawned P4-STORAGE worker process."""
    config = AppConfig.from_dict(config_dict)
    runtime = P4StorageRuntime(
        config=config,
        cmd_queue=cmd_queue,
        status_queue=status_queue,
        emg_data_queue=emg_data_queue,
        vision_data_queue=vision_data_queue,
        discrete_event_queue=discrete_event_queue,
        heartbeat_interval_sec=heartbeat_interval_sec,
    )
    runtime.run_forever()


__all__ = [
    "P4StorageRuntime",
    "run_p4_storage_worker",
]
