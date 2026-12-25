"""Four-process spawn supervisor with anti-deadlock queue draining shutdown."""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
import uuid
from dataclasses import dataclass
from multiprocessing.connection import wait
from multiprocessing.process import BaseProcess
from typing import Any

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    QueueAccounting,
    SessionParticipants,
    StatusEvent,
    StatusEventType,
)
from emg_client.emg.contracts import EmgBatch, EmgRecordedPacket, EmgStandardizedBatch
from emg_client.emg.ring_ipc import (
    EmgWaveformDualSnapshot,
    EmgWaveformShmReader,
    EmgWaveformShmWriter,
)
from emg_client.processes.workers import worker_entrypoint
from emg_client.vision.contracts import HandLandmarkFrame
from emg_client.vision.preview_signal import PreviewFrameSignal

WORKER_ROLES: tuple[ProcessRole, ...] = (
    ProcessRole.P2_EMG,
    ProcessRole.P3_VISION,
    ProcessRole.P4_STORAGE,
)


@dataclass(slots=True)
class ManagedWorker:
    """Runtime handle for a single spawned worker process."""

    role: ProcessRole
    process: BaseProcess
    cmd_queue: Any


class ProcessSupervisor:
    """Manages P2/P3/P4 using multiprocessing('spawn') and guarantees deadlock-free shutdown."""

    def __init__(
        self,
        config: AppConfig | None = None,
        status_queue_maxsize: int = 2048,
        emg_data_queue_maxsize: int = 8192,
        vision_data_queue_maxsize: int = 2048,
        heartbeat_interval_sec: float = 0.5,
    ) -> None:
        self.config = config or AppConfig()
        self.config.validate()
        self._ctx = mp.get_context("spawn")
        self._status_queue: Any = self._ctx.Queue(maxsize=status_queue_maxsize)
        self._emg_data_queue: Any = self._ctx.Queue(maxsize=emg_data_queue_maxsize)
        self._vision_data_queue: Any = self._ctx.Queue(maxsize=vision_data_queue_maxsize)
        self._waveform_owner: EmgWaveformShmWriter | None = None
        self._waveform_reader: EmgWaveformShmReader | None = None
        self._waveform_previous_consumed = 0
        self._waveform_previous_overwritten = 0
        self._waveform_previous_raw_consumed = 0
        self._waveform_previous_raw_overwritten = 0
        self._waveform_previous_std_consumed = 0
        self._waveform_previous_std_overwritten = 0
        self._vision_gui_queue: Any = self._ctx.Queue(maxsize=16)
        self.preview_ready_event = PreviewFrameSignal(self._ctx)
        self.enable_gui_streams = False
        self._workers: dict[ProcessRole, ManagedWorker] = {}
        self._heartbeat_interval_sec = heartbeat_interval_sec
        self.status_accounting = QueueAccounting(queue_name="P1.status_consumer")
        self.emg_data_accounting = QueueAccounting(queue_name="P2-EMG->P4.emg_data")
        self.emg_sample_accounting = QueueAccounting(queue_name="P2-EMG->P4.emg_samples")
        self.emg_standardized_accounting = QueueAccounting(queue_name="P2-EMG->P4.emg_standardized")
        self.vision_data_accounting = QueueAccounting(queue_name="P3-VISION->P4.vision_data")
        self.vision_tracked_accounting = QueueAccounting(
            queue_name="P3-VISION->P4.tracked_landmarks"
        )
        self._closed = False
        self.received_events: list[StatusEvent] = []
        self.received_emg_batches: list[EmgBatch] = []
        self.received_vision_frames: list[HandLandmarkFrame] = []

    @property
    def workers(self) -> dict[ProcessRole, ManagedWorker]:
        return self._workers

    @property
    def emg_data_queue(self) -> Any:
        return self._emg_data_queue

    @property
    def vision_data_queue(self) -> Any:
        return self._vision_data_queue

    @property
    def emg_waveform_stats(self) -> dict[str, int]:
        reader = self._waveform_reader
        return {
            "consumed_samples": self._waveform_previous_consumed + (
                reader.consumed_samples if reader else 0),
            "overwritten_samples": self._waveform_previous_overwritten + (
                reader.overwritten_samples if reader else 0),
            "raw_consumed_samples": self._waveform_previous_raw_consumed + (
                reader.raw_consumed_samples if reader else 0),
            "raw_overwritten_samples": self._waveform_previous_raw_overwritten + (
                reader.raw_overwritten_samples if reader else 0),
            "std_consumed_samples": self._waveform_previous_std_consumed + (
                reader.std_consumed_samples if reader else 0),
            "std_overwritten_samples": self._waveform_previous_std_overwritten + (
                reader.std_overwritten_samples if reader else 0),
            "busy_reads": reader.busy_reads if reader else 0,
        }

    def _close_waveform(self) -> None:
        if self._waveform_reader is not None:
            self._waveform_previous_consumed += self._waveform_reader.consumed_samples
            self._waveform_previous_overwritten += self._waveform_reader.overwritten_samples
            self._waveform_previous_raw_consumed += self._waveform_reader.raw_consumed_samples
            self._waveform_previous_raw_overwritten += (
                self._waveform_reader.raw_overwritten_samples
            )
            self._waveform_previous_std_consumed += self._waveform_reader.std_consumed_samples
            self._waveform_previous_std_overwritten += (
                self._waveform_reader.std_overwritten_samples
            )
            self._waveform_reader.close()
            self._waveform_reader = None
        if self._waveform_owner is not None:
            self._waveform_owner.close()
            self._waveform_owner = None

    @property
    def vision_gui_queue(self) -> Any:
        return self._vision_gui_queue

    def drain_emg_waveform_snapshot(self, max_items: int = 500) -> EmgWaveformDualSnapshot:
        """Read bounded v3 dual-ring SHM snapshots; GUI overwrite never blocks recording."""
        if self._waveform_reader is None:
            return EmgWaveformDualSnapshot([], [])
        return self._waveform_reader.read_dual(max_items)

    def drain_emg_gui_batches(
        self, max_items: int = 500,
    ) -> list[tuple[EmgBatch | EmgStandardizedBatch, int]]:
        """Read bounded SHM snapshots; GUI overwrite is separate from recording loss."""
        return self._waveform_reader.read(max_items) if self._waveform_reader is not None else []

    def drain_vision_gui_updates(self, max_items: int = 64) -> list[Any]:
        """Drain GUI-only vision results, retaining only the freshest result for overlays."""
        latest: list[Any] = []
        for _ in range(max_items):
            try:
                update = self._vision_gui_queue.get_nowait()
            except queue.Empty:
                break
            latest.append(update)
        return latest[-1:]

    def drain_status_events(
        self, max_items: int = 500, *, retain: bool = True
    ) -> list[StatusEvent]:
        """Drain pending status events from worker processes to prevent feeder-thread deadlock."""
        drained: list[StatusEvent] = []
        for _ in range(max_items):
            try:
                event = self._status_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(event, StatusEvent):
                self.status_accounting.record_get(1)
                if retain:
                    self.received_events.append(event)
                drained.append(event)
        return drained

    def drain_emg_batches(
        self,
        max_items: int = 1000,
        *,
        retain: bool = False,
    ) -> list[EmgBatch]:
        """Drain recording packets without P4, retaining raw arrivals for diagnostics."""
        drained: list[EmgBatch] = []
        for _ in range(max_items):
            try:
                item = self._emg_data_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, EmgRecordedPacket):
                batch = item.raw_batch
                if item.standardized_batch is not None:
                    self.emg_standardized_accounting.record_get(item.standardized_batch.sample_count)
            elif isinstance(item, EmgBatch):
                batch = item
            else:
                continue
            self.emg_data_accounting.record_get(1)
            if batch is not None:
                self.emg_sample_accounting.record_get(batch.sample_count)
                if retain:
                    self.received_emg_batches.append(batch)
                drained.append(batch)
        return drained

    def drain_vision_frames(
        self,
        max_items: int = 1000,
        *,
        retain: bool = False,
    ) -> list[HandLandmarkFrame]:
        """Drain pending HandLandmarkFrame items produced by P3-VISION from vision_data_queue."""
        drained: list[HandLandmarkFrame] = []
        for _ in range(max_items):
            try:
                frame = self._vision_data_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(frame, HandLandmarkFrame):
                self.vision_data_accounting.record_get(1)
                if frame.should_write_csv_row():
                    self.vision_tracked_accounting.record_get(1)
                if retain:
                    self.received_vision_frames.append(frame)
                drained.append(frame)
        return drained

    def _wait_for_activity(
        self, deadline: float, *, discard_data: bool = False, discard_gui: bool = False,
        sentinels: list[Any] | None = None,
    ) -> None:
        readers = [self._status_queue._reader]
        if discard_data:
            readers += [self._emg_data_queue._reader, self._vision_data_queue._reader]
        if discard_gui:
            readers.append(self._vision_gui_queue._reader)
        # A finished sentinel is permanently ready; never wait on it again.
        readers += (sentinels if sentinels is not None else
                    [w.process.sentinel for w in self._workers.values() if w.process.is_alive()])
        wait(readers, timeout=max(0.0, deadline - time.monotonic()))

    @staticmethod
    def _discard_queue_bytes(channel: Any, max_items: int = 5000) -> int:
        """CPython Queue.get(False) without unpickling deliberately discarded payloads.

        Only used after the storage reader exits (or when it was never started).
        Keep the Queue read lock and capacity semaphore protocol in one place.
        """
        count = 0
        for _ in range(max_items):
            if not channel._rlock.acquire(False):
                break
            try:
                if not channel._poll():
                    break
                channel._recv_bytes()
                channel._sem.release()
                count += 1
            finally:
                channel._rlock.release()
        return count

    def session_participants(self, mode: str | None = None) -> SessionParticipants:
        """Resolve dynamic worker participation for the given or configured collection mode."""
        target_mode = self.config.collection_mode if mode is None else mode
        return SessionParticipants.for_mode(target_mode)

    def roles_for_mode(self, mode: str | None = None) -> tuple[ProcessRole, ...]:
        """Return worker roles required for the mode (P3-VISION omitted for emg_only)."""
        return self.session_participants(mode).worker_roles

    def stop_worker(self, role: ProcessRole, timeout_sec: float = 15.0) -> int | None:
        """Cleanly shut down a single worker process (e.g. P3-VISION when entering emg_only)."""
        worker = self._workers.pop(role, None)
        if worker is None:
            return None
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        if worker.process.is_alive():
            try:
                cmd = ControlCommand(
                    command_type=ControlCommandType.SHUTDOWN,
                    target_role=role,
                    command_id=uuid.uuid4().hex,
                )
                worker.cmd_queue.put(cmd, block=False)
            except (RuntimeError, queue.Full, OSError):
                pass
            while worker.process.is_alive() and time.monotonic() < deadline:
                self.drain_status_events()
                self._discard_queue_bytes(self._vision_gui_queue)
                self._wait_for_activity(
                    deadline,
                    discard_gui=True,
                    sentinels=[worker.process.sentinel],
                )
            if worker.process.is_alive():
                worker.process.terminate()
                worker.process.join(timeout=1.0)
            if worker.process.is_alive():
                worker.process.kill()
            worker.process.join(timeout=0.5)
        self.drain_status_events()
        exitcode = worker.process.exitcode
        worker.cmd_queue.close()
        worker.cmd_queue.cancel_join_thread()
        return exitcode

    def start_all(
        self,
        roles: tuple[ProcessRole, ...] | None = None,
        timeout_sec: float = 10.0,
        *,
        mode: str | None = None,
    ) -> dict[ProcessRole, int]:
        """Spawn required worker processes for the active mode and wait for READY events."""
        resolved_roles = self.roles_for_mode(mode) if roles is None else roles
        cfg_dict = self.config.to_dict()
        ready_pids: dict[ProcessRole, int] = {}
        for role in resolved_roles:
            if role in self._workers and self._workers[role].process.is_alive():
                ready_pids[role] = self._workers[role].process.pid
                continue
            if role in self._workers:
                previous = self._workers[role]
                previous.process.join(timeout=0)
                previous.cmd_queue.close()
                previous.cmd_queue.cancel_join_thread()
            if role == ProcessRole.P2_EMG:
                self._close_waveform()
                if self.enable_gui_streams:
                    self._waveform_owner = EmgWaveformShmWriter.create()
                    try:
                        self._waveform_reader = EmgWaveformShmReader(self._waveform_owner.spec)
                    except BaseException:
                        self._close_waveform()
                        raise
            cmd_q = self._ctx.Queue(maxsize=256)
            proc = self._ctx.Process(
                target=worker_entrypoint,
                args=(
                    role.value,
                    cmd_q,
                    self._status_queue,
                    cfg_dict,
                    self._heartbeat_interval_sec,
                    self._emg_data_queue
                    if role in (ProcessRole.P2_EMG, ProcessRole.P4_STORAGE)
                    else None,
                    self._waveform_owner.spec
                    if self._waveform_owner is not None and role == ProcessRole.P2_EMG else None,
                    self._vision_data_queue
                    if role in (ProcessRole.P3_VISION, ProcessRole.P4_STORAGE)
                    else None,
                    self._vision_gui_queue
                    if self.enable_gui_streams and role == ProcessRole.P3_VISION else None,
                    self.preview_ready_event
                    if self.enable_gui_streams and role == ProcessRole.P3_VISION else None,
                ),
                name=role.value,
                daemon=False,
            )
            try:
                proc.start()
            except BaseException:
                cmd_q.close()
                cmd_q.cancel_join_thread()
                self.shutdown_all(timeout_sec=2.0)
                raise
            self._workers[role] = ManagedWorker(role=role, process=proc, cmd_queue=cmd_q)

        deadline = time.monotonic() + timeout_sec
        while len(ready_pids) < len(resolved_roles) and time.monotonic() < deadline:
            for ev in self.drain_status_events():
                if (ev.event_type == StatusEventType.READY and ev.source_role in resolved_roles
                        and ev.pid == self._workers[ev.source_role].process.pid):
                    ready_pids[ev.source_role] = ev.pid
            if len(ready_pids) < len(resolved_roles):
                self._wait_for_activity(deadline)

        if len(ready_pids) < len(resolved_roles):
            missing = [r.value for r in resolved_roles if r not in ready_pids]
            self.shutdown_all(timeout_sec=2.0)
            raise TimeoutError(f"Timed out waiting for READY from workers: {missing}")

        return ready_pids

    def send_command(
        self,
        role: ProcessRole,
        command_type: ControlCommandType,
        payload: dict[str, Any] | None = None,
        *,
        timeout_sec: float = 1.0,
    ) -> str:
        """Enqueue a control command to a target worker process."""
        worker = self._workers.get(role)
        if worker is None or not worker.process.is_alive():
            raise RuntimeError(f"Worker {role.value} is not running")
        command_id = uuid.uuid4().hex
        cmd = ControlCommand(
            command_type=command_type,
            target_role=role,
            command_id=command_id,
            payload=payload or {},
        )
        worker.cmd_queue.put(cmd, block=timeout_sec > 0, timeout=timeout_sec)
        return command_id

    def ping_all(self, timeout_sec: float = 5.0) -> dict[ProcessRole, StatusEvent]:
        """Send PING to all running workers and wait for matching PONG events."""
        expected_ids: dict[str, ProcessRole] = {}
        for role, worker in self._workers.items():
            if worker.process.is_alive():
                cmd_id = self.send_command(role, ControlCommandType.PING, {"ts": time.monotonic()})
                expected_ids[cmd_id] = role

        pongs: dict[ProcessRole, StatusEvent] = {}
        deadline = time.monotonic() + timeout_sec
        while len(pongs) < len(expected_ids) and time.monotonic() < deadline:
            for ev in self.drain_status_events():
                if (
                    ev.event_type == StatusEventType.PONG
                    and ev.correlation_id in expected_ids
                ):
                    pongs[ev.source_role] = ev
            if len(pongs) < len(expected_ids):
                self._wait_for_activity(deadline)

        if len(pongs) < len(expected_ids):
            missing = [r.value for r in expected_ids.values() if r not in pongs]
            raise TimeoutError(f"Timed out waiting for PONG from: {missing}")

        return pongs

    def shutdown_all(
        self,
        timeout_sec: float = 15.0,
        *,
        storage_timeout_sec: float | None = None,
        retain: bool = True,
    ) -> dict[ProcessRole, int]:
        """Stop producers, let their feeders flush into P4, then finalize storage.

        Phase 1 (producers) and Phase 2 (P4-STORAGE) each receive an independent
        timeout budget so a slow or timed-out producer never starves storage cleanup.
        P4 exclusively owns recording queues until it exits. GUI payloads are
        discarded as bytes; retained status events preserve the shutdown audit.
        """
        if self._closed:
            return {role: worker.process.exitcode for role, worker in self._workers.items()}
        producer_timeout = max(0.0, float(timeout_sec))
        storage_timeout = (
            producer_timeout
            if storage_timeout_sec is None
            else max(0.0, float(storage_timeout_sec))
        )
        storage = self._workers.get(ProcessRole.P4_STORAGE)
        producers = [w for role, w in self._workers.items() if role != ProcessRole.P4_STORAGE]
        final_payloads: dict[ProcessRole, dict[str, Any]] = {}

        def send_shutdown(worker: ManagedWorker, payload: dict | None = None) -> None:
            if worker.process.is_alive():
                try:
                    self.send_command(worker.role, ControlCommandType.SHUTDOWN, payload,
                                      timeout_sec=0)
                except (RuntimeError, queue.Full):
                    pass

        def drain() -> None:
            for event in self.drain_status_events(retain=retain):
                if event.event_type == StatusEventType.SESSION_STOPPED:
                    final_payloads[event.source_role] = event.payload
                elif event.event_type == StatusEventType.SHUTTING_DOWN:
                    stopped = final_payloads.get(event.source_role)
                    if stopped is None or stopped.get("session_id") != event.payload.get(
                        "session_id"
                    ):
                        final_payloads[event.source_role] = event.payload
            self._discard_queue_bytes(self._vision_gui_queue)
            if storage is None or not storage.process.is_alive():
                self._discard_queue_bytes(self._emg_data_queue)
                self._discard_queue_bytes(self._vision_data_queue)

        def finish_phase(workers: list[ManagedWorker], phase_timeout_sec: float) -> None:
            phase_deadline = time.monotonic() + phase_timeout_sec
            while True:
                active = [w for w in workers if w.process.is_alive()]
                if not active:
                    break
                # Capture before draining/checking again. If the final process exits
                # now, its latched sentinel must still wake wait (not disappear from
                # a freshly filtered list, leaving only empty queues until timeout).
                sentinels = [w.process.sentinel for w in active]
                drain()
                if time.monotonic() >= phase_deadline:
                    break
                self._wait_for_activity(
                    phase_deadline, discard_data=storage is None or not storage.process.is_alive(),
                    discard_gui=True, sentinels=sentinels,
                )
            for worker in workers:
                if worker.process.is_alive():
                    worker.process.terminate()
                    worker.process.join(timeout=1.0)
                if worker.process.is_alive():
                    worker.process.kill()
                worker.process.join(timeout=.5)
            drain()

        for worker in producers:
            send_shutdown(worker)
        finish_phase(producers, producer_timeout)
        if storage is not None:
            emg = final_payloads.get(ProcessRole.P2_EMG, {})
            has_vision_worker = ProcessRole.P3_VISION in self._workers
            vision = final_payloads.get(ProcessRole.P3_VISION, {}) if has_vision_worker else {}
            same_session = (not emg or not vision
                            or emg.get("session_id") == vision.get("session_id"))
            disc_acc = vision.get("discrete_event_accounting") or {}
            send_shutdown(storage, {
                "session_id": vision.get("session_id") or emg.get("session_id"),
                "producers_complete": same_session and emg.get("session_success", True) and all(
                    not worker.process.is_alive() and worker.process.exitcode == 0
                    for worker in producers
                ),
                "vision_status": "active" if has_vision_worker else "not_applicable",
                "vision_stop_success": (
                    vision.get("session_success", None) if has_vision_worker else None
                ),
                "vision_source_kind": (
                    vision.get("source_kind") if has_vision_worker else "disabled"
                ),
                "backfill_required": vision.get("backfill_required", False),
                "backfill_results_dir": vision.get("backfill_results_dir"),
                "emg_batches_enqueued": (emg.get("data_accounting") or {}).get("enqueued"),
                "emg_samples_enqueued": (emg.get("sample_accounting") or {}).get("enqueued"),
                "standardized_rows": emg.get("standardized_rows"),
                "vision_frames_enqueued": (
                    (vision.get("data_accounting") or {}).get("enqueued")
                    if has_vision_worker else None
                ),
                "discrete_events_generated": (
                    vision.get("generated_events", disc_acc.get("produced"))
                    if has_vision_worker else None
                ),
                "discrete_events_enqueued": (
                    disc_acc.get("enqueued", vision.get("enqueued_events"))
                    if has_vision_worker else None
                ),
                "session_discrete_events_generated": (
                    vision.get("generated_events") if has_vision_worker else None
                ),
                "session_discrete_events_enqueued": (
                    vision.get("enqueued_events") if has_vision_worker else None
                ),
                "session_discrete_event_drop_overflow": (
                    vision.get("event_queue_drop_overflow") if has_vision_worker else None
                ),
                "discrete_event_drop_overflow": (
                    vision.get("event_queue_drop_overflow", disc_acc.get("drop_overflow"))
                    if has_vision_worker else None
                ),
                "emg_quality_metrics": emg.get("quality_metrics"),
                "resampling_quality": emg.get("resampling_quality"),
                "reorder_quality": emg.get("reorder_quality"),
                "filter_epochs": emg.get("filter_epochs"),
                "tail_integrity": emg.get("tail_integrity"),
                "recording_duration_sec": emg.get("recording_duration_sec"),
                "raw_slot_segments": emg.get("raw_slot_segments"),
                "disconnect_count": emg.get("disconnect_count", 0),
                "vision_diagnostics": vision.get("diagnostics") if has_vision_worker else None,
                "video_recording": vision.get("video_recording") if has_vision_worker else None,
                "offline_backfill": vision.get("offline_backfill") if has_vision_worker else None,
                "backfill_frames_path": (
                    vision.get("backfill_frames_path") if has_vision_worker else None
                ),
            })
            finish_phase([storage], storage_timeout)
        drain()
        exit_codes = {role: worker.process.exitcode if worker.process.exitcode is not None else -1
                      for role, worker in self._workers.items()}
        for worker in self._workers.values():
            worker.cmd_queue.close()
            worker.cmd_queue.cancel_join_thread()
        for channel in (self._status_queue, self._emg_data_queue,
                        self._vision_data_queue, self._vision_gui_queue):
            channel.close()
            channel.cancel_join_thread()
        self._close_waveform()
        self._closed = True
        return exit_codes
