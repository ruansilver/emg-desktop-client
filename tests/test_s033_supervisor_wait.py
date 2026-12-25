"""Spawn/feeder shutdown invariants, including active storage and opaque discard."""

import json
import multiprocessing as mp
import time
from zipfile import ZipFile

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.processes.supervisor import ProcessSupervisor


def fail_if_unpickled():
    raise AssertionError("Discard must not deserialize payloads")


class Poison:
    def __reduce__(self):
        return fail_if_unpickled, ()


def test_raw_discard_skips_deserialization_and_releases_queue_capacity():
    channel = mp.get_context("spawn").Queue(maxsize=1)
    try:
        for _ in range(3):
            channel.put(Poison(), timeout=.5)
            assert channel._reader.poll(1)
            assert ProcessSupervisor._discard_queue_bytes(channel) == 1
            assert ProcessSupervisor._discard_queue_bytes(channel) == 0
    finally:
        channel.close()
        channel.join_thread()


def test_shutdown_never_takes_data_from_live_storage_and_saves_all_producer_samples(
    tmp_path, monkeypatch,
):
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.sample_rate_hz = 2000
    supervisor = ProcessSupervisor(cfg, heartbeat_interval_sec=.05)
    supervisor.enable_gui_streams = True
    supervisor.start_all(roles=(Role.P2_EMG, Role.P4_STORAGE))
    original = supervisor._discard_queue_bytes

    def checked_discard(channel, max_items=5000):
        if channel in (supervisor.emg_data_queue, supervisor.vision_data_queue):
            assert not supervisor.workers[Role.P4_STORAGE].process.is_alive()
        return original(channel, max_items)

    monkeypatch.setattr(supervisor, "_discard_queue_bytes", checked_discard)
    try:
        supervisor.send_command(Role.P4_STORAGE, Command.START_SESSION, {"session_id": "active"})
        supervisor.send_command(Role.P2_EMG, Command.START_SESSION, {"session_id": "active"})
        deadline = time.monotonic() + 5
        while True:
            events = supervisor.drain_status_events()
            if any(e.source_role == Role.P2_EMG and
                   e.payload.get("sample_accounting", {}).get("enqueued", 0) >= 500
                   for e in events):
                break
            assert time.monotonic() < deadline
            supervisor._wait_for_activity(deadline)
        codes = supervisor.shutdown_all(timeout_sec=5)
        assert codes == {Role.P2_EMG: 0, Role.P4_STORAGE: 0}
        final = next(e.payload for e in supervisor.received_events
                     if e.source_role == Role.P2_EMG and e.event_type == Event.SESSION_STOPPED)
        with ZipFile(tmp_path / "active.zip") as bundle:
            quality = json.loads(bundle.read("quality.json"))
            rows = len(bundle.read("emg.csv").splitlines()) - 1
            raw_rows = len(bundle.read("emg_raw.csv").splitlines()) - 1
            assert raw_rows >= 500
            assert raw_rows == final["sample_accounting"]["enqueued"]
            assert raw_rows == final["sample_accounting"]["produced"]
            assert rows == final["standardized_rows"]
            assert rows == final["standardized_accounting"]["produced"]
            assert 0 < rows < raw_rows
            assert quality["emg_rows_written"] == rows
            expected_quality = json.loads(json.dumps(final["quality_metrics"]))
            assert quality["emg_quality_metrics"] == expected_quality
            for key in (
                "standardized_samples_written", "sample_status_counts", "delay_calibration_ms",
            ):
                assert quality["resampling_quality"][key] == final["resampling_quality"][key]
        assert supervisor.shutdown_all() == codes  # deterministic, idempotent cleanup
        assert not mp.active_children()
    finally:
        supervisor.shutdown_all()


def test_nonretaining_shutdown_discards_backlogged_data_without_unpickling(tmp_path):
    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    supervisor.start_all(roles=(Role.P2_EMG,))
    supervisor.emg_data_queue.put(Poison())
    supervisor.vision_data_queue.put(Poison())
    supervisor.vision_gui_queue.put(Poison())
    assert supervisor.emg_data_queue._reader.poll(1)
    before = len(supervisor.received_events)
    assert supervisor.shutdown_all(retain=False) == {Role.P2_EMG: 0}
    assert len(supervisor.received_events) == before
    assert not mp.active_children()


def test_ready_and_ping_waits_ignore_unconsumed_gui_channel(tmp_path, monkeypatch):
    import emg_client.processes.supervisor as module

    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    calls = []
    monkeypatch.setattr(module, "wait", lambda handles, timeout: calls.append(handles))
    try:
        supervisor._wait_for_activity(time.monotonic() + 1)
        assert supervisor._vision_gui_queue._reader not in calls[-1]
        supervisor._wait_for_activity(time.monotonic() + 1, discard_gui=True)
        assert supervisor._vision_gui_queue._reader in calls[-1]
    finally:
        supervisor.shutdown_all()


def test_shutdown_retains_exit_signal_when_last_worker_exits_before_wait(tmp_path, monkeypatch):
    """The process exits between the loop's liveness check and assembling wait handles."""
    from types import SimpleNamespace

    import emg_client.processes.supervisor as module

    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    exit_signal = object()
    waited = []

    class ExitingProcess:
        sentinel = exit_signal
        exitcode = 0
        alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout=None):
            pass

    process = ExitingProcess()
    commands = SimpleNamespace(close=lambda: None, cancel_join_thread=lambda: None)
    supervisor._workers = {
        Role.P4_STORAGE: SimpleNamespace(role=Role.P4_STORAGE, process=process, cmd_queue=commands),
    }
    monkeypatch.setattr(supervisor, "send_command", lambda *_a, **_kw: "stop")

    monkeypatch.setattr(supervisor, "drain_status_events", lambda **_kw: [])
    original_wait = supervisor._wait_for_activity

    def exit_before_wait(*args, **kwargs):
        process.alive = False
        return original_wait(*args, **kwargs)

    monkeypatch.setattr(supervisor, "_wait_for_activity", exit_before_wait)

    def wait(handles, timeout):
        assert exit_signal in handles, "Lost the last process exit; would wait until deadline"
        waited.append(handles)
        return [exit_signal]

    monkeypatch.setattr(module, "wait", wait)
    assert supervisor.shutdown_all(timeout_sec=60) == {Role.P4_STORAGE: 0}
    assert len(waited) == 1


def _stuck_producer_worker(cmd_queue, status_queue):
    """Test helper: acknowledge READY, ignore SHUTDOWN so Phase 1 must time out."""
    import os

    from emg_client.contracts.ipc import ProcessRole, StatusEvent, StatusEventType

    status_queue.put(StatusEvent(StatusEventType.READY, ProcessRole.P3_VISION, os.getpid()))
    while True:
        try:
            cmd_queue.get(timeout=0.5)
        except Exception:
            pass
        time.sleep(0.5)


def _delayed_storage_worker(cmd_queue, status_queue, exit_delay_sec: float):
    """Test helper: exit cleanly after a bounded delay upon receiving SHUTDOWN."""
    import os

    from emg_client.contracts.ipc import (
        ControlCommandType,
        ProcessRole,
        StatusEvent,
        StatusEventType,
    )

    status_queue.put(StatusEvent(StatusEventType.READY, ProcessRole.P4_STORAGE, os.getpid()))
    while True:
        cmd = cmd_queue.get()
        if cmd.command_type == ControlCommandType.SHUTDOWN:
            time.sleep(exit_delay_sec)
            status_queue.put(StatusEvent(
                StatusEventType.SHUTTING_DOWN,
                ProcessRole.P4_STORAGE,
                os.getpid(),
                correlation_id=cmd.command_id,
                payload={"received_producers_complete": cmd.payload.get("producers_complete")},
            ))
            return


def _spawn_test_worker(ctx, role, target, status_queue, extra_args=()):
    from emg_client.processes.supervisor import ManagedWorker

    cmd_q = ctx.Queue(maxsize=32)
    proc = ctx.Process(target=target, args=(cmd_q, status_queue, *extra_args), daemon=False)
    proc.start()
    return ManagedWorker(role=role, process=proc, cmd_queue=cmd_q)


def test_shutdown_phase2_storage_gets_independent_budget_after_producer_timeout(tmp_path):
    """Phase 1 producer timeout must not starve Phase 2 P4-STORAGE into 0 ms SIGTERM."""
    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    ctx = supervisor._ctx
    p3 = _spawn_test_worker(ctx, Role.P3_VISION, _stuck_producer_worker, supervisor._status_queue)
    p4 = _spawn_test_worker(
        ctx, Role.P4_STORAGE, _delayed_storage_worker, supervisor._status_queue, (0.15,),
    )
    supervisor._workers = {Role.P3_VISION: p3, Role.P4_STORAGE: p4}
    try:
        deadline = time.monotonic() + 10.0
        ready: set[Role] = set()
        while len(ready) < 2 and time.monotonic() < deadline:
            for ev in supervisor.drain_status_events():
                if ev.event_type == Event.READY:
                    ready.add(ev.source_role)
            if len(ready) < 2:
                supervisor._wait_for_activity(deadline)
        assert ready == {Role.P3_VISION, Role.P4_STORAGE}

        codes = supervisor.shutdown_all(timeout_sec=0.4)
        assert codes[Role.P3_VISION] != 0
        assert codes[Role.P4_STORAGE] == 0
        p4_shutdown = [
            ev.payload for ev in supervisor.received_events
            if ev.source_role == Role.P4_STORAGE and ev.event_type == Event.SHUTTING_DOWN
        ]
        assert p4_shutdown and p4_shutdown[-1]["received_producers_complete"] is False
        assert not mp.active_children()
    finally:
        supervisor.shutdown_all(timeout_sec=1.0)


def test_shutdown_storage_timeout_sec_override_is_independent_of_phase1(tmp_path):
    """Explicit storage_timeout_sec governs Phase 2 independently from Phase 1 timeout_sec."""
    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    ctx = supervisor._ctx
    p3 = _spawn_test_worker(ctx, Role.P3_VISION, _stuck_producer_worker, supervisor._status_queue)
    p4 = _spawn_test_worker(
        ctx, Role.P4_STORAGE, _delayed_storage_worker, supervisor._status_queue, (0.35,),
    )
    supervisor._workers = {Role.P3_VISION: p3, Role.P4_STORAGE: p4}
    try:
        deadline = time.monotonic() + 10.0
        ready: set[Role] = set()
        while len(ready) < 2 and time.monotonic() < deadline:
            for ev in supervisor.drain_status_events():
                if ev.event_type == Event.READY:
                    ready.add(ev.source_role)
            if len(ready) < 2:
                supervisor._wait_for_activity(deadline)
        assert ready == {Role.P3_VISION, Role.P4_STORAGE}

        codes = supervisor.shutdown_all(timeout_sec=0.2, storage_timeout_sec=2.0)
        assert codes[Role.P3_VISION] != 0
        assert codes[Role.P4_STORAGE] == 0
        assert not mp.active_children()
    finally:
        supervisor.shutdown_all(timeout_sec=1.0)


def test_default_shutdown_and_stop_worker_budgets_tolerate_slow_teardown(tmp_path, monkeypatch):
    """Default shutdown_all and stop_worker timeouts (>= 15 s) must not SIGTERM an 8 s teardown."""
    import inspect
    from types import SimpleNamespace

    import emg_client.processes.supervisor as module

    assert inspect.signature(ProcessSupervisor.shutdown_all).parameters["timeout_sec"].default >= 15
    assert inspect.signature(ProcessSupervisor.stop_worker).parameters["timeout_sec"].default >= 15

    now = [100.0]

    class FakeClock:
        @staticmethod
        def monotonic() -> float:
            return now[0]

    class SlowProcess:
        def __init__(self, exit_at: float) -> None:
            self.sentinel = object()
            self.exit_at = exit_at
            self.terminated = False
            self.killed = False
            self.exitcode: int | None = None

        def is_alive(self) -> bool:
            if self.terminated or self.killed:
                return False
            if now[0] >= self.exit_at:
                self.exitcode = 0
                return False
            return True

        def terminate(self) -> None:
            self.terminated = True
            self.exitcode = -15

        def kill(self) -> None:
            self.killed = True
            self.exitcode = -9

        def join(self, timeout=None) -> None:
            pass

    monkeypatch.setattr(module, "time", FakeClock)

    def advance_wait(handles, timeout):
        now[0] += min(1.0, max(0.0, timeout))
        return []

    monkeypatch.setattr(module, "wait", advance_wait)

    # 1. shutdown_all() with default timeout tolerates 8 s P3 teardown without SIGTERM.
    supervisor = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    p3_proc = SlowProcess(exit_at=now[0] + 8.0)
    p4_proc = SlowProcess(exit_at=now[0] + 8.5)
    cmd_q = SimpleNamespace(
        put=lambda *_a, **_kw: None,
        close=lambda: None,
        cancel_join_thread=lambda: None,
    )
    supervisor._workers = {
        Role.P3_VISION: SimpleNamespace(role=Role.P3_VISION, process=p3_proc, cmd_queue=cmd_q),
        Role.P4_STORAGE: SimpleNamespace(role=Role.P4_STORAGE, process=p4_proc, cmd_queue=cmd_q),
    }
    codes = supervisor.shutdown_all()
    assert codes == {Role.P3_VISION: 0, Role.P4_STORAGE: 0}
    assert not p3_proc.terminated and not p4_proc.terminated

    # 2. stop_worker() with default timeout tolerates 8 s P3 teardown (e.g. entering emg_only).
    now[0] = 200.0
    supervisor2 = ProcessSupervisor(AppConfig(data_root_dir=str(tmp_path)))
    p3_single = SlowProcess(exit_at=now[0] + 8.0)
    supervisor2._workers = {
        Role.P3_VISION: SimpleNamespace(role=Role.P3_VISION, process=p3_single, cmd_queue=cmd_q),
    }
    try:
        assert supervisor2.stop_worker(Role.P3_VISION) == 0
        assert not p3_single.terminated
    finally:
        supervisor2.shutdown_all()
