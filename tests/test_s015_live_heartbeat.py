"""Pure-V5 CLOCK_PROBE auditing, stall watchdog, old-epoch draining, and recovery windows."""

from __future__ import annotations

import pytest

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions, VirtualClock
from emg_client.acceptance.evidence import EvidenceRun
from emg_client.emg.ble_source import BleakEmgSource, SimulatedBleGattTransport
from emg_client.emg.contracts import BleConstants, BleDeviceConfig, V5Opcode
from emg_client.emg.mock_source import MockEmgSource


def streaming_source():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    events = []
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(
            sampling_rate=2000, tick_unit="us", handshake_timeout_ms=100, command_timeout_ms=100
        ),
        event_callback=lambda name, at, details: events.append((name, details)),
        max_packets_per_read=2,
    )
    source.connect()
    source.start_stream()
    return source, transport, clock, events


def test_clock_probe_timeout_does_not_drop_fresh_data_or_break_stop():
    source, transport, clock, _ = streaming_source()
    packets = MockEmgSource(
        sample_rate_hz=2000, tick_unit="us", stream_id=source.active_stream_id
    )
    write = transport.write_fad1

    def drop_clock_probe(payload, **kwargs):
        is_probe = len(payload) >= 2 and payload[1] in (
            int(V5Opcode.CLOCK_PROBE),
            int(V5Opcode.QUERY_TXN),
        )
        transport.auto_ack_fad2 = not is_probe
        try:
            write(payload, **kwargs)
        finally:
            transport.auto_ack_fad2 = True

    transport.write_fad1 = drop_clock_probe
    try:
        with pytest.raises(TimeoutError):
            source.send_clock_probe()
        assert source.link_diagnostics.reconnect_attempt_count == 0
        assert source.link_diagnostics.clock_probe_sent_count == 1
        for _ in range(30):
            transport.push_fad3_packet(
                packets.build_next_fad3_packet(BleConstants.FAD3_DEFAULT_MAX_N)
            )
            before = clock.now()
            batch = source.read_batch(0)
            assert batch is not None and batch.sample_count == BleConstants.FAD3_DEFAULT_MAX_N
            assert clock.now() == before
            clock.sleep(0.01)
        assert source.notification_accounting()["pending"] == 0
        assert source.diagnostics.valid_samples == 30 * BleConstants.FAD3_DEFAULT_MAX_N
        source.stop_stream()
        assert source.is_connected and not source.is_streaming
    finally:
        source.disconnect()


def test_clock_probe_reply_is_audited_and_matches_exact_txn():
    source, transport, _, _ = streaming_source()
    try:
        before_acks = source.link_diagnostics.command_ack_count
        probe = source.send_clock_probe()
        assert probe.t3_dev_us >= probe.t2_dev_us
        assert source.link_diagnostics.clock_probe_sent_count == 1
        assert source.link_diagnostics.command_ack_count == before_acks + 1
        assert len(source.link_diagnostics.fad2_responses) >= 1
    finally:
        source.disconnect()


def test_data_stall_watchdog_triggers_recovery_after_stall_timeout():
    source, _, clock, _ = streaming_source()
    try:
        clock.sleep(5.1)
        source.read_batch(0)
        clock.sleep(5.0)
        source.read_batch(0)
        assert source.link_diagnostics.reconnect_attempt_count == 0
        clock.sleep(5.0)
        source.read_batch(0)
        assert source.link_diagnostics.watchdog_trigger_count == 1
        assert source.link_diagnostics.reconnect_success_count == 1
    finally:
        source.disconnect()


def test_real_disconnect_drains_old_epoch_before_reconnecting_and_never_discards_packets():
    source, transport, _, _ = streaming_source()
    packets = MockEmgSource(
        sample_rate_hz=2000, tick_unit="us", stream_id=source.active_stream_id
    )
    pkt_n = BleConstants.FAD3_DEFAULT_MAX_N
    try:
        for _ in range(5):
            transport.push_fad3_packet(packets.build_next_fad3_packet(pkt_n))
        transport.simulate_unexpected_disconnect()
        old = []
        while source.notification_accounting()["pending"]:
            batch = source.read_batch(0)
            assert batch is not None
            old.append(batch)
            assert source.link_diagnostics.reconnect_attempt_count == 0
        assert sum(batch.sample_count for batch in old) == 5 * pkt_n
        assert len({batch.clock_epoch_id for batch in old}) == 1
        source.read_batch(0)
        assert source.link_diagnostics.reconnect_success_count == 1
        assert source.notification_accounting()["discarded"] == 0
        packets = MockEmgSource(
            sample_rate_hz=2000, tick_unit="us", stream_id=source.active_stream_id
        )
        transport.push_fad3_packet(packets.build_next_fad3_packet(pkt_n))
        new = source.read_batch(0)
        assert new is not None
        assert new.clock_epoch_id != old[0].clock_epoch_id and new.seq_start == 5 * pkt_n
    finally:
        source.disconnect()


def test_recovery_during_stable_window_invalidates_stable_rate_claim(tmp_path):
    evidence = EvidenceRun(tmp_path, "mock", {})

    def hook(phase, runner):
        if phase == "stable_stream":
            runner.transport.simulate_unexpected_disconnect()

    runner = LinkAcceptance(
        LinkOptions(
            duration_seconds=6, restart_seconds=0.1, stop_seconds=0.1, skip_disconnect=True
        ),
        evidence,
        phase_hook=hook,
    )
    runner.run()
    stable = next(p for p in evidence.report["phases"] if p["name"] == "stable_stream")
    assert stable["samples"] > 0
    assert stable["stable_rate_window"] is False
    assert "automatic_recovery" in stable["rate_window_invalid_reasons"]
