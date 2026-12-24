"""Exercise pure-V5 FAD3 subscription lifecycle, control transactions, and stop/recovery."""

from __future__ import annotations

import struct

import pytest

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions, VirtualClock
from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleCommandRejected,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import (
    BleConstants,
    BleDeviceConfig,
    V5ErrCode,
    V5ErrorResponse,
    V5Opcode,
)
from emg_client.emg.mock_source import MockEmgSource
from emg_client.emg.parser import (
    decode_ctrl_req,
    encode_error_resp,
    v5_fad3_packet_len,
)


class NotifyTransport(SimulatedBleGattTransport):
    def __init__(self):
        super().__init__()
        self.subscriptions = 0
        self.unsubscriptions = 0

    def subscribe_fad3(self, callback):
        self.subscriptions += 1
        if self.subscriptions == 3:
            raise TimeoutError()
        super().subscribe_fad3(callback)

    def unsubscribe_fad3(self):
        self.unsubscriptions += 1
        super().unsubscribe_fad3()


def make_source(transport):
    clock = VirtualClock()
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(
            handshake_timeout_ms=100, command_timeout_ms=100, tick_unit="us"
        ),
    )
    source.connect()
    return source, clock


def test_three_streams_share_subscription_but_stopped_notifications_do_not_accumulate():
    transport = NotifyTransport()
    source, _ = make_source(transport)
    pkt_n = BleConstants.FAD3_DEFAULT_MAX_N
    try:
        for _ in range(3):
            source.start_stream()
            packets = MockEmgSource(tick_unit="us", stream_id=source.active_stream_id)
            transport.push_fad3_packet(packets.build_next_fad3_packet(pkt_n))
            batch = source.read_batch(0)
            assert batch is not None and batch.sample_count == pkt_n
            source.stop_stream()
            assert source.is_connected and not source.is_streaming
            assert transport.fad3_subscribed
            # A misbehaving/late device still must not grow the idle queue or next session.
            for _ in range(100):
                transport.push_fad3_packet(packets.build_next_fad3_packet(pkt_n))
            assert source.notification_accounting()["pending"] == 0
        assert transport.subscriptions == 1 and transport.unsubscriptions == 0
        assert source.notification_accounting()["inactive"] == 300
        assert source.diagnostics.valid_samples == 3 * pkt_n
        source.start_stream()
        transport.simulate_unexpected_disconnect()
        source.read_batch(0)
        assert transport.subscriptions == 2
        assert source.link_diagnostics.reconnect_success_count == 1
    finally:
        source.disconnect()


@pytest.mark.parametrize("case", ["timeout", "rejected", "wrong_rate"])
def test_missing_rejected_or_wrong_rate_config_ack_never_starts_sampling(case):
    transport = SimulatedBleGattTransport()
    source, _ = make_source(transport)
    if case == "timeout":
        transport.drop_next_fad2_acks = 10
    elif case == "rejected":
        transport.reject_opcodes[V5Opcode.SET_CONFIG] = V5ErrCode.INVALID_PARAM
    else:
        transport.override_set_config_rate_code = 1  # 500 Hz instead of configured 1000 Hz
    try:
        with pytest.raises((RuntimeError, BleCommandRejected)):
            source.start_stream()
        assert not source.is_streaming
        assert V5Opcode.START_STREAM not in transport.written_opcodes
    finally:
        source.disconnect()


def test_serialised_v5_control_transactions_ignore_mismatched_txn_replies():
    clock = VirtualClock()
    transport = SimulatedBleGattTransport()
    original_write = transport.write_fad1

    def write_with_stray_reply(payload, **kwargs):
        _, req = decode_ctrl_req(payload)
        assert req is not None
        # Inject an unrelated txn_id error before the real response; must be ignored.
        if transport._fad2_cb is not None:
            stray_tid = (req.txn_id + 99) & 0xFFFF or 1
            transport._fad2_cb(
                encode_error_resp(
                    V5ErrorResponse(stray_tid, int(req.opcode), V5ErrCode.BAD_FORMAT, 0)
                )
            )
        original_write(payload, **kwargs)

    transport.write_fad1 = write_with_stray_reply
    source = BleakEmgSource(
        transport=transport,
        source_kind="mock",
        clock_fn=clock.now,
        sleep_fn=clock.sleep,
        ble_config=BleDeviceConfig(handshake_timeout_ms=100, command_timeout_ms=100),
    )
    try:
        source.connect()
        source.start_stream()
        assert source.is_streaming
        source.stop_stream()
        assert not source.is_streaming and source.is_connected
    finally:
        source.disconnect()


def test_failed_subscribe_aborts_start_preserves_type_and_releases_link(tmp_path):
    evidence = EvidenceRun(tmp_path, "mock", {})
    transport = SimulatedBleGattTransport()
    packets = MockEmgSource(tick_unit="us", stream_id=1)

    def fail_subscribe(callback):
        # Bleak installs a callback before StartNotify replies; late/stray packets can arrive.
        SimulatedBleGattTransport.subscribe_fad3(transport, callback)
        for _ in range(4):
            transport.push_fad3_packet(packets.build_next_fad3_packet(BleConstants.FAD3_DEFAULT_MAX_N))
        raise TimeoutError("StartNotify timed out")

    transport.subscribe_fad3 = fail_subscribe
    runner = LinkAcceptance(
        LinkOptions(device_id="AA:BB:CC:DD:EE:01", tick_unit="us"),
        evidence,
        transport=transport,
    )
    with pytest.raises(AcceptanceFailure, match="FAD3.*TimeoutError") as error:
        runner.run()
    assert error.value.outcome == "stream_start_failed"
    assert V5Opcode.START_STREAM not in transport.written_opcodes
    assert evidence.report["link_final"]["notifications"]["pending"] == 0
    assert evidence.report["cleanup"]["ble"]["disconnected"]
    raw = (evidence.path / "fad3-packets.bin").read_bytes()
    assert raw[:8] == b"EMGFAD3\x01"
    if evidence.report["raw_fad3_capture"]["packet_count"] > 0:
        assert struct.unpack_from("<QI", raw, 8)[1] == v5_fad3_packet_len(
            BleConstants.FAD3_DEFAULT_MAX_N
        )


def test_phase2_failure_during_reconnect_does_not_disable_later_auto_reconnect():
    class FailOnce(SimulatedBleGattTransport):
        subscriptions = 0

        def subscribe_fad3(self, callback):
            self.subscriptions += 1
            super().subscribe_fad3(callback)
            if self.subscriptions == 2:
                raise TimeoutError()

    transport = FailOnce()
    source, _ = make_source(transport)
    try:
        source.start_stream()
        transport.simulate_unexpected_disconnect()
        source.read_batch(0)
        assert source.is_streaming and source.is_connected
        assert source.link_diagnostics.reconnect_failure_count == 1
        assert not source._manual_disconnect
        transport.simulate_unexpected_disconnect()
        source.read_batch(0)
        assert source.link_diagnostics.unexpected_disconnect_count == 2
        assert source.link_diagnostics.reconnect_success_count == 2
    finally:
        source.disconnect()


def test_unacknowledged_stop_keeps_link_without_claiming_device_acknowledgement():
    transport = SimulatedBleGattTransport()
    source, _ = make_source(transport)
    source.start_stream()
    transport.auto_ack_fad2 = False
    try:
        source.stop_stream()
        assert not source.is_streaming and source.is_connected
        assert transport.is_connected()
        assert source.link_diagnostics.stop_ack_count == 0
        assert source.link_diagnostics.stop_response_status == "timeout"
    finally:
        source.disconnect()


def test_disconnect_during_clock_probe_enters_recovery_instead_of_breaking_source():
    transport = SimulatedBleGattTransport()
    source, _ = make_source(transport)
    original_write = transport.write_fad1

    def write(payload, **kwargs):
        if len(payload) >= 2 and payload[1] == int(V5Opcode.CLOCK_PROBE):
            transport.auto_ack_fad2 = False
            original_write(payload, **kwargs)
            transport.simulate_unexpected_disconnect()
            transport.auto_ack_fad2 = True
        else:
            original_write(payload, **kwargs)

    transport.write_fad1 = write
    try:
        source.start_stream()
        with pytest.raises((ConnectionError, TimeoutError)):
            source.send_clock_probe()
        source.read_batch(0)
        assert source.link_diagnostics.unexpected_disconnect_count == 1
        assert source.link_diagnostics.reconnect_success_count == 1
        assert source.is_streaming and source.is_connected
    finally:
        source.disconnect()
