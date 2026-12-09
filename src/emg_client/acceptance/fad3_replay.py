"""Read-only replay of EMGFAD3 v1 captures through the production parser/reorderer."""
from __future__ import annotations

import struct
from dataclasses import asdict
from pathlib import Path

from emg_client.config.models import EmgConfig
from emg_client.emg.parser import EmgPacketParser
from emg_client.emg.reorder import EmgReorderBuffer


def replay_fad3_capture(path: Path, config: EmgConfig, *,
                        epoch_start_packets: tuple[int, ...] = ()) -> dict:
    """Replay incrementally; explicit zero-based packet indices mark source restarts.

    The original capture contains host timestamps and bytes, but no source epoch
    markers. Never infer reconnects from regressing ticks or mixed protocol bytes.
    0x04 long-silence boundaries are still detected by the production reorderer.
    """
    config.validate()
    if any(type(i) is not int or i <= 0 for i in epoch_start_packets):
        raise ValueError("Epoch starts must be positive zero-based packet indices")
    boundaries = set(epoch_start_packets)
    parser = EmgPacketParser(source_kind="ble", device_id="AA:BB:CC:DD:EE:01",
                             sample_rate_hz=config.sample_rate_hz, tick_unit=config.tick_unit)
    reorder = EmgReorderBuffer(config)
    packets = rows = 0
    first_s = last_s = None
    last_epoch = last_tick = None

    def consume(batches):
        nonlocal rows, first_s, last_s, last_epoch, last_tick
        for batch in batches:
            if (last_s is not None and batch.t_stream_s[0] < last_s) or (
                last_epoch == batch.clock_epoch_id and int(batch.tick_raw[0]) < last_tick
            ):
                raise ValueError("Replay produced a regressing output timeline")
            first_s = float(batch.t_stream_s[0]) if first_s is None else first_s
            last_s = float(batch.t_stream_s[-1])
            last_epoch, last_tick = batch.clock_epoch_id, int(batch.tick_raw[-1])
            rows += batch.sample_count

    with Path(path).open("rb") as stream:
        if stream.read(8) != b"EMGFAD3\x01":
            raise ValueError("Unsupported FAD3 capture header")
        previous_host = -1
        while header := stream.read(12):
            if len(header) != 12:
                raise ValueError("Truncated FAD3 capture record header")
            host, size = struct.unpack("<QI", header)
            # Notifications are bounded; reject corrupt lengths before allocation.
            if size > 65535 or host < previous_host or host >= 1 << 63:
                raise ValueError("Invalid FAD3 capture length or host timestamp")
            payload = stream.read(size)
            if len(payload) != size:
                raise ValueError("Truncated FAD3 capture payload")
            if packets in boundaries:
                parser.begin_clock_epoch("recorded_source_restart")
                boundaries.remove(packets)
            previous_host = host
            packets += 1
            batch = parser.parse_packet_to_batch(payload, host)
            if batch is not None:
                consume(reorder.push(batch, host).batches)
            else:
                consume(reorder.pop_due(host))
    if boundaries:
        raise ValueError("Epoch start lies beyond the captured packets")
    consume(reorder.flush_all())
    return {"packets": packets, "rows": rows, "first_stream_s": first_s,
            "last_stream_s": last_s, "source_epoch_starts": list(epoch_start_packets),
            "epoch_provenance": "explicit_indices" if epoch_start_packets else
            "capture_has_no_source_epoch_markers",
            "wire_protocol": reorder.diagnostics_snapshot()["wire_protocol"],
            "parser_quality": asdict(parser.diagnostics),
            "reorder_quality": reorder.diagnostics_snapshot()}
