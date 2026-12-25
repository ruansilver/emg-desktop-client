"""Read-only checks for the 1.1.0 dual-stream bundle contract."""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from itertools import pairwise
from zipfile import ZipFile

from emg_client.config.models import EmgConfig
from emg_client.emg.contracts import BleConstants
from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
    BIT_RATE_DEGRADED,
    ResamplingQualityAccumulator,
    iter_rle_status,
)
from emg_client.storage.bundle_writer import (
    EMG_CSV_COLUMNS,
    EMG_INTERVALS_FILENAME,
    EMG_SLOT_GAP_COLUMNS,
    EMG_SLOT_GAP_REASONS,
    EMG_SLOT_GAPS_FILENAME,
    EMG_STATUS_FILENAME,
    EMG_TIMING_COLUMNS,
)
from emg_client.storage.final_alignment import ANCHOR_COLUMNS
from emg_client.storage.quality_intervals import QUALITY_INTERVAL_COLUMNS

_WAVE_TOLERANCE_S = 1.1e-6
_FLAG_INTERVAL_BITS = {
    "filter_warmup": int(BIT_FILTER_WARMUP),
    "rate_degraded": int(BIT_RATE_DEGRADED),
}
type _FlagSpans = dict[tuple[int, str], list[tuple[int, int]]]


def has_dual_stream_contract(manifest: dict, quality: dict, files: set[str]) -> bool:
    return bool(
        {"hardware_sample_rate_hz", "time_grid_semantics", "resampling"} & manifest.keys()
        or quality.get("resampling_quality")
        or {EMG_STATUS_FILENAME, EMG_INTERVALS_FILENAME} & files
    )


@dataclass
class _Epoch:
    start_row: int
    first_s: float
    last_s: float
    coarse_ticks: bool = False
    first_slot: int | None = None
    last_slot: int | None = None
    is_v5: bool = False


@contextmanager
def _csv_rows(bundle: ZipFile, name: str, columns: tuple[str, ...]) -> Iterator:
    with io.TextIOWrapper(bundle.open(name), encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != columns:
            raise ValueError(f"Unexpected {name} header")
        yield reader


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _manifest_rates(manifest: dict, audit: dict, descriptors: dict, counts: dict,
                    expected_emg: EmgConfig | None) -> tuple[int, int, bool]:
    raw = manifest["hardware_sample_rate_hz"]
    output = manifest["sample_rate_hz"]
    params = manifest["resampling"]
    enabled = params["enabled"]
    _check(type(raw) is int and raw > 0 and type(output) is int and output > 0
           and type(enabled) is bool, "Expected positive integer rates and boolean enabled")
    if expected_emg is not None:
        expected_rates = (
            expected_emg.sample_rate_hz, expected_emg.effective_sample_rate_hz,
            expected_emg.resampler.enabled,
        )
        _check((raw, output, enabled) == expected_rates,
               f"Bundle rates/mode {(raw, output, enabled)} differ from product settings "
               f"{expected_rates}")
    for name, rate in (("emg.csv", output), ("emg_raw.csv", raw)):
        file = descriptors[name]
        _check(file["sample_rate_hz"] == rate and file["rows"] == counts[name],
               f"{name} manifest rate or row count disagrees")
    semantics = "piecewise_uniform_across_clock_epochs" if enabled else "raw_arrival_timestamps"
    _check(manifest["time_grid_semantics"] == semantics
           and output == (params["target_sample_rate_hz"] if enabled else raw)
           and audit["hardware_sample_rate_hz"] == raw and audit["target_sample_rate_hz"] == output
           and audit["resampling"] == params, "Manifest and audit rates or grid semantics disagree")
    _check(audit["sample_status_source"] in ("legacy_default_zero", "standardized")
           and (expected_emg is None or audit["sample_status_source"] == "standardized"),
           "Unexpected sample status provenance")
    if not enabled:
        _check(counts["emg.csv"] == counts["emg_raw.csv"], "Passthrough row counts disagree")
    return raw, output, enabled


def _raw_timing(bundle: ZipFile, descriptor: dict, quality: dict,
                counts: dict, expected_emg: EmgConfig | None) -> dict[int, _Epoch]:
    epochs: dict[int, _Epoch] = {}
    previous = None
    audit_unit = quality.get("emg_quality_metrics", {}).get("tick_unit")
    compact = (BleConstants.WIRE_PROTOCOL_V5,)
    protocol = quality.get("wire_protocol")
    expected_unit = ("us" if protocol in compact else
                     expected_emg.tick_unit if expected_emg is not None else audit_unit)
    _check(audit_unit is None or audit_unit == expected_unit, "Tick unit differs from settings")
    epoch_audit = {item["epoch_id"]: item for item in
                   quality.get("reorder_quality", {}).get("clock_epochs", [])}
    legacy_status = quality["resampling_quality"]["sample_status_source"] == "legacy_default_zero"
    with (
        _csv_rows(bundle, "emg_raw.csv", EMG_CSV_COLUMNS) as wave,
        _csv_rows(bundle, "emg_timing.csv", EMG_TIMING_COLUMNS) as timing,
    ):
        for index, (raw, row) in enumerate(zip(wave, timing, strict=True)):
            seq, slot, host, epoch, device_us, stream_s, sample_flags = row
            seq, slot, host, epoch, device_us, sample_flags = map(
                int, (seq, slot, host, epoch, device_us, sample_flags)
            )
            seconds = float(stream_s)
            _check(len(raw) == len(EMG_CSV_COLUMNS)
                   and min(seq, slot, host, epoch, device_us, sample_flags) >= 0
                   and device_us < 1 << 64 and sample_flags <= 0xFF
                   and math.isfinite(seconds)
                   and math.isclose(seconds, float(raw[0]), rel_tol=0, abs_tol=5.1e-7)
                   and all(math.isfinite(float(value)) for value in raw[1:]),
                   f"Raw waveform/timing mismatch at row {index}")
            epoch_protocol = epoch_audit.get(epoch, {}).get("wire_protocol", protocol)
            is_v5 = epoch_protocol in compact
            if previous is not None:
                last_seq, last_host, last_epoch, last_s, last_tick = previous
                sequence_valid = seq > last_seq if legacy_status else seq == last_seq + 1
                _check(sequence_valid and epoch >= last_epoch
                       and seconds >= last_s, f"Invalid raw timing sequence at row {index}")
                if epoch == last_epoch and is_v5:
                    _check(device_us > last_tick, f"Nonmonotonic unwrapped tick at row {index}")
            if epoch not in epochs:
                epochs[epoch] = _Epoch(
                    index, seconds, seconds, False,
                    first_slot=slot, last_slot=slot, is_v5=is_v5,
                )
            else:
                if is_v5:
                    assert epochs[epoch].last_slot is not None
                    _check(slot > epochs[epoch].last_slot, f"Nonmonotonic slot at row {index}")
                epochs[epoch].last_s = seconds
                epochs[epoch].last_slot = slot
            previous = seq, host, epoch, seconds, device_us
    _check(descriptor["rows"] == counts["emg_raw.csv"] == counts["emg_timing.csv"],
           "Raw timing row count disagrees with waveform or manifest")
    return epochs


def _record_flag_span(spans: _FlagSpans, epoch: int, kind: str, start: int, stop: int) -> None:
    ranges = spans.setdefault((epoch, kind), [])
    _check(start < stop and (not ranges or start >= ranges[-1][1]),
           f"Invalid or overlapping {kind} interval at standardized row {start}")
    if ranges and start == ranges[-1][1]:
        ranges[-1] = (ranges[-1][0], stop)
    else:
        ranges.append((start, stop))


def _standardized(bundle: ZipFile, descriptor: dict, audit: dict, counts: dict,
                  rate: int, enabled: bool) -> tuple[dict[int, _Epoch], _FlagSpans]:
    epochs: dict[int, _Epoch] = {}
    flag_spans: _FlagSpans = {}
    accumulator = ResamplingQualityAccumulator()
    run_count = 0
    last_epoch = last_s = None
    legacy_status = audit["sample_status_source"] == "legacy_default_zero"
    period = 1 / rate
    total = counts["emg.csv"]
    timing = nullcontext() if enabled else _csv_rows(bundle, "emg_timing.csv", EMG_TIMING_COLUMNS)
    with (
        _csv_rows(bundle, "emg.csv", EMG_CSV_COLUMNS) as wave,
        timing as raw_timing,
        io.TextIOWrapper(bundle.open(EMG_STATUS_FILENAME), encoding="utf-8", newline="") as side,
    ):
        for start, count, mask, epoch in iter_rle_status(side, total):
            run_count += 1
            accumulator.observe_run(mask, count)
            if enabled:
                for kind, bit in _FLAG_INTERVAL_BITS.items():
                    if mask & bit:
                        _record_flag_span(flag_spans, epoch, kind, start, start + count)
            new_epoch = epoch != last_epoch
            epoch_break = last_epoch is not None and new_epoch
            _check(not epoch_break or epoch > last_epoch, f"Epoch regressed at row {start}")
            has_marker = bool(mask & int(BIT_AFTER_EPOCH_BREAK))
            marker_valid = has_marker == epoch_break and (not epoch_break or count == 1)
            _check(mask == 0 if legacy_status else marker_valid,
                   f"Incorrect epoch marker at row {start}")
            for index in range(start, start + count):
                row = next(wave, ())
                _check(len(row) == len(EMG_CSV_COLUMNS), f"Invalid waveform row {index}")
                stamp = float(row[0])
                channels = list(map(float, row[1:]))
                _check(all(map(math.isfinite, channels)), f"Nonfinite waveform at row {index}")
                _check(math.isfinite(stamp) and (last_s is None or stamp >= last_s),
                       f"Standardized timestamp regressed at row {index}")
                if new_epoch and index == start:
                    epochs[epoch] = _Epoch(index, stamp, stamp)
                if enabled:
                    segment = epochs[epoch]
                    expected = segment.first_s + (index - segment.start_row) * period
                    _check(math.isclose(stamp, expected, rel_tol=0, abs_tol=_WAVE_TOLERANCE_S),
                           f"Standardized grid mismatch at row {index}")
                if raw_timing is not None:
                    raw_row = next(raw_timing)
                    _check(epoch == int(raw_row[3])
                           and abs(stamp - float(raw_row[5])) <= 5.1e-7,
                           f"Passthrough timestamp or epoch differs from raw at row {index}")
                if mask & int(BIT_DROPOUT_FILL):
                    _check(enabled and not any(channels),
                           f"Dropout waveform row {index} is not zero-filled")
                epochs[epoch].last_s = stamp
                last_s = stamp
            last_epoch = epoch
        _check(next(wave, None) is None, "Standardized waveform exceeds the RLE sidecar")
    counts[EMG_STATUS_FILENAME] = run_count
    _check(descriptor["encoding"] == "rle_uint8_v1"
           and descriptor["status_bitmask_version"] == "1.1.0"
           and descriptor["rows"] == run_count and descriptor["decoded_samples"] == total,
           "RLE manifest descriptor disagrees with the sidecar")
    status = accumulator.snapshot()
    _check(all(status[key] == audit[key] for key in (
        "sample_status_counts", "sample_status_ratios", "standardized_samples_written",
    )) and audit["raw_samples_received"] == counts["emg_raw.csv"],
           "RLE status counts/ratios or stream totals disagree with quality.json")
    _check(audit["resampling_epochs"] == [
        {"clock_epoch": epoch, "start_row": span.start_row, "origin_s": span.first_s}
        for epoch, span in epochs.items()
    ], "Standardized epoch boundaries disagree with quality.json")
    return epochs, flag_spans


def _grid_interval_rows(
    start: float, end: float, span: _Epoch, period: float,
    next_start_s: float | None, expected: list[tuple[int, int]],
) -> tuple[int, int]:
    first = span.start_row + round((start - span.first_s) / period)
    stop = span.start_row + round((end - span.first_s) / period)
    last = span.start_row + round((span.last_s - span.first_s) / period)
    _check(abs(start - (span.first_s + (first - span.start_row) * period)) <= _WAVE_TOLERANCE_S,
           "Quality interval starts off the standardized grid")
    # The writer clips an active range at the next epoch if it starts within the last sample period.
    if (next_start_s is not None and expected and expected[-1][1] == last + 1
            and span.last_s <= end <= span.last_s + period
            and abs(end - next_start_s) <= _WAVE_TOLERANCE_S):
        return first, last + 1
    _check(abs(end - (span.first_s + (stop - span.start_row) * period)) <= _WAVE_TOLERANCE_S,
           "Quality interval ends off the standardized grid")
    return first, stop


def _intervals(bundle: ZipFile, descriptor: dict, audit: dict, counts: dict, rates: tuple,
               raw: dict[int, _Epoch], standard: dict[int, _Epoch],
               flag_spans: _FlagSpans) -> None:
    raw_rate, output, enabled = rates
    period = 1 / output
    raw_period = 1 / raw_rate
    divisor = math.gcd(output, raw_rate)
    up = output // divisor
    down = raw_rate // divisor

    # For legacy millisecond ticks the grid engine can expand coincident end ticks.
    def raw_tolerance(epoch: int) -> float:
        return _WAVE_TOLERANCE_S + (0.001 if enabled and raw[epoch].coarse_ticks else 0)

    def nominal_raw_last_s(epoch: int) -> float:
        original = raw[epoch]
        assert original.first_slot is not None and original.last_slot is not None
        return original.first_s + (original.last_slot - original.first_slot) / raw_rate

    _check(raw.keys() == standard.keys(), "Raw and standardized clock epochs disagree")
    for epoch, span in standard.items():
        original = raw[epoch]
        if enabled and original.is_v5:
            assert original.first_slot is not None and original.last_slot is not None
            slot_span = original.last_slot - original.first_slot
            expected_last_k = (slot_span * up) // down
            expected_std_last_s = original.first_s + expected_last_k / output
            _check(
                abs(span.first_s - original.first_s) <= _WAVE_TOLERANCE_S
                and abs(span.last_s - expected_std_last_s) <= _WAVE_TOLERANCE_S,
                f"Standardized span disagrees with raw clock epoch {epoch}",
            )
            _check(
                abs(original.last_s - nominal_raw_last_s(epoch)) <= raw_period + _WAVE_TOLERANCE_S,
                f"Raw CH0 endpoint jitter exceeds one hardware period for clock epoch {epoch}",
            )
        else:
            _check(abs(span.first_s - original.first_s) <= _WAVE_TOLERANCE_S
                   and span.last_s <= original.last_s + raw_tolerance(epoch)
                   and original.last_s - span.last_s <= period + _WAVE_TOLERANCE_S,
                   f"Standardized span disagrees with raw clock epoch {epoch}")
    legacy_status = audit["sample_status_source"] == "legacy_default_zero"
    transitions = iter(()) if legacy_status else pairwise(raw)
    next_epoch_start = {
        current: standard[following].first_s for current, following in pairwise(standard)
    }
    observed: Counter[str] = Counter()
    interval_spans: _FlagSpans = {}
    dropout_duration_s = 0.0
    with _csv_rows(bundle, EMG_INTERVALS_FILENAME, QUALITY_INTERVAL_COLUMNS) as rows:
        for i, (lo, hi, duration_ms, kind, _, _, fill, epoch, _) in enumerate(rows, start=1):
            start, end, duration = float(lo), float(hi), float(duration_ms)
            epoch = int(epoch)
            _check(math.isfinite(start) and math.isfinite(end) and start <= end
                   and math.isclose((end - start) * 1000, duration, rel_tol=0, abs_tol=2e-6),
                   f"Invalid interval endpoints/duration at row {i}")
            observed[kind] += 1
            if kind == "epoch_break":
                boundary = next(transitions, None)
                _check(boundary is not None and boundary[1] == epoch and fill == "none"
                       and abs(start - raw[boundary[0]].last_s) <= raw_tolerance(boundary[0])
                       and abs(end - raw[epoch].first_s) <= _WAVE_TOLERANCE_S,
                       f"Epoch interval does not match raw timing at row {i}")
            elif kind == "dropout_gap":
                dropout_duration_s += end - start
                span = raw[epoch]
                raw_end_limit = (
                    max(span.last_s, nominal_raw_last_s(epoch))
                    if enabled and span.is_v5
                    else span.last_s
                ) + raw_tolerance(epoch)
                _check(start < end and fill == ("zero_fill" if enabled else "none")
                       and span.first_s <= start and end <= raw_end_limit,
                       f"Dropout interval is outside its raw epoch at row {i}")
            elif kind in {
                "rail_saturation",
                "scan_timing_anomaly",
                "slot_value_conflict",
                "disconnect_gap",
            }:
                _check(fill == "none", f"Raw anomaly interval has unexpected fill at row {i}")
            else:
                span = standard[epoch]
                _check(kind in {"rate_degraded", "filter_warmup", "filter_hot_reload"}
                       and fill == "none"
                       and span.first_s <= start <= span.last_s
                       and end <= span.last_s + period + _WAVE_TOLERANCE_S,
                       f"Quality interval is outside its standardized epoch at row {i}")
                if kind == "filter_hot_reload":
                    _check(start == end, f"Filter update must be a point at row {i}")
                    if enabled:
                        _grid_interval_rows(start, end, span, period, None, [])
                elif enabled:
                    first, stop = _grid_interval_rows(
                        start, end, span, period, next_epoch_start.get(epoch),
                        flag_spans.get((epoch, kind), []),
                    )
                    _record_flag_span(interval_spans, epoch, kind, first, stop)
    _check(interval_spans == flag_spans, "Warmup or low-rate intervals disagree with RLE positions")
    counts[EMG_INTERVALS_FILENAME] = observed.total()
    _check(next(transitions, None) is None and descriptor["rows"] == observed.total()
           and audit["clock_epoch_breaks"] == observed["epoch_break"]
           and audit["dropout_interval_count"] == observed["dropout_gap"],
           "Interval row counts or epoch/dropout totals disagree")
    if "dropout_total_duration_s" in audit:
        _check(math.isclose(dropout_duration_s, audit["dropout_total_duration_s"],
                            rel_tol=0, abs_tol=1.1e-9 * max(1, observed["dropout_gap"])),
               "Dropout duration disagrees with quality.json")


def _slot_gaps(bundle: ZipFile, descriptors: dict) -> None:
    if EMG_SLOT_GAPS_FILENAME not in descriptors:
        return
    descriptor = descriptors[EMG_SLOT_GAPS_FILENAME]
    row_count = 0
    with _csv_rows(bundle, EMG_SLOT_GAPS_FILENAME, EMG_SLOT_GAP_COLUMNS) as rows:
        for i, row in enumerate(rows, start=1):
            epoch_s, stream_s, start_s_slot, end_s_slot, gap_s, t0_s, t1_s, reason = row
            epoch, stream_id, start_slot, end_slot, gap_slots = map(
                int, (epoch_s, stream_s, start_s_slot, end_s_slot, gap_s)
            )
            t0, t1 = float(t0_s), float(t1_s)
            _check(
                epoch >= 0 and stream_id >= 0 and 0 <= start_slot < end_slot
                and gap_slots == end_slot - start_slot
                and math.isfinite(t0) and math.isfinite(t1) and t0 <= t1
                and reason in EMG_SLOT_GAP_REASONS,
                f"Invalid {EMG_SLOT_GAPS_FILENAME} row at line {i}",
            )
            row_count += 1
    _check(descriptor["rows"] == row_count, "Slot gap row count disagrees with manifest")


def _alignment_anchors(bundle: ZipFile, descriptors: dict, quality: dict) -> None:
    audit = quality["cross_stream_alignment"]
    if audit.get("method") == "bypassed_emg_only":
        return
    _check(audit["valid"] is True and audit["anchor_regressions"] == 0,
           "Invalid final alignment or regressing frontier anchors")
    previous = None
    last_seq = None
    count = 0
    fad3_count = 0
    with (_csv_rows(bundle, "alignment_anchors.csv", ANCHOR_COLUMNS) as rows,
          _csv_rows(bundle, "emg_timing.csv", EMG_TIMING_COLUMNS) as timing):
        raw = next(timing, None)
        for kind, host, _dev_us, _rtt_us, stamp, seq in rows:
            host, stamp = int(host), float(stamp)
            _check(kind in ("fad3_last_env", "clock_probe"), f"Unknown anchor kind: {kind}")
            _check(host >= 0 and math.isfinite(stamp), "Alignment anchor is nonfinite")
            if kind == "fad3_last_env":
                _check(previous is None or (host > previous[0] and stamp >= previous[1]),
                       "Frontier alignment anchor regressed or is nonfinite")
                if seq:
                    seq_int = int(seq)
                    _check(seq_int >= 0 and (last_seq is None or seq_int > last_seq),
                           "Frontier anchor sequence regressed")
                    while raw is not None and int(raw[0]) < seq_int:
                        raw = next(timing, None)
                    _check(raw is not None and int(raw[0]) == seq_int and int(raw[2]) == host
                           and math.isclose(float(raw[5]), stamp, rel_tol=0, abs_tol=1.1e-9),
                           "Frontier anchor does not match its raw timing row")
                    last_seq = seq_int
                previous = host, stamp
                fad3_count += 1
            count += 1
    _check(count == descriptors["alignment_anchors.csv"]["rows"]
           == audit["sidecar_rows"]["alignment_anchors.csv"]
           and fad3_count == audit["anchors"], "Anchor row counts disagree")


def _reorder_audit(manifest: dict, quality: dict, counts: dict,
                   expected_emg: EmgConfig | None) -> None:
    audit = quality.get("reorder_quality")
    # Pre-1.1.3 bundles have neither declaration; retain their existing contract.
    if not audit and "reorder_window_seconds" not in manifest and "reorder_mode" not in manifest:
        return
    _check(isinstance(audit, dict), "Missing reorder quality audit")
    window = audit["reorder_window_seconds"]
    mode = audit["reorder_mode"]
    _check(type(window) in (int, float) and math.isfinite(window) and 0 <= window <= 5
           and mode in ("active", "zero_delay_dedup", "bypassed_coarse_ms_high_rate")
           and manifest["reorder_window_seconds"] == window and manifest["reorder_mode"] == mode,
           "Reorder manifest and quality configuration disagree")
    if expected_emg is not None:
        if manifest.get("wire_protocol") == BleConstants.WIRE_PROTOCOL_V5:
            expected_emg = replace(expected_emg, tick_unit="us")
        _check(window == expected_emg.reorder_window_seconds and mode == expected_emg.reorder_mode,
               "Reorder configuration differs from settings")
    _check(audit["pending_samples"] == 0
           and audit["emitted_samples"] == audit["unique_samples_accepted"]
           == counts["emg_raw.csv"],
           "Reorder pool was not drained or raw row totals disagree")
    protocol = manifest.get("wire_protocol")
    if protocol is not None:
        _check(protocol == BleConstants.WIRE_PROTOCOL_V5, "Unknown wire protocol")
        _check(protocol == quality.get("wire_protocol") == audit.get("wire_protocol"),
               "Wire protocol declarations disagree")
        _check(manifest.get("effective_tick_unit") == quality.get("effective_tick_unit")
               == audit.get("effective_tick_unit"), "Effective tick unit declarations disagree")
        packet = quality.get("packet_seq_quality")
        _check(isinstance(packet, dict) and packet == audit.get("packet_seq_quality"),
               "Packet sequence audits disagree")
        supported = protocol == BleConstants.WIRE_PROTOCOL_V5
        _check(packet.get("supported") is supported, "Packet sequence applicability disagrees")
        missing = packet.get("confirmed_missing_packets")
        if not supported or not packet.get("tracking_complete"):
            _check(missing is None, "Unsupported/incomplete packet audit claims exact loss")
        else:
            _check(type(missing) is int and missing >= 0, "Invalid confirmed packet loss")


def inspect_dual_stream(bundle: ZipFile, manifest: dict, quality: dict, counts: dict,
                        expected_emg: EmgConfig | None) -> tuple[dict, dict]:
    checks = dict.fromkeys(("dual_stream_rates", "raw_timing_aligned",
                           "standardized_status_grid", "quality_intervals_aligned",
                           "frontier_alignment_valid", "reorder_audit_valid"), False)
    errors: dict[str, str] = {}
    stage = "dual_stream_rates"
    try:
        descriptors = {item["path"]: item for item in manifest["files"]}
        audit = quality["resampling_quality"]
        rates = _manifest_rates(manifest, audit, descriptors, counts, expected_emg)
        checks[stage] = True
        stage = "raw_timing_aligned"
        raw = _raw_timing(
            bundle, descriptors["emg_timing.csv"], quality, counts, expected_emg,
        )
        checks[stage] = True
        stage = "standardized_status_grid"
        standard, flag_spans = _standardized(
            bundle, descriptors[EMG_STATUS_FILENAME], audit, counts, rates[1], rates[2],
        )
        checks[stage] = True
        stage = "quality_intervals_aligned"
        _intervals(bundle, descriptors[EMG_INTERVALS_FILENAME], audit, counts,
                   rates, raw, standard, flag_spans)
        _slot_gaps(bundle, descriptors)
        checks[stage] = True
        stage = "frontier_alignment_valid"
        _alignment_anchors(bundle, descriptors, quality)
        checks[stage] = True
        stage = "reorder_audit_valid"
        _reorder_audit(manifest, quality, counts, expected_emg)
        checks[stage] = True
    except (KeyError, TypeError, ValueError, csv.Error) as exc:
        errors[stage] = str(exc)
    return checks, errors
