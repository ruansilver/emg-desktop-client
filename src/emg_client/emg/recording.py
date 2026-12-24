"""Session-local raw arrival audit, anomaly detection, and standardized EMG recording stream."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from emg_client.config.models import EmgConfig
from emg_client.emg.contracts import (
    RHS2116_LSB_UV,
    BleConstants,
    EmgBatch,
    EmgResampledBatch,
    EmgStandardizedBatch,
    RawQualityInterval,
    SlotGapInterval,
    V5Fad3Flags,
)
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.quality_status import ResamplingQualityAccumulator
from emg_client.emg.rate_audit import DeviceWindowRates
from emg_client.emg.resampler import GridPolyphaseResampler, SlidingRateMonitor

_CHANNELS = BleConstants.EMG_CHANNEL_COUNT
_ADC_MIN = 0
_ADC_MAX = 65535
_TIMING_FLAG_MASK = np.uint8(V5Fad3Flags.TIMING_ANOMALY)


class RawAnomalyDetector:
    """Detect rail_saturation and scan_timing_anomaly without modifying or dropping raw samples.

    Preserves 7-bit status_mask compatibility by emitting audit intervals into
    `emg_quality_intervals.csv` and scalar counters into `quality.json` (05 §4.2).
    """

    def __init__(
        self,
        hardware_sample_rate_hz: int,
        *,
        all_channel_min_slots: int = 2,
        single_channel_rail_ms: float = 50.0,
        timing_deviation_ratio: float = 0.25,
    ) -> None:
        if hardware_sample_rate_hz <= 0:
            raise ValueError("hardware_sample_rate_hz must be positive")
        if all_channel_min_slots < 1:
            raise ValueError("all_channel_min_slots must be >= 1")
        if not math.isfinite(single_channel_rail_ms) or single_channel_rail_ms <= 0.0:
            raise ValueError("single_channel_rail_ms must be finite and > 0")
        if not math.isfinite(timing_deviation_ratio) or timing_deviation_ratio <= 0.0:
            raise ValueError("timing_deviation_ratio must be finite and > 0")

        self.hardware_sample_rate_hz = int(hardware_sample_rate_hz)
        self._period_s = 1.0 / self.hardware_sample_rate_hz
        self._period_us = 1_000_000.0 / self.hardware_sample_rate_hz
        self._all_ch_min_slots = int(all_channel_min_slots)
        # "exceeds threshold (> 50 ms)": e.g. at 1000 Hz, > 50 ms means >= 51 contiguous samples.
        self._single_ch_min_slots = (
            int(math.floor(single_channel_rail_ms * self.hardware_sample_rate_hz / 1000.0 + 1e-12))
            + 1
        )
        self._timing_dev_us = timing_deviation_ratio * self._period_us
        self._timing_dev_s = timing_deviation_ratio * self._period_s
        self.reset()

    def reset(self) -> None:
        self.adc_rail_hit_samples: int = 0
        self.all_channel_rail_runs: int = 0
        self.single_channel_rail_runs: int = 0
        self.scan_timing_anomaly_samples: int = 0
        self.scan_timing_anomaly_intervals: int = 0
        self._intervals: list[RawQualityInterval] = []

        self._epoch: int | None = None
        self._last_slot: int | None = None
        self._last_time_s: float | None = None
        self._anchor_slot: int | None = None
        self._anchor_us: float | None = None

        # Open all-channel rail run: (start_s, last_s, count, epoch)
        self._all_rail_open: list[Any] | None = None
        # Open per-channel rail run: (start_s, last_s, count, epoch, had_non_all_channel)
        self._ch_rail_open: list[list[Any] | None] = [None] * _CHANNELS
        # Open timing anomaly run: (start_s, last_s, count, epoch, saw_flag, saw_dev)
        self._timing_open: list[Any] | None = None

    def _close_all_rail(self) -> None:
        run = self._all_rail_open
        if run is None:
            return
        self._all_rail_open = None
        start_s, last_s, count, epoch = run
        if count >= self._all_ch_min_slots:
            self.all_channel_rail_runs += 1
            self._intervals.append(
                RawQualityInterval(
                    start_s=start_s,
                    end_s=last_s + self._period_s,
                    clock_epoch=epoch,
                    interval_type="rail_saturation",
                    detail=f"all_channels;samples={count}",
                )
            )

    def _close_ch_rail(self, ch: int) -> None:
        run = self._ch_rail_open[ch]
        if run is None:
            return
        self._ch_rail_open[ch] = None
        start_s, last_s, count, epoch, had_non_all = run
        # Avoid 16x duplicate rows when the exact run is already captured as all_channels.
        if count >= self._single_ch_min_slots and (had_non_all or count < self._all_ch_min_slots):
            self.single_channel_rail_runs += 1
            self._intervals.append(
                RawQualityInterval(
                    start_s=start_s,
                    end_s=last_s + self._period_s,
                    clock_epoch=epoch,
                    interval_type="rail_saturation",
                    detail=f"ch={ch};samples={count}",
                )
            )

    def _close_all_rail_runs(self) -> None:
        self._close_all_rail()
        for ch in range(_CHANNELS):
            if self._ch_rail_open[ch] is not None:
                self._close_ch_rail(ch)

    def _close_timing_run(self) -> None:
        run = self._timing_open
        if run is None:
            return
        self._timing_open = None
        start_s, last_s, count, epoch, saw_flag, saw_dev = run
        self.scan_timing_anomaly_intervals += 1
        reasons: list[str] = []
        if saw_flag:
            reasons.append("fw_flag")
        if saw_dev:
            reasons.append("interval_deviation")
        self._intervals.append(
            RawQualityInterval(
                start_s=start_s,
                end_s=last_s + self._period_s,
                clock_epoch=epoch,
                interval_type="scan_timing_anomaly",
                detail=f"{'+'.join(reasons)};samples={count}",
            )
        )

    def flush(self) -> None:
        """Finalize any open anomaly runs at session or epoch end."""
        self._close_all_rail_runs()
        self._close_timing_run()

    def take_intervals(self) -> tuple[RawQualityInterval, ...]:
        intervals = tuple(self._intervals)
        self._intervals.clear()
        return intervals

    def _extract_rail_matrix(self, raw: EmgBatch) -> np.ndarray:
        if raw.raw_adc is not None:
            return (raw.raw_adc == _ADC_MIN) | (raw.raw_adc == _ADC_MAX)
        uv = raw.raw_uv
        finite = np.isfinite(uv)
        codes = np.where(
            finite,
            np.clip(np.rint(uv / RHS2116_LSB_UV + BleConstants.EMG_RAW_MIDPOINT), 0, 65535),
            BleConstants.EMG_RAW_MIDPOINT,
        )
        return finite & ((codes == _ADC_MIN) | (codes == _ADC_MAX))

    def _detect_timing_anomalies(
        self, raw: EmgBatch, times: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = raw.sample_count
        flag_anom = (
            (raw.frame_flags & _TIMING_FLAG_MASK) != 0
            if raw.frame_flags is not None
            else np.zeros(n, dtype=np.bool_)
        )
        dev_anom = np.zeros(n, dtype=np.bool_)

        if raw.slot_nums is not None:
            slots = raw.slot_nums.astype(np.int64, copy=False)
            dev_us = (
                raw.tick_raw.astype(np.float64, copy=False)
                if raw.tick_raw is not None
                else raw.t_device_s * 1_000_000.0
            )
            if self._anchor_slot is None or self._anchor_us is None:
                self._anchor_slot = int(slots[0])
                self._anchor_us = float(dev_us[0])
            sched_us = self._anchor_us + (slots - self._anchor_slot) * self._period_us
            err_us = dev_us - sched_us
            dev_anom = np.abs(err_us) > self._timing_dev_us
            # Gently track crystal ppm drift on clean samples so multi-hour sessions never
            # trigger false timing anomalies while single-slot jitter (> 0.25 T) is caught.
            last_err = float(err_us[-1])
            if not dev_anom[-1] and abs(last_err) <= 0.1 * self._period_us:
                self._anchor_us += 0.002 * last_err
        else:
            prev = times[0] - self._period_s if self._last_time_s is None else self._last_time_s
            dt = np.diff(times, prepend=prev)
            contiguous = dt <= 1.5 * self._period_s + 1e-12
            dev_anom = contiguous & (np.abs(dt - self._period_s) > self._timing_dev_s)

        return flag_anom, dev_anom

    def observe(self, raw: EmgBatch, *, output_epoch: int | None = None) -> None:
        """Inspect one raw EmgBatch in-place (read-only) for physical anomalies."""
        n = raw.sample_count
        if n == 0:
            return
        times = raw.t_stream_s
        assert times is not None
        epoch = raw.clock_epoch_id if output_epoch is None else int(output_epoch)

        if self._epoch is not None and epoch != self._epoch:
            self.flush()
            self._last_slot = None
            self._last_time_s = None
            self._anchor_slot = None
            self._anchor_us = None
        self._epoch = epoch

        # Compute per-sample continuity break flags (gap > 1 slot closes contiguous runs).
        if raw.slot_nums is not None:
            slots = raw.slot_nums.astype(np.int64, copy=False)
            prev_slot = int(slots[0]) - 1 if self._last_slot is None else self._last_slot
            slot_step = np.diff(slots, prepend=prev_slot)
            gap_before = slot_step != 1
        else:
            prev_t = times[0] - self._period_s if self._last_time_s is None else self._last_time_s
            dt = np.diff(times, prepend=prev_t)
            gap_before = dt > 1.5 * self._period_s + 1e-12

        # 1. ADC rail saturation detection (fast-skip when batch has zero rail hits and no open run)
        at_rail = self._extract_rail_matrix(raw)
        any_rail_row = np.any(at_rail, axis=1)
        hit_count = int(np.count_nonzero(any_rail_row))
        self.adc_rail_hit_samples += hit_count
        has_open_rail = self._all_rail_open is not None or any(
            run is not None for run in self._ch_rail_open
        )
        if hit_count > 0 or has_open_rail:
            all_rail_row = np.all(at_rail, axis=1)
            for i in range(n):
                t_i = float(times[i])
                if gap_before[i]:
                    self._close_all_rail_runs()

                is_all = bool(all_rail_row[i])
                if is_all:
                    if self._all_rail_open is None:
                        self._all_rail_open = [t_i, t_i, 1, epoch]
                    else:
                        self._all_rail_open[1] = t_i
                        self._all_rail_open[2] += 1
                elif self._all_rail_open is not None:
                    self._close_all_rail()

                if any_rail_row[i]:
                    row_hits = at_rail[i]
                    for ch in range(_CHANNELS):
                        if row_hits[ch]:
                            run = self._ch_rail_open[ch]
                            if run is None:
                                self._ch_rail_open[ch] = [t_i, t_i, 1, epoch, not is_all]
                            else:
                                run[1] = t_i
                                run[2] += 1
                                if not is_all:
                                    run[4] = True
                        elif self._ch_rail_open[ch] is not None:
                            self._close_ch_rail(ch)
                else:
                    for ch in range(_CHANNELS):
                        if self._ch_rail_open[ch] is not None:
                            self._close_ch_rail(ch)

        # 2. Scan timing anomaly detection (fast-skip when zero anomalies and no open run)
        flag_anom, dev_anom = self._detect_timing_anomalies(raw, times)
        any_timing = flag_anom | dev_anom
        anom_count = int(np.count_nonzero(any_timing))
        self.scan_timing_anomaly_samples += anom_count
        if anom_count > 0 or self._timing_open is not None:
            for i in range(n):
                if gap_before[i] and self._timing_open is not None:
                    self._close_timing_run()
                if any_timing[i]:
                    t_i = float(times[i])
                    sf = bool(flag_anom[i])
                    sd = bool(dev_anom[i])
                    if self._timing_open is None:
                        self._timing_open = [t_i, t_i, 1, epoch, sf, sd]
                    else:
                        self._timing_open[1] = t_i
                        self._timing_open[2] += 1
                        self._timing_open[4] = self._timing_open[4] or sf
                        self._timing_open[5] = self._timing_open[5] or sd
                elif self._timing_open is not None:
                    self._close_timing_run()

        if raw.slot_nums is not None:
            self._last_slot = int(raw.slot_nums[-1])
        self._last_time_s = float(times[-1])

    def snapshot(self) -> dict[str, int]:
        return {
            "adc_rail_hit_samples": self.adc_rail_hit_samples,
            "all_channel_rail_runs": self.all_channel_rail_runs,
            "single_channel_rail_runs": self.single_channel_rail_runs,
            "scan_timing_anomaly_samples": self.scan_timing_anomaly_samples,
            "scan_timing_anomaly_intervals": self.scan_timing_anomaly_intervals,
        }


class EmgRecordingStream:
    """Formal V5 EMG recording pipeline: slot-direct grid + physical anomaly audit + filtering."""

    def __init__(self, emg: EmgConfig, hardware_rate: int, pipeline: EmgPipeline) -> None:
        config = emg.resampler
        self.resampler = GridPolyphaseResampler(hardware_rate, config)
        self.pipeline = pipeline
        self.anomalies = RawAnomalyDetector(hardware_rate)
        self.rate = SlidingRateMonitor(
            self.resampler.target_sample_rate_hz, window_seconds=emg.rate_window_seconds,
        )
        self.device_rates = DeviceWindowRates(
            self.rate.target_sample_rate_hz, emg.rate_window_seconds,
        )
        self.quality = ResamplingQualityAccumulator(
            target_sample_rate_hz=self.resampler.target_sample_rate_hz,
        )
        self._rate_epoch: int | None = None
        self._gap_last_s: float | None = None
        self._conflict_intervals: list[RawQualityInterval] = []
        self._slot_value_conflict_intervals: int = 0
        self.gap_metrics = {
            "tick_jump_count": 0,
            "estimated_missing_samples": 0,
            "max_gap_ms": 0.0,
        }

    def record_slot_value_conflicts(self, intervals: Sequence[RawQualityInterval]) -> None:
        """Attach slot_value_conflict intervals detected upstream by EmgReorderBuffer."""
        for interval in intervals:
            if interval.interval_type != "slot_value_conflict":
                raise ValueError(
                    f"Expected slot_value_conflict interval, got {interval.interval_type!r}"
                )
            self._conflict_intervals.append(interval)
            self._slot_value_conflict_intervals += 1

    def take_raw_quality_intervals(self) -> tuple[RawQualityInterval, ...]:
        """Consume all raw quality intervals (gaps, epoch breaks, rail, timing, conflicts) once."""
        resampler_iv = self.resampler.take_raw_quality_intervals()
        anomaly_iv = self.anomalies.take_intervals()
        if not self._conflict_intervals:
            return (*resampler_iv, *anomaly_iv)
        conflicts = tuple(self._conflict_intervals)
        self._conflict_intervals.clear()
        return (*resampler_iv, *anomaly_iv, *conflicts)

    def take_slot_gap_intervals(self) -> tuple[SlotGapInterval, ...]:
        """Consume compact missing-slot intervals from the latest push/flush."""
        return self.resampler.take_slot_gap_intervals()

    def push(self, raw: EmgBatch) -> EmgResampledBatch | None:
        # Quality is measured on the recovered V5 microsecond device timeline, never on
        # receive times (which can regress after out-of-order backfill).
        times = raw.t_stream_s
        assert times is not None
        epoch_changed = self._rate_epoch != raw.clock_epoch_id
        if epoch_changed:
            self.rate.begin_epoch()
            self._gap_last_s = None
            self._rate_epoch = raw.clock_epoch_id

        degraded = np.empty(raw.sample_count, dtype=np.bool_)
        period = 1.0 / self.resampler.hardware_sample_rate_hz
        for index, stamp in enumerate(times):
            degraded[index] = self.rate.observe(float(stamp), 1)

        dt = np.diff(times, prepend=times[0] if self._gap_last_s is None else self._gap_last_s)
        self._gap_last_s = float(times[-1])
        self.gap_metrics["max_gap_ms"] = max(
            self.gap_metrics["max_gap_ms"], float(np.max(dt)) * 1000.0,
        )
        gaps = dt[dt > max(0.002, 2.5 * period) + 1e-10]
        self.gap_metrics["tick_jump_count"] += len(gaps)
        self.gap_metrics["estimated_missing_samples"] += int(
            np.maximum(0, np.rint(gaps / period).astype(np.int64) - 1).sum()
        )

        output = self.resampler.push(raw, rate_degraded=degraded)
        self.anomalies.observe(raw, output_epoch=self.resampler.active_output_epoch)
        self.device_rates.observe(raw.t_stream_s, raw.clock_epoch_id)
        return output

    def flush_session(self) -> EmgResampledBatch | None:
        """Flush both physical anomaly runs and the terminal resampler tail."""
        self.anomalies.flush()
        return self.resampler.flush_session()

    def filter(self, batch: EmgResampledBatch) -> Iterator[EmgStandardizedBatch]:
        filtered, status = self.pipeline.process_segmented_batch(
            batch.resampled_uv, batch.status_mask, reset_before_indices=batch.reset_before_indices,
        )
        self.quality.observe_status(status)
        has_filter = self.pipeline.has_active_preprocessing
        output_unit = self.pipeline.output_unit
        voltage_scale_to_v = self.pipeline.voltage_scale_to_v
        epochs = batch.clock_epoch_ids
        boundaries = np.flatnonzero(epochs[1:] != epochs[:-1]) + 1
        start = 0
        for stop in [*boundaries.tolist(), batch.sample_count]:
            yield EmgStandardizedBatch(
                source_kind=batch.source_kind,
                device_id=batch.device_id,
                seq_start=batch.seq_start + start,
                clock_epoch_id=int(epochs[start]),
                sample_rate_hz=batch.sample_rate_hz,
                t_stream_s=batch.t_stream_s[start:stop],
                resampled_uv=batch.resampled_uv[start:stop],
                filtered_uv=filtered[start:stop] if has_filter else None,
                sample_status=status[start:stop],
                output_unit=output_unit,
                voltage_scale_to_v=voltage_scale_to_v,
            )
            start = stop

    def _stable_live_fields(self) -> dict[str, Any]:
        target_fs = float(self.resampler.target_sample_rate_hz)
        std_rows = self.quality.standardized_samples_written
        elapsed_std_s = std_rows / target_fs if target_fs > 0.0 else 0.0
        expected_warmup_s = (
            float(self.pipeline.config.warmup_sample_count(segmented=True)) / target_fs
            if target_fs > 0.0
            else 0.0
        )
        stable_s = self.quality.stable_usable_seconds
        has_proc = self.pipeline.has_active_preprocessing
        repeated_warmup = bool(
            has_proc
            and expected_warmup_s > 0.0
            and elapsed_std_s >= expected_warmup_s + 0.25
            and stable_s <= 0.0
            and (
                self.quality.warmup_episode_count >= 2
                or self.quality.last_row_warming_up
            )
        )
        return {
            "preprocessing_enabled": has_proc,
            "stable_usable_seconds": stable_s,
            "expected_warmup_seconds": expected_warmup_s,
            "warmup_episode_count": self.quality.warmup_episode_count,
            "is_currently_warming_up": self.quality.last_row_warming_up,
            "repeated_warmup_no_stable": repeated_warmup,
            "max_single_gap_ms": self.resampler._quality.max_single_gap_ms,
            "dropout_total_duration_s": self.resampler._quality.dropout_total_duration_s,
        }

    def quality_snapshot(self) -> dict[str, Any]:
        snapshot = self.resampler.quality_snapshot()
        final = self.quality.snapshot()
        for key in ("sample_status_counts", "sample_status_ratios"):
            snapshot[key] = final[key]
        group_delay = self.pipeline.iir_group_delay_ms_by_frequency_hz
        snapshot["delay_calibration_ms"].update({
            "filter_epoch_id": self.pipeline.epoch_id,
            "iir_group_delay_ms_by_frequency_hz": group_delay.copy(),
        })
        return {
            **snapshot,
            **self.rate.snapshot(),
            **self.anomalies.snapshot(),
            **self._stable_live_fields(),
            "slot_value_conflict_intervals": self._slot_value_conflict_intervals,
            "output_unit": self.pipeline.output_unit,
            "voltage_scale_to_v": self.pipeline.voltage_scale_to_v,
            "signal_stage": self.pipeline.signal_stage,
            "instant_rate_hz": self.rate.rate_hz,
            "device_window_rates": self.device_rates.snapshot(),
        }

    def live_quality_snapshot(self, arrival_rate: float | None) -> dict[str, Any]:
        return {
            "hardware_sample_rate_hz": self.resampler.hardware_sample_rate_hz,
            "target_sample_rate_hz": self.resampler.target_sample_rate_hz,
            "rate_window_seconds": self.rate.window_seconds,
            "instant_rate_hz": arrival_rate,
            "raw_samples_received": self.resampler._quality.raw_samples_received,
            "standardized_samples_written": self.quality.standardized_samples_written,
            "sample_status_ratios": self.quality.snapshot()["sample_status_ratios"],
            "output_unit": self.pipeline.output_unit,
            "signal_stage": self.pipeline.signal_stage,
            "adc_rail_hit_samples": self.anomalies.adc_rail_hit_samples,
            "all_channel_rail_runs": self.anomalies.all_channel_rail_runs,
            **self._stable_live_fields(),
        }
