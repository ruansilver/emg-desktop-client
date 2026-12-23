"""Single-segment joint time alignment (ED-010) and online preview anchor buffer.

1.2.1 (DEC-019 / DEC-025 / DEC-026 / ED-010):
- Multimodal sessions (`continuous` / `discrete`) stop cleanly on disconnect and therefore
  have strictly one continuous clock epoch. Cross-disconnect multi-epoch visual re-alignment
  is permanently removed.
- `emg_only` sessions bypass cross-stream synchronization completely.
- Final archive alignment uses decoupled single-segment joint fitting:
    1) Slope `a_hat` (`host_s = a * dev_s + b`): lower-envelope bucketing (5 s buckets; 1 s
       for < 30 s sessions) on FAD3 packet last-sample anchors + Theil-Sen robust regression,
       subject to physical crystal bounds `[0.999, 1.001]` (±1000 ppm).
    2) Intercept `b_hat`: low-frequency `CLOCK_PROBE` 4-tuples `(T1, T2, T3, T4)` filtered
       by `RTT <= RTT_min + 5 ms`, with mathematical asymmetry upper bound `±RTT_min / 2`.
       Falls back to lower-envelope intercept `b_env` (`degraded_oneway_only`) only when no
       valid `CLOCK_PROBE` observations exist.
"""

from __future__ import annotations

import bisect
import math
import threading
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

NOMINAL_NS_TO_S_SLOPE = 1.0e-9
MIN_VALID_SLOPE_S_PER_NS = 0.2e-9
MAX_VALID_SLOPE_S_PER_NS = 5.0e-9

# Physical HFXO crystal drift bounds for single-segment joint fitting (ED-010 / 06 §2.1)
PHYSICAL_SLOPE_MIN = 0.999
PHYSICAL_SLOPE_MAX = 1.001
HIGH_CONFIDENCE_SLOPE_MIN = 0.9995
HIGH_CONFIDENCE_SLOPE_MAX = 1.0005
DEFAULT_ENVELOPE_BUCKET_S = 5.0
SHORT_SESSION_THRESHOLD_S = 30.0
SHORT_SESSION_BUCKET_S = 1.0
PROBE_RTT_SLACK_S = 0.005
HIGH_CONFIDENCE_RTT_MAX_MS = 40.0
MODERATE_CONFIDENCE_RTT_MAX_MS = 80.0
HIGH_CONFIDENCE_MAD_MAX_MS = 5.0
MODERATE_CONFIDENCE_MAD_MAX_MS = 15.0
_MAX_THEIL_SEN_POINTS = 320


@dataclass(frozen=True, slots=True)
class EmgTimeAnchor:
    """Single cross-clock correspondence between host monotonic ns and EMG device/stream seconds."""

    t_host_mono_ns: int
    emg_timestamp_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ClockProbeRecord:
    """Single bidirectional CLOCK_PROBE observation `(T1_ns, T2_us, T3_us, T4_ns)`."""

    txn_id: int
    t1_host_ns: int
    t2_dev_us: int
    t3_dev_us: int
    t4_host_ns: int
    conn_gen: int = 0
    boot_id: int = 0
    stream_origin_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class JointAlignmentFit:
    """Result of single-segment decoupled joint linear fit (`host_s = a_hat * stream_s + b_hat`)."""

    has_model: bool
    a_hat: float
    a_raw: float
    b_hat: float | None
    b_env: float | None
    slope_ppm: float
    slope_clamped: bool
    alignment_confidence: str
    anchor_count: int
    envelope_points: int
    valid_probe_count: int
    selected_probe_count: int
    rejected_probe_count: int
    anchor_regressions: int
    rtt_min_ms: float | None
    asymmetry_bound_ms: float | None
    d0_down_ms: float | None
    mad_env_ms: float | None
    stream_origin_s: float
    bucket_duration_s: float

    def map_host_ns(
        self,
        host_mono_ns: int | None,
        fallback: float,
        align: bool = True,
    ) -> tuple[float, str]:
        """Map a single host monotonic timestamp (ns) into the aligned EMG stream seconds axis."""
        if not align:
            return fallback, "disabled"
        if host_mono_ns is None or host_mono_ns <= 0:
            return fallback, "missing_host"
        if not self.has_model or self.b_hat is None:
            return fallback, "no_anchors"
        aligned_s = (host_mono_ns * NOMINAL_NS_TO_S_SLOPE - self.b_hat) / self.a_hat
        if self.valid_probe_count > 0:
            return aligned_s, "joint_linear"
        if self.anchor_count == 1:
            return aligned_s, "single_anchor"
        return aligned_s, "envelope_linear"

    def to_quality_dict(self) -> dict[str, Any]:
        return {
            "method": "single_segment_joint_fit",
            "anchor_policy": "last_sample_per_host_lower_envelope",
            "a_hat": self.a_hat,
            "a_raw": self.a_raw,
            "b_hat": self.b_hat,
            "b_env": self.b_env,
            "slope_ppm": self.slope_ppm,
            "slope_clamped": self.slope_clamped,
            "alignment_confidence": self.alignment_confidence,
            "anchors": self.anchor_count,
            "envelope_points": self.envelope_points,
            "clock_probes": self.valid_probe_count,
            "selected_clock_probes": self.selected_probe_count,
            "rejected_clock_probes": self.rejected_probe_count,
            "anchor_regressions": self.anchor_regressions,
            "rtt_min_ms": self.rtt_min_ms,
            "asymmetry_bound_ms": self.asymmetry_bound_ms,
            "d0_down_ms": self.d0_down_ms,
            "mad_env_ms": self.mad_env_ms,
            "stream_origin_s": self.stream_origin_s,
            "bucket_duration_s": self.bucket_duration_s,
        }


def _theil_sen_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Compute exact deterministic Theil-Sen median pairwise slope."""
    n = len(x)
    if n < 2:
        return 1.0
    if n > _MAX_THEIL_SEN_POINTS:
        idx = np.linspace(0, n - 1, _MAX_THEIL_SEN_POINTS, dtype=np.int64)
        idx = np.unique(idx)
        x = x[idx]
        y = y[idx]
        n = len(x)
    i_idx, j_idx = np.triu_indices(n, k=1)
    dx = x[j_idx] - x[i_idx]
    valid = dx > 1e-6
    if not np.any(valid):
        return 1.0
    slopes = (y[j_idx[valid]] - y[i_idx[valid]]) / dx[valid]
    return float(np.median(slopes))


def fit_single_segment_joint_alignment(
    fad3_anchors: Sequence[tuple[int, float, int | None, int | None]],
    clock_probes: Sequence[ClockProbeRecord] = (),
    *,
    bucket_duration_s: float = DEFAULT_ENVELOPE_BUCKET_S,
    short_session_threshold_s: float = SHORT_SESSION_THRESHOLD_S,
    short_bucket_duration_s: float = SHORT_SESSION_BUCKET_S,
    slope_min: float = PHYSICAL_SLOPE_MIN,
    slope_max: float = PHYSICAL_SLOPE_MAX,
    probe_rtt_slack_s: float = PROBE_RTT_SLACK_S,
) -> JointAlignmentFit:
    """Fit single-segment `(a_hat, b_hat)` via FAD3 lower-envelope + low-frequency CLOCK_PROBE.

    Each element of `fad3_anchors` is `(host_mono_ns, stream_seconds, sample_seq, device_us)`.
    """
    ordered = sorted(
        (
            (int(h), float(s), seq, dev_us)
            for h, s, seq, dev_us in fad3_anchors
            if h is not None and int(h) > 0 and math.isfinite(float(s))
        ),
        key=lambda row: (row[0], -1 if row[2] is None else int(row[2])),
    )

    # Count physical device clock regressions only when ordered by sample sequence
    # (or arrival order if seq is absent). BLE burst queuing can deliver an earlier
    # packet after a later-jittered host timestamp without indicating device clock rollback.
    ordered_by_seq = sorted(
        ordered,
        key=lambda row: (row[0] if row[2] is None else int(row[2]), row[0]),
    )
    anchor_regressions = 0
    prev_s: float | None = None
    origins: list[float] = []
    for _host, stream_s, _seq, dev_us in ordered_by_seq:
        if prev_s is not None and stream_s < prev_s:
            anchor_regressions += 1
        prev_s = stream_s
        if dev_us is not None:
            origins.append(int(dev_us) * 1e-6 - stream_s)

    stream_origin_s = float(np.median(origins)) if origins else 0.0
    anchor_count = len(ordered)

    # Step 1: Lower-envelope extraction & physical-bounded Theil-Sen slope
    a_raw = 1.0
    a_hat = 1.0
    slope_clamped = False
    b_env: float | None = None
    mad_env_ms: float | None = None
    envelope_points = 0
    used_bucket_s = float(bucket_duration_s)

    if anchor_count == 1:
        host_s0 = ordered[0][0] * NOMINAL_NS_TO_S_SLOPE
        dev_s0 = ordered[0][1]
        b_env = host_s0 - dev_s0
        envelope_points = 1
        mad_env_ms = 0.0
        used_bucket_s = float(short_bucket_duration_s)
    elif anchor_count >= 2:
        host_arr = np.fromiter(
            (row[0] * NOMINAL_NS_TO_S_SLOPE for row in ordered),
            dtype=np.float64,
            count=anchor_count,
        )
        dev_arr = np.fromiter(
            (row[1] for row in ordered),
            dtype=np.float64,
            count=anchor_count,
        )
        dev_min = float(np.min(dev_arr))
        dev_max = float(np.max(dev_arr))
        span_s = dev_max - dev_min

        if span_s <= 1e-9:
            b_env = float(np.min(host_arr - dev_arr))
            envelope_points = 1
            mad_env_ms = 0.0
            used_bucket_s = float(short_bucket_duration_s)
        else:
            used_bucket_s = (
                float(bucket_duration_s)
                if span_s >= short_session_threshold_s
                else float(short_bucket_duration_s)
            )
            if span_s / used_bucket_s < 5.0 and anchor_count >= 5:
                used_bucket_s = max(span_s / 5.0, 1e-6)

            buckets: dict[int, tuple[float, float, float]] = {}
            offsets = host_arr - dev_arr
            for dev_val, host_val, off_val in zip(dev_arr, host_arr, offsets, strict=True):
                b_idx = int(math.floor((float(dev_val) - dev_min) / used_bucket_s))
                existing = buckets.get(b_idx)
                if existing is None or off_val < existing[2]:
                    buckets[b_idx] = (float(dev_val), float(host_val), float(off_val))

            if len(buckets) >= 2:
                sorted_env = sorted(buckets.values(), key=lambda item: item[0])
                env_dev = np.array([item[0] for item in sorted_env], dtype=np.float64)
                env_host = np.array([item[1] for item in sorted_env], dtype=np.float64)
            else:
                order_idx = np.argsort(dev_arr, kind="mergesort")
                env_dev = dev_arr[order_idx]
                env_host = host_arr[order_idx]

            envelope_points = len(env_dev)
            a_raw = _theil_sen_slope(env_dev, env_host)
            if slope_min <= a_raw <= slope_max:
                a_hat = a_raw
                slope_clamped = False
            else:
                a_hat = 1.0
                slope_clamped = True

            residuals = env_host - a_hat * env_dev
            b_env = float(np.median(residuals))
            mad_env_ms = float(np.median(np.abs(residuals - b_env))) * 1000.0

    # Step 2: Filter unambiguous CLOCK_PROBE 4-tuples & solve absolute intercept b_hat
    grouped_probes: dict[tuple[int, int, int], list[ClockProbeRecord]] = {}
    rejected_probe_count = 0
    for probe in clock_probes:
        if (
            probe.t1_host_ns <= 0
            or probe.t4_host_ns < probe.t1_host_ns
            or probe.t3_dev_us < probe.t2_dev_us
        ):
            rejected_probe_count += 1
            continue
        key = (int(probe.conn_gen), int(probe.boot_id), int(probe.txn_id))
        grouped_probes.setdefault(key, []).append(probe)

    valid_probes: list[tuple[float, float, float, float, float]] = []
    for group in grouped_probes.values():
        unique_tuples = {
            (p.t1_host_ns, p.t2_dev_us, p.t3_dev_us, p.t4_host_ns)
            for p in group
        }
        if len(unique_tuples) > 1:
            # Ambiguous retransmitted transaction with conflicting timestamps
            rejected_probe_count += len(group)
            continue
        p = group[0]
        t1_s = p.t1_host_ns * NOMINAL_NS_TO_S_SLOPE
        t4_s = p.t4_host_ns * NOMINAL_NS_TO_S_SLOPE
        origin = p.stream_origin_s if p.stream_origin_s is not None else stream_origin_s
        t2_s = p.t2_dev_us * 1e-6 - origin
        t3_s = p.t3_dev_us * 1e-6 - origin
        raw_rtt_s = (t4_s - t1_s) - (t3_s - t2_s)
        if not math.isfinite(raw_rtt_s) or raw_rtt_s < -0.005:
            rejected_probe_count += 1
            continue
        rtt_s = max(0.0, raw_rtt_s)
        valid_probes.append((t1_s, t2_s, t3_s, t4_s, rtt_s))

    valid_probe_count = len(valid_probes)
    selected_probe_count = 0
    rtt_min_ms: float | None = None
    asymmetry_bound_ms: float | None = None
    d0_down_ms: float | None = None
    b_hat: float | None

    if valid_probe_count > 0:
        rtt_min_s = min(item[4] for item in valid_probes)
        selected = [item for item in valid_probes if item[4] <= rtt_min_s + probe_rtt_slack_s]
        selected_probe_count = len(selected)
        b_candidates = [
            0.5 * ((t1_s + t4_s) - a_hat * (t2_s + t3_s))
            for t1_s, t2_s, t3_s, t4_s, _rtt_s in selected
        ]
        b_hat = float(np.median(b_candidates))
        rtt_min_ms = rtt_min_s * 1000.0
        asymmetry_bound_ms = 0.5 * rtt_min_ms
        if b_env is not None:
            d0_down_ms = (b_env - b_hat) * 1000.0
    else:
        b_hat = b_env

    # Step 3: Four-tier alignment_confidence (06 §2.1)
    has_model = b_hat is not None and math.isfinite(b_hat)
    if valid_probe_count == 0:
        alignment_confidence = "degraded_oneway_only"
    elif (
        slope_clamped
        or (rtt_min_ms is not None and rtt_min_ms > MODERATE_CONFIDENCE_RTT_MAX_MS)
        or (mad_env_ms is not None and mad_env_ms > MODERATE_CONFIDENCE_MAD_MAX_MS)
    ):
        alignment_confidence = "degraded_high_rtt"
    elif (
        valid_probe_count >= 2
        and rtt_min_ms is not None
        and rtt_min_ms <= HIGH_CONFIDENCE_RTT_MAX_MS
        and HIGH_CONFIDENCE_SLOPE_MIN <= a_hat <= HIGH_CONFIDENCE_SLOPE_MAX
        and (mad_env_ms is None or mad_env_ms < HIGH_CONFIDENCE_MAD_MAX_MS)
    ):
        alignment_confidence = "high"
    else:
        alignment_confidence = "moderate"

    return JointAlignmentFit(
        has_model=has_model,
        a_hat=a_hat,
        a_raw=a_raw,
        b_hat=b_hat,
        b_env=b_env,
        slope_ppm=(a_hat - 1.0) * 1e6,
        slope_clamped=slope_clamped,
        alignment_confidence=alignment_confidence,
        anchor_count=anchor_count,
        envelope_points=envelope_points,
        valid_probe_count=valid_probe_count,
        selected_probe_count=selected_probe_count,
        rejected_probe_count=rejected_probe_count,
        anchor_regressions=anchor_regressions,
        rtt_min_ms=rtt_min_ms,
        asymmetry_bound_ms=asymmetry_bound_ms,
        d0_down_ms=d0_down_ms,
        mad_env_ms=mad_env_ms,
        stream_origin_s=stream_origin_s,
        bucket_duration_s=used_bucket_s,
    )


class SingleSegmentTimeAligner:
    """In-memory single-segment joint aligner (multimodal only; bypassed in emg_only)."""

    def __init__(self, *, mode: str = "continuous") -> None:
        self._mode = str(mode).strip().lower()
        self._anchors: list[tuple[int, float, int | None, int | None]] = []
        self._probes: list[ClockProbeRecord] = []

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def bypassed(self) -> bool:
        return self._mode == "emg_only"

    def add_fad3_last_anchor(
        self,
        host_mono_ns: int,
        stream_seconds: float,
        *,
        sample_seq: int | None = None,
        device_us: int | None = None,
    ) -> None:
        if self.bypassed:
            return
        self._anchors.append((int(host_mono_ns), float(stream_seconds), sample_seq, device_us))

    def add_clock_probe(self, probe: ClockProbeRecord) -> None:
        if self.bypassed:
            return
        self._probes.append(probe)

    def add_clock_probes(self, probes: Iterable[ClockProbeRecord]) -> None:
        if self.bypassed:
            return
        self._probes.extend(probes)

    def fit(self) -> JointAlignmentFit:
        if self.bypassed:
            return JointAlignmentFit(
                has_model=False,
                a_hat=1.0,
                a_raw=1.0,
                b_hat=None,
                b_env=None,
                slope_ppm=0.0,
                slope_clamped=False,
                alignment_confidence="not_applicable",
                anchor_count=0,
                envelope_points=0,
                valid_probe_count=0,
                selected_probe_count=0,
                rejected_probe_count=0,
                anchor_regressions=0,
                rtt_min_ms=None,
                asymmetry_bound_ms=None,
                d0_down_ms=None,
                mad_env_ms=None,
                stream_origin_s=0.0,
                bucket_duration_s=DEFAULT_ENVELOPE_BUCKET_S,
            )
        return fit_single_segment_joint_alignment(self._anchors, self._probes)


class EmgTimeAnchorBuffer:
    """Sliding anchor buffer mapping vision host monotonic timestamps to the EMG time axis.

    Fixes Android GestureAnalyzer.kt:227-230's defective end-of-trial anchoring
    (`trialDuration = offsetMs - trialStartMs`, `eventEndTs = currentEmgTs`) by storing
    `(t_host_mono_ns, emg_timestamp_s)` anchors and performing binary-search bracketed
    linear interpolation (with local-slope linear extrapolation outside anchor bounds
    and session-relative fallback when no EMG anchors exist).
    """

    def __init__(
        self,
        *,
        max_anchors: int = 8192,
        session_start_host_mono_ns: int | None = None,
    ) -> None:
        if max_anchors < 2:
            raise ValueError(f"max_anchors must be >= 2, got {max_anchors}")
        self._max_anchors = int(max_anchors)
        self._session_start_host_mono_ns: int | None = (
            int(session_start_host_mono_ns)
            if session_start_host_mono_ns is not None
            else None
        )
        self._lock = threading.Lock()
        self._host_ns: list[int] = []
        self._emg_s: list[float] = []
        self._start_index = 0

    @property
    def max_anchors(self) -> int:
        return self._max_anchors

    @property
    def session_start_host_mono_ns(self) -> int | None:
        with self._lock:
            return self._session_start_host_mono_ns

    def set_session_start_host_mono_ns(self, t_host_mono_ns: int | None) -> None:
        with self._lock:
            self._session_start_host_mono_ns = (
                int(t_host_mono_ns) if t_host_mono_ns is not None else None
            )

    @property
    def anchor_count(self) -> int:
        with self._lock:
            return len(self._host_ns) - self._start_index

    def clear(self, *, session_start_host_mono_ns: int | None = None) -> None:
        """Clear all recorded anchors and optionally reset session start reference."""
        with self._lock:
            self._host_ns.clear()
            self._emg_s.clear()
            self._start_index = 0
            if session_start_host_mono_ns is not None:
                self._session_start_host_mono_ns = int(session_start_host_mono_ns)

    def record_anchor(
        self,
        t_host_mono_ns: int,
        emg_timestamp_s: float,
    ) -> EmgTimeAnchor:
        """Record a `(t_host_mono_ns, emg_timestamp_s)` time correspondence anchor."""
        t_ns = int(t_host_mono_ns)
        emg_s = float(emg_timestamp_s)
        if t_ns < 0:
            raise ValueError(f"t_host_mono_ns must be >= 0, got {t_ns}")
        if not math.isfinite(emg_s):
            raise ValueError(f"emg_timestamp_s must be finite, got {emg_s}")

        anchor = EmgTimeAnchor(t_host_mono_ns=t_ns, emg_timestamp_s=emg_s)
        with self._lock:
            if not self._host_ns or t_ns > self._host_ns[-1]:
                self._host_ns.append(t_ns)
                self._emg_s.append(emg_s)
            elif t_ns == self._host_ns[-1]:
                self._emg_s[-1] = emg_s
            else:
                idx = bisect.bisect_left(self._host_ns, t_ns, lo=self._start_index)
                if idx < len(self._host_ns) and self._host_ns[idx] == t_ns:
                    self._emg_s[idx] = emg_s
                else:
                    self._host_ns.insert(idx, t_ns)
                    self._emg_s.insert(idx, emg_s)

            overflow = len(self._host_ns) - self._start_index - self._max_anchors
            if overflow > 0:
                self._start_index += overflow
            # Binary search stays O(log A); retire the prefix once per A evictions,
            # instead of shifting both 8192-entry lists on every incoming anchor.
            if self._start_index >= self._max_anchors:
                del self._host_ns[:self._start_index]
                del self._emg_s[:self._start_index]
                self._start_index = 0

        return anchor

    @staticmethod
    def _compute_safe_slope(t0_ns: int, emg0_s: float, t1_ns: int, emg1_s: float) -> float:
        dt_ns = t1_ns - t0_ns
        if dt_ns <= 0:
            return NOMINAL_NS_TO_S_SLOPE
        raw_slope = (emg1_s - emg0_s) / float(dt_ns)
        if not (MIN_VALID_SLOPE_S_PER_NS <= raw_slope <= MAX_VALID_SLOPE_S_PER_NS):
            return NOMINAL_NS_TO_S_SLOPE
        return raw_slope

    def find_bracketing_anchors(
        self,
        t_host_mono_ns: int,
    ) -> tuple[EmgTimeAnchor | None, EmgTimeAnchor | None]:
        """Return the `(left_anchor, right_anchor)` bracketing `t_host_mono_ns`."""
        t_ns = int(t_host_mono_ns)
        with self._lock:
            n = len(self._host_ns)
            first = self._start_index
            if n == first:
                return (None, None)
            if n - first == 1:
                only = EmgTimeAnchor(self._host_ns[first], self._emg_s[first])
                return (only, only)
            pos = bisect.bisect_right(self._host_ns, t_ns, lo=first)
            if pos <= first:
                left = EmgTimeAnchor(self._host_ns[first], self._emg_s[first])
                right = EmgTimeAnchor(self._host_ns[first + 1], self._emg_s[first + 1])
                return (left, right)
            if pos >= n:
                prev_a = EmgTimeAnchor(self._host_ns[n - 2], self._emg_s[n - 2])
                last_a = EmgTimeAnchor(self._host_ns[n - 1], self._emg_s[n - 1])
                return (prev_a, last_a)
            left = EmgTimeAnchor(self._host_ns[pos - 1], self._emg_s[pos - 1])
            right = EmgTimeAnchor(self._host_ns[pos], self._emg_s[pos])
            return (left, right)

    def map_host_ns_to_emg_s(self, t_host_mono_ns: int) -> float:
        """Map a vision host monotonic timestamp (ns) to the EMG time axis (seconds)."""
        t_ns = int(t_host_mono_ns)
        with self._lock:
            n = len(self._host_ns)
            first = self._start_index
            if n == first:
                base_ns = (
                    self._session_start_host_mono_ns
                    if self._session_start_host_mono_ns is not None
                    else 0
                )
                return max(0.0, (t_ns - base_ns) * NOMINAL_NS_TO_S_SLOPE)

            if n - first == 1:
                t0_ns = self._host_ns[first]
                emg0_s = self._emg_s[first]
                return max(0.0, emg0_s + (t_ns - t0_ns) * NOMINAL_NS_TO_S_SLOPE)

            pos = bisect.bisect_right(self._host_ns, t_ns, lo=first)
            if pos <= first:
                # Left boundary linear extrapolation using first two anchors
                t0_ns, t1_ns = self._host_ns[first], self._host_ns[first + 1]
                emg0_s, emg1_s = self._emg_s[first], self._emg_s[first + 1]
                slope = self._compute_safe_slope(t0_ns, emg0_s, t1_ns, emg1_s)
                return max(0.0, emg0_s + (t_ns - t0_ns) * slope)

            if pos >= n:
                # Right boundary linear extrapolation using last two anchors
                t0_ns, t1_ns = self._host_ns[n - 2], self._host_ns[n - 1]
                emg0_s, emg1_s = self._emg_s[n - 2], self._emg_s[n - 1]
                slope = self._compute_safe_slope(t0_ns, emg0_s, t1_ns, emg1_s)
                return max(0.0, emg1_s + (t_ns - t1_ns) * slope)

            # Exact bracketed linear interpolation: host_ns[pos - 1] <= t_ns < host_ns[pos]
            t0_ns = self._host_ns[pos - 1]
            t1_ns = self._host_ns[pos]
            emg0_s = self._emg_s[pos - 1]
            emg1_s = self._emg_s[pos]
            dt_ns = t1_ns - t0_ns
            if dt_ns <= 0:
                return emg0_s
            ratio = (t_ns - t0_ns) / float(dt_ns)
            return emg0_s + ratio * (emg1_s - emg0_s)

    def align_interval(
        self,
        onset_host_mono_ns: int,
        offset_host_mono_ns: int,
    ) -> tuple[float, float]:
        """Map an `(onset_host_mono_ns, offset_host_mono_ns)` interval to `(start_s, end_s)`."""
        start_s = self.map_host_ns_to_emg_s(onset_host_mono_ns)
        end_s = self.map_host_ns_to_emg_s(offset_host_mono_ns)
        if end_s < start_s:
            end_s = start_s
        return (start_s, end_s)

    def snapshot_anchors(self) -> list[EmgTimeAnchor]:
        with self._lock:
            return [
                EmgTimeAnchor(t_host_mono_ns=self._host_ns[i], emg_timestamp_s=self._emg_s[i])
                for i in range(self._start_index, len(self._host_ns))
            ]


__all__ = [
    "ClockProbeRecord",
    "DEFAULT_ENVELOPE_BUCKET_S",
    "EmgTimeAnchor",
    "EmgTimeAnchorBuffer",
    "HIGH_CONFIDENCE_MAD_MAX_MS",
    "HIGH_CONFIDENCE_RTT_MAX_MS",
    "HIGH_CONFIDENCE_SLOPE_MAX",
    "HIGH_CONFIDENCE_SLOPE_MIN",
    "JointAlignmentFit",
    "MAX_VALID_SLOPE_S_PER_NS",
    "MIN_VALID_SLOPE_S_PER_NS",
    "MODERATE_CONFIDENCE_MAD_MAX_MS",
    "MODERATE_CONFIDENCE_RTT_MAX_MS",
    "NOMINAL_NS_TO_S_SLOPE",
    "PHYSICAL_SLOPE_MAX",
    "PHYSICAL_SLOPE_MIN",
    "PROBE_RTT_SLACK_S",
    "SHORT_SESSION_BUCKET_S",
    "SHORT_SESSION_THRESHOLD_S",
    "SingleSegmentTimeAligner",
    "fit_single_segment_joint_alignment",
]
