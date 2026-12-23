"""Constant-memory 30-120Hz zero-drop local raw video streaming recorder (REQ-004, DEC-008)."""

from __future__ import annotations

import os
import queue
import shutil
import struct
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, TextIO

import cv2
import numpy as np

from emg_client.vision.contracts import VideoRecordingSummary, VisionFramePacket

FRAME_INDEX_CSV_COLUMNS: tuple[str, ...] = (
    "seq_num",
    "camera_id",
    "t_host_mono_ns",
    "timestamp_s",
    "width",
    "height",
    "synthetic_hand_present",
)

RAW_FALLBACK_MAGIC = b"EMGR"
RAW_BGR_MAGIC = b"EMGB"
RAW_FALLBACK_HEADER_STRUCT = struct.Struct("<4sIII")

DEFAULT_CODEC_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("MJPG", ".avi"),
    ("mp4v", ".mp4"),
    ("RAW_BGR", ".rawframes"),
)


@dataclass(slots=True)
class FrameTimestampRecord:
    """Per-frame monotonic timestamp index entry stored alongside raw video."""

    seq_num: int
    camera_id: str
    t_host_mono_ns: int
    timestamp_s: float
    width: int
    height: int
    synthetic_hand_present: bool | None = None

    def to_csv_row(self) -> str:
        syn_str = (
            ""
            if self.synthetic_hand_present is None
            else ("1" if self.synthetic_hand_present else "0")
        )
        return (
            f"{self.seq_num},{self.camera_id},{self.t_host_mono_ns},"
            f"{self.timestamp_s!r},{self.width},{self.height},{syn_str}"
        )

    @classmethod
    def from_csv_row(cls, line: str) -> FrameTimestampRecord:
        parts = [p.strip() for p in line.strip().split(",")]
        if len(parts) < 4:
            raise ValueError(f"Malformed FrameTimestampRecord CSV line: {line!r}")
        seq_num = int(parts[0])
        camera_id = parts[1]
        t_host_mono_ns = int(parts[2])
        timestamp_s = float(parts[3])
        width = int(parts[4]) if len(parts) >= 5 and parts[4] else 0
        height = int(parts[5]) if len(parts) >= 6 and parts[5] else 0
        syn_val: bool | None = None
        if len(parts) >= 7 and parts[6] != "":
            syn_val = parts[6] in ("1", "true", "True")
        return cls(
            seq_num=seq_num,
            camera_id=camera_id,
            t_host_mono_ns=t_host_mono_ns,
            timestamp_s=timestamp_s,
            width=width,
            height=height,
            synthetic_hand_present=syn_val,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def iter_frame_timestamp_records(csv_path: str | Path) -> Iterator[FrameTimestampRecord]:
    """Stream FrameTimestampRecord entries from `<camera_id>_frames.csv` with O(1) memory."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if line_idx == 0 and stripped.startswith("seq_num,"):
                continue
            yield FrameTimestampRecord.from_csv_row(stripped)


def load_frame_timestamp_records(csv_path: str | Path) -> list[FrameTimestampRecord]:
    """Load all FrameTimestampRecord entries from `<camera_id>_frames.csv`."""
    return list(iter_frame_timestamp_records(csv_path))


def _fsync_file_safely(file_obj: TextIO | BinaryIO) -> None:
    try:
        file_obj.flush()
        os.fsync(file_obj.fileno())
    except OSError:
        pass


def _fsync_path_safely(path: Path) -> None:
    if not path.exists():
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


class _EncodedMjpegWriter:
    """JPEG codec + AVI packet muxer, independent of resize's OpenCV parallel region.

    FFmpeg's default MJPEG encoder is serial and CV_MJPEG's parallel encoder can
    become serial when capture is resizing concurrently. imencode uses the JPEG
    codec directly; RAW_VIDEO writes those JPEG packets without re-encoding pixels.
    """

    def __init__(self, path: str, fps: float, size: tuple[int, int]) -> None:
        self._writer = cv2.VideoWriter(
            path, cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"MJPG"), fps, size,
            [cv2.VIDEOWRITER_PROP_RAW_VIDEO, 1],
        )

    def isOpened(self) -> bool:
        return self._writer.isOpened()

    def getBackendName(self) -> str:
        return "JPEG+FFMPEG_AVI"

    @staticmethod
    def encode(pixels: np.ndarray) -> np.ndarray:
        ok, packet = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise OSError("JPEG frame encoding failed")
        return packet.reshape(1, -1)

    def write_encoded(self, packet: np.ndarray) -> None:
        self._writer.write(packet)

    def release(self) -> None:
        self._writer.release()


class VideoFramePool:
    """Lazily-allocated reusable BGR slots and compressed-packet reserve within one byte budget.

    1.2.1 (DEC-022): no large frame buffers are allocated until raw video recording actually
    starts (`ensure_allocated()`), and `release()` frees them immediately when disabled or
    when switching modes (e.g. `emg_only`).
    """

    def __init__(self, width: int, height: int, budget_bytes: int, capacity: int = 64) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid frame pool dimensions: {width}x{height}")
        frame_bytes = width * height * 3
        # Reserve compressed buffering *inside* the same total byte budget. Keep
        # at least two native slots, including for explicitly tiny test budgets.
        self.encoded_budget_bytes = min(16 * 1024 * 1024, max(0, budget_bytes - 2 * frame_bytes))
        resolved_capacity = min(capacity, (budget_bytes - self.encoded_budget_bytes) // frame_bytes)
        if resolved_capacity < 2:
            raise ValueError("Video byte budget must hold at least two native frames")
        self.width = int(width)
        self.height = int(height)
        self.shape = (self.height, self.width, 3)
        self.capacity = int(resolved_capacity)
        self.planned_bytes = self.capacity * frame_bytes
        self.frames: list[np.ndarray] = []
        self.budget_bytes = int(budget_bytes)
        self.in_use = False

    @property
    def is_allocated(self) -> bool:
        return bool(self.frames)

    @property
    def allocated_bytes(self) -> int:
        return sum(frame.nbytes for frame in self.frames)

    def ensure_allocated(self) -> list[np.ndarray]:
        """Allocate reusable native BGR slots on first active recording start."""
        if not self.frames:
            self.frames = [
                np.empty(self.shape, dtype=np.uint8) for _ in range(self.capacity)
            ]
        return self.frames

    def release(self) -> None:
        """Explicitly release allocated frame buffers when no recorder holds this pool."""
        if self.in_use:
            raise RuntimeError("Cannot release video frame pool while in use")
        self.frames.clear()


@dataclass(slots=True)
class _EncodedFrame:
    """Ordered handoff; native pixels and the encoded packet have separate owners."""

    order: int
    slot_idx: int
    record: FrameTimestampRecord
    ready: threading.Event = field(default_factory=threading.Event)
    consumed: threading.Event = field(default_factory=threading.Event)
    packet: np.ndarray | None = None
    error: str | None = None
    reserved_bytes: int = 0

    def result(self) -> np.ndarray:
        self.ready.wait()
        if self.error is not None:
            raise OSError(self.error)
        assert self.packet is not None
        return self.packet


class StreamingVideoRecorder:
    """Bounded-buffer, constant-memory streaming raw video recorder (30-120Hz, zero frame drops).

    Writes raw video and per-frame host monotonic timestamps to a sibling directory outside
    the 2GiB platform upload ZIP (`<data_root_dir>/videos/<session_id>/`), staging files in
    `<data_root_dir>/videos/<session_id>.partial/` during capture and atomically finalizing
    on `stop_and_finalize()`.
    """

    def __init__(
        self,
        *,
        data_root_dir: str | Path,
        session_id: str,
        camera_id: str = "cam0",
        width: int = 1920,
        height: int = 1080,
        target_fps: float = 30.0,
        queue_capacity: int = 64,
        block_timeout_s: float = 0.0,
        buffer_budget_bytes: int = 192 * 1024 * 1024,
        frame_pool: VideoFramePool | None = None,
        codec_candidates: Sequence[tuple[str, str]] | None = None,
        video_writer_factory: Callable[[str, int, float, tuple[int, int]], Any] | None = None,
    ) -> None:
        if not str(session_id).strip():
            raise ValueError("session_id must not be empty")
        if not str(camera_id).strip():
            raise ValueError("camera_id must not be empty")
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions: {width}x{height}")
        if target_fps <= 0.0:
            raise ValueError(f"target_fps must be > 0, got {target_fps}")
        if queue_capacity < 2:
            raise ValueError(f"queue_capacity must be >= 2, got {queue_capacity}")

        self._data_root_dir = Path(data_root_dir)
        self._session_id = str(session_id).strip()
        self._camera_id = str(camera_id).strip()
        self._width = int(width)
        self._height = int(height)
        self._target_fps = float(target_fps)
        self.frame_pool = frame_pool or VideoFramePool(
            self._width, self._height, int(buffer_budget_bytes), int(queue_capacity),
        )
        if self.frame_pool.in_use:
            raise RuntimeError("Video frame pool is still held by a recorder")
        if self.frame_pool.shape != (self._height, self._width, 3):
            raise ValueError("Video frame pool dimensions do not match recording")
        if (self.frame_pool.planned_bytes + self.frame_pool.encoded_budget_bytes
                > buffer_budget_bytes):
            raise ValueError("Video frame pool exceeds recording budget")
        self._queue_capacity = self.frame_pool.capacity
        self._block_timeout_s = max(0.0, float(block_timeout_s))
        self._codec_candidates: tuple[tuple[str, str], ...] = (
            tuple(codec_candidates)
            if codec_candidates is not None
            else DEFAULT_CODEC_CANDIDATES
        )
        self._video_writer_factory = video_writer_factory

        self._videos_root = self._data_root_dir / "videos"
        self._partial_dir = self._videos_root / f"{self._session_id}.partial"
        self._final_dir = self._videos_root / self._session_id

        self._codec_backend = "raw"
        self._codec_fourcc = "MJPG"
        self._container_ext = ".avi"
        self._partial_video_path: Path | None = None
        self._partial_csv_path: Path | None = None
        self._final_video_path: Path | None = None
        self._final_csv_path: Path | None = None

        self._video_writer: Any | None = None
        self._raw_fallback_fh: BinaryIO | None = None
        self._csv_fh: TextIO | None = None

        self._slot_frames = self.frame_pool.frames
        self._slot_records: list[FrameTimestampRecord | None] = [
            None for _ in range(self._queue_capacity)
        ]
        self._submit_lock = threading.Lock()

        self._free_slots: queue.Queue[int] = queue.Queue(maxsize=self._queue_capacity)
        for idx in range(self._queue_capacity):
            self._free_slots.put_nowait(idx)
        # A count limit bounds tiny JPEGs/metadata independently of the byte limit.
        self._encoded_capacity = 64
        self._pending_slots = threading.BoundedSemaphore(
            self._queue_capacity + self._encoded_capacity,
        )
        self._write_queue: queue.Queue[int | _EncodedFrame | None] = queue.Queue(
            maxsize=self._queue_capacity + self._encoded_capacity + 1,
        )
        self._encode_queue: queue.Queue[_EncodedFrame | None] = queue.Queue(
            maxsize=self._queue_capacity + 2,
        )
        self._encode_threads: list[threading.Thread] = []
        self._encoded_condition = threading.Condition()
        self._encode_order = 0
        self._next_publish_order = 0
        self._encoded_bytes = 0
        self._encoded_frames = 0
        self._peak_encoded_bytes = 0
        self._peak_encoded_frames = 0

        self._stats_lock = threading.RLock()
        self._submitted_frames = 0
        self._written_frames = 0
        self._dropped_frames = 0
        self._write_errors = 0
        self._bytes_written = 0
        self._peak_queue_depth = 0
        self._is_recording = False
        self._finalized = False
        self._partial_cleaned = False
        self._worker_thread: threading.Thread | None = None

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def is_recording(self) -> bool:
        with self._stats_lock:
            return self._is_recording

    @property
    def is_finalized(self) -> bool:
        with self._stats_lock:
            return self._finalized

    @property
    def partial_dir(self) -> Path:
        return self._partial_dir

    @property
    def final_dir(self) -> Path:
        return self._final_dir

    @property
    def video_path(self) -> Path | None:
        return self._final_video_path if self._finalized else self._partial_video_path

    @property
    def frames_csv_path(self) -> Path | None:
        return self._final_csv_path if self._finalized else self._partial_csv_path

    @property
    def submitted_frames(self) -> int:
        with self._stats_lock:
            return self._submitted_frames

    @property
    def written_frames(self) -> int:
        with self._stats_lock:
            return self._written_frames

    @property
    def dropped_frames(self) -> int:
        with self._stats_lock:
            return self._dropped_frames

    @property
    def write_errors(self) -> int:
        with self._stats_lock:
            return self._write_errors

    def _open_negotiated_writer(self) -> None:
        """Negotiate MJPG .avi -> mp4v .mp4 -> RAW_BGR .rawframes fallback."""
        for fourcc_name, ext in self._codec_candidates:
            candidate_path = self._partial_dir / f"{self._camera_id}_raw.partial{ext}"
            if fourcc_name in ("RAW_RGB", "RAW_BGR"):
                raw_fh = candidate_path.open("wb", buffering=1024 * 1024)
                header = RAW_FALLBACK_HEADER_STRUCT.pack(
                    RAW_BGR_MAGIC if fourcc_name == "RAW_BGR" else RAW_FALLBACK_MAGIC,
                    self._width,
                    self._height,
                    3,
                )
                raw_fh.write(header)
                self._raw_fallback_fh = raw_fh
                self._codec_fourcc = fourcc_name
                self._container_ext = ext
                self._partial_video_path = candidate_path
                return

            fourcc_int = cv2.VideoWriter_fourcc(*fourcc_name)
            if self._video_writer_factory is not None:
                writer = self._video_writer_factory(
                    str(candidate_path),
                    fourcc_int,
                    self._target_fps,
                    (self._width, self._height),
                )
            else:
                writer = None
                if fourcc_name == "MJPG":
                    try:
                        writer = _EncodedMjpegWriter(
                            str(candidate_path), self._target_fps, (self._width, self._height),
                        )
                    except (cv2.error, AttributeError):
                        writer = None
                if writer is None or not writer.isOpened():
                    if writer is not None:
                        writer.release()
                    writer = cv2.VideoWriter(
                        str(candidate_path), fourcc_int, self._target_fps,
                        (self._width, self._height),
                    )

            if writer is not None and writer.isOpened():
                self._video_writer = writer
                self._codec_backend = (
                    writer.getBackendName() if hasattr(writer, "getBackendName") else "injected"
                )
                self._codec_fourcc = fourcc_name
                self._container_ext = ext
                self._partial_video_path = candidate_path
                return

            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            if candidate_path.exists():
                try:
                    candidate_path.unlink()
                except OSError:
                    pass

        raise RuntimeError(
            f"Unable to initialize video writer for camera {self._camera_id!r} "
            f"across candidates {self._codec_candidates!r}"
        )

    def start(self) -> None:
        """Create `.partial` directory, negotiate VideoWriter, and launch writer thread."""
        with self._stats_lock:
            if self._is_recording:
                return
            if self._finalized:
                raise RuntimeError("Cannot restart a finalized StreamingVideoRecorder")
            if self.frame_pool.in_use:
                raise RuntimeError("Cannot restart while the video writer is still draining")

        if self._partial_dir.exists():
            shutil.rmtree(self._partial_dir, ignore_errors=True)
        self._partial_dir.mkdir(parents=True, exist_ok=True)

        self._open_negotiated_writer()

        self._partial_csv_path = self._partial_dir / f"{self._camera_id}_frames.csv.partial"
        self._csv_fh = self._partial_csv_path.open("w", encoding="utf-8", buffering=65536)
        self._csv_fh.write(",".join(FRAME_INDEX_CSV_COLUMNS) + "\n")

        self._slot_frames = self.frame_pool.ensure_allocated()

        with self._stats_lock:
            self._is_recording = True
            self.frame_pool.in_use = True

        if isinstance(self._video_writer, _EncodedMjpegWriter):
            self._encode_threads = [threading.Thread(
                target=self._encoder_loop, name=f"P3-Jpeg-{index}", daemon=True,
            ) for index in range(2)]
            for thread in self._encode_threads:
                thread.start()
        self._worker_thread = threading.Thread(
            target=self._writer_loop,
            name=f"P3-VideoRecorder-{self._camera_id}",
            daemon=True,
        )
        self._worker_thread.start()

    def submit_frame(self, packet: VisionFramePacket) -> bool:
        """Copy borrowed pixels into an exclusive slot; default never waits for space.

        submitted = written + dropped + write_errors + pending/in-flight. Invalid
        pixels count as a write error, with the acquired slot returned immediately.
        """
        with self._submit_lock:
            with self._stats_lock:
                if not self._is_recording:
                    return False
                self._submitted_frames += 1
            if not self._pending_slots.acquire(blocking=False):
                with self._stats_lock:
                    self._dropped_frames += 1
                return False
            try:
                slot_idx = self._free_slots.get(block=self._block_timeout_s > 0.0,
                                                timeout=self._block_timeout_s or None)
            except queue.Empty:
                self._pending_slots.release()
                with self._stats_lock:
                    self._dropped_frames += 1
                return False

            try:
                src = packet.pixels
                slot = self._slot_frames[slot_idx]
                if src.shape != slot.shape or src.dtype != np.uint8:
                    raise ValueError("Recorder requires native uint8 HxWx3 pixels")
                if packet.pixel_format not in ("RGB", "BGR"):
                    raise ValueError("Recorder requires RGB or BGR pixels")
                target_format = "RGB" if self._codec_fourcc == "RAW_RGB" else "BGR"
                if packet.pixel_format == target_format:
                    np.copyto(slot, src)
                else:
                    cv2.cvtColor(src, cv2.COLOR_BGR2RGB, dst=slot)
                record = FrameTimestampRecord(
                    seq_num=int(packet.seq_num), camera_id=packet.camera_id,
                    t_host_mono_ns=int(packet.t_host_mono_ns),
                    timestamp_s=float(packet.timestamp_s), width=self._width,
                    height=self._height, synthetic_hand_present=packet.synthetic_hand_present,
                )
                if isinstance(self._video_writer, _EncodedMjpegWriter):
                    job = _EncodedFrame(self._encode_order, slot_idx, record)
                    self._encode_order += 1
                    # Both queues have room by the native/pending admission limits.
                    self._encode_queue.put_nowait(job)
                    self._write_queue.put_nowait(job)
                else:
                    self._slot_records[slot_idx] = record
                    self._write_queue.put_nowait(slot_idx)
            except Exception:
                self._slot_records[slot_idx] = None
                self._free_slots.put_nowait(slot_idx)
                self._pending_slots.release()
                with self._stats_lock:
                    self._write_errors += 1
                return False
            with self._stats_lock:
                self._peak_queue_depth = max(self._peak_queue_depth, self._write_queue.qsize())
            return True

    def _encoder_loop(self) -> None:
        while (job := self._encode_queue.get()) is not None:
            packet = None
            try:
                packet = self._video_writer.encode(self._slot_frames[job.slot_idx])
            except Exception as exc:
                # Store text only: exception tracebacks can retain this recorder
                # and its native buffers through cycles during repeated failures.
                job.error = f"{type(exc).__name__}: {exc}"
            size = 0 if packet is None else int(packet.nbytes)
            buffered = 0 < size <= self.frame_pool.encoded_budget_bytes
            with self._encoded_condition:
                # Reserve in capture order: a later result must never take the
                # last credits while the muxer is waiting for an earlier result.
                self._encoded_condition.wait_for(lambda buffered=buffered, size=size: (
                    job.order == self._next_publish_order
                    and (not buffered or (
                        self._encoded_bytes + size <= self.frame_pool.encoded_budget_bytes
                        and self._encoded_frames < self._encoded_capacity
                    ))
                ))
                if buffered:
                    job.reserved_bytes = size
                    self._encoded_bytes += size
                    self._encoded_frames += 1
                    self._peak_encoded_bytes = max(self._peak_encoded_bytes, self._encoded_bytes)
                    self._peak_encoded_frames = max(self._peak_encoded_frames, self._encoded_frames)
                job.packet = packet
                packet = None
                self._next_publish_order += 1
                job.ready.set()
                self._encoded_condition.notify_all()
            if size and not buffered:
                # Oversized packets (or a zero reserve) remain owned by one of
                # only two encoder threads until consumed; never accumulate an
                # unbudgeted packet backlog or silently reject valid JPEGs.
                job.consumed.wait()
            self._free_slots.put_nowait(job.slot_idx)

    def _write_slot(self, slot_idx: int, encoded: _EncodedFrame | None = None) -> None:
        record = encoded.record if encoded is not None else self._slot_records[slot_idx]
        if encoded is None:
            self._slot_records[slot_idx] = None
        try:
            if isinstance(self._video_writer, _EncodedMjpegWriter):
                self._video_writer.write_encoded(encoded.result())
            elif self._video_writer is not None:
                self._video_writer.write(self._slot_frames[slot_idx])
            elif self._raw_fallback_fh is not None:
                self._raw_fallback_fh.write(memoryview(self._slot_frames[slot_idx]))
            else:
                raise RuntimeError("No active video writer handle")
            if self._csv_fh is not None and record is not None:
                self._csv_fh.write(record.to_csv_row() + "\n")
            with self._stats_lock:
                self._written_frames += 1
        except Exception:
            with self._stats_lock:
                self._write_errors += 1
        finally:
            if encoded is not None:
                encoded.packet = None
                with self._encoded_condition:
                    if encoded.reserved_bytes:
                        self._encoded_bytes -= encoded.reserved_bytes
                        self._encoded_frames -= 1
                    self._encoded_condition.notify_all()
                encoded.consumed.set()
            else:
                self._free_slots.put_nowait(slot_idx)
            self._pending_slots.release()

    def _writer_loop(self) -> None:
        while True:
            item = self._write_queue.get()
            if item is None:
                break
            if isinstance(item, _EncodedFrame):
                self._write_slot(item.slot_idx, item)
            else:
                self._write_slot(item)
        for thread in self._encode_threads:
            thread.join()
        self._encode_threads.clear()

    def stop_and_finalize(self, timeout_s: float = 10.0) -> VideoRecordingSummary:
        """Drain bounded write queue, fsync files, and atomically move `.partial` to final path."""
        with self._submit_lock:
            with self._stats_lock:
                if self._finalized:
                    return self.snapshot_summary()
                was_recording = self._is_recording
                self._is_recording = False
            if was_recording:
                for _ in self._encode_threads:
                    self._encode_queue.put_nowait(None)
                self._write_queue.put_nowait(None)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout_s)
            if self._worker_thread.is_alive():
                # Keep handles and pool owned by this recorder. A later close can
                # finish draining; never close files beneath a still-running writer.
                raise TimeoutError("Video writer is still draining; recording remains partial")
            self._worker_thread = None

        if self._video_writer is not None:
            try:
                self._video_writer.release()
            except Exception:
                pass
            self._video_writer = None

        if self._raw_fallback_fh is not None:
            _fsync_file_safely(self._raw_fallback_fh)
            try:
                self._raw_fallback_fh.close()
            except Exception:
                pass
            self._raw_fallback_fh = None

        if self._csv_fh is not None:
            _fsync_file_safely(self._csv_fh)
            try:
                self._csv_fh.close()
            except Exception:
                pass
            self._csv_fh = None

        total_bytes = 0
        if self._partial_video_path is not None and self._partial_video_path.exists():
            _fsync_path_safely(self._partial_video_path)
            staged_video = self._partial_dir / f"{self._camera_id}_raw{self._container_ext}"
            os.replace(self._partial_video_path, staged_video)
            self._partial_video_path = staged_video

        if self._partial_csv_path is not None and self._partial_csv_path.exists():
            _fsync_path_safely(self._partial_csv_path)
            staged_csv = self._partial_dir / f"{self._camera_id}_frames.csv"
            os.replace(self._partial_csv_path, staged_csv)
            self._partial_csv_path = staged_csv

        if self._partial_dir.exists():
            self._videos_root.mkdir(parents=True, exist_ok=True)
            if not self._final_dir.exists():
                os.replace(self._partial_dir, self._final_dir)
            else:
                for item in list(self._partial_dir.iterdir()):
                    os.replace(item, self._final_dir / item.name)
                try:
                    self._partial_dir.rmdir()
                except OSError:
                    shutil.rmtree(self._partial_dir, ignore_errors=True)
            _fsync_path_safely(self._videos_root)

        final_vid = self._final_dir / f"{self._camera_id}_raw{self._container_ext}"
        final_csv = self._final_dir / f"{self._camera_id}_frames.csv"
        if final_vid.is_file():
            self._final_video_path = final_vid
            total_bytes += int(final_vid.stat().st_size)
        if final_csv.is_file():
            self._final_csv_path = final_csv
            total_bytes += int(final_csv.stat().st_size)

        partial_cleaned = not self._partial_dir.exists()
        with self._stats_lock:
            self._bytes_written = total_bytes
            self._finalized = True
            self.frame_pool.in_use = False
            self._partial_cleaned = partial_cleaned

        return self.snapshot_summary()

    def snapshot_summary(self) -> VideoRecordingSummary:
        """Return a thread-safe snapshot of current or finalized recording metrics."""
        with self._stats_lock:
            finalized = self._finalized
            vid_path = self._final_video_path if finalized else self._partial_video_path
            csv_path = self._final_csv_path if finalized else self._partial_csv_path
            return VideoRecordingSummary(
                session_id=self._session_id,
                camera_id=self._camera_id,
                enabled=True,
                codec_fourcc=self._codec_fourcc,
                container_ext=self._container_ext,
                video_path=str(vid_path) if vid_path is not None else None,
                frames_csv_path=str(csv_path) if csv_path is not None else None,
                width=self._width,
                height=self._height,
                target_fps=self._target_fps,
                submitted_frames=self._submitted_frames,
                written_frames=self._written_frames,
                dropped_frames=self._dropped_frames,
                bytes_written=self._bytes_written,
                write_errors=self._write_errors,
                peak_queue_depth=self._peak_queue_depth,
                finalized=finalized,
                partial_cleaned=self._partial_cleaned,
                codec_backend=self._codec_backend,
                buffer_bytes=(self.frame_pool.allocated_bytes
                              + self.frame_pool.encoded_budget_bytes),
                buffer_capacity=self._queue_capacity,
                buffer_budget_bytes=self.frame_pool.budget_bytes,
                native_buffer_bytes=self.frame_pool.allocated_bytes,
                encoded_buffer_budget_bytes=self.frame_pool.encoded_budget_bytes,
                peak_encoded_buffer_bytes=self._peak_encoded_bytes,
                peak_encoded_buffer_frames=self._peak_encoded_frames,
            )

    def close(self) -> VideoRecordingSummary:
        """Idempotently stop and finalize the video recorder."""
        return self.stop_and_finalize()


__all__ = [
    "DEFAULT_CODEC_CANDIDATES",
    "FRAME_INDEX_CSV_COLUMNS",
    "FrameTimestampRecord",
    "RAW_FALLBACK_HEADER_STRUCT",
    "RAW_FALLBACK_MAGIC",
    "StreamingVideoRecorder",
    "VideoFramePool",
    "VideoRecordingSummary",
    "iter_frame_timestamp_records",
    "load_frame_timestamp_records",
]
