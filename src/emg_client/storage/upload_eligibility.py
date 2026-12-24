"""Unified upload eligibility gate for EMG session bundles (08 §2.3, DEC-011/023/025-027)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

MAX_UPLOAD_DURATION_SEC: float = 3600.0
MAX_UPLOAD_SIZE_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB
_EXPECTED_SCHEMA = "emg-session-bundle"
_EXPECTED_FILE_FORMAT = "emg_session_bundle_v1"
_FORBIDDEN_VIDEO_EXTENSIONS = frozenset({".avi", ".mp4", ".mkv", ".mov", ".rawframes"})
_HASH_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class UploadEligibility:
    """Structured result of the single unified upload eligibility gate."""

    eligible: bool
    code: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "code": self.code,
            "reason": self.reason,
        }


class UploadEligibilityError(ValueError):
    """Raised when any upload entry point rejects an ineligible or corrupted session bundle."""

    def __init__(self, eligibility: UploadEligibility) -> None:
        self.eligibility = eligibility
        self.code = eligibility.code
        self.reason = eligibility.reason
        super().__init__(f"[{eligibility.code}] {eligibility.reason}")


def _norm_token(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def parse_schema_version(raw: Any) -> tuple[int, ...] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    parts: list[int] = []
    for segment in text.split("."):
        digits = ""
        for ch in segment:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            return None
        parts.append(int(digits))
    return tuple(parts)


def is_schema_v12_or_newer(manifest: dict[str, Any]) -> bool:
    parsed = parse_schema_version(manifest.get("schema_version"))
    return parsed is not None and parsed >= (1, 2)


def _evaluate_metadata(
    manifest: dict[str, Any],
    quality: dict[str, Any] | None = None,
    file_size: int | None = None,
) -> UploadEligibility:
    if not isinstance(manifest, dict):
        return UploadEligibility(
            eligible=False,
            code="bundle_corrupted",
            reason="会话清单 manifest.json 结构损坏，禁止上传",
        )
    if quality is not None and not isinstance(quality, dict):
        return UploadEligibility(
            eligible=False,
            code="bundle_corrupted",
            reason="会话质量文件 quality.json 结构损坏，禁止上传",
        )

    is_v12 = is_schema_v12_or_newer(manifest)
    schema = manifest.get("schema")
    file_format = manifest.get("file_format")
    if schema is not None and schema != _EXPECTED_SCHEMA:
        return UploadEligibility(
            eligible=False,
            code="bundle_corrupted",
            reason=f"会话包 schema 不合规（{schema!r}），禁止上传",
        )
    if file_format is not None and file_format != _EXPECTED_FILE_FORMAT:
        return UploadEligibility(
            eligible=False,
            code="bundle_corrupted",
            reason=f"会话包 file_format 不合规（{file_format!r}），禁止上传",
        )

    # 1. Mode gate (DEC-025)
    mode = _norm_token(manifest.get("mode") or "continuous")
    if mode == "emg_only":
        return UploadEligibility(
            eligible=False,
            code="local_only_emg_only",
            reason="仅肌电（emg_only）模式仅保留本地，当前平台不支持无标签包转换与上传",
        )
    if mode not in ("continuous", "discrete"):
        return UploadEligibility(
            eligible=False,
            code="local_only_unsupported_mode",
            reason=f"不支持上传的采集模式（{mode!r}），仅允许本地保存",
        )

    q = quality or {}

    # 2. Simulated source gate (DEC-027)
    if manifest.get("is_simulated_session") is True or q.get("is_simulated_session") is True:
        return UploadEligibility(
            eligible=False,
            code="local_only_simulated",
            reason="本场包含模拟数据来源（is_simulated_session=true），仅作本地测试保存，禁止上传",
        )
    if q.get("is_mock_emg") is True:
        return UploadEligibility(
            eligible=False,
            code="local_only_simulated",
            reason="本场肌电来源为模拟源（mock），仅作本地测试保存，禁止上传",
        )
    emg_kind = (
        _norm_token(manifest.get("emg_source_kind"))
        or _norm_token(q.get("emg_source_kind"))
        or _norm_token(q.get("source_kind"))
    )
    if (emg_kind and emg_kind != "ble") or (is_v12 and not emg_kind):
        return UploadEligibility(
            eligible=False,
            code="local_only_simulated",
            reason=(
                "本场肌电来源非真实 BLE 腕带"
                f"（emg_source_kind={emg_kind or 'missing'}），禁止上传"
            ),
        )
    vision_diag = (
        q.get("vision_diagnostics") if isinstance(q.get("vision_diagnostics"), dict) else {}
    )
    vis_kind = (
        _norm_token(manifest.get("vision_source_kind"))
        or _norm_token(q.get("vision_source_kind"))
        or _norm_token(vision_diag.get("source_kind"))
    )
    if (vis_kind and vis_kind != "opencv") or (is_v12 and not vis_kind):
        return UploadEligibility(
            eligible=False,
            code="local_only_simulated",
            reason=(
                "本场视觉来源非真实摄像头"
                f"（vision_source_kind={vis_kind or 'missing'}），禁止上传"
            ),
        )

    # 3. Tail integrity gate (DEC-011 / DEC-026)
    tail_integrity = _norm_token(manifest.get("tail_integrity")) or _norm_token(
        q.get("tail_integrity")
    )
    if (tail_integrity and tail_integrity != "verified") or (is_v12 and not tail_integrity):
        return UploadEligibility(
            eligible=False,
            code="local_only_integrity_unknown",
            reason=(
                f"本场尾部完整性为 {tail_integrity or 'missing'}（可能因断连或异常中断未能核实），"
                "按 DEC-011 仅保留本地、禁止上传"
            ),
        )
    closure = q.get("discrete_event_closure")
    if isinstance(closure, dict) and closure.get("complete") is False:
        return UploadEligibility(
            eligible=False,
            code="local_only_integrity_unknown",
            reason="离散事件终值闭环校验未通过（存在队列溢出丢事件），仅保留本地、禁止上传",
        )

    # 4. Recording duration gate (DEC-023: <= 3600.0 s by recording boundary)
    raw_duration = manifest.get("recording_duration_sec")
    if raw_duration is None:
        raw_duration = q.get("recording_duration_sec")
    if raw_duration is not None:
        if isinstance(raw_duration, bool) or not isinstance(raw_duration, (int, float)):
            return UploadEligibility(
                eligible=False,
                code="bundle_corrupted",
                reason=f"recording_duration_sec 非法（{raw_duration!r}），禁止上传",
            )
        dur = float(raw_duration)
        if not math.isfinite(dur) or dur < 0.0:
            return UploadEligibility(
                eligible=False,
                code="bundle_corrupted",
                reason=f"recording_duration_sec 非法（{raw_duration!r}），禁止上传",
            )
        if dur > MAX_UPLOAD_DURATION_SEC:
            return UploadEligibility(
                eligible=False,
                code="local_only_duration_exceeded",
                reason=(
                    f"本场录制时长 {dur:.1f} s 超过平台单场上限 "
                    f"{int(MAX_UPLOAD_DURATION_SEC)} s，仅保留本地保存"
                ),
            )

    # 5. Archive size gate (<= 2 GiB)
    if file_size is not None:
        if isinstance(file_size, bool) or not isinstance(file_size, int) or file_size < 0:
            return UploadEligibility(
                eligible=False,
                code="bundle_corrupted",
                reason=f"文件体积非法（{file_size!r}），禁止上传",
            )
        if file_size > MAX_UPLOAD_SIZE_BYTES:
            return UploadEligibility(
                eligible=False,
                code="local_only_size_exceeded",
                reason=(
                    f"压缩包体积 {file_size} B 超过平台 2 GiB "
                    f"（{MAX_UPLOAD_SIZE_BYTES} B）上限，仅保留本地保存"
                ),
            )

    return UploadEligibility(eligible=True, code="eligible", reason="符合平台上传准入条件")


def evaluate_zip_upload_eligibility(
    source: str | Path | BinaryIO,
    *,
    file_size: int | None = None,
    verify_member_hashes: bool = True,
) -> tuple[UploadEligibility, dict[str, Any] | None, dict[str, Any] | None]:
    """Validate a ZIP bundle on disk or open stream and run the unified eligibility gate."""
    resolved_size = file_size
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            st = path.stat()
        except OSError as exc:
            return (
                UploadEligibility(
                    eligible=False,
                    code="bundle_corrupted",
                    reason=f"无法读取会话压缩包：{exc}",
                ),
                None,
                None,
            )
        if resolved_size is None:
            resolved_size = int(st.st_size)
    else:
        if resolved_size is None:
            try:
                resolved_size = int(os.fstat(source.fileno()).st_size)
            except (OSError, AttributeError, ValueError):
                pos = source.tell()
                source.seek(0, os.SEEK_END)
                resolved_size = int(source.tell())
                source.seek(pos)

    if resolved_size is not None and resolved_size > MAX_UPLOAD_SIZE_BYTES:
        return (
            UploadEligibility(
                eligible=False,
                code="local_only_size_exceeded",
                reason=(
                    f"压缩包体积 {resolved_size} B 超过平台 2 GiB "
                    f"（{MAX_UPLOAD_SIZE_BYTES} B）上限，仅保留本地保存"
                ),
            ),
            None,
            None,
        )

    manifest: dict[str, Any] | None = None
    quality: dict[str, Any] | None = None
    try:
        with zipfile.ZipFile(source, "r") as bundle:
            infos = bundle.infolist()
            names = {info.filename for info in infos}
            for info in infos:
                name = info.filename
                if "/" in name or "\\" in name or name in ("", ".", ".."):
                    return (
                        UploadEligibility(
                            eligible=False,
                            code="bundle_corrupted",
                            reason=f"压缩包违反扁平根目录契约（包含异常路径 {name!r}）",
                        ),
                        None,
                        None,
                    )
                if Path(name).suffix.lower() in _FORBIDDEN_VIDEO_EXTENSIONS:
                    return (
                        UploadEligibility(
                            eligible=False,
                            code="bundle_corrupted",
                            reason=f"压缩包含禁止嵌入的原始视频文件 {name!r}",
                        ),
                        None,
                        None,
                    )
            if "manifest.json" not in names:
                return (
                    UploadEligibility(
                        eligible=False,
                        code="bundle_corrupted",
                        reason="压缩包缺少必需清单 manifest.json",
                    ),
                    None,
                    None,
                )
            raw_manifest = json.loads(bundle.read("manifest.json").decode("utf-8"))
            if not isinstance(raw_manifest, dict):
                return (
                    UploadEligibility(
                        eligible=False,
                        code="bundle_corrupted",
                        reason="manifest.json 根节点不是 JSON 对象",
                    ),
                    None,
                    None,
                )
            manifest = raw_manifest
            if is_schema_v12_or_newer(manifest):
                if manifest.get("schema") != _EXPECTED_SCHEMA:
                    return (
                        UploadEligibility(
                            eligible=False,
                            code="bundle_corrupted",
                            reason=f"1.2 会话清单 schema 不合规（{manifest.get('schema')!r}）",
                        ),
                        manifest,
                        None,
                    )
                if manifest.get("file_format") != _EXPECTED_FILE_FORMAT:
                    return (
                        UploadEligibility(
                            eligible=False,
                            code="bundle_corrupted",
                            reason=(
                                "1.2 会话清单 file_format 不合规"
                                f"（{manifest.get('file_format')!r}）"
                            ),
                        ),
                        manifest,
                        None,
                    )

            if "quality.json" in names:
                raw_quality = json.loads(bundle.read("quality.json").decode("utf-8"))
                if not isinstance(raw_quality, dict):
                    return (
                        UploadEligibility(
                            eligible=False,
                            code="bundle_corrupted",
                            reason="quality.json 根节点不是 JSON 对象",
                        ),
                        manifest,
                        None,
                    )
                quality = raw_quality

            # Verify declared file descriptors, sizes, and SHA-256 digests in O(1) memory
            declared_files = manifest.get("files")
            declared_by_path: dict[str, dict[str, Any]] = {}
            if declared_files is not None:
                if not isinstance(declared_files, list):
                    return (
                        UploadEligibility(
                            eligible=False,
                            code="bundle_corrupted",
                            reason="manifest.files 格式损坏",
                        ),
                        manifest,
                        quality,
                    )
                for item in declared_files:
                    if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                        return (
                            UploadEligibility(
                                eligible=False,
                                code="bundle_corrupted",
                                reason="manifest.files 包含无效成员描述",
                            ),
                            manifest,
                            quality,
                        )
                    member_path = item["path"]
                    if member_path not in names:
                        return (
                            UploadEligibility(
                                eligible=False,
                                code="bundle_corrupted",
                                reason=f"压缩包缺失 manifest 声明成员 {member_path!r}",
                            ),
                            manifest,
                            quality,
                        )
                    declared_by_path[member_path] = item
            elif is_schema_v12_or_newer(manifest):
                return (
                    UploadEligibility(
                        eligible=False,
                        code="bundle_corrupted",
                        reason="1.2 会话清单缺少必需的 files 成员声明",
                    ),
                    manifest,
                    quality,
                )

            if verify_member_hashes:
                for info in infos:
                    if info.filename == "manifest.json":
                        continue
                    desc = declared_by_path.get(info.filename)
                    need_hash = bool(desc and desc.get("sha256"))
                    hasher = hashlib.sha256() if need_hash else None
                    actual_size = 0
                    with bundle.open(info, "r") as member:
                        while chunk := member.read(_HASH_CHUNK_BYTES):
                            actual_size += len(chunk)
                            if hasher is not None:
                                hasher.update(chunk)
                    if desc is not None:
                        expected_size = desc.get("size_bytes")
                        if expected_size is not None and actual_size != int(expected_size):
                            return (
                                UploadEligibility(
                                    eligible=False,
                                    code="bundle_corrupted",
                                    reason=(
                                        f"成员 {info.filename!r} 大小不一致："
                                        f"实际 {actual_size} B != 清单 {expected_size} B"
                                    ),
                                ),
                                manifest,
                                quality,
                            )
                        if hasher is not None and hasher.hexdigest() != str(desc["sha256"]).lower():
                            return (
                                UploadEligibility(
                                    eligible=False,
                                    code="bundle_corrupted",
                                    reason=f"成员 {info.filename!r} SHA-256 校验失败（文件损坏）",
                                ),
                                manifest,
                                quality,
                            )
    except (
        OSError,
        zipfile.BadZipFile,
        zlib.error,
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        ValueError,
        NotImplementedError,
    ) as exc:
        return (
            UploadEligibility(
                eligible=False,
                code="bundle_corrupted",
                reason=f"会话压缩包损坏或校验失败：{exc}",
            ),
            manifest,
            quality,
        )

    eligibility = _evaluate_metadata(manifest, quality, resolved_size)
    return eligibility, manifest, quality


def evaluate_upload_eligibility(
    manifest: dict[str, Any] | str | Path | BinaryIO,
    quality: dict[str, Any] | None = None,
    file_size: int | None = None,
    *,
    verify_member_hashes: bool = True,
) -> UploadEligibility:
    """Single unified upload eligibility gate (pure dict check or full ZIP verification)."""
    if isinstance(manifest, (str, Path)) or hasattr(manifest, "read"):
        eligibility, _, _ = evaluate_zip_upload_eligibility(
            manifest,  # type: ignore[arg-type]
            file_size=file_size,
            verify_member_hashes=verify_member_hashes,
        )
        return eligibility
    return _evaluate_metadata(manifest, quality, file_size)


def evaluate_ledger_record_fast(record: Any) -> UploadEligibility:
    """Fast metadata-only pre-check from LocalSessionRecord (no ZIP disk I/O on caller thread)."""
    quality = record.quality if isinstance(getattr(record, "quality", None), dict) else {}
    manifest_hint: dict[str, Any] = {
        "mode": getattr(record, "mode", "continuous"),
    }
    if "schema_version" in quality:
        manifest_hint["schema_version"] = quality["schema_version"]
    for key in (
        "emg_source_kind",
        "vision_source_kind",
        "is_simulated_session",
        "tail_integrity",
        "recording_duration_sec",
    ):
        if key in quality:
            manifest_hint[key] = quality[key]
    if "emg_source_kind" not in manifest_hint:
        src = _norm_token(getattr(record, "source_kind", ""))
        if src and src != "unknown":
            manifest_hint["emg_source_kind"] = src
    return _evaluate_metadata(
        manifest_hint,
        quality,
        getattr(record, "size_bytes", None),
    )


__all__ = [
    "MAX_UPLOAD_DURATION_SEC",
    "MAX_UPLOAD_SIZE_BYTES",
    "UploadEligibility",
    "UploadEligibilityError",
    "evaluate_ledger_record_fast",
    "evaluate_upload_eligibility",
    "evaluate_zip_upload_eligibility",
    "is_schema_v12_or_newer",
    "parse_schema_version",
]
