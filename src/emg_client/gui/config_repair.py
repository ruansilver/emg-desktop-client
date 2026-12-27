"""Interactive recovery for settings that cannot be migrated without a user choice."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from emg_client.config.models import (
    DISCRETE_MAX_SESSION_DURATION_SEC,
    AppConfig,
    CloudPlatformConfig,
    ConfigValidationError,
    LegacyConfigConflict,
)
from emg_client.emg.filter_config import EmgPipelineConfig
from emg_client.gui.controller import _save_settings
from emg_client.gui.theme import apply_widget_theme
from emg_client.platform_adapters.packaged_runtime import packaged_data_root
from emg_client.storage.sqlite_repo import can_migrate_platform


def load_startup_config(path: Path, *, default_settings: bool = False) -> AppConfig | None:
    """Keep the bytes that produced the draft until the operator confirms or cancels."""
    try:
        original = path.read_bytes()
        config = AppConfig.from_json_bytes(original)
    except LegacyConfigConflict as conflict:
        dialog = ConfigRepairDialog(path, original, conflict)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.saved_config is None:
            return None
        config = dialog.saved_config
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        QMessageBox.critical(None, "无法加载配置", f"{path}\n{exc}")
        return None
    # Earlier releases persisted the development URL even for ordinary GUI users.
    # Keep explicit --config profiles intact, including local development setups.
    if default_settings and config.cloud.base_url == "http://127.0.0.1:8080/api/v1":
        root = config.data_root_dir
        if getattr(sys, "frozen", False):
            root = packaged_data_root(root, path)
        if can_migrate_platform(root):
            config.cloud.base_url = CloudPlatformConfig().base_url
    return config


class ConfigRepairDialog(QDialog):
    def __init__(self, path: Path, original: bytes, conflict: LegacyConfigConflict) -> None:
        super().__init__()
        self.path = path
        self.original = original
        self.conflict = conflict
        self.saved_config: AppConfig | None = None
        self.setWindowTitle("修正旧版采集配置")
        self.setMinimumWidth(500)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        title = QLabel("确认实验参数后进入工作台")
        title.setProperty("role", "heading")
        layout.addWidget(title)
        source = QLabel(str(path))
        source.setTextFormat(Qt.TextFormat.PlainText)
        source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        source.setWordWrap(True)
        source.setProperty("role", "muted")
        layout.addWidget(source)
        reason = QLabel(str(conflict))
        reason.setTextFormat(Qt.TextFormat.PlainText)
        reason.setWordWrap(True)
        layout.addWidget(reason)

        form = QFormLayout()
        self.fields: dict[str, QLineEdit] = {}

        def field(key: str, label: str, value: float) -> None:
            # Preserve exact source values, including those outside the new legal range.
            edit = QLineEdit(str(value))
            edit.setAccessibleName(label)
            edit.textChanged.connect(self._refresh)
            form.addRow(label, edit)
            self.fields[key] = edit

        if conflict.bandpass_limit is not None:
            emg = conflict.draft.emg
            field("bandpass_low_hz", "低截止频率 (Hz)", emg.bandpass_low_hz)
            field("bandpass_high_hz", "高截止频率 (Hz)", emg.bandpass_high_hz)
        if conflict.timing:
            d = conflict.draft.discrete
            field("max_session_duration_sec", "单场时长上限 (秒)", d.max_session_duration_sec)
            field("start_pause_sec", "开始停顿 (秒)", d.start_pause_sec)
            field("prepare_countdown_sec", "准备倒计时 (秒)", d.prepare_countdown_sec)
            field("action_window_sec", "动作窗口 (秒)", d.action_window_sec)
            if d.sub_mode == "fast_transition":
                field("fast_transition_delay_sec", "切换延迟 (秒)", d.fast_transition_delay_sec)
            field("max_actions_per_session", "试次数", d.max_actions_per_session)
        layout.addLayout(form)
        self.feedback = QLabel()
        self.feedback.setTextFormat(Qt.TextFormat.PlainText)
        self.feedback.setWordWrap(True)
        self.feedback.setProperty("role", "danger")
        layout.addWidget(self.feedback)
        note = QLabel("保存前会在同一目录备份原文件（.bak）。取消将退出，不改动文件。")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        layout.addWidget(note)
        buttons = QDialogButtonBox()
        self.save = buttons.addButton("备份并保存", QDialogButtonBox.ButtonRole.AcceptRole)
        self.save.setProperty("role", "accent")
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        apply_widget_theme(self, conflict.draft.gui.theme)
        self._refresh()

    def _candidate(self) -> AppConfig:
        emg = self.conflict.draft.emg
        discrete = self.conflict.draft.discrete
        values = {}
        for key, edit in self.fields.items():
            whole = key in ("max_session_duration_sec", "max_actions_per_session")
            try:
                value = int(edit.text()) if whole else float(edit.text())
                if not whole and not math.isfinite(value):
                    raise ValueError
            except ValueError as exc:
                kind = "整数" if whole else "有限数值"
                raise ConfigValidationError(f"{edit.accessibleName()} 请输入{kind}。") from exc
            values[key] = value
        limit = self.conflict.bandpass_limit
        if limit is not None:
            low, high = values.pop("bandpass_low_hz"), values.pop("bandpass_high_hz")
            if not 0.1 <= low < high <= limit:
                raise ConfigValidationError(f"请设置有效的带通范围，高截止最多为 {limit:g} Hz。")
            if low != round(low, 1) or high != round(high, 1):
                raise ConfigValidationError("工作台的截止频率只支持一位小数，请确认频率。")
            emg = replace(emg, bandpass_low_hz=low, bandpass_high_hz=high)
        if self.conflict.timing:
            discrete = replace(discrete, **values)
            # Match the workbench controls. Never silently round or clamp the repair.
            if not 30 <= discrete.max_session_duration_sec <= DISCRETE_MAX_SESSION_DURATION_SEC:
                raise ConfigValidationError(
                    f"工作台单场时长上限为 30 至 {DISCRETE_MAX_SESSION_DURATION_SEC} 秒。"
                )
            for key in ("start_pause_sec", "prepare_countdown_sec", "action_window_sec"):
                seconds = values[key]
                if seconds < 0.01 or seconds != round(seconds, 2):
                    label = self.fields[key].accessibleName()
                    raise ConfigValidationError(f"{label} 最少 0.01 秒，最多保留两位小数。")
            if values.get("fast_transition_delay_sec", 0) < 0:
                raise ConfigValidationError("切换延迟不能为负数。")
            maximum = discrete.max_schedulable_actions
            if not maximum:
                raise ConfigValidationError("当前无法安排一次试次，请增加单场时长或缩短时序。")
            if not 1 <= discrete.max_actions_per_session <= maximum:
                raise ConfigValidationError(f"按当前时序可排 1 至 {maximum} 次，请调整试次数。")
        cfg = replace(self.conflict.draft, emg=emg, discrete=discrete)
        cfg.validate()
        EmgPipelineConfig.from_emg_config(cfg.emg, effective_rate=True)
        return cfg

    def _refresh(self) -> None:
        try:
            self._candidate()
        except (ValueError, TypeError, OverflowError) as exc:
            self.feedback.setText(str(exc))
            self.save.setEnabled(False)
        else:
            self.feedback.clear()
            self.save.setEnabled(True)

    def _save(self) -> None:
        try:
            snapshot = self._candidate().to_dict()
            if self.path.read_bytes() != self.original:
                raise OSError("配置文件已被其他程序修改，请取消并重新打开。")
            with NamedTemporaryFile(
                dir=self.path.parent, prefix=self.path.name + ".", suffix=".bak", delete=False,
            ) as backup:
                backup.write(self.original)
                backup.flush()
                os.fsync(backup.fileno())
            _save_settings(self.path, snapshot)
            saved = AppConfig.load_json(self.path)
            if saved.to_dict() != snapshot:
                raise OSError("重新读取的配置与确认的参数不同，请取消并重新打开。")
            self.saved_config = saved
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            self.feedback.setText(f"无法保存配置。{exc}")
            return
        self.accept()
