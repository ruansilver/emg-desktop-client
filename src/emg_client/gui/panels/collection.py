"""Three-mode collection task controls (continuous, discrete, emg_only) with dynamic bounds."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from emg_client.config.models import (
    DISCRETE_MAX_SESSION_DURATION_SEC,
    ConfigValidationError,
    DiscreteCollectionConfig,
)
from emg_client.gui.components import (
    CollapsibleSectionCard,
    DraggableTrialListWidget,
    LabeledSliderSpin,
)
from emg_client.gui.panels.controls import combo
from emg_client.gui.panels.motion_tuning import MotionTuningPanel
from emg_client.vision.discrete_gesture import (
    SUPPORTED_ASSET_EXTENSIONS,
    DiscreteTrialPlan,
    GestureLabelCatalog,
)

_END_ON_DISCONNECT = "腕带断开后，本场结束并尝试保存已采数据。"


def _format_mmss(total_sec: int) -> str:
    mins, secs = divmod(max(0, int(total_sec)), 60)
    return f"{mins:02d}:{secs:02d}"


class CollectionTaskPanel(CollapsibleSectionCard):
    """Edit collection settings and snapshot the exact displayed plan when starting."""

    changed = Signal()
    mode_changed = Signal(str)
    start_requested = Signal(object)
    stop_requested = Signal()
    readiness_action_requested = Signal(str)

    def __init__(
        self,
        config: DiscreteCollectionConfig,
        *,
        collection_mode: str = "continuous",
        emg_only_auto_resume: bool = False,
    ) -> None:
        super().__init__("采集任务与试次", "待采集", expanded=True)
        self.config = config
        self.catalog = GestureLabelCatalog.from_config(config)
        self._readiness_action_key = ""

        initial_mode = (
            collection_mode
            if collection_mode in ("continuous", "discrete", "emg_only")
            else "continuous"
        )
        # Core session fields & primary CTA mounted inside the pinned workbench bar.
        self.mode = combo(
            "采集模式",
            (
                ("连续采集", "continuous"),
                ("离散手势", "discrete"),
                ("仅采集肌电", "emg_only"),
            ),
            initial_mode,
        )
        self.emg_only_auto_resume = QCheckBox("断连后自动续录")
        self.emg_only_auto_resume.setChecked(
            bool(emg_only_auto_resume and initial_mode == "emg_only")
        )
        self.subject_id = QLineEdit()
        self.subject_id.setPlaceholderText("受试者 ID (可选)")
        self.subject_id.setMinimumWidth(118)
        self.subject_id.setMaximumWidth(180)
        self.hand_side = combo("采集手", (("右手", "right"), ("左手", "left")), "right")

        self.task_fields = QWidget()
        fields_layout = QHBoxLayout(self.task_fields)
        fields_layout.setContentsMargins(0, 0, 0, 0)
        fields_layout.setSpacing(8)
        for caption, widget in (
            ("模式", self.mode),
            ("受试者", self.subject_id),
            ("采集手", self.hand_side),
        ):
            lbl = QLabel(caption)
            lbl.setProperty("role", "caption")
            fields_layout.addWidget(lbl)
            fields_layout.addWidget(widget)
        fields_layout.addWidget(self.emg_only_auto_resume)

        self.start_button = QPushButton("开始采集")
        self.start_button.setProperty("role", "accent")
        self.start_button.setMinimumHeight(34)
        self.start_button.setMinimumWidth(96)
        self.start_button.clicked.connect(self._start)

        self.stop_button = QPushButton("停止采集")
        self.stop_button.setProperty("role", "danger")
        self.stop_button.setMinimumHeight(34)
        self.stop_button.setMinimumWidth(96)
        self.stop_button.clicked.connect(self.stop_requested)

        self.readiness_label = QLabel("就绪")
        self.readiness_label.setProperty("role", "muted")
        self.readiness_label.setWordWrap(False)
        self.readiness_label.setMinimumWidth(0)
        self.readiness_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.readiness_action = QPushButton()
        self.readiness_action.setProperty("role", "ghost")
        self.readiness_action.hide()
        self.readiness_action.clicked.connect(
            lambda: self.readiness_action_requested.emit(self._readiness_action_key)
        )

        # Own detached surfaces until the workbench layouts reparent them.
        # A standalone panel must not leave them to unordered PySide exit cleanup.
        self.task_bar = QFrame(self)
        self.task_bar.setObjectName("workbenchTaskBar")
        bar_layout = QHBoxLayout(self.task_bar)
        bar_layout.setContentsMargins(16, 8, 16, 8)
        bar_layout.setSpacing(12)
        bar_layout.addWidget(self.task_fields)
        bar_layout.addWidget(self.readiness_label, 1)
        bar_layout.addWidget(self.readiness_action)
        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        cta_row.addWidget(self.start_button)
        cta_row.addWidget(self.stop_button)
        bar_layout.addLayout(cta_row)

        # Secondary settings hosted inside the collapsible task drawer section.
        self.discrete_section = QWidget(self)
        discrete_layout = QVBoxLayout(self.discrete_section)
        discrete_layout.setContentsMargins(0, 2, 0, 0)
        discrete_layout.setSpacing(8)
        discrete_title = QLabel("离散试次编排", self.discrete_section)
        discrete_title.setProperty("role", "sectionTitle")
        discrete_layout.addWidget(discrete_title)

        self.timing_section = self._build_timing_section()
        self.motion_section = MotionTuningPanel(config)
        self.motion_section.setParent(self)
        self.motion_mode = self.motion_section.mode
        self.catalog_section = self._build_catalog_section()

        # Timing edits that fit no trials must stay out of the shared AppConfig.
        self._pending_timing: dict[str, str | float | int] = {}
        self._preferred_count = config.max_actions_per_session
        self.trial_count = QSpinBox()
        self.trial_count.setAccessibleName("试次数")
        self.trial_count.setKeyboardTracking(False)
        self.trial_count.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.trial_count.setMinimumWidth(84)
        self.strategy = combo(
            "生成顺序",
            (("均衡随机", "balanced_random"), ("顺序排列", "sequential")),
            "balanced_random",
        )
        self.strategy.setMinimumWidth(0)
        self.strategy.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.generate_button = QPushButton("生成列表")
        self.generate_button.setProperty("role", "accent")
        self.generate_button.clicked.connect(self.generate_trials)

        generation = QHBoxLayout()
        generation.setSpacing(6)
        count_lbl = QLabel("试次数")
        count_lbl.setProperty("role", "caption")
        generation.addWidget(count_lbl)
        generation.addWidget(self.trial_count)
        generation.addWidget(self.strategy, 1)

        self.trial_list = DraggableTrialListWidget()
        self.trial_list.setFixedHeight(144)
        self.trial_list.setMinimumWidth(0)
        discrete_layout.addLayout(generation)
        discrete_layout.addWidget(self.generate_button)
        discrete_layout.addWidget(self.trial_list)
        self.plan_status = QLabel()
        self.plan_status.setProperty("role", "caption")
        self.plan_status.setWordWrap(True)
        discrete_layout.addWidget(self.plan_status)

        self.error = QLabel()
        self.error.setWordWrap(True)
        self.error.setProperty("role", "danger")
        self.error.hide()

        self.continuous_hint = QLabel(
            "连续采集没有定时上限。单场超过 1 小时只能保存在本机。" + _END_ON_DISCONNECT
        )
        self.emg_only_hint = QLabel()
        self.discrete_hint = QLabel(
            "动作已开始但到时仍未停稳，只保留时间记录，不计入完整试次。" + _END_ON_DISCONNECT
        )
        for hint in (self.continuous_hint, self.emg_only_hint, self.discrete_hint):
            hint.setProperty("role", "caption")
            hint.setWordWrap(True)
        for section in (self.discrete_hint, self.timing_section, self.catalog_section):
            discrete_layout.addWidget(section)

        self.body_layout.addWidget(self.error)
        self.body_layout.addWidget(self.continuous_hint)
        self.body_layout.addWidget(self.emg_only_hint)
        self.body_layout.addWidget(self.discrete_section)

        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.emg_only_auto_resume.toggled.connect(self._auto_resume_toggled)
        self.trial_list.order_changed.connect(self.changed)
        self.trial_count.valueChanged.connect(self._set_trial_count)
        self.strategy.currentIndexChanged.connect(self._plan_changed)
        self._sync_discrete_bounds()
        self._mode_changed()
        self.set_active(False)

    @property
    def current_mode(self) -> str:
        return str(self.mode.currentData() or "continuous")

    def set_readiness_hint(
        self,
        text: str,
        *,
        tone: str = "muted",
        action_label: str | None = None,
        action_key: str = "",
    ) -> None:
        role = tone if tone in {"danger", "positive", "warning"} else "muted"
        self.readiness_label.setText(text)
        if self.readiness_label.property("role") != role:
            self.readiness_label.setProperty("role", role)
            self.readiness_label.style().unpolish(self.readiness_label)
            self.readiness_label.style().polish(self.readiness_label)
        self._readiness_action_key = action_key
        if action_label:
            self.readiness_action.setText(action_label)
            self.readiness_action.show()
        else:
            self.readiness_action.hide()

    def _build_timing_section(self) -> CollapsibleSectionCard:
        section = CollapsibleSectionCard("动作时序与节奏", expanded=False, subtle=True)
        self.sub_mode = combo(
            "完成后切换",
            (("快速流转", "fast_transition"), ("固定窗口", "fixed_window")),
            self.config.sub_mode,
        )
        self.sub_mode.setMinimumWidth(0)
        self.sub_mode.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setSpacing(6)
        form.addRow("完成后切换", self.sub_mode)
        section.body_layout.addLayout(form)
        self.sub_mode.currentIndexChanged.connect(
            lambda: self._set_timing("sub_mode", self.sub_mode.currentData())
        )
        self.max_session_duration = LabeledSliderSpin(
            "单场时长上限",
            30,
            DISCRETE_MAX_SESSION_DURATION_SEC,
            self.config.max_session_duration_sec,
            suffix=" s",
        )
        self.max_session_duration.value_changed.connect(
            lambda seconds: self._set_timing("max_session_duration_sec", int(seconds))
        )
        section.body_layout.addWidget(self.max_session_duration)

        for key, title in (
            ("start_pause_sec", "开始停顿"),
            ("prepare_countdown_sec", "准备倒计时"),
            ("action_window_sec", "动作窗口"),
        ):
            value = getattr(self.config, key)
            control = LabeledSliderSpin(
                title,
                0.01,
                max(value, float(DISCRETE_MAX_SESSION_DURATION_SEC)),
                value,
                decimals=2,
                suffix=" s",
            )
            control.value_changed.connect(lambda seconds, key=key: self._set_timing(key, seconds))
            section.body_layout.addWidget(control)
        return section

    def _sync_discrete_bounds(self) -> None:
        maximum = replace(self.config, **self._pending_timing).max_schedulable_actions
        # A temporary restriction must not erase the last explicit selection.
        count = min(self._preferred_count, maximum)
        with QSignalBlocker(self.trial_count):
            self.trial_count.setRange(1 if maximum else 0, maximum)
            self.trial_count.setValue(count)
        self.trial_count.setEnabled(maximum > 0)
        self.generate_button.setEnabled(maximum > 0)
        if maximum:
            for key, value in self._pending_timing.items():
                setattr(self.config, key, value)
            self._pending_timing.clear()
            self.config.max_actions_per_session = count

    def _set_timing(self, key: str, value: str | float | int) -> None:
        self._pending_timing[key] = value
        self._sync_discrete_bounds()
        self._plan_changed()

    def _set_trial_count(self, count: int) -> None:
        self._preferred_count = count
        self.config.max_actions_per_session = count
        self._plan_changed()

    def _plan_changed(self) -> None:
        self.error.hide()
        self._show_plan_status()
        self.changed.emit()

    def _build_catalog_section(self) -> CollapsibleSectionCard:
        section = CollapsibleSectionCard("手势标签与素材管理", expanded=False, subtle=True)
        self.labels = QComboBox()
        self.labels.setAccessibleName("选择手势标签")
        self.labels.setMinimumWidth(0)
        self.labels.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.label_name = QLineEdit()
        self.label_name.setAccessibleName("手势名称")
        self.label_name.setPlaceholderText("手势名称")
        self.label_name.setMinimumWidth(0)
        self.asset_display = QLineEdit()
        self.asset_display.setAccessibleName("绑定素材路径")
        self.asset_display.setPlaceholderText("可选图片或 GIF")
        self.asset_display.setReadOnly(True)
        self.asset_display.setMinimumWidth(0)
        self.choose_asset_button = QPushButton("选择素材")
        self.clear_asset_button = QPushButton("移除素材")
        self.choose_asset_button.clicked.connect(self._choose_asset)
        self.clear_asset_button.clicked.connect(self.asset_display.clear)
        asset_buttons = QHBoxLayout()
        asset_buttons.setSpacing(6)
        asset_buttons.addWidget(self.choose_asset_button, 1)
        asset_buttons.addWidget(self.clear_asset_button, 1)

        self.save_label_button = QPushButton("新增标签")
        self.delete_label_button = QPushButton("删除标签")
        self.save_label_button.clicked.connect(self._save_label)
        self.delete_label_button.clicked.connect(self._delete_label)
        edit_buttons = QHBoxLayout()
        edit_buttons.setSpacing(6)
        edit_buttons.addWidget(self.save_label_button, 1)
        edit_buttons.addWidget(self.delete_label_button, 1)
        for widget in (self.labels, self.label_name, self.asset_display):
            section.body_layout.addWidget(widget)
        section.body_layout.addLayout(asset_buttons)
        section.body_layout.addLayout(edit_buttons)
        self.labels.currentIndexChanged.connect(self._load_label)
        self.asset_display.textChanged.connect(
            lambda path: self.clear_asset_button.setEnabled(bool(path))
        )
        self._refresh_labels()
        return section

    def _refresh_labels(self, selected: int | None = None) -> None:
        with QSignalBlocker(self.labels):
            self.labels.clear()
            self.labels.addItem("新建手势标签", None)
            for label in self.catalog.active_labels():
                self.labels.addItem(f"{label.code}  {label.name}", label.code)
            self.labels.setCurrentIndex(max(0, self.labels.findData(selected)))
        self._load_label()

    def _load_label(self) -> None:
        code = self.labels.currentData()
        label = self.catalog.get_label(code) if code is not None else None
        self.label_name.setText(label.name if label else "")
        path = (label.asset_path or "") if label else ""
        self.asset_display.setText(path)
        self.asset_display.setToolTip(path)
        self.clear_asset_button.setEnabled(bool(path))
        self.delete_label_button.setEnabled(label is not None)
        self.save_label_button.setText("保存标签" if label else "新增标签")

    def _choose_asset(self) -> None:
        patterns = " ".join(f"*{suffix}" for suffix in sorted(SUPPORTED_ASSET_EXTENSIONS))
        path, _ = QFileDialog.getOpenFileName(
            self, "选择手势素材", self.asset_display.text(), f"图片和 GIF ({patterns})"
        )
        if path:
            absolute_path = str(Path(path).absolute())
            self.asset_display.setText(absolute_path)
            self.asset_display.setToolTip(absolute_path)

    def _save_label(self) -> None:
        name = self.label_name.text().strip()
        if not name:
            self._show_error("请输入手势名称。")
            self.label_name.setFocus()
            return
        code = self.labels.currentData()
        path = self.asset_display.text() or None
        try:
            if code is None:
                label = self.catalog.add_label(name, asset_path=path, verify_asset_exists=True)
            else:
                current = self.catalog.get_label(code)
                label = self.catalog.update_label(
                    code,
                    name=name,
                    asset_path=path,
                    clear_asset=path is None,
                    verify_asset_exists=path != current.asset_path,
                )
        except ConfigValidationError:
            self._show_error("请选择现有的图片或 GIF 素材。")
            return
        self._apply_catalog_change(label.code)

    def _delete_label(self) -> None:
        code = self.labels.currentData()
        if code is None:
            return
        label = self.catalog.get_label(code)
        answer = QMessageBox.question(
            self,
            "删除手势标签",
            f"删除「{label.name}」及本次列表中的对应试次？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.catalog.remove_label(code)
            self._apply_catalog_change()

    def _apply_catalog_change(self, selected: int | None = None) -> None:
        self.catalog.apply_to_config(self.config)
        self._refresh_labels(selected)
        plan = self.trial_list.plan
        if plan is not None:
            labels = {label.code: label for label in self.catalog.active_labels()}
            updated = [
                replace(
                    trial,
                    gesture_name=labels[trial.gesture_code].name,
                    asset_path=labels[trial.gesture_code].asset_path,
                )
                for trial in plan
                if trial.gesture_code in labels
            ]
            self.trial_list.set_plan(
                DiscreteTrialPlan(
                    updated,
                    strategy=plan.strategy,
                    max_actions_per_session=len(updated),
                )
                if updated
                else None
            )
            if updated and len(updated) != len(plan):
                self._preferred_count = len(updated)
                self._sync_discrete_bounds()
        self._plan_changed()

    def generate_trials(self) -> None:
        if not self.trial_count.maximum():
            return
        if not self.catalog.active_labels():
            self._show_error("请先新增手势标签。")
            return
        self._preferred_count = self.trial_count.value()
        self.trial_list.set_plan(
            DiscreteTrialPlan.generate(
                self.config,
                num_trials=self._preferred_count,
                strategy=self.strategy.currentData(),
            )
        )
        self._plan_changed()

    def _duration_estimate(self, plan: DiscreteTrialPlan) -> float:
        per_trial = self.config.prepare_countdown_sec + self.config.action_window_sec
        if self.config.sub_mode == "fast_transition":
            per_trial += self.config.fast_transition_delay_sec
        return self.config.start_pause_sec + len(plan) * per_trial

    @property
    def discrete_plan_error(self) -> str:
        if not self.trial_count.maximum():
            return "当前可排 0 个试次，请延长单场时长或缩短停顿、准备和动作窗口。"
        plan = self.trial_list.plan
        if plan is None:
            return "离散模式需先生成试次列表"
        if self._duration_estimate(plan) > self.config.max_session_duration_sec + 1e-9:
            return "列表超时，请延长单场时长或减少试次数后重新生成。"
        if (
            len(plan) != self.config.max_actions_per_session
            or plan.strategy != self.strategy.currentData()
        ):
            return "试次数或生成顺序已更改，请重新生成列表。"
        return ""

    def _update_start_button(self) -> None:
        can_start = self.current_mode != "discrete" or not self.discrete_plan_error
        self.start_button.setEnabled(self.task_fields.isEnabled() and can_start)

    def _show_plan_status(self) -> None:
        self._update_start_button()
        max_sched = self.trial_count.maximum()
        error = self.discrete_plan_error
        if not max_sched:
            self.plan_status.setText(error)
            return
        limit_text = _format_mmss(self.config.max_session_duration_sec)
        plan = self.trial_list.plan
        if plan is None:
            self.plan_status.setText(
                f"{error}（当前上限 {limit_text}，动态最多可排 {max_sched} 个试次）。"
            )
            return
        duration = self._duration_estimate(plan)
        strategy = self.strategy.itemText(self.strategy.findData(plan.strategy))
        feedback = (
            f"{strategy} · {len(plan)}/{max_sched} 个试次 · "
            f"最长约 {duration:g} s / 上限 {limit_text}"
        )
        if error:
            feedback += f"。{error}"
        self.plan_status.setText(feedback)

    def _sync_resume_control(self) -> None:
        editable = self.task_fields.isEnabled()
        self.emg_only_auto_resume.setEnabled(editable and self.current_mode == "emg_only")
        resume = self.emg_only_auto_resume.isChecked()
        behavior = (
            "腕带断开后会尝试重连。确认是同一腕带且设置一致后继续本场，断开期间的波形留空。"
            if resume else _END_ON_DISCONNECT
        )
        self.emg_only_hint.setText(
            "无需摄像头。此模式不记录动作标签，数据只保存在本机。" + behavior
        )
        self.emg_only_auto_resume.setToolTip(
            behavior if editable else "采集任务已锁定，暂时无法更改续录设置。"
        )

    def _auto_resume_toggled(self, _checked: bool) -> None:
        self._sync_resume_control()
        self.changed.emit()

    def _mode_changed(self) -> None:
        mode = self.current_mode
        is_discrete = mode == "discrete"
        is_emg_only = mode == "emg_only"
        self.discrete_section.setVisible(is_discrete)
        self.continuous_hint.setVisible(mode == "continuous")
        self.emg_only_hint.setVisible(is_emg_only)
        # DEC-026: auto-resume checkbox is strictly restricted to emg_only & forced off otherwise.
        self.emg_only_auto_resume.setVisible(is_emg_only)
        if not is_emg_only and self.emg_only_auto_resume.isChecked():
            with QSignalBlocker(self.emg_only_auto_resume):
                self.emg_only_auto_resume.setChecked(False)
        self._sync_resume_control()
        self.error.hide()
        self._show_plan_status()
        self.mode_changed.emit(mode)
        self.changed.emit()

    def _show_error(self, text: str) -> None:
        self.error.setText(text)
        self.error.show()

    def _start(self) -> None:
        mode = self.current_mode
        subject_id = self.subject_id.text().strip()
        payload: dict[str, object] = {
            "collection_mode": mode,
            "subject_id": subject_id or None,
            "hand_side": self.hand_side.currentData(),
            "emg_only_auto_resume_on_disconnect": bool(
                mode == "emg_only" and self.emg_only_auto_resume.isChecked()
            ),
        }
        if mode == "discrete":
            plan = self.trial_list.plan
            if error := self.discrete_plan_error:
                self._show_error(error)
                self.readiness_action_requested.emit("open_task")
                return
            payload.update(trial_plan=plan.to_list(), trial_strategy=plan.strategy)
        self.error.hide()
        self.start_requested.emit(payload)

    def set_active(self, active: bool, *, pending: bool = False) -> None:
        editable = not active and not pending
        self.task_fields.setEnabled(editable)
        self._sync_resume_control()
        self.discrete_section.setEnabled(editable)
        self.motion_section.setEnabled(not pending and self.current_mode != "emg_only")
        self._update_start_button()
        self.stop_button.setEnabled(active and not pending)
        if pending:
            self.summary.set_status("处理中", "warning")
        elif active:
            self.summary.set_status("采集中", "positive")
        else:
            self.summary.set_status("待采集")


__all__ = ["CollectionTaskPanel"]
