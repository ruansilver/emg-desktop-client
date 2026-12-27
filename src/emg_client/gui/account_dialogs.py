"""Platform account dialogs sharing the client's session and detachable async jobs."""

from __future__ import annotations

import re
from functools import partial

import httpx
from PySide6.QtCore import QObject, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from emg_client.cloud.auth_client import ApiError, AuthClient, UserProfile
from emg_client.gui.components import StatusPill
from emg_client.gui.task_coordinator import TaskCoordinator, TaskMailbox, TaskSignals
from emg_client.storage.naming import format_local_datetime_minute, format_local_datetime_tooltip


def validate_password(password: str, confirmation: str) -> str:
    if not 8 <= len(password) <= 128:
        return "密码须为 8–128 位"
    if not all(re.search(pattern, password) for pattern in (r"[A-Z]", r"[a-z]", r"[0-9]")):
        return "密码须包含大写字母、小写字母和数字"
    if password != confirmation:
        return "两次输入的密码不一致"
    return ""


def password_strength(password: str) -> int:
    if not password:
        return 0
    return sum((len(password) >= 8, len(password) >= 12,
                all(re.search(p, password) for p in (r"[A-Z]", r"[a-z]", r"[0-9]")),
                bool(re.search(r"[^A-Za-z0-9]", password))))


def account_error(error: Exception, operation: str) -> str:
    if isinstance(error, ApiError):
        if error.status_code == 401:
            if operation == "password" and error.code == "INVALID_CREDENTIALS":
                return "当前密码错误"
            return "用户名或密码错误" if operation == "login" else "登录已失效，请重新登录"
        if error.status_code == 429:
            return "操作过于频繁，请稍后重试"
        if error.status_code == 403 or error.status_code in (0, 400, 409):
            return str(error)
        if error.status_code >= 500:
            return f"平台服务暂不可用（HTTP {error.status_code}），请稍后重试"
        return str(error)
    if isinstance(error, httpx.HTTPError):
        return "无法连接平台，请检查网络、代理或证书设置后重试"
    return "平台操作未完成，请稍后重试"


def _label(text: str, role: str = "", *, wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    if role:
        label.setProperty("role", role)
    return label


def _button(text: str, callback, role: str = "") -> QPushButton:
    button = QPushButton(text)
    button.setAutoDefault(False)
    if role:
        button.setProperty("role", role)
    button.clicked.connect(callback)
    return button


def _field(layout: QVBoxLayout, title: str, *, password: bool = False) -> QLineEdit:
    layout.addWidget(_label(title))
    edit = QLineEdit()
    edit.setAccessibleName(title)
    if password:
        row = QHBoxLayout()
        edit.setEchoMode(QLineEdit.EchoMode.Password)
        toggle = QPushButton("显示")
        toggle.setAutoDefault(False)
        toggle.setCheckable(True)
        toggle.setAccessibleName(f"显示或隐藏{title}")

        def reveal(checked: bool) -> None:
            edit.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password)
            toggle.setText("隐藏" if checked else "显示")

        toggle.toggled.connect(reveal)
        row.addWidget(edit, 1)
        row.addWidget(toggle)
        layout.addLayout(row)
    else:
        layout.addWidget(edit)
    return edit


class _Jobs:
    """Cleanup is independent of the QWidget, including direct QObject deletion."""

    def __init__(self, owner: QObject) -> None:
        self.signals = TaskSignals(owner)
        self.mailbox = TaskMailbox(self.signals)
        self.queue = TaskCoordinator(self.mailbox, thread_name="emg-account")
        self.closed = False
        owner.destroyed.connect(self.close)

    def close(self, *_args) -> None:
        if not self.closed:
            self.closed = True
            self.mailbox.detach()
            self.queue.shutdown(cancel_pending=True)


class AccountController(QObject):
    changed = Signal()

    def __init__(self, client: AuthClient, parent: QWidget) -> None:
        super().__init__(parent)
        self.client = client
        self.owner = parent
        self.dialog: LoginRegisterDialog | AccountCenterDialog | None = None
        self.jobs = _Jobs(self)
        self.jobs.signals.changed.connect(self._changed, Qt.ConnectionType.QueuedConnection)
        self._unsubscribe = client.subscribe(partial(self.jobs.mailbox.changed, None))
        self.destroyed.connect(self._unsubscribe)

    @Slot(object)
    def _changed(self, _value=None) -> None:
        if not self.jobs.closed:
            self.changed.emit()

    @Slot()
    def open(self) -> None:
        if self.jobs.closed:
            return
        if self.dialog is not None:
            self.dialog.raise_()
            self.dialog.activateWindow()
            return
        dialog_type = AccountCenterDialog if self.client.access_token else LoginRegisterDialog
        self.dialog = dialog_type(self.client, self.owner)
        self.dialog.finished.connect(self._finished)
        self.dialog.open()

    @Slot(int)
    def _finished(self, _result: int) -> None:
        dialog, self.dialog = self.dialog, None
        if dialog is not None:
            dialog.deleteLater()
        self.changed.emit()

    def restore_profile(self) -> None:
        client = self.client
        # A slow keyring read may return the new manual session. The login job
        # fetches its own profile, possibly before this callback reaches Qt.
        if isinstance(self.dialog, LoginRegisterDialog) and self.dialog.busy:
            return
        profile = client.profile
        if profile and profile.username:
            return

        def fetch() -> None:
            try:
                client.me()
            except (ApiError, httpx.HTTPError):
                # AuthClient clears only explicit rejection; offline tokens stay usable.
                pass

        if not self.jobs.closed and client.access_token:
            self.jobs.queue.submit("profile", fetch)

    def shutdown(self) -> None:
        self._unsubscribe()
        self.jobs.close()
        if self.dialog is not None:
            self.dialog.reject()


class _AccountDialog(QDialog):
    def __init__(self, client: AuthClient, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.client = client
        self.setModal(True)
        self.jobs = _Jobs(self)
        self.jobs.signals.completed.connect(self._completed, Qt.ConnectionType.QueuedConnection)
        self.jobs.signals.failed.connect(self._failed, Qt.ConnectionType.QueuedConnection)
        self.busy = False
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)
        self.content = QWidget()
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.content)
        root.addWidget(scroll, 1)
        self.error = _label("", "danger")
        self.error.hide()
        root.addWidget(self.error)
        self.footer = QHBoxLayout()
        root.addLayout(self.footer)
        self.cancel_button = _button("取消", self.reject)
        self.footer.addStretch(1)
        self.footer.addWidget(self.cancel_button)
        self.resize(500, 420)

    def _run(self, operation: str, fn) -> None:
        if self.busy or self.jobs.closed:
            return
        self.error.hide()
        self.busy = True
        self.content.setEnabled(False)
        self.cancel_button.setEnabled(False)
        if hasattr(self, "submit_button"):
            self.submit_button.setEnabled(False)
        self.jobs.queue.submit(operation, fn)

    def _idle(self) -> None:
        self.busy = False
        self.content.setEnabled(True)
        self.cancel_button.setEnabled(True)
        if hasattr(self, "submit_button"):
            self.submit_button.setEnabled(True)

    @Slot(int, str, object)
    def _completed(self, _token: int, operation: str, result) -> None:
        if self.jobs.closed:
            return
        self._idle()
        self.completed(operation, result)

    @Slot(int, str, object)
    def _failed(self, _token: int, operation: str, error) -> None:
        if self.jobs.closed:
            return
        self._idle()
        self.error.setText(account_error(error, operation))
        self.error.show()
        self.failed(operation)

    def completed(self, operation: str, result) -> None:
        pass

    def failed(self, operation: str) -> None:
        pass

    def done(self, result: int) -> None:
        self.jobs.close()
        super().done(result)

    def _message(self, text: str) -> QMessageBox:
        box = QMessageBox(QMessageBox.Icon.Information, self.windowTitle(), text,
                          QMessageBox.StandardButton.Ok, self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()
        return box


class LoginRegisterDialog(_AccountDialog):
    authenticated = Signal()

    def __init__(self, client: AuthClient, parent: QWidget | None = None) -> None:
        super().__init__(client, parent)
        self.setWindowTitle("平台账号")
        self.registration_url = QUrl(client.base_url)
        self.registration_url.setUserInfo(None)
        self.registration_url.setQuery(None)
        self.registration_url.setFragment(None)
        root = self.registration_url.path().removesuffix("/api/v1").rstrip("/")
        self.registration_url.setPath(f"{root}/register")
        self.body.addWidget(_label(f"EMG 平台 · {self.registration_url.authority()}", "caption"))
        self.body.addWidget(_label("研究员登录", "pageTitle"))
        self.username = _field(self.body, "用户名")
        self.password = _field(self.body, "密码", password=True)
        self.password.returnPressed.connect(self.submit)
        self.body.addStretch(1)
        self.register_button = _button("在浏览器中注册", self.open_registration, "ghost")
        self.footer.insertWidget(0, self.register_button)
        self.submit_button = _button("登录", self.submit, "accent")
        self.footer.addWidget(self.submit_button)
        self.username.setFocus()

    @Slot()
    def open_registration(self) -> None:
        if self.busy or self.jobs.closed:
            return
        self.error.hide()
        if not QDesktopServices.openUrl(self.registration_url):
            self.error.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.error.setText(
                f"无法打开默认浏览器，请复制以下网址注册：\n{self.registration_url.toString()}"
            )
            self.error.show()

    @Slot()
    def submit(self) -> None:
        if self.busy or self.jobs.closed:
            return
        client = self.client
        username, password = self.username.text().strip(), self.password.text()
        if not username or not password:
            self.error.setText("请输入用户名和密码")
            self.error.show()
            return

        def login():
            client.login(username, password)
            try:
                client.me()
            except (ApiError, httpx.HTTPError):
                if not client.access_token:
                    raise
            return client.profile

        self.submit_button.setText("登录中…")
        self.register_button.setEnabled(False)
        self._run("login", login)

    def completed(self, operation: str, result) -> None:
        self.password.clear()
        self.authenticated.emit()
        self.accept()

    def failed(self, operation: str) -> None:
        self.register_button.setEnabled(True)
        self.submit_button.setText("登录")


class ChangePasswordDialog(_AccountDialog):
    password_changed = Signal()

    def __init__(self, client: AuthClient, parent: QWidget | None = None) -> None:
        super().__init__(client, parent)
        self.setWindowTitle("修改密码")
        self.body.addWidget(_label("修改密码", "pageTitle"))
        self.current_password = _field(self.body, "当前密码", password=True)
        self.new_password = _field(self.body, "新密码", password=True)
        self.confirmation = _field(self.body, "确认新密码", password=True)
        self.body.addWidget(_label("8–128 位，包含大写字母、小写字母和数字", "caption"))
        self.strength = QProgressBar()
        self.strength.setRange(0, 4)
        self.strength.setTextVisible(False)
        self.strength.setValue(0)
        self.strength_label = _label("密码强度 0 / 4", "caption")
        self.body.addWidget(self.strength_label)
        self.body.addWidget(self.strength)
        self.new_password.textChanged.connect(self._update_strength)
        self.submit_button = _button("更新密码", self.submit, "accent")
        self.footer.addWidget(self.submit_button)
        self.resize(500, 520)

    @Slot(str)
    def _update_strength(self, text: str) -> None:
        score = password_strength(text)
        self.strength.setValue(score)
        self.strength_label.setText(f"密码强度 {score} / 4")

    @Slot()
    def submit(self) -> None:
        error = validate_password(self.new_password.text(), self.confirmation.text())
        if not self.current_password.text():
            error = "请输入当前密码"
        if error:
            self.error.setText(error)
            self.error.show()
            return
        self._run("password", partial(self.client.change_password,
                                       self.current_password.text(), self.new_password.text()))

    def completed(self, operation: str, result) -> None:
        self.password_changed.emit()
        self.accept()


class AccountCenterDialog(_AccountDialog):
    def __init__(self, client: AuthClient, parent: QWidget | None = None) -> None:
        super().__init__(client, parent)
        self.setWindowTitle("账号中心")
        self.body.addWidget(_label("账号中心", "pageTitle"))
        card = QFrame()
        card.setProperty("role", "subtleCard")
        details = QVBoxLayout(card)
        details.setSpacing(8)
        self.display_name = _label("", "heading")
        details.addWidget(self.display_name)
        self.username_label = _label("", "caption")
        details.addWidget(self.username_label)
        self.role_badge = StatusPill()
        details.addWidget(self.role_badge)
        self.email_label = _label("")
        details.addWidget(self.email_label)
        self.last_login_label = _label("", "caption")
        details.addWidget(self.last_login_label)
        self.jobs.signals.changed.connect(self._profile_changed, Qt.ConnectionType.QueuedConnection)
        self._unsubscribe = client.subscribe(partial(self.jobs.mailbox.changed, None))
        self.destroyed.connect(self._unsubscribe)
        self._profile_changed()
        self.body.addWidget(card)
        actions = QHBoxLayout()
        self.password_button = _button("修改密码", self.change_password)
        actions.addWidget(self.password_button)
        actions.addStretch(1)
        self.logout_button = _button("登出", self.logout, "danger")
        actions.addWidget(self.logout_button)
        self.body.addLayout(actions)
        heading = QHBoxLayout()
        heading.addWidget(_label("我的设备", "monitorTitle"))
        heading.addStretch(1)
        self.refresh_button = _button("刷新", self.refresh_devices, "ghost")
        heading.addWidget(self.refresh_button)
        self.body.addLayout(heading)
        self.devices = QVBoxLayout()
        self.body.addLayout(self.devices)
        self.body.addStretch(1)
        self.retry_button = _button("重试设备列表", self.refresh_devices, "ghost")
        self.retry_button.hide()
        self.footer.insertWidget(0, self.retry_button)
        self.cancel_button.setText("关闭")
        self.device_buttons: list[QPushButton] = []
        self.resize(580, 590)
        self.refresh_devices()

    @Slot(object)
    def _profile_changed(self, _value=None) -> None:
        if self.jobs.closed:
            return
        if not self.client.access_token:
            self.accept()
            return
        profile = self.client.profile or UserProfile.placeholder()
        self.display_name.setText(profile.display_name)
        self.username_label.setText(f"@{profile.username}" if profile.username else "—")
        roles = {"USER": "研究员", "LAB_LEADER": "实验室负责人", "SUPER_ADMIN": "超级管理员"}
        self.role_badge.set_status(roles.get(profile.role, profile.role), "neutral")
        self.email_label.setText(profile.email or "")
        self.email_label.setVisible(bool(profile.email))
        login_time = format_local_datetime_minute(profile.last_login_at) \
            if profile.last_login_at else "—"
        self.last_login_label.setText(f"上次登录  {login_time}")

    def done(self, result: int) -> None:
        self._unsubscribe()
        super().done(result)

    @Slot()
    def refresh_devices(self) -> None:
        self.retry_button.hide()
        self._run("devices", self.client.list_devices)

    def completed(self, operation: str, result) -> None:
        if operation == "devices":
            while self.devices.count():
                item = self.devices.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            self.device_buttons.clear()
            if not result:
                self.devices.addWidget(_label("暂无已登记设备", "caption"))
            for device in result:
                row = QFrame()
                row.setProperty("role", "subtleCard")
                layout = QHBoxLayout(row)
                info = QVBoxLayout()
                info.addWidget(_label(str(device.get("deviceLabel") or "未知设备"), "sectionTitle"))
                when = device.get("lastUsedAt")
                time_label = _label(
                    f"IP  {device.get('createdIp') or '—'}\n最近使用  "
                    f"{format_local_datetime_minute(when) if when else '—'}", "caption",
                )
                time_label.setToolTip(format_local_datetime_tooltip(when) if when else "—")
                info.addWidget(time_label)
                layout.addLayout(info, 1)
                current = bool(device.get("isCurrent"))
                if current:
                    layout.addWidget(StatusPill("本设备", "positive"))
                button = _button("下线", partial(self.confirm_revoke, device), "ghost")
                button.setEnabled(not current and device.get("tokenId") is not None)
                self.device_buttons.append(button)
                layout.addWidget(button)
                self.devices.addWidget(row)
        elif operation == "revoke":
            self.refresh_devices()
        elif operation == "logout":
            self.accept()

    def failed(self, operation: str) -> None:
        self.retry_button.setVisible(operation in ("devices", "revoke"))

    def confirm_revoke(self, device: dict) -> None:
        if self.busy or device.get("isCurrent"):
            return
        self._revoke_id = device["tokenId"]
        self._confirm = QMessageBox(
            QMessageBox.Icon.Question, "下线设备", "确认下线此设备？该设备需要重新登录。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self,
        )
        self._confirm.setDefaultButton(QMessageBox.StandardButton.No)
        self._confirm.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._confirm.finished.connect(self._revoke_confirmed)
        self._confirm.open()

    @Slot(int)
    def _revoke_confirmed(self, result: int) -> None:
        if not self.jobs.closed and result == QMessageBox.StandardButton.Yes:
            self._run("revoke", partial(self.client.revoke_device, self._revoke_id))

    @Slot()
    def logout(self) -> None:
        self._run("logout", self.client.logout)

    @Slot()
    def change_password(self) -> None:
        self._password_dialog = ChangePasswordDialog(self.client, self)
        self._password_dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._password_dialog.password_changed.connect(self._password_changed)
        self._password_dialog.open()

    @Slot()
    def _password_changed(self) -> None:
        if not self.jobs.closed:
            self._message("密码已更新，其他设备已强制下线")
            self.refresh_devices()
