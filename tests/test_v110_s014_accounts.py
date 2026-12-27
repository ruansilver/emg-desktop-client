"""S014 API, lifecycle, and desktop account acceptance regressions."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt, QTimer
from PySide6.QtGui import QDesktopServices
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMessageBox, QScrollArea, QTextEdit

from emg_client.cloud.auth_client import ApiError, AuthClient, AuthTokens, UserProfile
from emg_client.config.models import AppConfig
from emg_client.gui.account_dialogs import (
    AccountCenterDialog,
    ChangePasswordDialog,
    LoginRegisterDialog,
    password_strength,
    validate_password,
)
from emg_client.gui.app import EmgMainWindow
from tests.test_s013_cloud_integration import MemoryCredentials

PROFILE = {"id": 7, "username": "researcher", "real_name": "林研究员", "role": "LAB_LEADER",
           "email": "lab@example.org", "group_id": 4, "last_login_at": "2026-12-03T02:15:00Z"}
TOKENS = {"access_token": "access", "refresh_token": "refresh"}


def client_for(handler):
    return AuthClient("http://platform.invalid", credentials=MemoryCredentials(),
                      transport=httpx.MockTransport(handler))


def authenticated_client(handler):
    client = client_for(handler)
    client._tokens = AuthTokens(**TOKENS)
    client._profile = UserProfile.placeholder()
    client._persist(client.tokens)
    return client


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(5)
    assert predicate()


@pytest.fixture
def qapp(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("label", ["实验室 B", "lab\nB"])
def test_custom_device_label_preserves_keyring_identity_and_valid_http_headers(label):
    def handler(request):
        assert request.headers["X-Device-Label"] == "emg-desktop-client"
        return httpx.Response(200, json=TOKENS)

    credentials = MemoryCredentials()
    client = AuthClient("https://lab.invalid", device_label=label, credentials=credentials,
                        transport=httpx.MockTransport(handler))
    try:
        client.login("researcher", "Password1")
        assert credentials.get_password(client.credential_service, label)
        client.refresh()
        client.request("GET", "/probe")
        client.logout()
        assert not credentials.values
    finally:
        client.close()


def test_saved_session_is_scoped_to_the_normalized_platform():
    credentials = MemoryCredentials()
    credentials.set_password("emg-desktop-client", "desktop-client-01", json.dumps(TOKENS))

    def client_for_url(url):
        return AuthClient(url, device_label="desktop-client-01", credentials=credentials)

    production = client_for_url(AppConfig().cloud.base_url)
    local = client_for_url("http://127.0.0.1:8080/api/v1")
    reopened = client_for_url("https://oemg.ruansilver.com/")
    try:
        assert production.load_saved_session() is None
        production._persist(AuthTokens(**TOKENS))
        assert local.load_saved_session() is None
        assert reopened.load_saved_session() == AuthTokens(**TOKENS)
    finally:
        for client in (production, local, reopened):
            client.close()


def test_profile_model_and_me_contract():
    def handler(request):
        assert request.url.path == "/api/v1/auth/me"
        assert request.headers["Authorization"] == "Bearer access"
        return httpx.Response(200, json=PROFILE)

    client = authenticated_client(handler)
    assert client.me() == UserProfile(**PROFILE)
    assert client.profile.display_name == "林研究员"
    assert UserProfile(real_name=" ", username="alice").display_name == "alice"
    assert UserProfile.placeholder().display_name == "研究员"
    client.close()


@pytest.mark.parametrize("status", [429, 500, 503, 401, 403])
def test_profile_refresh_failure_keeps_only_recoverable_sessions(status):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/auth/refresh"):
            return httpx.Response(status, json={"detail": "refresh error"})
        return httpx.Response(401, json={"code": "TOKEN_EXPIRED"})

    client = authenticated_client(handler)
    with pytest.raises(ApiError) as caught:
        client.me()
    assert caught.value.status_code == status
    assert len(calls) == 2
    assert bool(client.tokens) == (status not in (401, 403))
    assert bool(client.profile) == bool(client.tokens)
    assert bool(client.credentials.values) == bool(client.tokens)
    client.close()


def test_me_rejected_after_successful_refresh_clears_credentials():
    def handler(request):
        if request.url.path.endswith("/auth/refresh"):
            return httpx.Response(200, json=TOKENS)
        return httpx.Response(401, json={"code": "TOKEN_EXPIRED"})

    client = authenticated_client(handler)
    with pytest.raises(ApiError):
        client.me()
    assert client.tokens is client.profile is None
    assert not client.credentials.values
    client.close()


@pytest.mark.parametrize("status", [204, 401, 429])
def test_change_password_contract_and_business_401_no_refresh(status):
    calls = []

    def handler(request):
        calls.append(request)
        assert request.url.path == "/api/v1/users/me/password"
        assert json.loads(request.content) == {"oldPassword": "old", "newPassword": "NewPass123",
                                               "currentRefreshToken": "refresh"}
        return httpx.Response(status, json={"code": "INVALID_CREDENTIALS"})

    client = authenticated_client(handler)
    if status == 204:
        client.change_password("old", "NewPass123")
    else:
        with pytest.raises(ApiError) as caught:
            client.change_password("old", "NewPass123")
        assert caught.value.status_code == status
    assert len(calls) == 1
    assert client.tokens and client.credentials.values
    client.close()


def test_change_password_expired_access_retries_with_current_refresh_token():
    calls = []

    def handler(request):
        if request.url.path.endswith("/auth/refresh"):
            return httpx.Response(200, json={"access_token": "new", "refresh_token": "new-refresh"})
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(401, json={"code": "TOKEN_EXPIRED"})
        assert request.headers["Authorization"] == "Bearer new"
        return httpx.Response(204)

    client = authenticated_client(handler)
    client.change_password("old", "NewPass123")
    assert [body["currentRefreshToken"] for body in calls] == ["refresh", "new-refresh"]
    client.close()


@pytest.mark.parametrize("operation", ["me", "refresh", "login"])
@pytest.mark.parametrize("next_action", ["logout", "login"])
def test_late_auth_operations_cannot_restore_old_session(operation, next_action):
    entered, release = threading.Event(), threading.Event()

    def handler(request):
        path = request.url.path
        if path.endswith(f"/auth/{operation}") and not entered.is_set():
            entered.set()
            assert release.wait(3)
            return httpx.Response(200, json=PROFILE if operation == "me" else TOKENS)
        if path.endswith("/auth/login"):
            return httpx.Response(200, json={"access_token": "new", "refresh_token": "new-ref"})
        return httpx.Response(204)

    client = authenticated_client(handler)
    fn = (lambda: client.login("old-user", "pw")) if operation == "login" else (
        getattr(client, operation))
    with ThreadPoolExecutor() as pool:
        future = pool.submit(fn)
        assert entered.wait(1)
        if next_action == "logout":
            client.logout()
        else:
            client.login("new-user", "pw")
        release.set()
        with pytest.raises(ApiError, match="账号状态已变更"):
            future.result(2)
    assert client.access_token == ("new" if next_action == "login" else None)
    assert client.profile == (UserProfile.placeholder() if next_action == "login" else None)
    client.close()


def test_logout_offline_and_slow_keyring_never_blocks_state_read():
    entered, release = threading.Event(), threading.Event()

    def handler(request):
        raise httpx.ConnectError("offline", request=request)

    client = authenticated_client(handler)
    original = client.credentials.delete_password

    def slow_delete(*args):
        entered.set()
        assert release.wait(3)
        original(*args)

    client.credentials.delete_password = slow_delete
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.logout)
        assert entered.wait(1)
        started = time.monotonic()
        assert client.tokens is client.profile is None
        assert time.monotonic() - started < 0.1
        release.set()
        future.result(2)
    assert not client.credentials.values
    client.close()


@pytest.mark.parametrize("password,valid", [
    ("Aa12345", False), ("Aa123456", True), ("A1" + "a" * 126, True),
    ("A1" + "a" * 127, False), ("abcde123", False), ("ABCDE123", False), ("Abcdefgh", False),
])
def test_password_policy_boundaries(password, valid):
    assert (not validate_password(password, password)) == valid
    assert validate_password("Password1", "different")


def test_password_strength():
    assert password_strength("") == 0
    assert password_strength("StrongPassword1!") == 4


@pytest.mark.parametrize("restore_timing", ["before_login", "during_profile", "after_login"])
def test_login_updates_shared_header_and_lazy_management(qapp, tmp_path, restore_timing):
    reading, release_read = threading.Event(), threading.Event()
    fetching, release_profile = threading.Event(), threading.Event()

    def read(*_args):
        reading.set()
        assert release_read.wait(3)
        return None

    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window.cloud_client.credentials = MemoryCredentials()
    window.cloud_client.credentials.get_password = read
    requests = []

    def handler(request):
        requests.append((request.method, str(request.url)))
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json=TOKENS)
        fetching.set()
        assert release_profile.wait(3)
        return httpx.Response(200, json=PROFILE)

    window.cloud_client._transport = httpx.MockTransport(handler)
    try:
        window.show()
        wait_for(reading.is_set)
        if restore_timing == "before_login":
            release_read.set()
            wait_for(lambda: window._credential_restore_finished)
        window.account_button.click()
        dialog = window.account_controller.dialog
        assert isinstance(dialog, LoginRegisterDialog)
        dialog.username.setText("researcher")
        dialog.password.setText("Password1")
        dialog.submit()
        assert not dialog.username.isEnabled()
        assert not dialog.register_button.isEnabled()
        wait_for(fetching.is_set)
        if restore_timing == "during_profile":
            release_read.set()
            wait_for(lambda: window._credential_restore_finished)
        release_profile.set()
        wait_for(lambda: window.account_controller.dialog is None)
        release_read.set()
        wait_for(lambda: window._credential_restore_finished)
        # Drain any profile refresh enqueued by a late credential callback.
        window.account_controller.jobs.queue.submit("barrier", lambda: None)[1].result(2)
        assert requests == [
            ("POST", "https://oemg.ruansilver.com/api/v1/auth/login"),
            ("GET", "https://oemg.ruansilver.com/api/v1/auth/me"),
        ]
        assert window.account_button.text() == "林研究员"
        assert not window.session_panel_created
        assert window.session_panel.account_pill.text() == "林研究员"
        assert not hasattr(window.session_panel, "account_panel")
    finally:
        release_read.set()
        release_profile.set()
        dispose(window)


@pytest.mark.parametrize("status,message", [(401, "用户名或密码错误"), (403, "账号审批中"),
                                            (429, "操作过于频繁"), (503, "HTTP 503")])
def test_login_error_messages(qapp, status, message):
    client = client_for(lambda r: httpx.Response(status, json={"detail": "账号审批中"}))
    dialog = LoginRegisterDialog(client)
    dialog.open()
    dialog.username.setText("user")
    dialog.password.setText("pw")
    dialog.submit()
    wait_for(lambda: not dialog.busy)
    assert message in dialog.error.text()
    assert dialog.username.isEnabled()
    assert dialog.register_button.isEnabled()
    dispose(dialog)
    client.close()


@pytest.mark.parametrize(("base_url", "expected"), [
    (None, "https://oemg.ruansilver.com/register"),
    ("https://lab.invalid:8443/emg/api/v1/", "https://lab.invalid:8443/emg/register"),
    ("https://user:secret@lab.invalid/api/v1?key=secret#test", "https://lab.invalid/register"),
    ("http://127.0.0.1:8080", "http://127.0.0.1:8080/register"),
])
def test_registration_only_opens_the_platform_in_the_browser(qapp, monkeypatch, base_url, expected):
    opened = []

    def open_url(url):
        opened.append(url.toString())
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", open_url)
    client = AuthClient(base_url or AppConfig().cloud.base_url, credentials=MemoryCredentials())
    dialog = LoginRegisterDialog(client)
    try:
        dialog.open()
        dialog.username.setText("researcher")
        dialog.password.setText("Password1")
        dialog.register_button.click()
        assert opened == [expected]
        assert client._http is None
        assert dialog.isVisible() and dialog.submit_button.text() == "登录"
        assert dialog.username.text() == "researcher"
        assert set(dialog.findChildren(QLineEdit)) == {dialog.username, dialog.password}
        assert not dialog.findChildren(QTextEdit)
        assert not dialog.findChild(QScrollArea).verticalScrollBar().isVisible()
        assert any(expected.split("/")[2] in label.text() for label in dialog.findChildren(QLabel))
    finally:
        dispose(dialog)
        client.close()


def test_registration_browser_failure_shows_copyable_url_and_allows_retry(qapp, monkeypatch):
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: False)
    client = client_for(lambda request: httpx.Response(200, json=TOKENS))
    dialog = LoginRegisterDialog(client)
    try:
        dialog.open()
        dialog.register_button.click()
        assert dialog.error.isVisible()
        assert "http://platform.invalid/register" in dialog.error.text()
        assert dialog.error.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse
        assert dialog.submit_button.isEnabled() and not dialog.busy
        monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: True)
        dialog.register_button.click()
        assert not dialog.error.isVisible()
        assert client._http is None
    finally:
        dispose(dialog)
        client.close()


def test_account_center_devices_confirmation_password_and_logout(qapp):
    requests = []
    devices = [
        {"tokenId": 1, "deviceLabel": "本机采集工作站", "createdIp": "192.0.2.1", "isCurrent": True,
         "lastUsedAt": "2026-12-03T02:15:00Z"},
        {"tokenId": 2, "deviceLabel": "旧采集工作站", "createdIp": "192.0.2.2", "isCurrent": False},
    ]

    def handler(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json=devices)
        if request.method == "DELETE":
            devices.pop()
        return httpx.Response(204)

    client = authenticated_client(handler)
    client._profile = UserProfile(**PROFILE)
    dialog = AccountCenterDialog(client)
    dialog.open()
    wait_for(lambda: not dialog.busy)
    assert dialog.display_name.text() == "林研究员"
    assert not dialog.device_buttons[0].isEnabled()
    dialog.device_buttons[1].click()
    assert len(requests) == 1
    dialog._confirm.done(QMessageBox.StandardButton.No)
    assert len(requests) == 1
    dialog.device_buttons[1].click()
    dialog._confirm.done(QMessageBox.StandardButton.Yes)
    wait_for(lambda: len(dialog.device_buttons) == 1 and not dialog.busy)
    assert requests[1].url.path.endswith("/devices/2")
    dialog.change_password()
    change = dialog._password_dialog
    change.current_password.setText("old")
    change.new_password.setText("NewPassword123!")
    change.confirmation.setText("NewPassword123!")
    change.submit()
    wait_for(lambda: not change.busy)
    wait_for(lambda: len([r for r in requests if r.method == "GET"]) == 3 and not dialog.busy)
    for box in dialog.findChildren(QMessageBox):
        box.accept()
    dialog.logout()
    wait_for(lambda: not dialog.isVisible())
    assert client.tokens is client.profile is None
    assert not client.credentials.values
    dispose(dialog)
    client.close()


@pytest.mark.parametrize("status,code,message", [(401, "INVALID_CREDENTIALS", "当前密码错误"),
                                                (429, "RATE_LIMITED", "操作过于频繁")])
def test_change_password_dialog_failure(qapp, status, code, message):
    client = authenticated_client(lambda r: httpx.Response(status, json={"code": code}))
    dialog = ChangePasswordDialog(client)
    dialog.open()
    dialog.current_password.setText("old")
    dialog.new_password.setText("Password123!")
    dialog.confirmation.setText("Password123!")
    dialog.submit()
    wait_for(lambda: not dialog.busy)
    assert message in dialog.error.text()
    assert client.tokens
    dispose(dialog)
    client.close()


@pytest.mark.parametrize("ending", ["close", "reject", "delete"])
def test_late_dialog_callback_is_detached_and_does_not_block_gui(qapp, ending):
    entered, release = threading.Event(), threading.Event()

    def handler(request):
        entered.set()
        assert release.wait(3)
        return httpx.Response(503, json={"detail": "later"})

    client = authenticated_client(handler)
    dialog = AccountCenterDialog(client)
    dialog.open()
    assert entered.wait(1)
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(5)
    QTest.qWait(50)
    assert len(ticks) >= 2
    jobs = dialog.jobs
    if ending == "delete":
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    else:
        getattr(dialog, ending)()
    assert jobs.closed
    release.set()
    QTest.qWait(50)
    timer.stop()
    if ending != "delete":
        dispose(dialog)
    client.close()


@pytest.mark.parametrize("response", ["offline", 429, 503, 401])
def test_startup_profile_recovery_nonblocking_and_classifies_errors(qapp, tmp_path, monkeypatch,
                                                                   response):
    entered, release = threading.Event(), threading.Event()

    def restore(self):
        self._tokens = AuthTokens(**TOKENS)
        self._profile = UserProfile.placeholder()
        return self.tokens

    def handler(request):
        entered.set()
        assert release.wait(3)
        if response == "offline":
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(response, json={"detail": "unavailable"})

    monkeypatch.setattr(AuthClient, "load_saved_session", restore)
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window.cloud_client.credentials = MemoryCredentials()
    window.cloud_client._transport = httpx.MockTransport(handler)
    try:
        window.show()
        wait_for(lambda: entered.is_set())
        assert window._credential_restore_finished
        assert not window.session_panel_created
        assert window.account_button.text() == "研究员"
        release.set()
        if response == 401:
            wait_for(lambda: window.account_button.text() == "登录 / 未登录")
        else:
            QTest.qWait(100)
            assert window.account_button.text() == "研究员"
            assert window.cloud_client.tokens
    finally:
        release.set()
        dispose(window)


def test_corrupt_slow_keyring_read_does_not_delete_new_login():
    entered, release = threading.Event(), threading.Event()
    client = client_for(lambda r: httpx.Response(200, json=TOKENS))

    def slow_read(*_args):
        entered.set()
        assert release.wait(3)
        return "broken old JSON"

    client.credentials.get_password = slow_read
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.load_saved_session)
        assert entered.wait(1)
        client.login("researcher", "password")
        release.set()
        assert future.result(2) == client.tokens
    assert client.credentials.values
    client.close()


def test_inflight_request_and_refresh_do_not_cross_accounts():
    entered, release = threading.Event(), threading.Event()
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith("/users/me/password"):
            entered.set()
            assert release.wait(3)
            return httpx.Response(401, json={"code": "TOKEN_EXPIRED"})
        return httpx.Response(200, json={"access_token": "new", "refresh_token": "new-ref"})

    client = authenticated_client(handler)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.change_password, "old", "NewPassword1")
        assert entered.wait(1)
        client.login("new-user", "pw")
        release.set()
        with pytest.raises(ApiError) as caught:
            future.result(2)
        assert caught.value.code == "SESSION_CHANGED"
    assert len(requests) == 2
    assert json.loads(requests[0].content)["currentRefreshToken"] == "refresh"
    assert client.access_token == "new"
    client.close()


def test_account_center_profile_refresh_and_device_retry(qapp):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/auth/me"):
            return httpx.Response(200, json=PROFILE)
        return httpx.Response(503, json={}) if len(calls) == 1 else httpx.Response(200, json=[])

    client = authenticated_client(handler)
    dialog = AccountCenterDialog(client)
    dialog.open()
    wait_for(lambda: not dialog.busy)
    assert dialog.retry_button.isVisible()
    assert "暂不可用" in dialog.error.text()
    client.me()
    wait_for(lambda: dialog.display_name.text() == "林研究员")
    dialog.retry_button.click()
    wait_for(lambda: not dialog.busy)
    assert not dialog.retry_button.isVisible()
    assert not dialog.error.isVisible()
    dispose(dialog)
    client.close()


def test_close_window_during_profile_fetch_ignores_completion(qapp, tmp_path, monkeypatch):
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()

    def restore(self):
        self._tokens = AuthTokens(**TOKENS)
        return self.tokens

    def handler(request):
        entered.set()
        assert release.wait(3)
        returned.set()
        return httpx.Response(200, json=PROFILE)

    monkeypatch.setattr(AuthClient, "load_saved_session", restore)
    window = EmgMainWindow(AppConfig(data_root_dir=str(tmp_path)))
    window.cloud_client._transport = httpx.MockTransport(handler)
    window.show()
    wait_for(entered.is_set)
    assert not window.session_panel_created
    window.close()
    release.set()
    assert returned.wait(2)
    QTest.qWait(50)
    assert window.account_controller.jobs.closed
    assert not window.session_panel_created
    dispose(window)


def test_login_network_error_and_offline_profile_fallback(qapp):
    def handler(request):
        if request.url.path.endswith("/login"):
            return httpx.Response(200, json=TOKENS)
        raise httpx.ConnectError("offline", request=request)

    client = client_for(handler)
    dialog = LoginRegisterDialog(client)
    dialog.open()
    dialog.username.setText("user")
    dialog.password.setText("password")
    dialog.submit()
    wait_for(lambda: not dialog.isVisible())
    assert client.profile == UserProfile.placeholder()
    assert client.tokens
    dispose(dialog)
    client.close()

    client = client_for(lambda r: (_ for _ in ()).throw(httpx.ConnectError("offline", request=r)))
    dialog = LoginRegisterDialog(client)
    dialog.open()
    dialog.username.setText("user")
    dialog.password.setText("password")
    dialog.submit()
    wait_for(lambda: not dialog.busy)
    assert "网络" in dialog.error.text()
    dispose(dialog)
    client.close()


def test_unavailable_keyring_read_does_not_delete_persisted_session():
    client = client_for(lambda r: httpx.Response(200, json={}))
    client._persist(AuthTokens(**TOKENS))
    client.credentials.get_password = lambda *_args: None  # Temporarily unavailable backend.
    assert client.load_saved_session() is None
    assert client.credentials.values
    client.close()
