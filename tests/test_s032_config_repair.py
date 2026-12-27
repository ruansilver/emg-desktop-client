"""Offline startup, recovery and strict reloading of v1.1.4 settings (REQ-022)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel

from emg_client.config.models import (
    CONFIG_SCHEMA_VERSION,
    AppConfig,
    ConfigValidationError,
    LegacyConfigConflict,
)
from emg_client.gui import config_repair
from emg_client.gui.app import EmgMainWindow
from emg_client.gui.config_repair import ConfigRepairDialog, load_startup_config
from emg_client.storage.sqlite_repo import SessionLedger

# Default settings saved by 718a7380a9560e8d8c65089fdf2fc2185b26bd14. Keep tests usable
# in source archives and shallow checkouts without importing an old model at runtime.
_DEFAULT = Path(__file__).parent / "fixtures" / "legacy_v114.json"


def _legacy(case, path, *, bom=False):
    raw = json.loads(_DEFAULT.read_bytes())
    emg = raw["emg"]
    if case in ("bandpass", "both"):
        emg.update(sample_rate_hz=250, bandpass_low_hz=130, bandpass_high_hz=200)
        emg["resampler"]["allow_static_upsampling"] = True
    if case in ("timing", "both"):
        raw["discrete"].update(max_session_duration_sec=30, action_window_sec=40)
    if case == "custom":
        emg.update(source_kind="ble", sample_rate_hz=1949,
                   bandpass_low_hz=16.3, bandpass_high_hz=49.9)
        emg["resampler"].update(target_sample_rate_hz=798, allow_static_upsampling=True)
    if case == "both":
        raw["gui"]["theme"] = "dark"
        raw["cloud"]["device_label"] = "实验室 B"
        raw["discrete"]["labels"][1]["name"] = "握拳"
        raw["discrete"]["sub_mode"] = "fixed_window"
    data = (json.dumps(raw, ensure_ascii=False, indent=2) + "\n").encode()
    path.write_bytes(b"\xef\xbb\xbf" + data if bom else data)
    return path.read_bytes()


def _check(path, passed):
    result = subprocess.run(
        [sys.executable, "-m", "emg_client", "--config", str(path), "--self-check"],
        cwd=path.parent, capture_output=True, encoding="utf-8", timeout=30,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
             "PYTHONUTF8": "1"},
    )
    assert "Traceback" not in result.stderr
    assert result.returncode == (0 if passed else 1), result.stderr
    report = json.loads(result.stdout)
    assert report["passed"] is passed
    assert report["errors"] == (0 if passed else 1)
    check = report["checks"][0]
    assert check["name"] == "configuration"
    assert check["status"] == ("ok" if passed else "error")
    return check["detail"]


@pytest.mark.parametrize(("base_url", "default_settings", "expected"), [
    ("http://127.0.0.1:8080/api/v1", True, "https://oemg.ruansilver.com/api/v1"),
    ("http://127.0.0.1:8080/api/v1", False, "http://127.0.0.1:8080/api/v1"),
    ("https://lab.invalid/api/v1", True, "https://lab.invalid/api/v1"),
])
def test_only_auto_saved_local_default_moves_to_production(
    tmp_path, base_url, default_settings, expected,
):
    path = tmp_path / "settings.json"
    config = AppConfig()
    config.data_root_dir = str(tmp_path / "sessions")
    config.cloud.base_url = base_url
    config.cloud.device_label = "实验室 B"
    config.save_json(path)
    original = path.read_bytes()
    loaded = load_startup_config(path, default_settings=default_settings)
    config.cloud.base_url = expected
    assert loaded == config
    assert path.read_bytes() == original
    assert not Path(config.data_root_dir).exists()


@pytest.mark.parametrize(
    "history", ["empty", "local", "paused", "uploaded", "synced", "unreadable"],
)
def test_legacy_platform_respects_packaged_ledger(tmp_path, monkeypatch, history):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    path = tmp_path / "settings.json"
    config = AppConfig()
    config.data_root_dir = "实验记录 #1"
    config.cloud.base_url = "http://127.0.0.1:8080/api/v1"
    config.save_json(path)
    ledger = SessionLedger(tmp_path / config.data_root_dir)
    ledger.initialize()
    if history == "synced":
        ledger.set_sync_cursor("mirror", "42")
    if history in ("local", "paused", "uploaded"):
        bundle = ledger.data_root_dir / "test.zip"
        with ZipFile(bundle, "w") as archive:
            archive.writestr("manifest.json", json.dumps({"session_id": "test"}))
            archive.writestr("quality.json", "{}")
        ledger.register_bundle(bundle, uploaded=history == "uploaded")
        if history == "paused":
            ledger.save_upload_job("job", "test", status="paused", upload_id="42")
    ledger.close()
    if history == "unreadable":
        ledger.db_path.write_bytes(b"invalid database")
    before = ledger.db_path.read_bytes()
    loaded = load_startup_config(path, default_settings=True)
    expected = (AppConfig() if history in ("empty", "local") else config).cloud.base_url
    assert loaded.cloud.base_url == expected
    assert ledger.db_path.read_bytes() == before


@pytest.mark.parametrize("case", ["default", "custom"])
def test_unambiguous_legacy_migration(case, tmp_path):
    path = tmp_path / "旧设置.json"
    original = _legacy(case, path, bom=case == "custom")
    _check(path, True)
    config = AppConfig.load_json(path)
    emg = config.emg
    assert not emg.resampler.allow_static_upsampling
    assert (emg.sample_rate_hz, emg.effective_sample_rate_hz,
            emg.bandpass_low_hz, emg.bandpass_high_hz) == (
        (1000, 1000, 20, 450) if case == "default" else (1949, 798, 16.3, 49.9)
    )
    assert AppConfig.from_dict(config.to_dict()) == config
    assert path.read_bytes() == original


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.chdir(tmp_path)
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("case", ["bandpass", "timing", "both"])
def test_review_cancel_correct_reload_and_enter_workbench(case, app, tmp_path, monkeypatch):
    path = tmp_path / "现场 settings.json"
    original = _legacy(case, path, bom=case == "both")
    detail = _check(path, False)
    assert "修正" in detail and "图形界面" in detail
    assert path.read_bytes() == original

    def interact(dialog):
        dialog.show()
        app.processEvents()
        text = "\n".join(label.text() for label in dialog.findChildren(QLabel))
        assert not dialog.save.isEnabled()
        if case != "timing":
            for expected in ("130–200", "250 Hz", "500 Hz", "120 Hz"):
                assert expected in text and expected in detail
            assert dialog.fields["bandpass_high_hz"].text() == "200"
            dialog.fields["bandpass_low_hz"].setText("16.3")
            assert not dialog.save.isEnabled()  # no automatic high-cut adjustment
            dialog.fields["bandpass_high_hz"].setText("120.1")
            assert not dialog.save.isEnabled()
            dialog.fields["bandpass_high_hz"].setText("119.99")
            assert not dialog.save.isEnabled()  # workbench would display 120.0
            dialog.fields["bandpass_high_hz"].setText("120")
        if case != "bandpass":
            for expected in ("30 秒", "40 秒"):
                assert expected in text and expected in detail
            dialog.fields["action_window_sec"].setText("nan")
            assert not dialog.save.isEnabled()
            dialog.fields["max_session_duration_sec"].setText("20")
            dialog.fields["max_actions_per_session"].setText("1")
            dialog.fields["action_window_sec"].setText("1")
            assert not dialog.save.isEnabled()  # workbench minimum is 30 s
            dialog.fields["max_session_duration_sec"].setText("30")
            dialog.fields["action_window_sec"].setText("1.234")
            assert not dialog.save.isEnabled()
            dialog.fields["max_actions_per_session"].setText("20")
            dialog.fields["action_window_sec"].setText("40")
            dialog.fields["max_session_duration_sec"].setText("60")
            assert not dialog.save.isEnabled()  # 20 requested, only one fits
            dialog.fields["max_actions_per_session"].setText("1")
        assert dialog.save.isEnabled(), dialog.feedback.text()
        assert path.read_bytes() == original and not list(tmp_path.glob("*.bak"))
        if cancel:
            buttons = dialog.findChild(QDialogButtonBox)
            next(b for b in buttons.buttons() if b.text() == "取消").click()
        else:
            dialog.save.click()
            assert dialog.result() == QDialog.DialogCode.Accepted, dialog.feedback.text()
        return dialog.result()

    monkeypatch.setattr(ConfigRepairDialog, "exec", interact)
    cancel = True
    assert load_startup_config(path) is None
    assert path.read_bytes() == original and not list(tmp_path.glob("*.bak"))
    cancel = False
    config = load_startup_config(path)
    backup, = tmp_path.glob("*.bak")
    assert backup.read_bytes() == original
    assert config.config_schema_version == CONFIG_SCHEMA_VERSION
    assert config.to_dict() == json.loads(path.read_bytes())
    assert load_startup_config(path) == AppConfig.load_json(path) == config
    assert AppConfig.from_dict(config.to_dict()) == config
    assert not config.emg.resampler.allow_static_upsampling
    if case == "both":
        assert config.gui.theme == "dark" and config.cloud.device_label == "实验室 B"
        assert config.discrete.labels[1].name == "握拳"
        assert config.discrete.sub_mode == "fixed_window"
    _check(path, True)

    window = EmgMainWindow(config)
    try:
        window.show()
        app.processEvents()
        task = window.task_panel
        assert task.current_mode == "continuous"
        if case != "timing":
            assert window.waveform_monitor.sample_rate_hz == 250
            assert window.processing_panel.lowcut.value() == 16.3
            assert window.processing_panel.highcut.value() == 120
        if case != "bandpass":
            assert config.discrete.max_session_duration_sec == 60
            assert config.discrete.action_window_sec == 40
            task.mode.setCurrentIndex(task.mode.findData("discrete"))
            task.generate_button.click()
            assert task.current_mode == "discrete" and len(task.trial_list.plan) == 1
    finally:
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("failure", ["changed", "backup", "save"])
def test_failed_save_does_not_replace_original(failure, app, tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    original = _legacy("timing", path, bom=True)
    with pytest.raises(LegacyConfigConflict) as error:
        AppConfig.load_json(path)
    dialog = ConfigRepairDialog(path, original, error.value)
    dialog.fields["max_session_duration_sec"].setText("900")
    assert dialog.save.isEnabled()

    def fail(*args, **kwargs):
        raise OSError("write denied")

    if failure == "changed":
        path.write_bytes(b"external change")
    else:
        target = "NamedTemporaryFile" if failure == "backup" else "_save_settings"
        monkeypatch.setattr(config_repair, target, fail)
    dialog.save.click()
    assert not dialog.result() and dialog.saved_config is None
    assert "无法保存" in dialog.feedback.text()
    assert path.read_bytes() == (b"external change" if failure == "changed" else original)
    dialog.reject()


@pytest.mark.parametrize("case", ["timing", "bandpass", "upsampling", "missing_resampler"])
def test_current_schema_is_never_repaired(case):
    raw = AppConfig().to_dict()
    if case == "timing":
        raw["discrete"].update(max_session_duration_sec=30, action_window_sec=40)
    elif case == "upsampling":
        raw["emg"]["resampler"]["allow_static_upsampling"] = True
    else:
        raw["emg"].update(bandpass_low_hz=130, bandpass_high_hz=550)
        if case == "missing_resampler":
            del raw["emg"]["resampler"]
    with pytest.raises(ConfigValidationError) as error:
        AppConfig.from_dict(raw)
    assert not isinstance(error.value, LegacyConfigConflict)
