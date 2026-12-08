"""Native AI settings workflows; network generation is a protocol fixture only."""
from __future__ import annotations

import os
import threading
from time import monotonic

import httpx
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1",
                                reason="Native Qt UI; set MATWORK_GUI_TESTS=1")


def wait(app, predicate, seconds=5):
    from PySide6.QtTest import QTest
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        QTest.qWait(10)
    raise AssertionError("Native AI settings operation timed out")


@pytest.fixture
def dialog(tmp_path, native_app):
    from PySide6.QtCore import QCoreApplication, QEvent

    from matwork.ui.ai_settings import AIConnectionsDialog
    app = native_app
    widget = AIConnectionsDialog(tmp_path)
    widget.show()
    app.processEvents()
    yield app, widget
    widget.reject()
    wait(app, lambda: not widget._requests)
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@pytest.fixture(scope="session")
def native_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def preset(widget, provider):
    widget.provider_combo.setCurrentIndex(widget.provider_combo.findData(provider))
    widget._preset_selected()


def test_new_dialog_offline_model_optional_and_cancel_does_not_save(dialog, tmp_path):
    app, widget = dialog
    assert widget.provider_combo.currentData() == "ollama"
    assert not widget.network_check.isChecked() and not widget.research_check.isChecked()
    assert widget.model_combo.currentText() == ""
    widget.name_edit.setText("unsaved fixture")
    widget.reject()
    assert not (tmp_path / "ai-connections.json").exists()


def test_save_blank_cloud_key_and_model_valid_metadata_with_signal(dialog, tmp_path):
    from matwork.ai.connections import ProfileStore
    app, widget = dialog
    preset(widget, "deepseek")
    received = []
    widget.settingsSaved.connect(lambda: received.append(True))
    widget.save_settings()
    result = ProfileStore(tmp_path / "ai-connections.json").load()
    assert len(result.profiles) == 1 and result.profiles[0].model == ""
    assert not result.profiles[0].external_network_enabled and received == [True]
    assert not (tmp_path / "ai-secrets").exists()


def test_copy_config_does_not_copy_key_or_external_permission(dialog):
    app, widget = dialog
    preset(widget, "deepseek")
    widget.key_edit.setText("fixture-key")
    widget.network_check.setChecked(True)
    widget._form_changed()
    original = widget._current_id
    widget.copy_profile()
    assert widget._current_id != original and len(widget._drafts) == 2
    assert not widget.key_edit.text() and not widget.network_check.isChecked()
    assert original in widget._pending_keys and widget._current_id not in widget._pending_keys
    assert "未复制" in widget.status.text()


def test_profile_switch_keeps_unsaved_model_and_does_not_persist(dialog):
    app, widget = dialog
    widget.model_combo.setEditText("fixture-local")
    widget._form_changed()
    original = widget._current_id
    widget.add_profile()
    widget.profile_list.setCurrentRow(0)
    app.processEvents()
    assert widget._current_id == original and widget.model_combo.currentText() == "fixture-local"
    assert not widget.profile_store.path.exists()


def test_external_network_off_test_is_inline_and_issues_no_request(dialog, monkeypatch):
    from matwork.ai import connections
    app, widget = dialog
    preset(widget, "deepseek")
    monkeypatch.setattr(connections, "_make_http_client", lambda profile: pytest.fail("not allowed"))
    widget._test("connection")
    assert "外部网络" in widget.status.text() and not widget._requests


def test_model_probe_async_keeps_entered_model_and_no_secret_persistence(dialog, monkeypatch):
    from matwork.ai import connections
    app, widget = dialog
    preset(widget, "deepseek")
    widget.network_check.setChecked(True)
    widget.model_combo.setEditText("chosen-fixture")
    widget.key_edit.setText("fixture-key")
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"data": [{"id": "model-A"}, {"id": "chosen-fixture"}]})
    monkeypatch.setattr(connections, "_make_http_client", lambda profile: httpx.Client(transport=httpx.MockTransport(handler)))
    widget._test("models")
    wait(app, lambda: not widget._requests)
    assert len(calls) == 1 and widget.model_combo.count() == 2
    assert widget.model_combo.currentText() == "chosen-fixture"
    assert "尚未测试" in widget.status.text()
    assert not widget.profile_store.path.exists() and not widget.secret_store.directory.exists()


def test_changed_form_cancels_late_model_response_and_preserves_input(dialog, monkeypatch):
    from matwork.ai import connections
    app, widget = dialog
    preset(widget, "deepseek")
    widget.network_check.setChecked(True)
    widget.key_edit.setText("fixture-key")
    entered, release = threading.Event(), threading.Event()
    def handler(request):
        entered.set()
        release.wait(3)
        return httpx.Response(200, json={"data": [{"id": "late-model"}]})
    monkeypatch.setattr(connections, "_make_http_client", lambda profile: httpx.Client(transport=httpx.MockTransport(handler)))
    widget._test("models")
    wait(app, entered.is_set)
    widget.model_combo.setEditText("new-input")
    widget._form_changed()
    release.set()
    wait(app, lambda: not widget._requests)
    assert widget.model_combo.currentText() == "new-input" and widget.model_combo.count() == 0
    assert "不会覆盖" in widget.status.text()


def test_saved_dpapi_key_endpoint_change_warning_clear_cancel_and_data_scope(tmp_path, native_app):
    from PySide6.QtCore import QCoreApplication, QEvent

    from matwork.ai.connections import ProfileStore, profile_from_preset
    from matwork.ai.secrets import DPAPISecretStore
    from matwork.ui.ai_settings import AIConnectionsDialog
    app = native_app
    profile = profile_from_preset("deepseek", model="fixture")
    ProfileStore(tmp_path / "ai-connections.json").save([profile], profile.id)
    keys = DPAPISecretStore(tmp_path / "ai-secrets")
    keys.set(profile, "fixture-secret")
    widget = AIConnectionsDialog(tmp_path)
    assert "已安全保存" in widget.key_status.text() and not widget.key_edit.text()
    widget.address_edit.setText("https://changed.example/v1")
    widget._form_changed()
    assert "重新填写" in widget.key_status.text()
    widget.toggle_clear_key()
    assert "保存后清除" in widget.key_status.text()
    widget.reject()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert keys.get(profile) == "fixture-secret"
    widget = AIConnectionsDialog(tmp_path)
    widget.scope_checks["research_metadata"].setChecked(True)
    widget.research_check.setChecked(True)
    widget.toggle_clear_key()
    widget.save_settings()
    loaded = ProfileStore(tmp_path / "ai-connections.json").load()
    assert loaded.research_network_enabled and "research_metadata" in loaded.profiles[0].allowed_scopes
    assert not keys.has(profile)
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_save_failure_rolls_back_previous_ciphertext_and_configuration(tmp_path, monkeypatch, native_app):
    from PySide6.QtCore import QCoreApplication, QEvent

    from matwork.ai.connections import ProfileStore, profile_from_preset
    from matwork.ai.secrets import DPAPISecretStore
    from matwork.ui.ai_settings import AIConnectionsDialog
    app = native_app
    profile = profile_from_preset("deepseek", model="fixture")
    store = ProfileStore(tmp_path / "ai-connections.json")
    store.save([profile], profile.id)
    original = store.path.read_bytes()
    keys = DPAPISecretStore(tmp_path / "ai-secrets")
    keys.set(profile, "original-fixture-key")
    widget = AIConnectionsDialog(tmp_path)
    widget.key_edit.setText("changed-fixture-key")
    monkeypatch.setattr(widget.profile_store, "save", lambda *a, **kw: (_ for _ in ()).throw(OSError("fixture write failure")))
    widget.save_settings()
    assert keys.get(profile) == "original-fixture-key" and store.path.read_bytes() == original
    assert "未全部保存" in widget.status.text() and widget.key_edit.text() == "changed-fixture-key"
    widget.reject()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_concurrent_window_configuration_change_does_not_overwrite(dialog):
    from matwork.ai.connections import ProfileStore, profile_from_preset
    app, widget = dialog
    outside = profile_from_preset("deepseek")
    widget.profile_store.save([outside], outside.id)
    widget.save_settings()
    loaded = ProfileStore(widget.profile_store.path).load()
    assert loaded.profiles == [outside] and "另一个窗口" in widget.status.text()


def test_invalid_profile_stays_open_and_does_not_echo_key_in_error(dialog):
    app, widget = dialog
    widget.address_edit.setText("http://external.test")
    widget.key_edit.setText("fixture-secret-must-not-show")
    widget.save_settings()
    assert "未全部保存" in widget.status.text() and "fixture-secret-must-not-show" not in widget.status.text()
    assert not widget.profile_store.path.exists()
