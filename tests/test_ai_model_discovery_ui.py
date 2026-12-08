"""Automatic model discovery uses only isolated fixture credentials and HTTP mocks."""
from __future__ import annotations

import os
import threading
from types import SimpleNamespace

import httpx
import pytest
from test_ai_settings_ui import preset, wait

pytest_plugins = ["test_ai_settings_ui"]


pytestmark = pytest.mark.skipif(
    os.environ.get("MATWORK_GUI_TESTS") != "1",
    reason="Native Qt UI; set MATWORK_GUI_TESTS=1",
)


@pytest.fixture(autouse=True)
def model_http(monkeypatch):
    """Intercept every network route before constructing any settings window."""
    from matwork.ai import connections, provider

    mock = SimpleNamespace(calls=[], response=lambda request: httpx.Response(
        200, json={"data": [{"id": "fixture-first"}, {"id": "fixture-second"}]}))

    def handler(request):
        mock.calls.append(request)
        return mock.response(request)

    monkeypatch.setattr(connections, "_make_http_client", lambda profile: httpx.Client(
        transport=httpx.MockTransport(handler)))

    def local_models(settings):
        # Ollama has a separate transport; even an unwanted startup call stays offline.
        mock.calls.append(httpx.Request("GET", settings.base_url + "/api/tags"))
        return []

    monkeypatch.setattr(provider, "list_models", local_models)
    return mock


@pytest.fixture
def themed_dialog(tmp_path, native_app, theme):
    from PySide6.QtCore import QCoreApplication, QEvent

    from matwork.ui.ai_settings import AIConnectionsDialog
    from matwork.ui.appearance import AppearanceSettings
    from matwork.ui.style import apply_theme

    app = native_app
    previous_style = app.style().objectName() or "Fusion"
    previous_sheet, previous_palette, previous_font = app.styleSheet(), app.palette(), app.font()
    previous_properties = {name: app.property(name) for name in (
        "matworkTheme", "matworkDensity", "matworkReducedMotion")}
    apply_theme(app, AppearanceSettings(theme=theme))
    widget = AIConnectionsDialog(tmp_path)
    widget.show()
    app.processEvents()
    try:
        yield app, widget
    finally:
        widget.reject()
        wait(app, lambda: not widget._requests)
        widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.setStyleSheet(previous_sheet)
        app.setStyle(previous_style)
        app.setPalette(previous_palette)
        app.setFont(previous_font)
        for name, value in previous_properties.items():
            app.setProperty(name, value)


def type_text(edit, text):
    from PySide6.QtTest import QTest

    QTest.keyClicks(edit, text)


def advance(app, milliseconds=950):
    from PySide6.QtTest import QTest

    QTest.qWait(milliseconds)
    app.processEvents()


def wait_for_catalog(app, widget, mock, count=1):
    wait(app, lambda: len(mock.calls) == count and not widget._requests
         and not widget._discovery_timer.isActive())


def enable_cloud(widget):
    preset(widget, "deepseek")
    widget.network_check.setChecked(True)
    type_text(widget.key_edit, "fixture-key")


def test_new_local_dialog_stays_offline_and_permission_is_on_first_page(dialog, model_http):
    from PySide6.QtWidgets import QTabWidget

    app, widget = dialog
    tabs = widget.findChild(QTabWidget)
    assert tabs.widget(0).isAncestorOf(widget.network_check)
    assert not widget.network_check.isChecked()
    assert widget.provider_combo.currentData() == "ollama"
    advance(app)
    assert model_http.calls == []
    assert widget.model_combo.currentText() == ""
    assert not widget._discovery_timer.isActive()


def test_key_typing_debounces_to_one_get_and_selects_first_returned_model(dialog, model_http):
    app, widget = dialog
    preset(widget, "deepseek")
    widget.network_check.setChecked(True)
    assert widget._discovery_timer.interval() == 750
    for part in ("fixture-", "key", "-final"):
        type_text(widget.key_edit, part)
        assert not widget.save_button.isEnabled()
        advance(app, 400)
        assert model_http.calls == []
    wait_for_catalog(app, widget, model_http)
    assert widget.model_combo.currentText() == "fixture-first"
    assert widget.save_button.isEnabled()
    assert [widget.model_combo.itemText(i) for i in range(widget.model_combo.count())] == [
        "fixture-first", "fixture-second"]
    request = model_http.calls[0]
    assert request.method == "GET" and request.url.path == "/models"
    assert request.headers["authorization"] == "Bearer fixture-key-final"
    advance(app)
    assert len(model_http.calls) == 1
    assert not widget.profile_store.path.exists()
    assert not widget.secret_store.directory.exists()


def test_key_waits_for_network_permission_then_loads_automatically(dialog, model_http):
    app, widget = dialog
    preset(widget, "deepseek")
    type_text(widget.key_edit, "fixture-key")
    advance(app)
    assert model_http.calls == []
    widget.network_check.setChecked(True)
    wait_for_catalog(app, widget, model_http)
    assert widget.model_combo.currentText() == "fixture-first"


@pytest.mark.parametrize("selected", ["", "manual-fixture"])
def test_empty_catalog_never_invents_a_model(dialog, model_http, selected):
    app, widget = dialog
    model_http.response = lambda request: httpx.Response(200, json={"data": []})
    preset(widget, "deepseek")
    type_text(widget.model_combo.lineEdit(), selected)
    widget.network_check.setChecked(True)
    type_text(widget.key_edit, "fixture-key")
    wait_for_catalog(app, widget, model_http)
    assert widget.model_combo.count() == 0
    assert widget.model_combo.currentText() == selected
    assert "0" in widget.status.text()
    assert widget.models_button.isEnabled()
    assert widget.save_button.isEnabled()
    advance(app)
    assert len(model_http.calls) == 1


def test_failed_automatic_request_requires_manual_retry(dialog, model_http):
    app, widget = dialog
    model_http.response = lambda request: httpx.Response(
        401, json={"error": "fixture-key must never appear in a displayed error"})
    enable_cloud(widget)
    wait_for_catalog(app, widget, model_http)
    assert "401" in widget.status.text()
    assert "fixture-key" not in widget.status.text()
    assert widget.models_button.isEnabled()
    assert widget.save_button.isEnabled()
    assert widget.model_combo.currentText() == ""
    advance(app, 1650)
    assert len(model_http.calls) == 1
    model_http.response = lambda request: httpx.Response(200, json={"data": [{"id": "retry-model"}]})
    widget.models_button.click()
    wait_for_catalog(app, widget, model_http, count=2)
    assert widget.model_combo.currentText() == "retry-model"


def test_save_keeps_automatically_selected_model(dialog, model_http):
    from matwork.ai.connections import ProfileStore

    app, widget = dialog
    enable_cloud(widget)
    wait_for_catalog(app, widget, model_http)
    identifier = widget._current_id
    widget.save_settings()
    loaded = ProfileStore(widget.profile_store.path).load()
    profile = next(profile for profile in loaded.profiles if profile.id == identifier)
    assert profile.model == "fixture-first"
    assert profile.external_network_enabled
    assert len(model_http.calls) == 1
    assert b"fixture-key" not in widget.profile_store.path.read_bytes()


def test_manual_model_and_later_selection_survive_catalog_refresh(dialog, model_http):
    app, widget = dialog
    preset(widget, "deepseek")
    type_text(widget.model_combo.lineEdit(), "manual-fixture")
    widget.network_check.setChecked(True)
    type_text(widget.key_edit, "fixture-key")
    wait_for_catalog(app, widget, model_http)
    assert widget.model_combo.currentText() == "manual-fixture"
    widget.model_combo.setCurrentIndex(widget.model_combo.findText("fixture-second"))
    widget.model_combo.activated.emit(widget.model_combo.currentIndex())
    widget.models_button.click()
    wait_for_catalog(app, widget, model_http, count=2)
    assert widget.model_combo.currentText() == "fixture-second"


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_choose_model_button_opens_keyboard_selectable_catalog(themed_dialog, model_http, theme):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    app, widget = themed_dialog
    model_http.response = lambda request: httpx.Response(200, json={"data": [
        {"id": "deepseek-flash"}, {"id": "deepseek-v4-pro"}]})
    assert app.property("matworkTheme") == theme
    assert not widget.choose_model_button.isEnabled()
    enable_cloud(widget)
    wait_for_catalog(app, widget, model_http)
    assert widget.choose_model_button.isEnabled()
    assert widget.model_combo.currentText() == "deepseek-flash"
    widget.showNormal()
    widget.raise_()
    widget.activateWindow()
    wait(app, widget.isActiveWindow)
    assert widget.isActiveWindow()
    QTest.qWait(200)
    QTest.mouseClick(widget.choose_model_button, Qt.MouseButton.LeftButton)
    wait(app, lambda: app.activePopupWidget() is not None)
    keyboard_target = app.focusWidget()
    assert keyboard_target is not None
    QTest.keyClick(keyboard_target, Qt.Key.Key_Down)
    QTest.keyClick(keyboard_target, Qt.Key.Key_Return)
    wait(app, lambda: widget.model_combo.currentText() == "deepseek-v4-pro")
    assert app.activePopupWidget() is None
    assert widget._drafts[widget._current_id]["model"] == "deepseek-v4-pro"
    assert len(model_http.calls) == 1


@pytest.mark.parametrize("action", ["close", "switch", "disable_network"])
def test_pending_timer_is_cancelled_before_any_request(dialog, model_http, action):
    app, widget = dialog
    enable_cloud(widget)
    assert widget._discovery_timer.isActive()
    if action == "close":
        widget.reject()
    elif action == "switch":
        widget.add_profile()
    else:
        widget.network_check.setChecked(False)
    advance(app)
    assert model_http.calls == []
    assert not widget._discovery_timer.isActive()
    assert widget.save_button.isEnabled()


@pytest.mark.parametrize("change", ["address", "protocol"])
def test_endpoint_changes_clear_pending_key_and_do_not_forward_it(dialog, model_http, change):
    app, widget = dialog
    enable_cloud(widget)
    identifier = widget._current_id
    assert identifier in widget._pending_keys
    if change == "address":
        widget.address_edit.selectAll()
        type_text(widget.address_edit, "https://changed.example/v1")
    else:
        index = widget.protocol_combo.findData("anthropic")
        widget.protocol_combo.setCurrentIndex(index)
        widget.protocol_combo.activated.emit(index)
    assert not widget.key_edit.text()
    assert identifier not in widget._pending_keys
    advance(app)
    assert model_http.calls == []
    widget.models_button.click()
    wait(app, lambda: not widget._requests)
    assert model_http.calls == []
    assert "密钥" in widget.status.text()


@pytest.mark.parametrize("provider", ["ark", "zhipu", "minimax"])
def test_provider_without_catalog_prompts_for_manual_model_without_network(dialog, model_http, provider):
    app, widget = dialog
    preset(widget, provider)
    widget.network_check.setChecked(True)
    type_text(widget.key_edit, "fixture-key")
    advance(app)
    assert model_http.calls == []
    assert not widget._discovery_timer.isActive()
    assert "模型" in widget.status.text()
    assert "填写" in widget.status.text() or "手填" in widget.status.text()


def test_replaced_key_cancels_stale_result_before_next_discovery(dialog, model_http):
    app, widget = dialog
    entered, release = threading.Event(), threading.Event()

    def blocked_response(request):
        entered.set()
        release.wait(4)
        model = "fresh-fixture" if request.headers["authorization"].endswith("-updated") else "stale-fixture"
        return httpx.Response(200, json={"data": [{"id": model}]})

    model_http.response = blocked_response
    enable_cloud(widget)
    try:
        wait(app, entered.is_set)
        cancellation = widget._cancel_event
        type_text(widget.key_edit, "-updated")
        assert cancellation.is_set()
        release.set()
        wait(app, lambda: not widget._requests)
        assert widget.model_combo.currentText() == ""
        assert widget.model_combo.findText("stale-fixture") == -1
        assert widget._current_id not in widget._catalogs
        wait_for_catalog(app, widget, model_http, count=2)
        assert widget.model_combo.currentText() == "fresh-fixture"
        assert widget.model_combo.findText("stale-fixture") == -1
    finally:
        release.set()


def test_name_and_scope_edits_during_discovery_keep_request_and_preserve_model(dialog, model_http):
    app, widget = dialog
    entered, release = threading.Event(), threading.Event()

    def blocked_response(request):
        entered.set()
        release.wait(4)
        return httpx.Response(200, json={"data": [{"id": "returned-fixture"}]})

    model_http.response = blocked_response
    preset(widget, "deepseek")
    type_text(widget.model_combo.lineEdit(), "manual-fixture")
    widget.network_check.setChecked(True)
    type_text(widget.key_edit, "fixture-key")
    assert not widget.save_button.isEnabled()
    try:
        wait(app, entered.is_set)
        cancellation = widget._cancel_event
        assert not widget.save_button.isEnabled()
        type_text(widget.name_edit, " renamed")
        widget.scope_checks["structure_summary"].setChecked(True)
        assert not cancellation.is_set()
        assert not widget.save_button.isEnabled()
        release.set()
        wait_for_catalog(app, widget, model_http)
        assert widget.model_combo.currentText() == "manual-fixture"
        assert widget.model_combo.findText("returned-fixture") != -1
        assert widget.save_button.isEnabled()
    finally:
        release.set()


@pytest.mark.parametrize("action", ["close", "switch"])
def test_inflight_request_is_cancelled_when_window_closes_or_profile_changes(dialog, model_http, action):
    app, widget = dialog
    entered, release = threading.Event(), threading.Event()

    def blocked_response(request):
        entered.set()
        release.wait(4)
        return httpx.Response(200, json={"data": [{"id": "discarded-fixture"}]})

    model_http.response = blocked_response
    enable_cloud(widget)
    identifier = widget._current_id
    try:
        wait(app, entered.is_set)
        cancellation = widget._cancel_event
        if action == "close":
            widget.reject()
        else:
            widget.add_profile()
        assert cancellation.is_set()
        release.set()
        wait(app, lambda: not widget._requests)
        assert widget.model_combo.currentText() == ""
        assert widget.model_combo.findText("discarded-fixture") == -1
        assert identifier not in widget._catalogs
        assert len(model_http.calls) == 1
    finally:
        release.set()


def test_profile_switch_restores_catalog_and_current_selection(dialog, model_http):
    app, widget = dialog
    enable_cloud(widget)
    wait_for_catalog(app, widget, model_http)
    identifier = widget._current_id
    widget.model_combo.setCurrentIndex(widget.model_combo.findText("fixture-second"))
    widget.model_combo.activated.emit(widget.model_combo.currentIndex())
    widget.add_profile()
    assert widget.model_combo.count() == 0
    assert widget.model_combo.currentText() == ""
    widget.profile_list.setCurrentRow(0)
    app.processEvents()
    assert widget._current_id == identifier
    assert widget.model_combo.currentText() == "fixture-second"
    assert [widget.model_combo.itemText(i) for i in range(widget.model_combo.count())] == [
        "fixture-first", "fixture-second"]
    advance(app)
    assert len(model_http.calls) == 1


def test_selecting_same_provider_again_resets_its_catalog(dialog, model_http):
    app, widget = dialog
    enable_cloud(widget)
    wait_for_catalog(app, widget, model_http)
    identifier = widget._current_id
    assert identifier in widget._catalogs
    preset(widget, "deepseek")
    assert widget._current_id == identifier
    assert identifier not in widget._catalogs
    assert widget.model_combo.count() == 0
    assert widget.model_combo.currentText() == ""
    assert not widget.network_check.isChecked()
    assert not widget.key_edit.text()
    advance(app)
    assert len(model_http.calls) == 1


@pytest.mark.parametrize("authorized", [False, True])
def test_saved_fixture_key_only_autoloads_when_network_was_authorized(
    tmp_path, native_app, model_http, authorized,
):
    from PySide6.QtCore import QCoreApplication, QEvent

    from matwork.ai.connections import ProfileStore, profile_from_preset
    from matwork.ai.secrets import DPAPISecretStore
    from matwork.ui.ai_settings import AIConnectionsDialog

    profile = profile_from_preset("deepseek", external_network_enabled=authorized)
    ProfileStore(tmp_path / "ai-connections.json").save([profile], profile.id)
    keys = DPAPISecretStore(tmp_path / "ai-secrets")
    keys.set(profile, "saved-fixture-key")
    original_ciphertext = keys._path(profile).read_bytes()
    widget = AIConnectionsDialog(tmp_path)
    widget.show()
    try:
        assert widget.key_edit.text() == ""
        if authorized:
            wait_for_catalog(native_app, widget, model_http)
            assert model_http.calls[0].headers["authorization"] == "Bearer saved-fixture-key"
            assert widget.model_combo.currentText() == "fixture-first"
        else:
            advance(native_app)
            assert model_http.calls == []
            assert widget.model_combo.currentText() == ""
        assert keys._path(profile).read_bytes() == original_ciphertext
    finally:
        widget.reject()
        wait(native_app, lambda: not widget._requests)
        widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
