"""Actual desktop interactions for the 0.2 product workflow.

Provider/research and study records explicitly labelled as protocol fixtures
never represent an AI evaluation or a successfully executed scientific task.
Run with MATWORK_GUI_TESTS=1 on an interactive Windows desktop.
"""
from __future__ import annotations

import json
import os
import threading
from time import monotonic

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires actual Qt desktop")


class NoEngineRuntime:
    def health(self):
        return {"ready": False, "engines": {}, "message": "Product UI protocol fixture; no engine execution"}

    def configure(self, settings):
        pass

    def submit(self, *args, **kwargs):
        raise AssertionError("Product UI tests must not execute a scientific task")


def wait_for(app, condition, timeout=10):
    from PySide6.QtTest import QTest

    deadline = monotonic() + timeout
    while monotonic() < deadline:
        app.processEvents()
        if condition():
            QTest.qWait(30)
            return
        QTest.qWait(10)
    raise AssertionError("Product UI operation timed out")


@pytest.fixture
def product(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from matwork.backend.service import Service
    from matwork.ui.window import MainWindow

    monkeypatch.setenv("MATWORK_SKIP_ONBOARDING", "1")
    app = QApplication.instance() or QApplication([])
    service = Service(tmp_path / "data", runtime=NoEngineRuntime())
    window = MainWindow(service)
    window.resize(1280, 850)
    window.show()
    wait_for(app, lambda: not window._tasks)
    yield app, window, service
    window.close()
    wait_for(app, lambda: not window._tasks)
    from PySide6.QtCore import QCoreApplication, QEvent
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def project_with_structure(product):
    from matwork.science.structures import build_si_bulk

    app, window, service = product
    project = service.create_project("产品UI测试 · 无科学计算")
    structure = service.save_structure(project["id"], build_si_bulk())
    window.refresh_projects(project["id"])
    wait_for(app, lambda: window._structure is not None and window._structure.id == structure.id and not window._tasks)
    return project, structure


def automate_modal(monkeypatch, app, dialog_type, invoke, start, ready, finish):
    """Drive either a native modal or the real embedded workflow event loop."""
    from PySide6.QtCore import QTimer

    from matwork.ui.assistant import AssistantHost

    original_exec = dialog_type.exec
    original_open = AssistantHost.open_workflow
    errors = []
    observed = []
    completed = []
    timers = []

    def prepare(dialog):
        observed.append(dialog)
        deadline = monotonic() + 10
        timer = QTimer(dialog)
        timers.append(timer)
        timer.setInterval(15)

        def guard(action):
            try:
                action()
            except Exception as error:
                errors.append(error)
                timer.stop()
                dialog.reject()

        def poll():
            if monotonic() > deadline:
                raise AssertionError("Modal automation timed out: " + dialog.status.text())
            if ready(dialog):
                timer.stop()
                finish(dialog)
                if dialog.isVisible():
                    raise AssertionError("Modal action did not close: " + dialog.status.text())
                completed.append(dialog)

        timer.timeout.connect(lambda: guard(poll))
        QTimer.singleShot(0, lambda: guard(lambda: (start(dialog), timer.start())))
        return timer

    def execute(dialog):
        timer = prepare(dialog)
        result = original_exec(dialog)
        timer.stop()
        return result

    def open_embedded(host, dialog, title=None):
        opened = original_open(host, dialog, title)
        if opened and isinstance(dialog, dialog_type):
            prepare(dialog)
        return opened

    monkeypatch.setattr(dialog_type, "exec", execute)
    monkeypatch.setattr(AssistantHost, "open_workflow", open_embedded)
    invoke()
    assert observed, "The requested workflow was never opened"
    try:
        wait_for(app, lambda: bool(completed or errors), timeout=12)
    finally:
        for timer in timers:
            timer.stop()
    assert not errors, repr(errors)
    assert len(completed) == 1


def advice_for(window):
    from matwork.ai.operations import ParameterAdvice, ParameterSuggestion, settings_fingerprint

    current = window._request().qe
    return ParameterAdvice(summary="UI protocol fixture; not researched or validated parameter advice",
        settings_fingerprint=settings_fingerprint(current), structure_id=window._structure.id, mode="ui_protocol_fixture",
        suggestions=[ParameterSuggestion(field="ecutwfc_ry", before=current.ecutwfc_ry, after=50.0,
                       original_after=50.0, reason="UI fixture for selective acceptance", source_ids=[], origin="rule"),
                     ParameterSuggestion(field="ecutrho_ry", before=current.ecutrho_ry, after=400.0,
                       original_after=400.0, reason="UI fixture, intentionally not accepted", source_ids=[], origin="rule")],
        warnings=["No scientific or AI accuracy claim"])


def test_sentence_preview_and_accept_save_through_real_main_window(product, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.ui.workflows import StructureBuilderDialog

    app, window, service = product
    project = service.create_project("一句话建模测试")
    window.refresh_projects(project["id"])
    wait_for(app, lambda: window._project_id == project["id"] and not window._tasks)

    def start(dialog):
        dialog.query.setText("Si金刚石体相，晶格常数5.43Å，2×2×2超胞")
        QTest.mouseClick(dialog.generate, Qt.MouseButton.LeftButton)

    def finish(dialog):
        assert len(dialog.structure.sites) == 64
        assert dialog.viewer.structure.id == dialog.structure.id
        assert dialog.accept_structure.isEnabled()
        assert not service.list_structures(project["id"])
        QTest.mouseClick(dialog.accept_structure, Qt.MouseButton.LeftButton)

    automate_modal(monkeypatch, app, StructureBuilderDialog, window.build_with_ai, start,
                   lambda d: not d._pending and d.structure is not None, finish)
    wait_for(app, lambda: window._structure is not None and len(window._structure.sites) == 64 and not window._tasks)
    assert len(service.list_structures(project["id"])) == 1
    assert window._structure.metadata["optimized"] is False
    assert window._structure.metadata["recipe_provenance"]["mode"] == "deterministic_rule"
    assert not service.list_runs(project["id"])


def test_edited_recipe_requires_new_valid_preview(product):
    from matwork.ui.workflows import StructureBuilderDialog

    app, window, _ = product
    project_with_structure(product)
    dialog = StructureBuilderDialog(window)
    dialog.show()
    dialog.query.setText("Si bulk 2x2x2")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    original = dialog.structure
    recipe = json.loads(dialog.recipe.toPlainText())
    recipe["repeat"] = [1, 1, 1]
    dialog.recipe.setPlainText(json.dumps(recipe))
    assert not dialog.accept_structure.isEnabled()
    assert dialog.structure.id == original.id
    dialog.rebuild()
    wait_for(app, lambda: not dialog._pending)
    assert dialog.accept_structure.isEnabled()
    assert len(dialog.structure.sites) == 8
    assert dialog.structure.id != original.id
    dialog.reject()


def test_invalid_edited_recipe_cannot_accept_old_preview(product):
    from matwork.ui.workflows import StructureBuilderDialog

    app, window, _ = product
    project_with_structure(product)
    dialog = StructureBuilderDialog(window)
    dialog.show()
    dialog.query.setText("Si bulk")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    original = dialog.structure
    dialog.recipe.setPlainText('{"invalid": true}')
    assert not dialog.accept_structure.isEnabled()
    dialog.rebuild()
    wait_for(app, lambda: not dialog._pending)
    assert dialog.structure.id == original.id
    assert not dialog.accept_structure.isEnabled()
    assert "保留" in dialog.status.text()
    dialog.reject()


def test_cancelled_recipe_rebuild_does_not_reenable_stale_preview(product, monkeypatch):
    from matwork.science import recipes
    from matwork.ui.workflows import StructureBuilderDialog

    app, window, _ = product
    project_with_structure(product)
    dialog = StructureBuilderDialog(window)
    dialog.show()
    dialog.query.setText("Si bulk 2x2x2")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    original = dialog.structure
    value = json.loads(dialog.recipe.toPlainText())
    value["repeat"] = [1, 1, 1]
    dialog.recipe.setPlainText(json.dumps(value))
    gate, entered = threading.Event(), threading.Event()
    actual_builder = recipes.build_recipe

    def delayed(recipe):
        entered.set()
        gate.wait(5)
        return actual_builder(recipe)

    monkeypatch.setattr(recipes, "build_recipe", delayed)
    dialog.rebuild()
    wait_for(app, entered.is_set)
    dialog.cancel_pending()
    assert not dialog.accept_structure.isEnabled()
    gate.set()
    wait_for(app, lambda: not dialog._jobs)
    assert dialog.structure.id == original.id
    assert not dialog.accept_structure.isEnabled()
    assert len(dialog.structure.sites) == 64
    dialog.reject()


def test_selected_parameter_application_and_manual_edit_are_reviewable(product, monkeypatch):
    from PySide6.QtCore import Qt

    from matwork.ui.workflows import ParameterAdviceDialog

    app, window, _ = product
    project_with_structure(product)
    advice = advice_for(window)
    original = window._request().qe.model_dump()

    def start(dialog):
        dialog.show_advice((None, advice))
        assert window.qe_ecut.value() == original["ecutwfc_ry"]
        dialog.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
        dialog.table.item(0, 2).setText("55.0")

    automate_modal(monkeypatch, app, ParameterAdviceDialog, window.research_parameters, start,
                   lambda d: d.advice is not None, lambda d: d.apply_selected())
    current = window._request().qe.model_dump()
    assert current["ecutwfc_ry"] == 55
    assert current["ecutrho_ry"] == original["ecutrho_ry"]
    for key in ("functional", "total_charge", "conv_thr_ry", "pseudopotentials", "occupations"):
        assert current[key] == original[key]


def test_parameter_lock_refuses_batch_without_mutation(product):
    from PySide6.QtCore import Qt

    from matwork.ui.workflows import ParameterAdviceDialog

    _, window, _ = product
    project_with_structure(product)
    dialog = ParameterAdviceDialog(window)
    original = window._request().qe.model_dump()
    dialog.show_advice((None, advice_for(window)))
    dialog.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    dialog.locks["ecutwfc_ry"].setChecked(True)
    dialog.apply_selected()
    assert dialog.accepted_settings is None
    assert "锁定" in dialog.status.text()
    assert window._request().qe.model_dump() == original
    dialog.reject()


def test_parameter_advice_rejects_current_settings_change(product):
    from PySide6.QtCore import Qt

    from matwork.ui.workflows import ParameterAdviceDialog

    _, window, _ = product
    project_with_structure(product)
    dialog = ParameterAdviceDialog(window)
    dialog.show_advice((None, advice_for(window)))
    dialog.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    window.qe_charge.setValue(1)
    dialog.apply_selected()
    assert dialog.accepted_settings is None
    assert "改变" in dialog.status.text()
    assert window.qe_charge.value() == 1
    assert window.qe_ecut.value() == 40
    dialog.reject()


def test_cancelled_late_response_cannot_overwrite_new_result(product):
    from matwork.ui.workflows import ReviewDialog

    app, window, _ = product
    dialog = ReviewDialog("取消协议测试", window)
    gate = threading.Event()
    entered = threading.Event()
    accepted = []

    def slow(event):
        entered.set()
        gate.wait(5)
        return "old-late-result"

    dialog.start_job(slow, accepted.append)
    wait_for(app, entered.is_set)
    dialog.cancel_pending()
    dialog.start_job(lambda event: "new-result", accepted.append)
    wait_for(app, lambda: not dialog._pending and accepted == ["new-result"])
    gate.set()
    wait_for(app, lambda: not dialog._jobs)
    assert accepted == ["new-result"]
    dialog.reject()


def test_settings_preview_cancel_then_save_persists_only_acceptance(product):
    from matwork.ui.appearance import load_appearance
    from matwork.ui.settings import SettingsDialog

    app, window, service = product
    initial = window.appearance.model_copy(deep=True)
    dialog = SettingsDialog(window)
    dialog.show()
    dialog.theme.setCurrentIndex(dialog.theme.findData("dark"))
    app.processEvents()
    assert window.appearance.theme == "dark"
    assert load_appearance(service.data_dir) == initial
    dialog.reject()
    assert window.appearance == initial
    assert not (service.data_dir / "appearance.json").exists()
    saved = SettingsDialog(window)
    saved.theme.setCurrentIndex(saved.theme.findData("minimal"))
    saved.font_size.setValue(11)
    saved.autosave.setChecked(False)
    saved.save()
    assert load_appearance(service.data_dir).theme == "minimal"
    assert load_appearance(service.data_dir).font_size == 11
    assert window.settings.value("general/autosave_parameters", True, type=bool) is False
    assert not (service.data_dir / "ai-connections.json").exists()


def test_structure_search_clear_restores_current_project_scope(product):
    from matwork.science.structures import build_si_slab

    app, window, service = product
    project, structure = project_with_structure(product)
    service.save_structure(project["id"], build_si_slab())
    window.refresh_structures(structure.id)
    wait_for(app, lambda: len(window._structures) == 2 and not window._tasks)
    selected = window._structure.id
    window._show_dock('projects')
    window.structure_search.setText("a-keyword-that-does-not-exist")
    wait_for(app, lambda: not window.structure_filter_timer.isActive())
    assert "找到0/2" in window.project_caption.text()
    assert window.empty_projects.isVisible()
    assert "清除" in window.empty_projects.text()
    assert window._structure.id == selected
    window.structure_search.clear()
    wait_for(app, lambda: not window.structure_filter_timer.isActive())
    assert not window.empty_projects.isVisible()
    assert any(not window.structure_tree.topLevelItem(i).isHidden() for i in range(window.structure_tree.topLevelItemCount()))


def test_automatic_parameter_drafts_are_saved_and_project_isolated(product):
    app, window, service = product
    first, _ = project_with_structure(product)
    window.qe_ecut.setValue(57)
    key = f"parameters/{first['id']}"
    wait_for(app, lambda: window.settings.contains(key) and json.loads(window.settings.value(key))["qe_ecut"] == 57)
    second = service.create_project("独立草稿项目")
    window.refresh_projects(second["id"])
    wait_for(app, lambda: window._project_id == second["id"] and not window._tasks)
    assert window.qe_ecut.value() == 40
    window.qe_ecut.setValue(73)
    key2 = f"parameters/{second['id']}"
    wait_for(app, lambda: window.settings.contains(key2) and json.loads(window.settings.value(key2))["qe_ecut"] == 73)
    window.refresh_projects(first["id"])
    wait_for(app, lambda: window._project_id == first["id"] and not window._tasks)
    assert window.qe_ecut.value() == 57
    assert json.loads(window.settings.value(key2))["qe_ecut"] == 73


def test_study_dialog_submits_explicit_budget_and_stable_ids_only(product, monkeypatch):
    from matwork.ui.study import ConvergenceStudyDialog

    app, window, service = product
    project_with_structure(product)
    submitted, records, stopped = [], [], []

    def create(payload):
        submitted.append(payload)
        record = {"id": payload.study_id, "state": "RUNNING", "message": "UI protocol fixture; not an actual calculation",
                  "request": payload.model_dump(mode="json"), "points": [], "updated_at": "2026-10-16T10:00:00Z"}
        records[:] = [record]
        return record

    def stop(identity):
        stopped.append(identity)
        records[0]["state"] = "CANCELLED"
        return records[0]

    monkeypatch.setattr(service, "create_study", create)
    monkeypatch.setattr(service, "list_studies", lambda project_id: list(records))
    monkeypatch.setattr(service, "cancel_study", stop)
    dialog = ConvergenceStudyDialog(window)
    dialog.show()
    wait_for(app, lambda: not dialog._pending)
    dialog.values.setText("40, 50")
    dialog.start_study()
    assert not submitted
    assert "未启动" in dialog.status.text()
    dialog.values.setText("40, 50, 60")
    assert "3次计算" in dialog.budget.text()
    assert "非耗时预测" in dialog.budget.text()
    dialog.start_study()
    wait_for(app, lambda: len(submitted) == 1 and not dialog._pending and dialog.table.rowCount() == 1)
    assert submitted[0].values == [40.0, 50.0, 60.0]
    assert submitted[0].workflow.qe.calculation == "scf"
    dialog.start_study()
    wait_for(app, lambda: len(submitted) == 2 and not dialog._pending)
    assert submitted[0].study_id == submitted[1].study_id
    assert submitted[0].workflow.submission_id == submitted[1].workflow.submission_id
    assert dialog.stop_button.isEnabled()
    dialog.stop_study()
    wait_for(app, lambda: stopped and not dialog._pending and not dialog.stop_button.isEnabled())
    assert stopped == [submitted[0].study_id]
    dialog.reject()
    assert not dialog.timer.isActive()


@pytest.mark.parametrize("theme", ["light", "dark", "minimal"])
def test_minimum_window_keeps_navigation_and_primary_actions_reachable(product, theme):
    from PySide6.QtCore import QPoint

    from matwork.ui.appearance import AppearanceSettings

    app, window, _ = product
    project_with_structure(product)
    window.apply_appearance(AppearanceSettings(theme=theme), persist=False)
    window._apply_work_mode('monitor')
    window.resize(1000, 650)
    app.processEvents()
    assert window.width() == 1000 and window.height() == 650
    # 0.4 moves the parameter form into a dock; its primary actions remain in
    # the always-visible toolbar while the form is closed.
    for control in (window.primary_toolbar.widgetForAction(window.preview_action),
                    window.primary_toolbar.widgetForAction(window.submit_action),
                    window.sidebar.search):
        position = control.mapTo(window, QPoint(0, 0))
        assert control.isVisible()
        assert position.y() >= 0
        assert position.y() + control.height() <= window.height()
        assert control.height() >= 20
    window.show_bottom('详情与日志')
    app.processEvents()
    tabs = window.bottom_tabs.tabBar()
    position = tabs.mapTo(window, QPoint(0, 0))
    assert tabs.isVisible()
    assert 0 <= position.y() < window.height()
    index = next(i for i in range(window.bottom_tabs.count()) if window.bottom_tabs.tabText(i) == '详情与日志')
    assert tabs.tabRect(index).height() >= 20
    assert window.tasks_page.isVisible()


def test_long_structure_names_do_not_force_window_off_screen(product):
    from matwork.science.structures import build_si_bulk

    app, window, service = product
    project_with_structure(product)
    structure = build_si_bulk()
    structure.name = "长名称边界：Si晶体与表面的未优化初始结构与计算方案；" * 5
    saved = service.save_structure(window._project_id, structure)
    window._structures[saved.id] = saved
    window._set_structure(saved)
    window.resize(1000, 650)
    app.processEvents()
    assert window.width() == 1000
    assert window.viewer.width() >= 280
    assert window.primary_toolbar.widgetForAction(window.submit_action).isVisible()
