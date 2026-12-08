"""Real native workspace behavior; synthetic structures, no engine execution."""
import os

import pytest
import test_product_ui
from test_product_ui import project_with_structure, wait_for

product = test_product_ui.product
pytestmark = pytest.mark.skipif(os.environ.get('MATWORK_GUI_TESTS') != '1', reason='Requires native Qt')


def test_model_scroll_keeps_header_fixed_and_columns_independent(product):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QScrollArea
    app, window, _ = product
    project_with_structure(product)
    window.resize(1280, 650)
    window._show_dock('process')
    window._set_structure_height(900)
    window.sidebar_scroll.widget().setMinimumHeight(1100)
    window.process_host.setMinimumHeight(1200)
    app.processEvents()
    areas = (window.sidebar_scroll, window.center_scroll, window.process_scroll)
    assert all(isinstance(area, QScrollArea) for area in areas)
    assert window.content_stack.currentWidget() is window.workspace
    before = window.primary_toolbar.mapToGlobal(QPoint(0, 0))
    assert all(area.verticalScrollBar().maximum() > 0 for area in areas)
    for area in areas:
        values = [other.verticalScrollBar().value() for other in areas]
        area.verticalScrollBar().setValue(70)
        app.processEvents()
        for other, previous in zip(areas, values):
            if other is not area:
                assert other.verticalScrollBar().value() == previous
    assert window.primary_toolbar.mapToGlobal(QPoint(0, 0)) == before
    window.center_scroll.ensureWidgetVisible(window.structure_ai_prompt)
    app.processEvents()
    assert window.structure_ai_prompt.isVisible()


def test_canvas_resize_is_bounded_and_does_not_discard_ai_draft(product):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    app, window, _ = product
    project_with_structure(product)
    window.structure_ai_prompt.setPlainText('GaAs(001) 表面\n' * 40)
    window._set_structure_height(420)
    app.processEvents()
    height = window.workspace.area.height()
    handle = window.model_splitter.handle(1)
    handle.setFocus()
    QTest.keyClick(handle, Qt.Key.Key_Down)
    app.processEvents()
    assert window.workspace.area.height() > height
    window._set_structure_height(99999)
    app.processEvents()
    assert window.workspace.area.height() <= 1200
    assert window.structure_ai_prompt.toPlainText().endswith('表面\n')
    assert window.structure_ai_prompt.maximumHeight() <= 100


def test_no_task_inspector_is_compact_and_run_reveals_data(product):
    app, window, _ = product
    window._sync_inspector_state(None)
    app.processEvents()
    assert window.docks['monitor'].isVisible()
    for key in ('live_chart', 'live_files', 'live_structure'):
        assert window.docks[key].isHidden()
    assert not window.monitor.progress.isVisible()
    window._sync_inspector_state({'id': 'synthetic', 'state': 'RUNNING'})
    app.processEvents()
    assert window.docks['live_chart'].isVisible()
    assert window.docks['live_files'].isVisible()
    assert not window.docks['live_structure'].isExpanded()
    assert window.monitor.progress.isVisible()


def test_monitor_refresh_preserves_explicit_panel_choices(product):
    app, window, _ = product
    run = {'id': 'synthetic', 'state': 'RUNNING'}
    window._sync_inspector_state(run)
    chart = window.docks['live_chart']
    chart.setExpanded(False)
    window.docks['live_files'].hide()
    frame = window.docks['live_structure']
    frame.setFloating(True)
    window._sync_inspector_state(None)
    window._sync_inspector_state(run)
    app.processEvents()
    assert not chart.isExpanded()
    assert window.docks['live_files'].isHidden()
    assert frame.isFloating() and frame._dialog.isVisible()
    frame.setFloating(False)


def test_panel_more_menu_restores_hides_and_floats(product):
    app, window, _ = product
    window._sync_inspector_state({'id': 'synthetic'})
    panel = window.docks['live_chart']
    assert panel.more_button.accessibleName() == '实际能量面板选项'
    assert panel.more_button.menu() is not None
    panel.float_action.trigger()
    wait_for(app, panel.isFloating)
    panel._dialog.close()
    wait_for(app, lambda: not panel.isFloating())
    panel.hide_action.trigger()
    assert panel.isHidden()
    panel.toggleViewAction().trigger()
    assert panel.isVisible()


def test_manual_inspector_choices_restore_without_empty_defaults_overwriting(product):
    from matwork.ui.window import MainWindow
    app, window, service = product
    project_with_structure(product)
    window._sync_inspector_state({'id': 'synthetic'})
    window.docks['live_chart'].setExpanded(False)
    window.docks['live_files'].hide()
    window.close()
    wait_for(app, lambda: not window._tasks)
    restored = MainWindow(service)
    try:
        restored.show()
        wait_for(app, lambda: not restored._tasks)
        restored._sync_inspector_state({'id': 'other-synthetic'})
        assert not restored.docks['live_chart'].isExpanded()
        assert restored.docks['live_files'].isHidden()
    finally:
        restored.close()
        wait_for(app, lambda: not restored._tasks)
        restored.deleteLater()


def test_explicit_inspector_open_survives_narrow_window_resize(product):
    app, window, _ = product
    window.resize(1000, 650)
    app.processEvents()
    window._show_dock('process')
    window.resize(1050, 660)
    app.processEvents()
    assert window.docks['process'].isVisible()


def test_focusing_canvas_preserves_user_height_when_assistant_returns(product):
    app, window, _ = product
    project_with_structure(product)
    window._set_structure_height(480)
    window._set_structure_height(.95)
    assert window.model_splitter.widget(1).isHidden()
    window._set_structure_height(.65)
    app.processEvents()
    assert window.workspace.area.height() == 480
    assert window.structure_ai_prompt.isVisible()


def test_explicitly_hidden_floating_panel_stays_hidden_on_refresh(product):
    app, window, _ = product
    window._sync_inspector_state({'id': 'synthetic'})
    panel = window.docks['live_chart']
    panel.setFloating(True)
    panel.hide()
    window._sync_inspector_state({'id': 'synthetic', 'state': 'SUCCEEDED'})
    app.processEvents()
    assert panel.isHidden()
    assert panel.isFloating()
    assert not panel._dialog.isVisible()
    panel.setFloating(False)


def test_focused_canvas_restores_previous_height_after_restart(product):
    from matwork.ui.window import MainWindow
    app, window, service = product
    project_with_structure(product)
    window._set_structure_height(480)
    window._set_structure_height(.95)
    window.close()
    wait_for(app, lambda: not window._tasks)
    restored = MainWindow(service)
    try:
        restored.show()
        wait_for(app, lambda: not restored._tasks)
        assert restored.model_splitter.widget(1).isHidden()
        restored._set_structure_height(.65)
        app.processEvents()
        assert restored.workspace.area.height() == 480
    finally:
        restored.close()
        wait_for(app, lambda: not restored._tasks)
        restored.deleteLater()


def test_manual_inspector_visibility_restores_in_narrow_window(product):
    from matwork.ui.window import MainWindow
    app, window, service = product
    window.resize(1000, 650)
    app.processEvents()
    window._show_dock('process')
    window.close()
    wait_for(app, lambda: not window._tasks)
    restored = MainWindow(service)
    try:
        restored.show()
        wait_for(app, lambda: not restored._tasks)
        restored.resize(1050, 660)
        app.processEvents()
        assert restored.docks['process'].isVisible()
    finally:
        restored.close()
        wait_for(app, lambda: not restored._tasks)
        restored.deleteLater()
