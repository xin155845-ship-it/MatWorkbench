"""Native project navigation tests; no scientific engine or paid AI calls."""
import os

import pytest
import test_product_ui
from test_product_ui import project_with_structure, wait_for

product = test_product_ui.product
pytestmark = pytest.mark.skipif(os.environ.get('MATWORK_GUI_TESTS') != '1', reason='Requires native Qt')


def test_project_rows_use_stable_ids_and_preserve_independent_drafts(product):
    from PySide6.QtCore import Qt
    app, window, service = product
    first, _structure = project_with_structure(product)
    second = service.create_project(first['name'])
    window.refresh_projects(first['id'])
    wait_for(app, lambda: not window._tasks)
    window.qe_ecut.setValue(77)
    window.project_start.prompt.setText('first project draft')
    for index in range(window.sidebar.projects.count()):
        item = window.sidebar.projects.item(index)
        if item.data(Qt.ItemDataRole.UserRole) == second['id']:
            window.sidebar.projects.setCurrentItem(item)
            break
    wait_for(app, lambda: window._project_id == second['id'] and not window._tasks)
    assert window.content_stack.currentWidget() is window.project_start
    assert window.project_start.prompt.text() == ''
    assert window.qe_ecut.value() != 77
    window._navigate_project(first['id'])
    wait_for(app, lambda: window._project_id == first['id'] and not window._tasks)
    assert window.qe_ecut.value() == 77
    assert window.project_start.prompt.text() == 'first project draft'
    assert window.content_stack.currentWidget() is window.workspace


def test_search_does_not_change_project_and_clear_restores_rows(product):
    app, window, service = product
    project, _structure = project_with_structure(product)
    window.sidebar.search.setText('no such project')
    app.processEvents()
    assert window._project_id == project['id']
    assert window.sidebar.empty.isVisible()
    assert all(window.sidebar.projects.item(i).isHidden() for i in range(window.sidebar.projects.count()))
    window.sidebar.search.clear()
    app.processEvents()
    assert window._project_id == project['id']
    assert not window.sidebar.empty.isVisible()
    assert not window.sidebar.projects.item(0).isHidden()


def test_results_use_central_canvas_and_sidebar_stays_reachable(product):
    app, window, service = product
    project_with_structure(product)
    window.sidebar.modes['results'].click()
    wait_for(app, lambda: not window._tasks)
    assert window.content_stack.currentWidget() is window.results_page
    assert window.docks['navigation'].isVisible()
    assert not window.docks['live_structure'].isVisible()
    window.sidebar.modes['model'].click()
    assert window.content_stack.currentWidget() is window.workspace
    assert not window.menuBar().isVisible()
    assert window.sidebar.modes['model'].isChecked()


def test_structure_list_is_explicitly_accessible(product):
    app, window, service = product
    project_with_structure(product)
    assert not window.docks['projects'].isVisible()
    window._show_dock('projects')
    assert window.structure_search.isVisible()
    assert window.structure_tree.topLevelItemCount() == 1
    window.refresh_runs()
    wait_for(app, lambda: not window._tasks)
    assert window.content_stack.currentWidget() is window.docks['projects']
    item = window.structure_tree.topLevelItem(0).child(0)
    window._tree_clicked(item, 0)
    assert window.content_stack.currentWidget() is window.workspace


def test_sidebar_and_results_restore_after_restart(product):
    from matwork.ui.window import MainWindow
    app, window, service = product
    project, _structure = project_with_structure(product)
    window._apply_work_mode('results')
    wait_for(app, lambda: not window._tasks)
    window.close()
    wait_for(app, lambda: not window._tasks)
    restored = MainWindow(service)
    try:
        restored.show()
        wait_for(app, lambda: restored._project_id == project['id'] and not restored._tasks)
        assert restored.sidebar.modes['results'].isChecked()
        assert restored.content_stack.currentWidget() is restored.results_page
        assert restored.docks['navigation'].isVisible()
    finally:
        restored.close()
        wait_for(app, lambda: not restored._tasks)
        restored.deleteLater()


def test_collapse_preserves_structure_draft_and_keyboard_navigation(product):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    app, window, service = product
    project, structure = project_with_structure(product)
    window.qe_ecut.setValue(83)
    window.sidebar.collapse_button.click()
    app.processEvents()
    assert window.sidebar.collapsed
    assert window.docks['navigation'].width() <= 80
    assert not window.sidebar.search.isVisible()
    assert window.sidebar.modes['parameters'].isVisible()
    window.sidebar.modes['parameters'].click()
    assert window.content_stack.currentWidget() is window.docks['parameters']
    window._update_enabled()
    assert window.content_stack.currentWidget() is window.docks['parameters']
    assert window.qe_ecut.value() == 83
    QTest.keyClick(window, Qt.Key.Key_Backslash, Qt.KeyboardModifier.ControlModifier)
    app.processEvents()
    assert not window.sidebar.collapsed
    assert window._project_id == project['id'] and window._structure.id == structure.id


def test_three_regions_scroll_independently_and_resize(product):
    app, window, service = product
    project_with_structure(product)
    window.resize(1100, 650)
    window._show_dock('process')
    window._set_structure_height(900)
    window.sidebar_scroll.widget().setMinimumHeight(1050)
    window.process_host.setMinimumHeight(1200)
    app.processEvents()
    areas = (window.sidebar_scroll, window.center_scroll, window.process_scroll)
    for area in areas:
        assert area.verticalScrollBar().maximum() > 0
    for area in areas:
        values = [other.verticalScrollBar().value() for other in areas]
        area.verticalScrollBar().setValue(70)
        app.processEvents()
        for other, previous in zip(areas, values):
            if other is not area:
                assert other.verticalScrollBar().value() == previous
    previous = window.docks['process'].width()
    sizes = window.workbench_splitter.sizes()
    sizes[1] -= 75
    sizes[2] += 75
    window.workbench_splitter.setSizes(sizes)
    app.processEvents()
    assert window.docks['process'].width() > previous
    assert window._structure is not None


def test_collapsed_sidebar_restores_after_restart(product):
    from matwork.ui.window import MainWindow
    app, window, service = product
    project_with_structure(product)
    window._toggle_sidebar(True)
    window.close()
    wait_for(app, lambda: not window._tasks)
    restored = MainWindow(service)
    try:
        restored.show()
        wait_for(app, lambda: not restored._tasks)
        assert restored.sidebar.collapsed
        assert restored.docks['navigation'].width() <= 80
        restored.sidebar.collapse_button.click()
        app.processEvents()
        assert restored.sidebar.search.isVisible()
        assert restored.docks['navigation'].width() > 200
    finally:
        restored.close()
        wait_for(app, lambda: not restored._tasks)
        restored.deleteLater()


def test_process_selector_prefers_active_run_and_preserves_manual_selection(product, monkeypatch):
    import copy
    app, window, service = product
    project, structure = project_with_structure(product)
    runs = [dict(id='synthetic-finished', state='SUCCEEDED'), dict(id='synthetic-active', state='RUNNING')]
    for run in runs:
        run.update(project_id=project['id'], structure_id=structure.id, engine='qe', result={}, bundle={},
                   created_at='2026-01-01T00:00:00Z')
    monkeypatch.setattr(service, 'list_runs', lambda _project: copy.deepcopy(runs))
    monkeypatch.setattr(service, 'get_run', lambda identity: copy.deepcopy(next(r for r in runs if r['id'] == identity)))
    monkeypatch.setattr(service, 'events', lambda *_args, **_kwargs: [])
    window.refresh_runs()
    wait_for(app, lambda: not window._tasks)
    assert window.run_selector.currentData() == 'synthetic-active'
    window.run_selector.setCurrentIndex(window.run_selector.findData('synthetic-finished'))
    wait_for(app, lambda: not window._tasks)
    assert window.monitor.run_id == 'synthetic-finished'
    window.refresh_runs()
    wait_for(app, lambda: not window._tasks)
    assert window.run_selector.currentData() == 'synthetic-finished'


def test_structure_assistant_draft_tracks_project_and_tools_are_reachable(product):
    app, window, service = product
    first, _structure = project_with_structure(product)
    text = 'GaAs(001)表面\n添加一个Al原子，先预览'
    window.structure_ai_prompt.setPlainText(text)
    app.processEvents()
    assert window.project_start.prompt.text() == text
    assert window.structure_ai_prompt.toPlainText() == text
    window.center_scroll.ensureWidgetVisible(window.structure_ai_prompt)
    for action in window.structure_tool_buttons.values():
        assert action.isVisible() and action.isEnabled()
    second = service.create_project('AI工具草稿隔离')
    window.refresh_projects(second['id'])
    wait_for(app, lambda: window._project_id == second['id'] and not window._tasks)
    assert not window.structure_ai_prompt.toPlainText()
    window._navigate_project(first['id'])
    wait_for(app, lambda: window._project_id == first['id'] and not window._tasks)
    assert window.structure_ai_prompt.toPlainText() == text
