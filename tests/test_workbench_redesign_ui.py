"""Workspace ownership regressions; isolated service, no scientific submissions."""
import os

import pytest
import test_product_ui
from test_product_ui import project_with_structure, wait_for

product = test_product_ui.product
pytestmark = pytest.mark.skipif(os.environ.get('MATWORK_GUI_TESTS') != '1', reason='Requires native Qt')


def test_import_completion_does_not_replace_another_project(product, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QInputDialog
    app, window, service = product
    first, structure = project_with_structure(product)
    output = tmp_path / 'external.out'
    output.write_text('isolated protocol fixture', encoding='utf-8')
    callbacks = []
    original = window._async

    def capture(title, operation, callback, **kwargs):
        if title == '解析已有计算输出':
            callbacks.append(callback)
        else:
            original(title, operation, callback, **kwargs)

    monkeypatch.setattr(window, '_async', capture)
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: (str(output), ''))
    monkeypatch.setattr(QInputDialog, 'getItem', lambda *a, **k: ('Quantum ESPRESSO', True))
    window.import_result()
    second = service.create_project('另一个项目')
    window.refresh_projects(second['id'])
    wait_for(app, lambda: window._project_id == second['id'] and not window._tasks)
    page = window.content_stack.currentWidget()
    callbacks[0]({'id': 'external-first', 'project_id': first['id'], 'structure_id': structure.id,
                  'engine': 'qe', 'state': 'IMPORTED', 'result': {}, 'bundle': {}})
    assert window._selected_run is None
    assert window.content_stack.currentWidget() is page


def test_unrelated_structure_starts_from_default_parameters(product):
    from matwork.science.structures import build_si_bulk
    app, window, service = product
    project, _ = project_with_structure(product)
    default = window._parameter_defaults['qe_ecut']
    window.qe_ecut.setValue(99)
    window._autosave_parameters()
    other = service.save_structure(project['id'], build_si_bulk())
    window._structures[other.id] = other
    window._set_structure(other)
    app.processEvents()
    assert window.qe_ecut.value() == default


def test_tasks_page_and_assistant_survive_background_refresh(product):
    app, window, service = product
    project_with_structure(product)
    window._apply_work_mode('monitor')
    window._update_enabled()
    assert window.content_stack.currentWidget() is window.tasks_page
    window.content_stack.setCurrentWidget(window.assistant_page)
    window._update_enabled()
    assert window.content_stack.currentWidget() is window.assistant_page


def test_ai_mode_change_recreates_client_but_preserves_scoped_prompt(product):
    app, window, _ = product
    project_with_structure(product)
    window.ai_mode.setCurrentIndex(window.ai_mode.findData('rules'))
    window.build_with_ai()
    first = window.assistant_host.current_workflow
    first.query.setText('保留此项目的建模需求')
    window.assistant_host.close_current()
    window.ai_mode.setCurrentIndex(window.ai_mode.findData('ollama'))
    window.build_with_ai()
    second = window.assistant_host.current_workflow
    assert second is not first
    assert second.query.text() == '保留此项目的建模需求'
    window.assistant_host.close_current()


@pytest.mark.parametrize('outcome', ['complete', 'cancel'])
def test_legacy_ai_status_update_keeps_current_embedded_workflow(product, monkeypatch, outcome):
    app, window, _ = product
    project_with_structure(product)
    window.ai_mode.setCurrentIndex(window.ai_mode.findData('rules'))
    original_async = window._async
    pending = []

    def hold_ai(title, operation, callback=None, **kwargs):
        if title == '隔离旧助手响应':
            pending.append(callback)
        else:
            original_async(title, operation, callback, **kwargs)

    monkeypatch.setattr(window, '_async', hold_ai)
    window._run_ai_action('隔离旧助手响应', lambda _: {'summary': 'Protocol fixture, no AI call'})
    window.build_with_ai()
    dialog = window.assistant_host.current_workflow
    dialog.query.setText('继续编辑，不应被另一助手的状态更新关闭')
    revision = window._ai_connection_revision
    if outcome == 'complete':
        pending[0]({'result': {'summary': 'Protocol fixture, no AI call'}})
    else:
        window.cancel_ai_action()
    assert window._ai_connection_revision == revision
    assert window.assistant_host.current_workflow is dialog
    assert dialog.query.text() == '继续编辑，不应被另一助手的状态更新关闭'
    assert not window._ai_pending


def test_approved_shell_uses_splitters_and_reachable_main_actions(product):
    from PySide6.QtWidgets import QMainWindow, QSplitter
    app, window, service = product
    project_with_structure(product)
    window.resize(1000, 650)
    app.processEvents()
    assert isinstance(window.workbench_splitter, QSplitter)
    assert not isinstance(window.process_host, QMainWindow)
    assert window.primary_toolbar.isVisible()
    assert window.workspace.area.maximumHeight() > 1000
    window._toggle_sidebar(True)
    app.processEvents()
    assert window.docks['navigation'].width() <= 80
    assert window.sidebar.modes['parameters'].isVisible()
