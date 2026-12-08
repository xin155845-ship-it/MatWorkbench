"""Reproduce user-visible workflow regressions with explicit synthetic records."""
import copy
import os

import pytest
import test_product_ui
from test_product_ui import project_with_structure, wait_for

product = test_product_ui.product
pytestmark = pytest.mark.skipif(os.environ.get('MATWORK_GUI_TESTS') != '1', reason='Requires native Qt')


def test_unchanged_poll_preserves_items_text_selection_and_plot(product, monkeypatch):
    app, window, service = product
    project, structure = project_with_structure(product)
    run = {'id': 'synthetic-poll', 'project_id': project['id'], 'structure_id': structure.id,
           'engine': 'qe', 'state': 'SUCCEEDED', 'result': {}, 'bundle': {},
           'created_at': '2026-01-01T00:00:00Z'}
    monkeypatch.setattr(service, 'list_runs', lambda _project: [copy.deepcopy(run)])
    monkeypatch.setattr(service, 'get_run', lambda _identity: copy.deepcopy(run))
    monkeypatch.setattr(service, 'events', lambda *_args, **_kwargs: [])
    window._selected_run = run['id']
    window.refresh_runs()
    wait_for(app, lambda: not window._tasks)
    item = window.queue_table.item(0, 0)
    cursor = window.run_json.textCursor()
    cursor.select(cursor.SelectionType.Document)
    window.run_json.setTextCursor(cursor)
    def unexpected_plot(*_args, **_kwargs):
        pytest.fail('Unchanged output reset the result plot')
    monkeypatch.setattr(window.results_plot, 'set_result', unexpected_plot)
    window.refresh_runs()
    wait_for(app, lambda: not window._tasks)
    assert window.queue_table.item(0, 0) is item
    assert window.run_json.textCursor().selectedText()


def test_log_only_updates_do_not_rebuild_unchanged_scene(product, monkeypatch):
    app, window, service = product
    _, structure = project_with_structure(product)
    run = {'id': 'synthetic-frame', 'state': 'RUNNING', 'bundle': {}}
    window.monitor.bind(run, structure)
    value = {'run_id': run['id'], 'state': 'RUNNING', 'fingerprint': 'first',
             'structure': structure.model_dump(mode='json'), 'series': {'energy_ev': [-1.]},
             'energy_rows': [], 'errors': [], 'log': 'synthetic first'}
    window.monitor.update_snapshot(value)
    def unexpected(*_args, **_kwargs):
        pytest.fail('Log text invalidated unchanged scientific geometry or energy')
    monkeypatch.setattr(window.monitor.viewer, 'set_structure', unexpected)
    monkeypatch.setattr(window.monitor, 'draw', unexpected)
    window.monitor.update_snapshot({**value, 'fingerprint': 'second', 'log': 'synthetic second'})
    assert window.monitor.raw_output.toPlainText() == 'synthetic second'


def test_md_can_run_with_unfinished_inactive_dft_draft(product):
    app, window, service = product
    project_with_structure(product)
    window.qe_conv.setText('unfinished draft')
    window.qe_pseudos.setPlainText('unfinished mapping')
    window.engine_combo.setCurrentIndex(1)
    request = window._request()
    assert request.engine == 'lammps'
    assert request.md.temperature_k == window.md_temperature.value()


def test_work_views_keep_parameters_docked_and_model_area_clear(product):
    app, window, service = product
    project_with_structure(product)
    window._apply_work_mode('model')
    assert not window.docks['live_structure'].isVisible()
    assert window.docks['output'].isVisible()  # The bottom log header remains reachable.
    window._show_dock('parameters')
    assert window.docks['parameters'].isVisible()
    assert not window.docks['parameters'].isFloating()
    window._apply_work_mode('monitor')
    assert window.docks['output'].isVisible()
    assert window.content_stack.currentWidget() is window.tasks_page
    assert window.docks['live_chart'].isHidden()  # No empty graph without a selected task.
    assert not window.docks['parameters'].isVisible()
    window._show_dock('live_chart')
    assert window.docks['live_chart'].isVisible()


def test_unrelated_request_failure_does_not_unlock_pending_reads(product):
    app, window, service = product
    window._poll_pending = window._detail_pending = True
    window._tasks['synthetic-error'] = (None, None, '无关测试请求', True, False)
    window._task_failed('synthetic-error', 'synthetic failure', '')
    assert window._poll_pending and window._detail_pending
    window._poll_pending = window._detail_pending = False
