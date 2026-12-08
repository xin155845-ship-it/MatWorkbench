"""Selection and incremental event history through the real main window."""
import os

import pytest
import test_product_ui
from test_product_ui import project_with_structure, wait_for

product = test_product_ui.product
pytestmark = pytest.mark.skipif(os.environ.get('MATWORK_GUI_TESTS') != '1', reason='Requires native Qt')


def monitored_run(product, monkeypatch):
    app, window, service = product
    project, structure = project_with_structure(product)
    window.poll_timer.stop()
    window.monitor_timer.stop()
    run = {'id': 'isolated-monitor-fixture', 'project_id': project['id'],
           'structure_id': structure.id, 'engine': 'qe', 'state': 'RUNNING', 'bundle': {}}
    window._selected_run = run['id']
    monkeypatch.setattr(service, 'get_run', lambda identity: run)
    return run


def test_inspector_follows_run_and_clears_on_project_switch(product, monkeypatch):
    app, window, service = product
    run = monitored_run(product, monkeypatch)
    received = []
    monkeypatch.setattr(window, '_sync_inspector_state', received.append, raising=False)
    monkeypatch.setattr(service, 'events', lambda identity, after=0: [])
    window._load_run()
    wait_for(app, lambda: not window._tasks)
    assert received and received[-1]['id'] == run['id']
    other = service.create_project('Another isolated monitor project')
    window.refresh_projects(other['id'])
    wait_for(app, lambda: window._project_id == other['id'] and not window._tasks)
    assert received[-1] is None


def test_event_polling_uses_cursor_and_preserves_visible_history(product, monkeypatch):
    app, window, service = product
    monitored_run(product, monkeypatch)
    cursors = []

    def events(identity, after=0):
        cursors.append(after)
        rows = [{'id': 1, 'message': 'created'}, {'id': 2, 'message': 'started'}]
        if len(cursors) > 1:
            rows.append({'id': 3, 'message': 'iteration received'})
        return [row for row in rows if row['id'] > after]

    monkeypatch.setattr(service, 'events', events)
    window._load_run()
    wait_for(app, lambda: not window._tasks)
    assert window.events_table.rowCount() == 2
    window._load_run()
    wait_for(app, lambda: not window._tasks)
    assert cursors == [0, 2]
    assert window.events_table.rowCount() == 3
    assert window.events_table.item(0, 2).text() == 'created'
    assert window.events_table.item(2, 2).text() == 'iteration received'


def test_return_to_same_project_rejects_old_increment_and_reloads_history(product, monkeypatch):
    app, window, service = product
    run = monitored_run(product, monkeypatch)
    monkeypatch.setattr(service, 'list_runs', lambda identity: [run] if identity == run['project_id'] else [])
    rows = [{'id': 1, 'message': 'created'}, {'id': 2, 'message': 'started'}]
    cursors = []

    def events(identity, after=0):
        cursors.append(after)
        return [row.copy() for row in rows if row['id'] > after]

    monkeypatch.setattr(service, 'events', events)
    window._load_run()
    wait_for(app, lambda: not window._tasks)
    assert [row['id'] for row in window._event_rows] == [1, 2]

    # Hold a real incremental response from A, then leave and return before it arrives.
    pending = []
    original_async = window._async

    def hold_details(title, operation, callback=None, **kwargs):
        if title == '读取任务详情':
            pending.append((operation, callback))
        else:
            original_async(title, operation, callback, **kwargs)

    monkeypatch.setattr(window, '_async', hold_details)
    rows.append({'id': 3, 'message': 'new iteration'})
    window._load_run()
    stale_result = pending[0][0]()
    assert cursors == [0, 2]
    other = service.create_project('Different project during incremental read')
    window.refresh_projects(other['id'])
    wait_for(app, lambda: window._project_id == other['id'] and not window._tasks)
    window.refresh_projects(run['project_id'])
    wait_for(app, lambda: window._project_id == run['project_id']
             and window._selected_run == run['id'] and not window._tasks)

    pending[0][1](stale_result)
    # Same run ID is insufficient: the cache was cleared during the project switch.
    assert not window._event_rows
    assert window._event_cursor == 0
    wait_for(app, lambda: len(pending) >= 2)
    fresh_result = pending[-1][0]()
    pending[-1][1](fresh_result)
    assert cursors == [0, 2, 0]
    assert [row['id'] for row in window._event_rows] == [1, 2, 3]
    assert window.events_table.item(0, 2).text() == 'created'
