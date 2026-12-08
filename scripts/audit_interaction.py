"""Native UI measurements with explicitly synthetic records; no engine execution."""
import argparse
import copy
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from matwork.backend.service import Service
from matwork.science.structures import build_si_bulk, make_supercell
from matwork.ui.window import MainWindow


class NoEngine:
    def configure(self, _settings):
        pass

    def health(self):
        return {'ready': False, 'engines': {}}


def wait(app, condition):
    deadline = time.monotonic() + 20
    while not condition():
        app.processEvents()
        QTest.qWait(5)
        if time.monotonic() > deadline:
            raise TimeoutError('UI did not become idle')
    app.processEvents()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ['MATWORK_SKIP_ONBOARDING'] = '1'
    app = QApplication([])
    with tempfile.TemporaryDirectory(prefix='matwork-interaction-') as directory:
        service = Service(Path(directory), runtime=NoEngine())
        project = service.create_project('Synthetic interaction benchmark')
        initial = service.save_structure(project['id'], build_si_bulk())
        structure = service.save_structure(project['id'], make_supercell(initial, (2, 2, 2)))
        window = MainWindow(service)
        window.show()
        if hasattr(window, '_apply_work_mode'):
            window._apply_work_mode('monitor')
        wait(app, lambda: window._structure is not None and not window._tasks)
        for timer in (window.poll_timer, window.monitor_timer, window.install_timer):
            timer.stop()
        run = {'id': 'synthetic-benchmark', 'project_id': project['id'], 'structure_id': structure.id,
               'state': 'SUCCEEDED', 'engine': 'qe', 'result': {}, 'bundle': {}, 'created_at': '2026-01-01T00:00:00Z'}
        service.list_runs = lambda _project: [copy.deepcopy(run)]
        service.get_run = lambda _identity: copy.deepcopy(run)
        service.events = lambda *_args, **_kwargs: []
        window._selected_run = run['id']
        window.refresh_runs()
        wait(app, lambda: not window._tasks)
        original_item = window.queue_table.item(0, 0)
        result_draws = []
        original_result = window.results_plot.set_result

        def result(*args, **kwargs):
            result_draws.append(1)
            return original_result(*args, **kwargs)

        window.results_plot.set_result = result
        cursor = window.run_json.textCursor()
        cursor.select(cursor.SelectionType.Document)
        window.run_json.setTextCursor(cursor)
        for _ in range(6):
            window.refresh_runs()
            wait(app, lambda: not window._tasks)
        report = {'scope': 'synthetic Qt/VTK interaction benchmark, no scientific execution',
                  'unchanged_queue_item_retained': window.queue_table.item(0, 0) is original_item,
                  'unchanged_result_replots': len(result_draws),
                  'unchanged_json_selection_retained': bool(window.run_json.textCursor().selectedText())}
        window.monitor.bind(run, structure)
        frame_calls, plot_calls, elapsed = [], [], []
        original_frame = window.monitor.viewer.set_structure
        original_draw = window.monitor.draw

        def frame(*args, **kwargs):
            frame_calls.append(1)
            return original_frame(*args, **kwargs)

        def draw(*args, **kwargs):
            plot_calls.append(1)
            return original_draw(*args, **kwargs)

        window.monitor.viewer.set_structure = frame
        window.monitor.draw = draw
        for index in range(20):
            value = {'run_id': run['id'], 'state': 'SUCCEEDED', 'available': True,
                     'fingerprint': str(index), 'structure': structure.model_dump(mode='json'),
                     'energy_rows': [], 'series': {'energy_ev': [-1.]},
                     'log': f'SYNTHETIC log update {index}', 'errors': []}
            start = time.perf_counter()
            window.monitor.update_snapshot(value)
            app.processEvents()
            elapsed.append((time.perf_counter() - start) * 1000)
        report.update(log_only_updates=20, unchanged_structure_rebuilds=len(frame_calls),
                      unchanged_energy_replots=len(plot_calls), callback_median_ms=statistics.median(elapsed),
                      callback_max_ms=max(elapsed), atom_count=len(structure.sites))
        window.close()
        wait(app, lambda: not window._tasks)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report))


if __name__ == '__main__':
    main()
