"""Main-window provenance chain using synthetic QE-format logs, never a solver."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from time import monotonic

import pytest
from test_product_ui import project_with_structure, wait_for

pytest_plugins = ["test_product_ui"]
pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")


def _synthetic_qe_output(path, accuracy):
    """A parser-format fixture, explicitly not a successfully executed job."""
    path.write_text("Synthetic UI regression fixture; no scientific calculation was performed.\n"
                    "Program PWSCF\nSelf-consistent Calculation\n"
                    f"estimated scf accuracy < {accuracy} Ry\n"
                    "estimated scf accuracy < 0.000001 Ry\n"
                    "! total energy = -10.0000000 Ry\n"
                    "convergence has been achieved in 4 iterations\nJOB DONE.\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_import_select_menu_shortcut_and_export_keep_result_provenance(product, monkeypatch, tmp_path):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog, QInputDialog

    from matwork.ui.publication_plot import PublicationPlotDialog

    app, window, service = product
    window.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    window.show()
    project, structure = project_with_structure(product)
    print("Workflow QA: synthetic project and structure ready", flush=True)
    menu = next(action.menu() for action in window.menuBar().actions() if action.text().startswith("计算"))
    action = next(item for item in menu.actions() if item.text() == "科研绘图…")
    assert action.shortcut() == QKeySequence("Ctrl+Shift+P")
    assert not window.results_plot.publication_button.isEnabled()

    source_one = tmp_path / "synthetic-qe-first.out"
    first_hash = _synthetic_qe_output(source_one, "0.01")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(source_one), "计算输出"))
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: ("Quantum ESPRESSO", True))
    observed_context = []
    original_set_result = window.results_plot.set_result

    def track_result(result, *, context=None):
        observed_context.append(copy.deepcopy(context or {}))
        return original_set_result(result, context=context)

    monkeypatch.setattr(window.results_plot, "set_result", track_result)
    window.import_result()
    wait_for(app, lambda: not window._tasks and not window._detail_pending
             and window._selected_run is not None and window.results_plot.publication_button.isEnabled(), timeout=90)
    print("Workflow QA: synthetic output imported and result available", flush=True)
    first_run_id = window._selected_run
    first = service.get_run(first_run_id)
    assert first["state"] == "IMPORTED"
    assert first["result"]["execution_complete"]
    assert first["result"]["metadata"]["source_sha256"] == first_hash
    assert first["extra"]["linkage_status"] == "user_declared_not_verified"
    assert any(context.get("source_id") == source_one.name for context in observed_context)
    expected_context = {"run_id": first_run_id, "project_id": project["id"], "structure_id": structure.id}
    assert all(window.results_plot.plot_context.get(key) == value for key, value in expected_context.items())
    if "source_id" in window.results_plot.plot_context:
        assert window.results_plot.plot_context["source_id"] == source_one.name

    # The modal is real; the test only chooses a destination and drives its buttons.
    original_exec = PublicationPlotDialog.exec
    completed = []
    errors = []
    next_path = [tmp_path / "imported-from-menu.svg"]
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(next_path[0]), "SVG"))

    def drive_dialog(dialog):
        print("Workflow QA: entering real scientific plot dialog", flush=True)
        dialog.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        deadline = monotonic() + 90
        timer = QTimer(dialog)
        timer.setInterval(20)
        phase = ["preview"]

        def poll():
            try:
                if monotonic() >= deadline:
                    raise AssertionError("Scientific plot workflow timed out: " + dialog.status.text())
                if phase[0] == "preview" and not dialog._pending and dialog.export_button.isEnabled():
                    print("Workflow QA: preview ready, validating provenance before export", flush=True)
                    assert not dialog.preview.image.isNull()
                    assert dialog.plot_kind.currentData() == "scf_error_ry"
                    assert dialog.preferences is window.settings
                    assert dialog.context == window.results_plot.plot_context
                    assert dialog.result["metadata"]["source_sha256"] in dialog.source_details.toPlainText()
                    dialog.format_combo.setCurrentIndex(dialog.format_combo.findData("svg"))
                    phase[0] = "export"
                    print("Workflow QA: clicking export", flush=True)
                    QTest.mouseClick(dialog.export_button, Qt.MouseButton.LeftButton)
                elif phase[0] == "export" and not dialog._pending and dialog.last_export is not None:
                    print("Workflow QA: export completed", flush=True)
                    completed.append({"context": copy.deepcopy(dialog.context),
                                      "payload_hash": dialog.result["metadata"]["source_sha256"],
                                      "export": dialog.last_export})
                    timer.stop()
                    dialog.accept()
            except Exception as error:
                print("Workflow QA callback failed:", repr(error), "pending:", dialog._pending, flush=True)
                errors.append(error)
                timer.stop()
                dialog.reject()

        timer.timeout.connect(poll)
        timer.start()
        result = original_exec(dialog)
        timer.stop()
        return result

    monkeypatch.setattr(PublicationPlotDialog, "exec", drive_dialog)
    action.trigger()
    assert not errors, repr(errors)
    assert len(completed) == 1
    assert completed[0]["context"]["run_id"] == first_run_id
    assert completed[0]["payload_hash"] == first_hash
    assert window.content_stack.currentWidget() is window.results_page

    # Selecting another completed import must replace the previous run's context.
    source_two = tmp_path / "synthetic-qe-second.out"
    second_hash = _synthetic_qe_output(source_two, "0.02")
    second = service.import_result(project["id"], structure.id, "qe", str(source_two))
    window.refresh_runs()
    wait_for(app, lambda: not window._tasks and len(window._runs) == 2, timeout=90)
    row = next(index for index in range(window.queue_table.rowCount())
               if window.queue_table.item(index, 0).data(Qt.ItemDataRole.UserRole) == second["id"])
    window.show_bottom("任务队列")
    window.queue_table.clearSelection()
    window.queue_table.selectRow(row)
    wait_for(app, lambda: not window._tasks and not window._detail_pending
             and window.results_plot.plot_context.get("run_id") == second["id"], timeout=90)
    assert window.results_plot.payload["metadata"]["source_sha256"] == second_hash
    next_path[0] = tmp_path / "selected-via-shortcut.svg"
    window.raise_()
    window.activateWindow()
    window.setFocus()
    wait_for(app, window.isActiveWindow, timeout=90)
    QTest.keyClick(window, Qt.Key.Key_P, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
    wait_for(app, lambda: len(completed) == 2 or bool(errors), timeout=90)
    assert not errors, repr(errors)
    assert completed[1]["context"]["run_id"] == second["id"]
    assert completed[1]["payload_hash"] == second_hash

    for number, record in enumerate(completed):
        exported = record["export"]
        assert all(path.is_file() and path.stat().st_size > 50 for path in exported.paths)
        manifest = json.loads(exported.metadata.read_text("utf-8"))
        assert manifest["source"]["run_id"] == record["context"]["run_id"]
        assert manifest["source"]["project_id"] == project["id"]
        assert manifest["source"]["structure_id"] == structure.id
        assert manifest["source"]["engine"] == "qe"
        assert manifest["source"]["execution_complete"] is True
        assert len(manifest["source"]["selected_records_sha256"]) == 64
        assert "not the original engine log" in manifest["source"]["hash_scope"]
        assert manifest["data"]["csv_sha256"] == hashlib.sha256(exported.csv.read_bytes()).hexdigest()
        with exported.csv.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [float(row["x"]) for row in rows] == [1., 2.]
        assert [float(row["y"]) for row in rows] == [.01 if number == 0 else .02, 1e-6]
    assert len(service.list_runs(project["id"])) == 2
    assert all(run["state"] == "IMPORTED" for run in service.list_runs(project["id"]))
