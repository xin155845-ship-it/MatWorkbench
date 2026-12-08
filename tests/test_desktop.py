"""Opt-in native Windows GUI regression tests, including real VTK rendering.

Run with MATWORK_GUI_TESTS=1 in an interactive Windows session. These tests use
the real persistent service with an explicitly unavailable runtime; no fake
scientific result or installed simulation engine is implied.
"""
from __future__ import annotations

import os
from time import monotonic

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("MATWORK_GUI_TESTS") != "1",
    reason="Native Qt/VTK test requires an interactive desktop; set MATWORK_GUI_TESTS=1",
)


class UnavailableRuntime:
    def health(self):
        return {"ready": False, "engines": {}, "message": "GUI regression: runtime deliberately unavailable"}

    def submit(self, *args):
        raise AssertionError("The GUI test must never submit a real scientific calculation")

    def configure(self, settings):
        pass


@pytest.fixture
def desktop(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from matwork.backend.service import Service
    from matwork.ui.style import apply_theme
    from matwork.ui.window import MainWindow

    monkeypatch.setenv("MATWORK_SKIP_ONBOARDING", "1")
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    service = Service(tmp_path / "data", runtime=UnavailableRuntime())
    window = MainWindow(service)
    window.show()
    wait_for(app, lambda: not window._tasks)
    yield app, window, service
    window.close()
    wait_for(app, lambda: not window._tasks)
    # Manual processEvents() loops do not drain DeferredDelete. Release the
    # fixture-owned window before the next test reapplies the global theme.
    from PySide6.QtCore import QCoreApplication, QEvent
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def wait_for(app, condition, seconds=8):
    from PySide6.QtTest import QTest

    deadline = monotonic() + seconds
    while monotonic() < deadline:
        app.processEvents()
        if condition():
            QTest.qWait(40)
            return
        QTest.qWait(10)
    raise AssertionError("Desktop operation timed out")


def add_structure(app, window, service, structure):
    project = service.create_project("GUI交互验证")
    saved = service.save_structure(project["id"], structure)
    window.refresh_projects(project["id"])
    wait_for(app, lambda: window._structure is not None and window._structure.id == saved.id)
    return project, saved


def test_native_selection_fix_undo_redo(desktop, tmp_path):
    from matwork.science.structures import build_si_bulk

    app, window, service = desktop
    project, structure = add_structure(app, window, service, build_si_bulk())
    atom_id = structure.sites[0].atom_id
    window.viewer.select_ids([atom_id])
    assert window.viewer.selected_ids == {atom_id}
    window.fix_selected(True)
    wait_for(app, lambda: window._structure.id != structure.id)
    edited = window._structure
    assert edited.parent_id == structure.id
    assert next(site for site in edited.sites if site.atom_id == atom_id).fixed == (True, True, True)
    assert len(service.list_structures(project["id"])) == 2
    window.undo()
    assert window._structure.id == structure.id
    window.redo()
    assert window._structure.id == edited.id
    screenshot = tmp_path / "vtk.png"
    window.viewer.save_image(screenshot)
    assert screenshot.stat().st_size > 10000


def test_project_switch_clears_native_view(desktop):
    from matwork.science.structures import build_si_bulk

    app, window, service = desktop
    add_structure(app, window, service, build_si_bulk())
    empty = service.create_project("空项目")
    window.refresh_projects(empty["id"])
    wait_for(app, lambda: window._project_id == empty["id"] and not window._tasks)
    assert window._structure is None
    assert window.viewer.structure is None
    assert window.viewer.selected_ids == set()
    assert not window.preview_button.isEnabled()


def test_slab_settings_and_multi_file_input(desktop, tmp_path):
    from matwork.science.structures import build_si_bulk, build_si_slab
    from matwork.ui.window import InputPreviewDialog

    app, window, service = desktop
    add_structure(app, window, service, build_si_slab())
    assert window.k_spins[2].value() == window._parameter_defaults['k_2']
    assert '当前草稿未自动修改' in window.input_status.text()
    window.k_spins[2].setValue(1)  # An explicit choice, not a silent scientific edit.
    window.engine_combo.setCurrentIndex(1)
    # Input-generation-only fixture. It is never executed or treated as a valid force field.
    potential = tmp_path / "Si.sw"
    potential.write_text("# Inspection fixture, not an engine-validation or accuracy reference\n# UNITS: metal\nSi Si Si 2.1683 2.0951 1.8 21.0 1.2 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0\n", encoding="utf-8")
    window.md_potential.setText(str(potential))
    request = window._request()
    bundle = service.preview(request)
    assert any(check.code == "LAMMPS_PBC" and check.level == "error" for check in bundle.checks)
    assert not bundle.files
    bulk = service.save_structure(window._project_id, build_si_bulk())
    window._structures[bulk.id] = bulk
    window._set_structure(bulk)
    # An unrelated structure starts with its own parameter draft.
    window.engine_combo.setCurrentIndex(window.engine_combo.findData('lammps'))
    window.md_potential.setText(str(potential))
    bundle = service.preview(window._request())
    assert {"in.lammps", "structure.data"}.issubset(bundle.files)
    dialog = InputPreviewDialog(bundle, window)
    dialog.show()
    app.processEvents()
    assert dialog.bundle.engine == "lammps"
    dialog.close()


def test_result_view_does_not_retain_previous_numbers(desktop):
    app, window, _ = desktop
    # Series data exercise plotting only and are explicitly a unit-test fixture.
    window.results_plot.set_result({"engine": "qe", "series": {"scf_accuracy_ry": [1e-2, 1e-4]}})
    assert len(window.results_plot.series["scf_accuracy_ry"]) == 2
    window.results_plot.set_result({})
    assert window.results_plot.series == {}
    assert window.results_plot.y_combo.count() == 0


def test_each_project_keeps_its_parameters(desktop):
    from matwork.science.structures import build_si_bulk

    app, window, service = desktop
    first, _ = add_structure(app, window, service, build_si_bulk())
    window.qe_ecut.setValue(65)
    window.qe_pseudos.setPlainText("Si=my-project-specific.UPF")
    second = service.create_project("另一项目")
    window.refresh_projects(second["id"])
    wait_for(app, lambda: window._project_id == second["id"] and not window._tasks)
    assert window.qe_ecut.value() == 40
    assert not window.qe_pseudos.toPlainText()
    window.refresh_projects(first["id"])
    wait_for(app, lambda: window._project_id == first["id"] and window._structure is not None)
    assert window.qe_ecut.value() == 65
    assert window.qe_pseudos.toPlainText() == "Si=my-project-specific.UPF"


def test_settings_are_isolated_in_the_service_data_directory(desktop):
    from pathlib import Path

    _, window, service = desktop
    window.save_workspace()
    assert Path(window.settings.fileName()).resolve() == (service.data_dir / "ui.ini").resolve()
    assert (service.data_dir / "ui.ini").is_file()


def test_solver_status_and_lossy_export_are_explicit(desktop):
    from matwork.ui.window import SCIENTIFIC, MainWindow

    _, window, _ = desktop
    assert SCIENTIFIC["passed"] == "求解终止通过"
    window.results_plot.set_result({"engine": "qe", "scientific_status": "passed"})
    assert "求解终止通过" in window.results_plot.summary.text()
    assert "不代表参数收敛" in window.results_plot.summary.toolTip()
    assert not MainWindow.structure_export_notice("structure.json")
    assert "原子ID" in MainWindow.structure_export_notice("structure.cif")
    assert "部分方向约束" in MainWindow.structure_export_notice("POSCAR.vasp")


def test_installation_progress_is_nonblocking_and_explicit(desktop, monkeypatch):
    app, window, service = desktop
    status = {"state": "idle", "message": "UI protocol fixture; no installer is executed", "log_tail": ""}

    def start_fixture():
        status.update(state="running", message="协议测试，不执行安装", log_tail="installer-fixture-running")
        return {"started": True, "pid": 123, "log_path": str(service.data_dir / "fixture-install.log")}

    monkeypatch.setattr(service, "install_runtime", start_fixture, raising=False)
    monkeypatch.setattr(service, "installation_status", lambda: dict(status), raising=False)
    window.start_installation()
    wait_for(app, lambda: not window._install_start_pending and window._installation.get("state") == "running")
    window.refresh_installation_status()
    wait_for(app, lambda: "installer-fixture-running" in window.install_log.toPlainText())
    assert not window.install_button.isEnabled()
    assert window.install_timer.isActive()
    status.update(state="reboot_required", message="测试重启状态，不实际重启", log_tail="fixture requires reboot")
    window.refresh_installation_status()
    wait_for(app, lambda: window._installation.get("state") == "reboot_required")
    assert "重启" in window.installation_summary.text()
    assert not window.install_timer.isActive()
    assert window.install_button.isEnabled()


def test_installation_bootstrap_failure_remains_visible(desktop, monkeypatch):
    app, window, service = desktop
    failed = {"state": "failed", "message": "安装资源缺少控制组件wheel", "log_tail": "ImportError: installer bootstrap fixture", "exit_code": 1}
    monkeypatch.setattr(service, "installation_status", lambda: dict(failed), raising=False)
    window.show_installation_progress()
    wait_for(app, lambda: window._installation.get("state") == "failed")
    assert "wheel" in window.install_status_label.text()
    assert "ImportError" in window.install_log.toPlainText()
    assert window.install_button.isEnabled()
    assert not window.install_progress.isVisible()


def test_real_installer_status_detects_bootstrap_child_exit(desktop, monkeypatch):
    import subprocess
    import sys

    from matwork import installation

    app, window, service = desktop
    actual_popen = subprocess.Popen
    children = []

    def failed_bootstrap(_command, **kwargs):
        # Execute a harmless child to exercise real PID/birth bookkeeping;
        # neither PowerShell nor the operating-system installer is invoked.
        child = actual_popen([sys.executable, "-c", "import sys,time; time.sleep(.15); print('bootstrap-exit-fixture'); sys.exit(12)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(installation.subprocess, "Popen", failed_bootstrap)
    launched = installation.start(service.data_dir, service.get_settings())
    assert launched["pid"] == children[0].pid
    children[0].wait(timeout=10)
    monkeypatch.setattr(service, "installation_status", lambda: installation.status(service.data_dir), raising=False)
    window.show_installation_progress()
    wait_for(app, lambda: window._installation.get("state") == "failed")
    assert "进程已退出" in window.install_status_label.text()
    assert "bootstrap-exit-fixture" in window.install_log.toPlainText()


def test_project_backup_restore_is_isolated_and_never_submits(desktop, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from matwork.models import WorkflowRequest
    from matwork.science.structures import build_si_bulk

    app, window, service = desktop
    original, structure = add_structure(app, window, service, build_si_bulk())
    blocked = service.submit(WorkflowRequest(project_id=original["id"], structure_id=structure.id))
    assert blocked["state"] == "BLOCKED"
    backup = tmp_path / "project-backup.zip"
    service.export_project(original["id"], str(backup))
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda parent, title, text: messages.append((title, text)))
    window.restore_project(str(backup))
    wait_for(app, lambda: window._project_id is not None and window._project_id != original["id"] and window._structure is not None)
    restored_id = window._project_id
    restored = service.list_structures(restored_id)
    assert len(restored) == 1
    assert restored[0].id != structure.id
    assert [site.atom_id for site in restored[0].sites] == [site.atom_id for site in structure.sites]
    assert service.get_structure(structure.id).id == structure.id
    histories = service.list_runs(restored_id)
    assert len(histories) == 1
    assert histories[0]["state"] == "IMPORTED"
    assert histories[0]["workflow_uuid"] is None
    assert histories[0]["extra"]["restored_history"] is True
    assert histories[0]["extra"]["original_state"] == "BLOCKED"
    assert any("不会自动提交" in text for _, text in messages)
    window.refresh_runs()
    wait_for(app, lambda: window.queue_table.rowCount() == 1)
    assert "只读" in window.queue_table.item(0, 2).text()
    assert not window.cancel_button.isEnabled()


def test_optional_model_failure_does_not_fall_back_to_fake_ai(desktop, monkeypatch):
    import socket

    from matwork.science.structures import build_si_bulk

    app, window, service = desktop
    add_structure(app, window, service, build_si_bulk())
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        unused_port = probe.getsockname()[1]
    errors = []
    monkeypatch.setattr(window, "_show_error", lambda *args: errors.append(args))
    window._ai_config = {"base_url": f"http://127.0.0.1:{unused_port}", "model": "fixture-not-installed", "timeout_seconds": 1}
    window.ai_mode.setCurrentIndex(1)
    window.ai_question.setText("检查Si体相的计算步骤")
    window.plan_calculation()
    wait_for(app, lambda: not window._ai_pending)
    assert "没有自动切换" in window.ai_output.toPlainText()
    assert "已实际调用" not in window.ai_connection_status.text()
    assert errors
    assert not service.list_runs(window._project_id)


def test_model_diagnosis_displays_absolute_evidence_and_omission_range(desktop):
    from matwork.ui.window import MainWindow

    _, window, _ = desktop
    # Rendering-only contract fixture, never a claimed model evaluation.
    value = {"mode": "ollama", "model": "protocol-fixture", "summary": "待审阅", "suggestions": [{"message": "检查终止原因", "evidence_line_numbers": [231], "evidence": ["Error in routine electrons"]}], "log_excerpt": {"total_lines": 231, "included_line_numbers": [230, 231], "omitted_lines": 229}, "disclaimer": "协议测试，不代表模型科研正确性", "cautions": []}
    text = MainWindow._render_assistant_result(value)
    assert "[原文第231行] Error in routine electrons" in text
    assert "省略229行" in text
    assert "230—231" in text
    window.ai_output.setPlainText(text)


def test_plot_uses_actual_energy_definition_for_md_and_qe(desktop):
    _, window, _ = desktop
    plot = window.results_plot
    plot.set_result({"engine": "lammps", "energy_ev": -10.5, "metadata": {"energy_definition": "potential energy"}, "series": {"energy_ev": [-10.5]}})
    assert "势能 -10.5eV" in plot.summary.text()
    assert "总能量" not in plot.summary.text()
    assert plot.y_combo.itemText(0) == "势能（eV）"
    plot.set_result({"engine": "qe", "energy_ev": -10.5, "metadata": {"energy_definition": "QE total energy"}})
    assert "总能量 -10.5eV" in plot.summary.text()


def test_plot_never_connects_md_phases_across_step_reset(desktop):
    _, window, _ = desktop
    plot = window.results_plot
    # Rendering-only phase fixture, not a claimed molecular-dynamics result.
    plot.set_result({"engine": "lammps", "metadata": {"phases": ["minimize", "nvt", "nve"], "energy_definition": "potential energy"},
                     "series": {"step": [0, 1, 0, 100, 100, 200], "potential_energy_ev": [-10, -11, -10, -9.9, -9.9, -10], "phase_index": [0, 0, 1, 1, 2, 2]}})
    plot.x_combo.setCurrentIndex(plot.x_combo.findData("step"))
    plot.y_combo.setCurrentIndex(plot.y_combo.findData("potential_energy_ev"))
    plot.draw()
    lines = plot.figure.axes[0].get_lines()
    assert [line.get_label() for line in lines] == ["最小化", "NVT", "NVE"]
    assert [line.get_xdata().tolist() for line in lines] == [[0, 1], [0, 100], [100, 200]]
    assert plot.figure.axes[0].get_legend() is not None
    plot.set_result({"engine": "qe", "series": {"energy_ev": [-1, -2]}})
    assert len(plot.figure.axes[0].get_lines()) == 1
