"""Native monitor regressions using labelled synthetic observations only."""
import os
from unittest.mock import Mock

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt/VTK")


@pytest.fixture
def native_monitor():
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from matwork.ui.monitor import RunMonitor
    app = QApplication.instance() or QApplication([])
    monitor = RunMonitor()
    monitor.bind({"id": "synthetic-run", "state": "RUNNING", "engine": "qe"})
    yield app, monitor
    monitor.age_timer.stop()
    monitor.viewer.close()
    for panel in (monitor.frame_panel, monitor.chart_panel, monitor.files):
        panel.close()
        panel.deleteLater()
    monitor.close()
    monitor.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def observation(index=1, **changes):
    from matwork.science.structures import build_si_bulk
    structure = build_si_bulk(a=5.4 + index / 100)
    return {"run_id": "synthetic-run", "engine": "qe", "state": "RUNNING",
            "fingerprint": str(index), "structure": structure.model_dump(mode="json"),
            "available": True, "series": {}, "errors": [], **changes}


def test_hidden_frames_are_cached_and_latest_applied_once(native_monitor):
    _, monitor = native_monitor
    monitor.viewer.set_structure = Mock()
    monitor.set_frame_visible(False)
    monitor.update_snapshot(observation(1))
    latest = observation(2)
    monitor.update_snapshot(latest)
    monitor.viewer.set_structure.assert_not_called()
    monitor.set_frame_visible(True)
    assert monitor.viewer.set_structure.call_count == 1
    assert np.allclose(monitor.viewer.set_structure.call_args.args[0].cell, latest["structure"]["cell"])
    assert monitor.viewer.set_structure.call_args.kwargs["reset_camera"] is True
    monitor.set_frame_visible(True)
    monitor.update_snapshot({**latest, "fingerprint": "only-output-changed"})
    assert monitor.viewer.set_structure.call_count == 1
    monitor.update_snapshot(observation(3))
    assert monitor.viewer.set_structure.call_count == 2
    assert monitor.viewer.set_structure.call_args.kwargs["reset_camera"] is False


def test_selected_text_does_not_jump_to_latest(native_monitor):
    from PySide6.QtGui import QTextCursor

    from matwork.ui.monitor import replace_text
    app, monitor = native_monitor
    editor = monitor.raw_output
    editor.resize(450, 150)
    editor.show()
    replace_text(editor, "\n".join(f"sample {i}" for i in range(200)))
    app.processEvents()
    cursor = editor.textCursor()
    cursor.setPosition(12)
    cursor.setPosition(35, QTextCursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)
    editor.verticalScrollBar().setValue(editor.verticalScrollBar().maximum())
    selected = editor.textCursor().selectedText()
    before = editor.verticalScrollBar().value()
    replace_text(editor, editor.toPlainText() + "\n" + "new output\n" * 100)
    assert editor.textCursor().selectedText() == selected
    assert editor.verticalScrollBar().value() == before


def test_chart_empty_states_are_compact_and_distinct(native_monitor):
    _, monitor = native_monitor
    assert monitor.canvas.isHidden()
    assert not monitor.figure.axes
    assert monitor.chart_panel.maximumHeight() < 300
    assert "等待" in monitor.chart_empty.text()
    monitor.update_snapshot(observation(structure=None))
    assert "等待" in monitor.chart_empty.text()
    monitor.metric_selector.setCurrentIndex(monitor.metric_selector.findData("temperature_k"))
    assert "不适用" in monitor.chart_empty.text()
    monitor.metric_selector.setCurrentIndex(0)
    monitor.update_snapshot(observation(2, structure=None, state="FAILED", errors=["synthetic failure"]))
    assert "失败" in monitor.chart_empty.text()
    monitor.update_snapshot(observation(3, structure=None, state="SUCCEEDED"))
    assert "结束" in monitor.chart_empty.text()
    monitor.disconnected("synthetic unavailable")
    assert "连接" in monitor.chart_empty.text()


def test_hidden_viewer_defers_geometry_and_shows_latest_once(native_monitor, monkeypatch):
    from PySide6.QtTest import QTest

    from matwork.science.structures import build_si_bulk
    _, monitor = native_monitor
    viewer = monitor.viewer
    calls = []
    original = viewer._build_scene
    def build():
        calls.append(viewer.structure.cell[0][0])
        original()
    monkeypatch.setattr(viewer, "_build_scene", build)
    viewer.set_structure(build_si_bulk(a=5.4))
    viewer.set_structure(build_si_bulk(a=5.5))
    assert calls == []
    monitor.frame_panel.resize(620, 460)
    monitor.frame_panel.show()
    QTest.qWait(100)
    assert calls == [5.5]
    monitor.frame_panel.hide()


def test_atom_fit_excludes_slab_vacuum_and_info_remains_accessible(native_monitor):
    from PySide6.QtTest import QTest

    from matwork.science.structures import build_si_bulk
    _, monitor = native_monitor
    viewer = monitor.viewer
    structure = build_si_bulk()
    structure.cell = (structure.cell[0], structure.cell[1], (0.0, 0.0, 150.0))
    viewer.set_structure(structure)
    monitor.frame_panel.resize(720, 480)
    monitor.frame_panel.show()
    QTest.qWait(100)
    camera = viewer.renderer.GetActiveCamera()
    atoms_scale = camera.GetParallelScale()
    assert np.allclose(camera.GetFocalPoint(), viewer._positions.mean(axis=0))
    viewer.fit_cell()
    assert camera.GetParallelScale() > atoms_scale * 5
    viewer.reset_camera()
    assert camera.GetParallelScale() == pytest.approx(atoms_scale)
    assert viewer.info_button.isVisible()
    assert "近邻" in viewer.info_button.toolTip()
    assert "Si" in viewer.info_button.toolTip()
    monitor.frame_panel.hide()


def test_chart_and_export_use_same_observation_and_app_font(native_monitor):
    from matwork.science.telemetry import energy_export
    app, monitor = native_monitor
    values = [-10.0, -11.0]
    payload = observation(structure=None, series={"energy_ev": values},
                          energy_rows=[{"sample": i + 1, "energy_ev": energy} for i, energy in enumerate(values)])
    monitor.update_snapshot(payload)
    assert not monitor.canvas.isHidden()
    assert monitor.chart_panel.maximumHeight() > 1000
    assert monitor.figure.axes[0].lines[0].get_ydata().tolist() == values
    assert monitor.energy_text.toPlainText() == energy_export(payload)
    assert str(values[-1]) in energy_export(payload, "csv")
    assert monitor.figure.axes[0].xaxis.label.get_fontsize() >= 9.5
    font = app.font()
    original_size = font.pointSizeF()
    try:
        font.setPointSizeF(14)
        app.setFont(font)
        monitor.draw()
        assert monitor.figure.axes[0].xaxis.label.get_fontsize() >= 13
    finally:
        font.setPointSizeF(original_size)
        app.setFont(font)


def test_hidden_selection_and_display_changes_are_applied_on_show(native_monitor, monkeypatch):
    from PySide6.QtTest import QTest

    from matwork.science.structures import build_si_bulk
    _, monitor = native_monitor
    viewer = monitor.viewer
    structure = build_si_bulk()
    calls = []
    original = viewer._build_scene
    def build():
        calls.append(True)
        original()
    monkeypatch.setattr(viewer, "_build_scene", build)
    viewer.set_structure(structure)
    viewer.select_ids([structure.sites[0].atom_id])
    viewer.set_appearance(viewer.appearance.updated(representation="wireframe"))
    assert not calls
    monitor.frame_panel.show()
    QTest.qWait(80)
    assert calls == [True]
    assert viewer._selection_actor is not None
    assert viewer.selected_ids == {structure.sites[0].atom_id}


def test_visible_live_updates_preserve_camera_and_panel_lifecycle(native_monitor):
    from PySide6.QtTest import QTest
    _, monitor = native_monitor
    monitor.update_snapshot(observation(1))
    assert monitor.viewer.structure is None
    monitor.frame_panel.resize(600, 420)
    monitor.frame_panel.show()
    QTest.qWait(80)
    camera = monitor.viewer.renderer.GetActiveCamera()
    camera.Azimuth(35)
    before = camera.GetPosition(), camera.GetFocalPoint(), camera.GetParallelScale()
    monitor.update_snapshot(observation(2))
    assert (camera.GetPosition(), camera.GetFocalPoint(), camera.GetParallelScale()) == before
    monitor.frame_panel.hide()
    monitor.update_snapshot(observation(3))
    assert monitor.viewer.structure.cell[0][0] == pytest.approx(5.42)
    monitor.frame_panel.show()
    QTest.qWait(80)
    assert monitor.viewer.structure.cell[0][0] == pytest.approx(5.43)
    assert (camera.GetPosition(), camera.GetFocalPoint(), camera.GetParallelScale()) == before


def test_nonpositive_scf_residual_is_not_a_fake_curve(native_monitor):
    _, monitor = native_monitor
    monitor.metric_selector.setCurrentIndex(monitor.metric_selector.findData("scf_error_ry"))
    monitor.update_snapshot(observation(structure=None, series={"scf_error_ry": [0.0, -1.0]}))
    assert monitor.canvas.isHidden()
    assert not monitor.figure.axes
    assert "正值" in monitor.chart_empty.text()


def test_compact_toolbar_fits_inspector_and_keeps_view_controls(native_monitor):
    from PySide6.QtTest import QTest

    from matwork.science.structures import build_si_bulk
    from matwork.ui.style import apply_theme
    app, monitor = native_monitor
    apply_theme(app)
    monitor.viewer.set_structure(build_si_bulk())
    monitor.frame_panel.setFixedWidth(330)
    monitor.frame_panel.show()
    QTest.qWait(80)
    assert monitor.viewer.minimumSizeHint().width() <= 330
    assert monitor.viewer.info_button.isVisible()
    assert monitor.viewer.info_button.geometry().right() <= monitor.viewer.width()


def test_viewer_labels_follow_application_font_without_scene_rebuild(native_monitor, monkeypatch):
    from PySide6.QtTest import QTest

    from matwork.science.structures import build_si_bulk
    app, monitor = native_monitor
    viewer = monitor.viewer
    viewer.set_appearance(viewer.appearance.updated(show_labels=True))
    viewer.set_structure(build_si_bulk())
    monitor.frame_panel.show()
    QTest.qWait(80)
    mapper = next(actor.GetMapper() for actor in viewer._actors
                  if actor.GetMapper().IsA("vtkLabeledDataMapper"))
    before = mapper.GetLabelTextProperty().GetFontSize()
    rebuild = Mock(wraps=viewer._build_scene)
    monkeypatch.setattr(viewer, "_build_scene", rebuild)
    font = app.font()
    original_size = font.pointSizeF()
    try:
        font.setPointSizeF(original_size + 4)
        app.setFont(font)
        app.processEvents()
        assert mapper.GetLabelTextProperty().GetFontSize() > before
        rebuild.assert_not_called()
    finally:
        font.setPointSizeF(original_size)
        app.setFont(font)
