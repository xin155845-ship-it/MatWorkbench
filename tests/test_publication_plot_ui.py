"""Native Qt plotting interactions; all numerical data here are synthetic fixtures."""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import CancelledError
from time import monotonic

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")


def fixture_result():
    return {"engine": "qe", "execution_complete": True, "scientific_status": "warning",
            "series": {"scf_error_ry": [1e-2, 2e-3, 1e-5, 1e-7], "energy_ev": [-10., -10.1, -10.2, -10.21]},
            "warnings": ["合成绘图回归数据，不代表真实计算结果。"],
            "metadata": {"source_sha256": "synthetic-ui-fixture", "energy_definition": "QE total energy"}}


def wait_for(app, condition, timeout=20):
    from PySide6.QtTest import QTest

    deadline = monotonic() + timeout
    while monotonic() < deadline:
        app.processEvents()
        if condition():
            QTest.qWait(20)
            return
        QTest.qWait(10)
    raise AssertionError("Publication plotting UI timed out")


@pytest.fixture
def plotting_ui(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from matwork.ui.publication_plot import PublicationPlotDialog
    from matwork.ui.style import stylesheet

    app = QApplication.instance() or QApplication([])
    preferences = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    dialog = PublicationPlotDialog(fixture_result(), settings=preferences, context={"run_id": "synthetic-run"})
    dialog.setStyleSheet(stylesheet())
    dialog.show()
    wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
    yield app, dialog, preferences
    dialog.reject()
    wait_for(app, lambda: not dialog._pending)
    app.processEvents()


def test_auto_preview_real_exports_and_preferences(plotting_ui, tmp_path):
    from matwork.ui.publication_plot import PublicationPlotDialog

    app, dialog, preferences = plotting_ui
    assert dialog.plot_kind.currentData() == "scf_error_ry"
    assert not dialog.preview.image.isNull()
    assert "存在待核查项" in dialog.source_summary.text()
    assert "synthetic-run" in dialog.source_details.toPlainText()
    assert "不代表真实计算结果" in dialog.source_details.toPlainText()
    dialog.size_preset.setCurrentIndex(dialog.size_preset.findData("double"))
    dialog.title_edit.setText("Synthetic plotting regression")
    dialog.font_size.setValue(10)
    wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
    assert dialog.plot_settings().width_mm == 180
    for suffix in ("png", "pdf", "svg"):
        path = tmp_path / f"figure.{suffix}"
        dialog.export_to(path)
        wait_for(app, lambda: not dialog._pending, timeout=90)
        assert dialog.last_export.image == path
        assert all(item.is_file() and item.stat().st_size > 50 for item in dialog.last_export.paths)
        assert "synthetic-run" in dialog.last_export.metadata.read_text("utf-8")
    stored = json.loads(preferences.value("publication/style"))
    assert stored["width_mm"] == 180
    assert stored["font_size"] == 10
    assert "title" not in stored and "x_label" not in stored and "plot_key" not in stored
    reopened = PublicationPlotDialog(fixture_result(), settings=preferences)
    assert reopened.width_mm.value() == 180
    assert reopened.title_edit.text() == ""
    reopened.show()
    wait_for(app, lambda: not reopened._pending and reopened.export_button.isEnabled())
    reopened.reject()


def test_invalid_log_scale_preserves_previous_preview_and_recovers(plotting_ui):
    app, dialog, _ = plotting_ui
    dialog.plot_kind.setCurrentIndex(dialog.plot_kind.findData("energy_ev"))
    wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
    previous = dialog.preview.image.toImage()
    dialog.y_scale.setCurrentIndex(dialog.y_scale.findData("log"))
    wait_for(app, lambda: not dialog._pending and dialog.error_details.isVisible())
    assert "大于0" in dialog.error_details.toPlainText()
    assert not dialog.export_button.isEnabled()
    assert previous == dialog.preview.image.toImage()
    assert dialog.y_scale.currentData() == "log"
    dialog.y_scale.setCurrentIndex(dialog.y_scale.findData("linear"))
    wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
    assert not dialog.error_details.isVisible()


def test_custom_labels_are_reset_for_a_different_quantity(plotting_ui):
    app, dialog, _ = plotting_ui
    dialog.y_label.setText("My SCF label (Ry)")
    wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
    dialog.plot_kind.setCurrentIndex(dialog.plot_kind.findData("energy_ev"))
    assert dialog.y_label.text() == ""
    assert "eV" in dialog.y_label.placeholderText()
    wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
    dialog.restore_defaults()
    wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
    assert dialog.width_mm.value() == 85 and dialog.font_size.value() == 9


def test_overwrite_dialog_covers_all_sidecars_and_no_leaves_them_untouched(plotting_ui, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    app, dialog, _ = plotting_ui
    target = tmp_path / "manuscript.pdf"
    paths = (target, target.with_suffix(".csv"), target.with_suffix(".plot.json"))
    for path in paths:
        path.write_bytes(b"existing manuscript artifact")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), "PDF"))
    messages = []

    def decline(parent, title, message, *args):
        messages.append(message)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", decline)
    dialog.choose_export()
    assert not dialog._pending
    assert all(path.read_bytes() == b"existing manuscript artifact" for path in paths)
    assert all(path.name in messages[0] for path in paths)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    dialog.choose_export()
    wait_for(app, lambda: not dialog._pending)
    assert target.read_bytes().startswith(b"%PDF")
    assert target.with_suffix(".csv").read_bytes() != b"existing manuscript artifact"


def test_export_cancel_and_close_do_not_block_or_start_duplicate_jobs(plotting_ui, monkeypatch, tmp_path):
    from PySide6.QtCore import QTimer

    import matwork.ui.publication_plot as module

    app, dialog, _ = plotting_ui
    started = threading.Event()
    calls = []

    def slow_export(result, settings, path, *, context, cancel_event):
        calls.append(path)
        started.set()
        if cancel_event.wait(5):
            raise CancelledError()
        raise AssertionError("Test expected export cancellation")

    monkeypatch.setattr(module, "export_plot", slow_export)
    heartbeats = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: heartbeats.append(True))
    timer.start()
    path = tmp_path / "cancelled.svg"
    dialog.export_to(path)
    dialog.export_to(path)
    wait_for(app, lambda: started.is_set() and len(heartbeats) >= 3)
    assert len(calls) == 1
    assert dialog._pending
    dialog.reject()
    wait_for(app, lambda: not dialog._pending and not dialog.isVisible())
    timer.stop()
    assert not path.exists()
    assert "已取消" in dialog.status.text()


def test_typing_during_preview_retains_focus_and_discards_stale_work(plotting_ui, monkeypatch):
    from PySide6.QtTest import QTest

    import matwork.ui.publication_plot as module

    app, dialog, _ = plotting_ui
    original = module.render_preview_png
    started = threading.Event()
    seen = []

    def controlled_render(result, settings, *, dpi, cancel_event, include_info):
        seen.append(settings.title)
        if len(seen) == 1:
            started.set()
            if cancel_event.wait(5):
                raise CancelledError()
            raise AssertionError("New edits must cancel the stale preview")
        return original(result, settings, dpi=dpi, cancel_event=cancel_event, include_info=include_info)

    monkeypatch.setattr(module, "render_preview_png", controlled_render)
    dialog.title_edit.setFocus()
    dialog.title_edit.setText("First draft")
    wait_for(app, started.is_set)
    assert dialog.title_edit.isEnabled()
    assert dialog.title_edit.hasFocus()
    dialog.title_edit.selectAll()
    QTest.keyClicks(dialog.title_edit, "Final draft")
    assert dialog.title_edit.hasFocus()
    wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
    assert dialog._preview_settings["title"] == "Final draft"
    assert seen == ["First draft", "Final draft"]


def test_large_native_preview_supplies_physical_pixels_without_changing_export_dpi(plotting_ui):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.science.plotting import PlotSettings
    from matwork.ui.publication_plot import _preview_dpi

    app, dialog, _ = plotting_ui
    dialog.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    dialog.resize(1400, 820)
    dialog.show()
    dialog.raise_()
    QTest.qWait(450)
    wait_for(app, lambda: not dialog._pending and not dialog._timer.isActive()
             and dialog.export_button.isEnabled(), timeout=90)
    source, displayed = dialog.preview.image, dialog.preview.pixmap()
    ratio = dialog.preview.devicePixelRatioF()
    assert displayed.devicePixelRatio() == pytest.approx(ratio)
    assert displayed.width() / ratio <= dialog.preview.contentsRect().width() + 1
    assert displayed.height() / ratio <= dialog.preview.contentsRect().height() + 1
    assert source.width() >= displayed.width()
    assert source.height() >= displayed.height()
    assert 300 <= dialog._preview_render_dpi <= 600
    assert dialog.plot_settings().dpi == 300
    assert source.width() * source.height() <= 16_000_000
    huge = PlotSettings(plot_key="scf_error_ry", width_mm=300, height_mm=300)
    dpi = _preview_dpi(huge, 100_000, 100_000)
    assert 300 <= dpi <= 600
    assert max(huge.width_mm, huge.height_mm) / 25.4 * dpi <= 4096
    assert huge.width_mm * huge.height_mm / 25.4 ** 2 * dpi ** 2 <= 16_000_000


def test_empty_results_button_and_nested_source_context(monkeypatch):
    from PySide6.QtWidgets import QApplication

    from matwork.ui.plots import ResultsPlot
    from matwork.ui.publication_plot import PublicationPlotDialog

    app = QApplication.instance() or QApplication([])
    plot = ResultsPlot()
    assert not plot.publication_button.isEnabled()
    plot.set_result({"engine": "qe", "scientific_status": "passed"})
    assert not plot.publication_button.isEnabled()
    plot.set_result({"id": "source-run", "parsed_result": fixture_result()}, context={"project_id": "project-1"})
    assert plot.publication_button.isEnabled()
    opened = []

    def execute(dialog):
        opened.append(dialog.context)
        dialog.show()
        wait_for(app, lambda: not dialog._pending and dialog.export_button.isEnabled())
        dialog.reject()
        return 0

    monkeypatch.setattr(PublicationPlotDialog, "exec", execute)
    plot.open_publication_plot()
    assert opened == [{"run_id": "source-run", "project_id": "project-1"}]
    plot.set_result({})
    assert not plot.publication_button.isEnabled()
    assert plot.plot_context == {}
    plot.close()


@pytest.mark.parametrize("theme", ["light", "dark", "minimal"])
def test_native_small_window_has_visible_values_and_white_paper(plotting_ui, theme, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from matwork.ui.style import stylesheet

    app, dialog, _ = plotting_ui
    dialog.setStyleSheet(stylesheet({"theme": theme}))
    dialog.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    dialog.resize(800, 550)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    QTest.qWait(200)
    for spinbox in (dialog.width_mm, dialog.height_mm):
        assert spinbox.lineEdit().width() > 28
        assert spinbox.lineEdit().text()
        assert spinbox.isVisible()
    assert dialog.preview.width() >= 220
    assert dialog.preview.height() >= 200
    paper = dialog.preview.image.toImage()
    assert paper.pixelColor(0, 0).name() == "#ffffff"
    assert dialog.screen().grabWindow(int(dialog.winId())).save(str(tmp_path / f"publication-{theme}.png"))
    app.processEvents()
