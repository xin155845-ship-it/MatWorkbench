"""Resize regressions using labelled synthetic curves, never simulation results."""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt")


@pytest.fixture
def plotted_window():
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from matwork.ui.plots import ResultsPlot

    app = QApplication.instance() or QApplication([])
    window = ResultsPlot()
    window.set_result({"engine": "qe", "series": {"energy_ev": [-10.0, -10.2, -10.3]}})
    window.resize(680, 430)
    window.show()
    QTest.qWait(250)
    yield app, window
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _count_real_draws(canvas, monkeypatch):
    calls = []
    original = canvas.draw

    def draw(*args, **kwargs):
        calls.append(canvas.size())
        return original(*args, **kwargs)

    monkeypatch.setattr(canvas, "draw", draw)
    return calls


def test_continuous_resize_reuses_visible_frame_and_draws_final_size(plotted_window, monkeypatch):
    from PySide6.QtTest import QTest

    app, window = plotted_window
    canvas = window.canvas
    calls = _count_real_draws(canvas, monkeypatch)
    for step in range(20):
        window.resize(690 + step * 8, 440 + step * 2)
        app.processEvents()
        QTest.qWait(3)
    # An expensive full constrained-layout render must not run for every pixel.
    assert len(calls) <= 2
    image = canvas.grab().toImage()
    assert not image.isNull()
    colors = {image.pixelColor(x, y).rgba() for x in range(0, image.width(), 7)
              for y in range(0, image.height(), 7)}
    assert len(colors) > 12, "The last chart should remain visible while resizing"
    QTest.qWait(300)
    assert 1 <= len(calls) <= 3
    assert canvas.renderer.width == pytest.approx(canvas.width() * canvas.device_pixel_ratio, abs=1)
    assert canvas.renderer.height == pytest.approx(canvas.height() * canvas.device_pixel_ratio, abs=1)
    assert window.figure.get_layout_engine() is not None


def test_latest_curve_and_labels_survive_resize_and_hidden_transition(plotted_window):
    from PySide6.QtTest import QTest

    app, window = plotted_window
    window.resize(810, 510)
    app.processEvents()
    window.set_result({"engine": "qe", "series": {"energy_ev": [-20.0, -21.0, -21.5, -22.0]}})
    window.hide()
    window.resize(930, 580)
    QTest.qWait(200)
    window.show()
    QTest.qWait(300)
    ax = window.figure.axes[0]
    assert np.array_equal(ax.lines[0].get_ydata(), [-20.0, -21.0, -21.5, -22.0])
    renderer = window.canvas.renderer
    assert renderer.width == pytest.approx(window.canvas.width() * window.canvas.device_pixel_ratio, abs=1)
    label_bounds = ax.get_tightbbox(renderer)
    assert label_bounds.x0 >= -1 and label_bounds.y0 >= -1
    assert label_bounds.x1 <= renderer.width + 1 and label_bounds.y1 <= renderer.height + 1


def test_export_during_pending_resize_uses_current_figure_not_preview(plotted_window, tmp_path):
    from PIL import Image
    from PySide6.QtTest import QTest

    app, window = plotted_window
    window.resize(930, 570)
    app.processEvents()
    window.set_result({"engine": "qe", "series": {"energy_ev": [-30.0, -30.2, -30.4]}})
    path = tmp_path / "synthetic-resize.png"
    expected = tuple(round(value * 180) for value in window.figure.get_size_inches())
    window.canvas.print_figure(path, dpi=180)
    with Image.open(path) as exported:
        assert abs(exported.width - expected[0]) <= 1
        assert abs(exported.height - expected[1]) <= 1
        assert len(exported.convert("RGB").getcolors(exported.width * exported.height)) > 30
    QTest.qWait(300)
    assert np.array_equal(window.figure.axes[0].lines[0].get_ydata(), [-30.0, -30.2, -30.4])
    assert window.canvas.renderer.width == pytest.approx(window.canvas.width() * window.canvas.device_pixel_ratio, abs=1)


def test_toolbar_zoom_and_home_still_restore_data_limits_after_resize(plotted_window):
    from matplotlib.backend_bases import MouseButton, MouseEvent
    from PySide6.QtTest import QTest

    app, window = plotted_window
    window.resize(890, 560)
    app.processEvents()
    QTest.qWait(250)
    ax = window.figure.axes[0]
    original = ax.get_xlim()
    window.toolbar.push_current()
    window.toolbar.zoom()
    first = ax.transData.transform((1.3, -10.25))
    last = ax.transData.transform((2.6, -10.08))
    window.toolbar.press_zoom(MouseEvent("button_press_event", window.canvas, *first, MouseButton.LEFT))
    window.toolbar.release_zoom(MouseEvent("button_release_event", window.canvas, *last, MouseButton.LEFT))
    QTest.qWait(150)
    assert ax.get_xlim()[1] - ax.get_xlim()[0] < original[1] - original[0]
    window.toolbar.home()
    QTest.qWait(150)
    assert ax.get_xlim() == pytest.approx(original)
    assert np.array_equal(ax.lines[0].get_ydata(), [-10.0, -10.2, -10.3])
