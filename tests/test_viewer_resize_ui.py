"""Native GL resizing must preserve scroll geometry and scientific state."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('MATWORK_GUI_TESTS') != '1', reason='Requires native Qt')


def test_embedded_native_canvas_scrolls_without_promoting_unrelated_siblings(tmp_path):
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QScrollArea, QSplitter, QWidget

    from matwork.science.structures import build_si_bulk
    from matwork.ui.viewer import StructureViewer

    app = QApplication.instance() or QApplication([])
    host = QWidget()
    splitter = QSplitter()
    content = QWidget()
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(content)
    QHBoxLayout(host).addWidget(splitter)
    splitter.addWidget(scroll)
    sibling = QLabel('Unrelated controls stay Qt-painted')
    splitter.addWidget(sibling)
    # Matches the workbench's document creation then embedding order.
    viewer = StructureViewer()
    QHBoxLayout(content).addWidget(viewer)
    host.resize(780, 540)
    host.show()
    structure = build_si_bulk()
    viewer.set_structure(structure)
    QTest.qWait(100)
    before = structure.model_dump(mode='json')
    selected = structure.sites[0].atom_id
    viewer.select_ids([selected])
    camera = viewer.renderer.GetActiveCamera()
    view = (camera.GetPosition(), camera.GetFocalPoint(), camera.GetParallelScale())
    try:
        assert viewer.vtk.testAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        # Ancestors provide essential clipping and stacking for VTK. Making
        # them all alien is faster but breaks scrolling and overlapping MDI.
        assert all(widget.testAttribute(Qt.WidgetAttribute.WA_NativeWindow)
                   for widget in (viewer.viewport, viewer, content, scroll.viewport(), scroll, splitter))
        assert not sibling.testAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        for width in (900, 680, 820):
            host.resize(width, 500)
            app.processEvents()
        QTest.qWait(80)
        # Windows and Python round half pixels differently at 125% scaling.
        assert viewer.vtk.GetRenderWindow().GetSize()[0] == pytest.approx(
            viewer.vtk.width() * viewer.devicePixelRatioF(), abs=1)
        assert (camera.GetPosition(), camera.GetFocalPoint(), camera.GetParallelScale()) == view
        assert viewer.structure.model_dump(mode='json') == before
        assert viewer.selected_ids == {selected}
        viewer.save_image(tmp_path / 'resized.png')
        assert (tmp_path / 'resized.png').stat().st_size > 10000
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes

            get_rect = ctypes.windll.user32.GetWindowRect
            get_rect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            get_rect.restype = wintypes.BOOL

            def native_top():
                rect = wintypes.RECT()
                assert get_rect(int(viewer.vtk.winId()), ctypes.byref(rect))
                return rect.top

            content.setMinimumHeight(1100)
            QTest.qWait(100)
            bar = scroll.verticalScrollBar()
            bar.setValue(0)
            QTest.qWait(40)
            top = native_top()
            bar.setValue(240)
            QTest.qWait(40)
            assert bar.value() == 240
            assert native_top() - top == pytest.approx(-240 * viewer.devicePixelRatioF(), abs=2)
            assert (camera.GetPosition(), camera.GetFocalPoint(), camera.GetParallelScale()) == view
        scroll.hide()
        QTest.qWait(30)
        assert not viewer.vtk.render_ready
        scroll.show()
        QTest.qWait(80)
        assert viewer.vtk.render_ready
        viewer.save_image(tmp_path / 'reshown.png')
        assert (tmp_path / 'reshown.png').stat().st_size > 10000
    finally:
        viewer.close()
        host.close()
        host.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_native_paint_burst_coalesces_and_never_renders_after_hide():
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtGui import QPaintEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from matwork.science.structures import build_si_bulk
    from matwork.ui.viewer import StructureViewer

    app = QApplication.instance() or QApplication([])
    viewer = StructureViewer()
    viewer.resize(680, 490)
    viewer.show()
    viewer.set_structure(build_si_bulk())
    QTest.qWait(150)
    renders = []
    rw = viewer.vtk.GetRenderWindow()
    observer = rw.AddObserver('StartEvent', lambda *_: renders.append(rw.GetSize()))
    try:
        # Windows sends multiple native paints for one layout step. All must
        # lead to a final real frame, without doing duplicate GPU work inline.
        for _ in range(10):
            QCoreApplication.sendEvent(viewer.vtk, QPaintEvent(viewer.vtk.rect()))
        QTest.qWait(70)
        assert 1 <= len(renders) <= 2
        assert renders[-1][0] == pytest.approx(viewer.vtk.width() * viewer.devicePixelRatioF(), abs=1)
        renders.clear()
        QCoreApplication.sendEvent(viewer.vtk, QPaintEvent(viewer.vtk.rect()))
        viewer.hide()
        QTest.qWait(60)
        assert not renders
        viewer.show()
        QTest.qWait(100)
        assert renders and viewer.vtk.render_ready
    finally:
        rw.RemoveObserver(observer)
        viewer.close()
        viewer.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
