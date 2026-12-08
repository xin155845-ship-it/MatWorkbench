"""Keep real scientific charts responsive while their Qt viewport is resized."""
from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtCore import QTimer
from PySide6.QtGui import QColor, QImage, QPainter


class ResponsiveFigureCanvas(FigureCanvasQTAgg):
    """Reuse the last real frame during resize, then draw the final figure.

    Agg's constrained layout and font measurement run on the GUI thread. Qt's
    default zero-delay draw fires once per native resize, so even small plots
    can stall a splitter. Only that resize burst is deferred: explicit draw and
    print_figure retain Matplotlib's exact rendering and export semantics.
    """

    def __init__(self, figure):
        self._resize_active = False
        self._resize_timer = None
        self._last_frame = QImage()
        super().__init__(figure)
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(120)
        self._resize_timer.timeout.connect(self._finish_resize)

    def resizeEvent(self, event):
        if self._resize_timer is not None and not self._last_frame.isNull():
            self._resize_active = True
            self._resize_timer.start()
        # Keep Figure dimensions, DPR and resize callbacks current. Our
        # draw_idle gate defers only the expensive Agg/layout work.
        super().resizeEvent(event)
        if self._resize_active:
            self.update()

    def draw_idle(self):
        if self._resize_active:
            self._draw_pending = True
            return
        super().draw_idle()

    def _draw_idle(self):
        # QTAgg.paintEvent calls this directly as well as its zero-delay timer.
        if not self._resize_active:
            super()._draw_idle()

    def _finish_resize(self):
        if not self.isVisible():
            return
        self._resize_active = False
        self._draw_pending = False
        super().draw_idle()

    def draw(self):
        # An explicit draw (including tools needing accurate transforms) must
        # remain synchronous and must never return a scaled preview as data.
        if self._resize_timer is not None:
            self._resize_timer.stop()
        self._resize_active = False
        self._draw_pending = False
        super().draw()
        rgba = self.buffer_rgba()
        self._last_frame = QImage(rgba, rgba.shape[1], rgba.shape[0], rgba.strides[0],
                                 QImage.Format.Format_RGBA8888).copy()

    def paintEvent(self, event):
        if not self._resize_active or self._last_frame.isNull():
            return super().paintEvent(event)
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor.fromRgbF(*self.figure.get_facecolor()))
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(self.rect(), self._last_frame)
            self._draw_rect_callback(painter)
        finally:
            painter.end()

    def hideEvent(self, event):
        if self._resize_timer is not None:
            self._resize_timer.stop()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if self._resize_active:
            self._finish_resize()

    def mousePressEvent(self, event):
        if self._resize_active:
            self.draw()
        super().mousePressEvent(event)

    def wheelEvent(self, event):
        if self._resize_active:
            self.draw()
        super().wheelEvent(event)
