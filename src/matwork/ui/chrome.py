"""Quiet native window chrome; Qt retains docking, resizing and keyboard behavior."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMdiSubWindow,
    QProxyStyle,
    QStyle,
    QStyleFactory,
    QToolButton,
    QWidget,
)


class LineIcon(QIconEngine):
    def __init__(self, name):
        super().__init__()
        self.name = name

    def clone(self):
        return LineIcon(self.name)

    def paint(self, painter, rect, mode, state):
        palette = QApplication.palette()
        color = palette.color(
            QPalette.ColorGroup.Disabled if mode == QIcon.Mode.Disabled else QPalette.ColorGroup.Active,
            QPalette.ColorRole.WindowText,
        )
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(rect.x(), rect.y())
        painter.scale(rect.width() / 24, rect.height() / 24)
        painter.setPen(QPen(color, 1.55, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(Qt.BrushStyle.NoBrush)

        def line(*points):
            path = QPainterPath(QPointF(*points[0]))
            for point in points[1:]:
                path.lineTo(*point)
            painter.drawPath(path)

        name = self.name
        if name == "cube":
            line((12, 3), (21, 8), (21, 17), (12, 22), (3, 17), (3, 8), (12, 3))
            line((3, 8), (12, 13), (21, 8))
            line((12, 13), (12, 22))
        elif name == "folder":
            line((3, 8), (3, 5), (9, 5), (12, 8), (21, 8), (21, 20), (3, 20), (3, 8), (21, 8))
        elif name == "file":
            line((5, 3), (14, 3), (20, 9), (20, 21), (5, 21), (5, 3))
            line((14, 3), (14, 9), (20, 9))
        elif name == "close":
            line((7, 7), (17, 17))
            line((17, 7), (7, 17))
        elif name == "minimize":
            line((6, 16), (18, 16))
        elif name in {"window", "popout"}:
            painter.drawRoundedRect(QRectF(5, 7, 12, 12), 1, 1)
            if name == "popout":
                line((9, 4), (20, 4), (20, 15))
        elif name == "sliders":
            for x, y in ((5, 8), (12, 16), (19, 9)):
                line((x, 3), (x, y - 3))
                line((x, y + 3), (x, 21))
                painter.drawEllipse(QPointF(x, y), 2.5, 2.5)
        elif name == "code":
            line((7, 7), (2, 12), (7, 17))
            line((17, 7), (22, 12), (17, 17))
            line((14, 4), (10, 20))
        elif name == "ai":
            line((5, 6), (17, 7), (12, 18), (5, 6))
            for x, y in ((5, 6), (17, 7), (12, 18)):
                painter.setBrush(palette.base())
                painter.drawEllipse(QPointF(x, y), 2.5, 2.5)
        elif name == "save":
            line((4, 3), (18, 3), (21, 6), (21, 21), (4, 21), (4, 3))
            painter.drawRect(QRectF(8, 3, 8, 6))
            painter.drawRect(QRectF(8, 14, 9, 7))
        elif name == "play":
            line((8, 4), (20, 12), (8, 20), (8, 4))
        elif name == "grid":
            for x in (4, 14):
                for y in (4, 14):
                    painter.drawRoundedRect(QRectF(x, y, 6, 6), 1, 1)
        elif name == "tabs":
            painter.drawRoundedRect(QRectF(3, 5, 18, 15), 1, 1)
            line((3, 10), (21, 10))
            line((9, 5), (9, 10))
        elif name in {"sidebar-collapse", "sidebar-expand"}:
            painter.drawRoundedRect(QRectF(3, 4, 18, 16), 1.5, 1.5)
            line((9, 4), (9, 20))
            if name == "sidebar-collapse":
                line((16, 9), (13, 12), (16, 15))
            else:
                line((14, 9), (17, 12), (14, 15))
        elif name == "search":
            painter.drawEllipse(QPointF(10, 10), 6, 6)
            line((14.5, 14.5), (21, 21))
        elif name == "more":
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            for x in (5, 12, 19):
                painter.drawEllipse(QPointF(x, 12), 1.5, 1.5)
        else:
            painter.drawEllipse(QPointF(12, 12), 7, 7)
            painter.drawEllipse(QPointF(12, 12), 2.5, 2.5)
            for x, y, dx, dy in ((12, 2, 0, 3), (12, 19, 0, 3), (2, 12, 3, 0), (19, 12, 3, 0)):
                line((x, y), (x + dx, y + dy))
        painter.restore()

    def pixmap(self, size, mode, state):
        result = QPixmap(size)
        result.fill(Qt.GlobalColor.transparent)
        painter = QPainter(result)
        self.paint(painter, result.rect(), mode, state)
        painter.end()
        return result

    def scaledPixmap(self, size, mode, state, scale):
        result = QPixmap(size * scale)
        result.setDevicePixelRatio(scale)
        result.fill(Qt.GlobalColor.transparent)
        painter = QPainter(result)
        self.paint(painter, QRectF(0, 0, size.width(), size.height()), mode, state)
        painter.end()
        return result


def line_icon(name):
    return QIcon(LineIcon(name))


class WorkbenchStyle(QProxyStyle):
    def __init__(self):
        super().__init__(QStyleFactory.create("Fusion"))
        self.setObjectName("Fusion")

    def standardIcon(self, standard, option=None, widget=None):
        names = {
            QStyle.StandardPixmap.SP_FileIcon: "file",
            QStyle.StandardPixmap.SP_DirIcon: "folder",
            QStyle.StandardPixmap.SP_DialogOpenButton: "folder",
            QStyle.StandardPixmap.SP_FileDialogNewFolder: "folder",
            QStyle.StandardPixmap.SP_DialogSaveButton: "save",
            QStyle.StandardPixmap.SP_DialogCloseButton: "close",
            QStyle.StandardPixmap.SP_MediaPlay: "play",
            QStyle.StandardPixmap.SP_TitleBarCloseButton: "close",
            QStyle.StandardPixmap.SP_DockWidgetCloseButton: "close",
            QStyle.StandardPixmap.SP_TitleBarNormalButton: "popout",
        }
        return line_icon(names[standard]) if standard in names else super().standardIcon(standard, option, widget)

    def pixelMetric(self, metric, option=None, widget=None):
        if metric == QStyle.PixelMetric.PM_TitleBarHeight and isinstance(widget, QMdiSubWindow):
            return max(32, widget.fontMetrics().height() + 12)
        return super().pixelMetric(metric, option, widget)

    def drawPrimitive(self, element, option, painter, widget=None):
        if element == QStyle.PrimitiveElement.PE_IndicatorTabClose:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if option.state & QStyle.StateFlag.State_MouseOver:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(option.palette.alternateBase())
                painter.drawRoundedRect(option.rect, 3, 3)
            mode = QIcon.Mode.Normal if option.state & QStyle.StateFlag.State_Enabled else QIcon.Mode.Disabled
            line_icon("close").paint(painter, option.rect.adjusted(1, 1, -1, -1), Qt.AlignmentFlag.AlignCenter, mode)
            painter.restore()
            return
        arrows = {QStyle.PrimitiveElement.PE_IndicatorSpinUp: -1,
                  QStyle.PrimitiveElement.PE_IndicatorSpinDown: 1,
                  QStyle.PrimitiveElement.PE_IndicatorArrowDown: 1,
                  QStyle.PrimitiveElement.PE_IndicatorArrowUp: -1}
        if element in arrows:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            color = option.palette.color(QPalette.ColorRole.Text if option.state & QStyle.StateFlag.State_Enabled
                                         else QPalette.ColorRole.PlaceholderText)
            painter.setPen(QPen(color, 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            center = option.rect.center()
            radius = min(3.0, option.rect.width() / 3)
            direction = arrows[element]
            path = QPainterPath(QPointF(center.x() - radius, center.y() - direction))
            path.lineTo(center.x(), center.y() + 1.5 * direction)
            path.lineTo(center.x() + radius, center.y() - direction)
            painter.drawPath(path)
            painter.restore()
            return
        return super().drawPrimitive(element, option, painter, widget)

    def drawComplexControl(self, control, option, painter, widget=None):
        if control != QStyle.ComplexControl.CC_TitleBar or not isinstance(widget, QMdiSubWindow):
            return super().drawComplexControl(control, option, painter, widget)
        painter.save()
        palette = QApplication.palette()
        painter.fillRect(option.rect, palette.base())
        painter.setPen(palette.color(QPalette.ColorRole.Mid))
        painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())
        active = widget.mdiArea().activeSubWindow() is widget
        font = QApplication.font()
        font.setWeight(font.Weight.DemiBold if active else font.Weight.Normal)
        painter.setFont(font)
        right = option.rect.right() - 8
        for sub, name in (
            (QStyle.SubControl.SC_TitleBarCloseButton, "close"),
            (QStyle.SubControl.SC_TitleBarMaxButton, "window"),
            (QStyle.SubControl.SC_TitleBarNormalButton, "popout"),
            (QStyle.SubControl.SC_TitleBarMinButton, "minimize"),
        ):
            if not option.subControls & sub:
                continue
            if sub == QStyle.SubControl.SC_TitleBarNormalButton and not (widget.isMaximized() or widget.isMinimized()):
                continue
            if sub == QStyle.SubControl.SC_TitleBarMaxButton and widget.isMaximized():
                continue
            if sub == QStyle.SubControl.SC_TitleBarMinButton and widget.isMinimized():
                continue
            rect = self.subControlRect(control, option, sub, widget)
            if rect.isEmpty():
                continue
            right = min(right, rect.left() - 8)
            if option.activeSubControls & sub:
                painter.fillRect(rect, palette.alternateBase())
            line_icon(name).paint(painter, rect.adjusted(2, 2, -2, -2))
        painter.setPen(option.palette.color(QPalette.ColorRole.Text if active else QPalette.ColorRole.PlaceholderText))
        label_rect = option.rect.adjusted(12, 0, -(option.rect.right() - right), -1)
        text = painter.fontMetrics().elidedText(option.text, Qt.TextElideMode.ElideRight, max(0, label_rect.width()))
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        painter.restore()


class DockTitle(QWidget):
    """Unhandled pointer events propagate to QDockWidget for native dragging."""

    def __init__(self, dock):
        super().__init__(dock)
        self.setObjectName("dockTitle")
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 3, 6, 3)
        row.setSpacing(2)
        label = QLabel(dock.windowTitle())
        label.setProperty("role", "section")
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(label, 1)
        floating = QToolButton()
        floating.setIcon(line_icon("popout"))
        floating.setToolTip("浮动 / 停靠面板")
        floating.setAccessibleName("浮动或停靠" + dock.windowTitle())
        floating.clicked.connect(lambda: dock.setFloating(not dock.isFloating()))
        close = QToolButton()
        close.setIcon(line_icon("close"))
        close.setToolTip("关闭面板 · 可从视图菜单重新打开")
        close.setAccessibleName("关闭" + dock.windowTitle())
        close.clicked.connect(dock.close)
        for button in (floating, close):
            button.setFixedSize(32, 32)
            button.setIconSize(QSize(16, 16))
            row.addWidget(button)
        floating.setVisible(bool(dock.features() & QDockWidget.DockWidgetFeature.DockWidgetFloatable))
        close.setVisible(bool(dock.features() & QDockWidget.DockWidgetFeature.DockWidgetClosable))
