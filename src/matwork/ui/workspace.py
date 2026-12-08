"""Independent structure documents with stable selection and camera ownership."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QHBoxLayout, QMdiArea, QMdiSubWindow, QTabBar, QToolButton, QVBoxLayout, QWidget

from matwork.ui.chrome import line_icon
from matwork.ui.viewer import StructureViewer


class StructureDocument(QMdiSubWindow):
    def closeEvent(self, event):
        self.widget().close()
        super().closeEvent(event)


class StructureWorkspace(QWidget):
    activated = Signal(object)
    selectionChanged = Signal(list)
    appearanceChanged = Signal(dict)

    def __init__(self, appearance, parent=None):
        super().__init__(parent)
        self.appearance = appearance
        self._clearing = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        tools = self.tools_layout = QHBoxLayout()
        tools.addStretch()
        self.mode_buttons = {}
        for label, name, callback in (("标签视图", 'tabs', self.tabs), ("平铺视图", 'grid', self.tile)):
            button = QToolButton()
            button.setIcon(line_icon(name))
            button.setIconSize(QSize(16, 16))
            button.setToolTip(label)
            button.setAccessibleName(label)
            button.setCheckable(True)
            button.setChecked(name == 'tabs')
            self.mode_buttons[name] = button
            button.clicked.connect(callback)
            tools.addWidget(button)
        layout.addLayout(tools)
        self.area = QMdiArea()
        self.area.setDocumentMode(True)
        self.area.setTabsClosable(True)
        self.area.setTabsMovable(True)
        self.area.setViewMode(QMdiArea.ViewMode.TabbedView)
        self._style_document_tabs()
        self.area.setBackground(QBrush(QColor("#f6f7f9")))
        self.area.subWindowActivated.connect(self._active_changed)
        layout.addWidget(self.area, 1)
        self.placeholder = self._new_view()

    def _new_view(self):
        viewer = StructureViewer()
        viewer.compact = True
        viewer.title.hide()
        viewer.vtk.setMinimumSize(180, 120)
        viewer.setMinimumSize(270, 190)
        viewer.set_appearance(self.appearance)
        child = StructureDocument()
        child.setWidget(viewer)
        self.area.addSubWindow(child)
        child.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        child.setWindowTitle("结构")
        child.resize(520, 440)
        viewer.selectionChanged.connect(lambda ids: self.selectionChanged.emit(ids) if self.current_view() is viewer else None)
        viewer.appearanceChanged.connect(self.appearanceChanged)
        child.show()
        return viewer

    def current_view(self):
        child = self.area.activeSubWindow()
        return child.widget() if child else None

    def viewers(self):
        return [child.widget() for child in self.area.subWindowList()]

    def open_structure(self, structure):
        for child in self.area.subWindowList():
            viewer = child.widget()
            if viewer.structure and viewer.structure.id == structure.id:
                self.area.setActiveSubWindow(child)
                return viewer
        viewers = self.viewers()
        if len(viewers) >= 12:
            raise ValueError("已打开12个结构窗口，请先关闭不用的视图；已保存结构仍在项目中")
        viewer = next((v for v in viewers if v.structure is None), None) or self._new_view()
        viewer.set_structure(structure)
        child = viewer.parentWidget()
        child.setWindowTitle(structure.name)
        self.area.setActiveSubWindow(child)
        self.activated.emit(viewer)
        return viewer

    def _active_changed(self, child):
        if not self._clearing:
            self.activated.emit(child.widget() if child else None)
            if child is None:
                QTimer.singleShot(0, self._ensure_placeholder)

    def _ensure_placeholder(self):
        if not self._clearing and not self.area.subWindowList():
            self.placeholder = self._new_view()

    def tabs(self):
        self.area.setViewMode(QMdiArea.ViewMode.TabbedView)
        self._style_document_tabs()
        self.mode_buttons['tabs'].setChecked(True)
        self.mode_buttons['grid'].setChecked(False)

    def _style_document_tabs(self):
        for bar in self.area.findChildren(QTabBar):
            bar.setObjectName('structureDocumentTabs')
            bar.setExpanding(False)
            bar.setElideMode(Qt.TextElideMode.ElideRight)

    def tile(self):
        self.area.setViewMode(QMdiArea.ViewMode.SubWindowView)
        self.mode_buttons['tabs'].setChecked(False)
        self.mode_buttons['grid'].setChecked(True)
        for child in self.area.subWindowList():
            child.showNormal()
        self.area.tileSubWindows()

    def close_current(self):
        if self.area.activeSubWindow():
            self.area.activeSubWindow().close()

    def clear(self):
        self._clearing = True
        self.area.closeAllSubWindows()
        self.placeholder = self._new_view()
        self._clearing = False
        return self.placeholder

    def set_appearance(self, appearance):
        self.appearance = appearance
        for viewer in self.viewers():
            viewer.set_appearance(appearance)

    def closeEvent(self, event):
        self._clearing = True
        self.area.closeAllSubWindows()
        super().closeEvent(event)
