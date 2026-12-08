"""Nonmodal home for the existing reviewable, bounded AI workflows."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget


class AssistantHost(QWidget):
    """Own the visible panel, while the original window owns workflow context.

    Finished dialogs are hidden and kept alive. Callers may cache and reopen the
    same instance to retain its editable plan, result and any in-flight job.
    """

    workflow_opened = Signal(object)
    workflow_closed = Signal(object, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_workflow = None
        self._finished_slot = None
        self._saved_presentation = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel("助手")
        self.title.setProperty("role", "heading")
        layout.addWidget(self.title)
        self.empty = QLabel("选择建模、参数或研究，在当前结构旁审阅需求与结果。")
        self.empty.setWordWrap(True)
        self.empty.setProperty("role", "muted")
        layout.addWidget(self.empty)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.hide()
        layout.addWidget(self.scroll, 1)

    def open_workflow(self, dialog, title=None):
        if dialog is self.current_workflow:
            dialog.show()
            return True
        self.close_current()
        self.current_workflow = dialog
        self._saved_presentation = (dialog.minimumSize(), dialog.windowFlags())
        dialog._embedded = True
        dialog.setParent(self.scroll, Qt.WindowType.Widget)
        dialog.setMinimumSize(0, 0)
        self._finished_slot = lambda result: self._finished(dialog, result)
        dialog.finished.connect(self._finished_slot)
        self.title.setText(title or dialog.windowTitle())
        self.empty.hide()
        self.scroll.setWidget(dialog)
        self.scroll.show()
        dialog.show()
        self.workflow_opened.emit(dialog)
        return True

    def close_current(self):
        if self.current_workflow is not None:
            self.current_workflow.reject()
        return self.current_workflow is None

    def _finished(self, dialog, result):
        if dialog is not self.current_workflow:
            return
        dialog.finished.disconnect(self._finished_slot)
        self._finished_slot = None
        self.scroll.takeWidget()
        minimum, flags = self._saved_presentation
        dialog.setParent(dialog.owner_window, flags)
        dialog.setMinimumSize(minimum)
        dialog.hide()
        dialog._embedded = False
        self.current_workflow = None
        self._saved_presentation = None
        self.scroll.hide()
        self.empty.show()
        self.title.setText("助手")
        self.workflow_closed.emit(dialog, result)

    def closeEvent(self, event):
        self.close_current()
        super().closeEvent(event)
