"""Parameter widgets change on deliberate focus, rather than form scrolling."""
from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QScrollArea, QWidget


class _ParameterWheelGuard(QObject):
    def __init__(self, root: QWidget):
        super().__init__(root)
        self.root = root
        self.setObjectName("parameterWheelGuard")

    def refresh(self):
        for control in [self.root, *self.root.findChildren(QWidget)]:
            if isinstance(control, (QAbstractSpinBox, QComboBox)):
                # WheelFocus could focus the field before its wheel handler.
                # StrongFocus retains both click and deliberate Tab navigation.
                control.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                control.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() != QEvent.Type.Wheel or not isinstance(watched, (QAbstractSpinBox, QComboBox)):
            return super().eventFilter(watched, event)
        focus = QApplication.focusWidget()
        if watched.hasFocus() or (focus is not None and watched.isAncestorOf(focus)):
            return super().eventFilter(watched, event)
        parent = watched.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                viewport = parent.viewport()
                forwarded = QWheelEvent(
                    QPointF(viewport.mapFromGlobal(event.globalPosition().toPoint())), event.globalPosition(),
                    event.pixelDelta(), event.angleDelta(), event.buttons(), event.modifiers(),
                    event.phase(), event.inverted(), event.source(), event.pointingDevice())
                QCoreApplication.sendEvent(viewport, forwarded)
                break
            parent = parent.parentWidget()
        # Consume the original even at scroll boundaries or without a scroll
        # ancestor: a browsing gesture must never modify an unfocused field.
        event.accept()
        return True


def install_parameter_wheel_guard(root: QWidget) -> QObject:
    """Protect descendant spin/combo fields and return a root-owned guard.

    Click or Tab focus is an explicit editing choice and permits native wheel
    behavior; keyboard arrows remain native. Repeated installation is safe and
    picks up fields added after an earlier call. Install on the parameter form,
    rather than the entire application, to leave unrelated views unchanged.
    """
    guard = getattr(root, "_matwork_parameter_wheel_guard", None)
    if guard is None:
        guard = _ParameterWheelGuard(root)
        root._matwork_parameter_wheel_guard = guard
    guard.refresh()
    return guard
