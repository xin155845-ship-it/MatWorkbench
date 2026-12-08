"""Real Qt wheel and key events, with no runtime or account access."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt")


@pytest.fixture
def parameter_form():
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QLineEdit, QScrollArea, QVBoxLayout, QWidget

    from matwork.ui.controls import install_parameter_wheel_guard
    app = QApplication.instance() or QApplication([])
    root = QWidget()
    outer = QVBoxLayout(root)
    outside = QLineEdit()
    outer.addWidget(outside)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    outer.addWidget(scroll)
    content = QWidget()
    fields = QVBoxLayout(content)
    spin = QDoubleSpinBox()
    spin.setRange(1, 100)
    spin.setValue(50)
    combo = QComboBox()
    combo.addItems(["first", "second", "third"])
    combo.setCurrentIndex(1)
    fields.addWidget(spin)
    fields.addWidget(combo)
    fields.addSpacing(1500)
    scroll.setWidget(content)
    guard = install_parameter_wheel_guard(root)
    root.resize(420, 320)
    root.show()
    outside.setFocus()
    app.processEvents()
    yield app, root, scroll, spin, combo, outside, guard
    root.close()
    root.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def send_wheel(widget, delta=-120):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    position = widget.rect().center()
    event = QWheelEvent(QPointF(position), QPointF(widget.mapToGlobal(position)), QPoint(), QPoint(0, delta),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)
    QApplication.processEvents()


@pytest.mark.parametrize("field", ["spin", "combo"])
def test_unfocused_wheel_scrolls_form_without_changing_parameter(parameter_form, field):
    _, _, scroll, spin, combo, outside, _ = parameter_form
    outside.setFocus()
    before_value = spin.value(), combo.currentIndex()
    before_scroll = scroll.verticalScrollBar().value()
    send_wheel(spin if field == "spin" else combo)
    assert (spin.value(), combo.currentIndex()) == before_value
    assert scroll.verticalScrollBar().value() > before_scroll
    assert outside.hasFocus()


@pytest.mark.parametrize("field", ["spin", "combo"])
def test_explicit_focus_allows_wheel_and_keyboard_arrows(parameter_form, field):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    app, _, scroll, spin, combo, _, _ = parameter_form
    target = spin if field == "spin" else combo
    QTest.mouseClick(target, Qt.MouseButton.LeftButton, pos=target.rect().center())
    if field == "combo":
        target.hidePopup()
    target.setFocus(Qt.FocusReason.MouseFocusReason)
    app.processEvents()
    before = spin.value() if field == "spin" else combo.currentIndex()
    before_scroll = scroll.verticalScrollBar().value()
    send_wheel(target)
    after = spin.value() if field == "spin" else combo.currentIndex()
    assert after != before
    assert scroll.verticalScrollBar().value() == before_scroll
    QTest.keyClick(target, Qt.Key.Key_Up)
    assert (spin.value() if field == "spin" else combo.currentIndex()) == before


def test_installation_is_idempotent_and_wheel_does_not_acquire_focus(parameter_form):
    from PySide6.QtCore import Qt

    from matwork.ui.controls import install_parameter_wheel_guard
    _, root, scroll, spin, combo, _, guard = parameter_form
    assert install_parameter_wheel_guard(root) is guard
    assert spin.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert combo.focusPolicy() == Qt.FocusPolicy.StrongFocus
    send_wheel(combo)
    assert scroll.verticalScrollBar().value() > 0
    assert not combo.hasFocus()
