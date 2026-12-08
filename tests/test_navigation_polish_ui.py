"""Native navigation regressions: scrolling and refresh keep the user's place."""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('MATWORK_GUI_TESTS') != '1', reason='Requires native Qt desktop')


@pytest.fixture
def sidebar():
    from PySide6.QtWidgets import QApplication, QHBoxLayout, QWidget

    from matwork.ui.navigation import ProjectSidebar
    from matwork.ui.style import apply_theme

    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    host = QWidget()
    layout = QHBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    panel = ProjectSidebar(host)
    layout.addWidget(panel)
    host.resize(252, 650)
    panel.set_projects([{'id': str(i), 'name': f'半导体项目 {i:02d}'} for i in range(24)], '0')
    host.show()
    app.processEvents()
    yield app, panel
    host.close()
    host.deleteLater()
    app.processEvents()


def test_whole_sidebar_owns_project_scrolling(sidebar):
    app, panel = sidebar
    assert panel.body_scroll.verticalScrollBar().maximum() > 0
    assert panel.projects.verticalScrollBar().maximum() == 0
    assert panel.projects.height() >= panel.projects.sizeHintForRow(0) * panel.projects.count()
    assert panel.modes['model'].y() < panel.projects.y()


def test_refresh_preserves_project_rows_selection_and_scroll(sidebar):
    from PySide6.QtCore import QPersistentModelIndex, Qt

    app, panel = sidebar
    panel.search.setText('项目')
    panel.search.setFocus()
    app.processEvents()
    index = QPersistentModelIndex(panel.projects.model().index(4, 0))
    panel.select_project('4')
    panel.body_scroll.verticalScrollBar().setValue(180)
    before = panel.body_scroll.verticalScrollBar().value()
    emitted = []
    panel.projectSelected.connect(emitted.append)
    updated = [{'id': str(i), 'name': f'半导体项目 {i:02d}'} for i in range(25)]
    updated[4]['name'] = '半导体项目 04 · 新标题'
    panel.set_projects(updated, '4')
    app.processEvents()
    assert index.isValid(), 'Unchanged project identities must retain native model indexes'
    assert index.data() == updated[4]['name']
    assert panel.projects.currentItem().data(Qt.ItemDataRole.UserRole) == '4'
    assert panel.search.hasFocus()
    assert panel.body_scroll.verticalScrollBar().value() == before
    assert emitted == []


def test_keyboard_project_navigation_reveals_selected_row(sidebar):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    app, panel = sidebar
    panel.projects.setFocus()
    QTest.keyClick(panel.projects, Qt.Key.Key_End)
    app.processEvents()
    selected = panel.projects.currentItem()
    assert selected.data(Qt.ItemDataRole.UserRole) == '23'
    rect = panel.projects.visualItemRect(selected)
    center = panel.projects.viewport().mapTo(panel.body_scroll.viewport(), rect.center())
    assert panel.body_scroll.viewport().rect().contains(center)
    assert panel.projects.verticalScrollBar().value() == 0


def test_collapsed_menu_control_fits_rail_and_opens_by_keyboard(sidebar):
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMenu, QToolButton

    app, panel = sidebar
    more = panel.button('更多操作', 'more')
    menu = QMenu(more)
    menu.addAction('测试菜单项')
    more.setMenu(menu)
    more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    panel.actions_layout.addWidget(more)
    panel.set_collapsed(True)
    panel.resize(60, 650)
    app.processEvents()
    assert panel.width() == 60
    assert more.width() <= 44
    assert more.sizeHint().width() <= 44
    assert more.accessibleName() == '更多操作'
    more.setFocus()
    shown = []
    QTimer.singleShot(100, lambda: (shown.append(menu.isVisible()), menu.close()))
    QTest.keyClick(more, Qt.Key.Key_Space)
    QTest.qWait(120)
    assert shown == [True]


@pytest.mark.parametrize('theme', ['light', 'dark', 'minimal'])
@pytest.mark.parametrize('missing_assets', [False, True])
def test_native_form_controls_show_dropdown_and_step_arrows(sidebar, theme, missing_assets, monkeypatch, tmp_path):
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QComboBox, QSpinBox, QStyle, QStyleOptionComboBox, QStyleOptionSpinBox

    from matwork.ui.style import apply_theme, theme_tokens

    app, _panel = sidebar
    if missing_assets:
        monkeypatch.setattr('matwork.ui.style.UI_ICON_DIR', tmp_path / 'unavailable')
    apply_theme(app, {'theme': theme})
    controls = [(QComboBox(), QStyleOptionComboBox(), QStyle.ComplexControl.CC_ComboBox,
                 [QStyle.SubControl.SC_ComboBoxArrow]),
                (QSpinBox(), QStyleOptionSpinBox(), QStyle.ComplexControl.CC_SpinBox,
                 [QStyle.SubControl.SC_SpinBoxUp, QStyle.SubControl.SC_SpinBoxDown])]
    try:
        for widget, option, control, arrows in controls:
            if isinstance(widget, QComboBox):
                widget.addItem('选择任务')
            else:
                widget.setValue(24)
            widget.resize(300, 40)
            widget.show()
            app.processEvents()
            widget.initStyleOption(option)
            image = widget.grab().toImage()
            scale = image.devicePixelRatio()
            background = theme_tokens(theme).surface
            from PySide6.QtGui import QColor
            reference = QColor(background)
            for arrow in arrows:
                rect = widget.style().subControlRect(control, option, arrow, widget)
                center = rect.center()
                sample = QRect(int((center.x() - 5) * scale), int((center.y() - 5) * scale),
                               int(10 * scale), int(10 * scale))
                visible = sum(max(abs(image.pixelColor(x, y).red() - reference.red()),
                                  abs(image.pixelColor(x, y).green() - reference.green()),
                                  abs(image.pixelColor(x, y).blue() - reference.blue())) > 70
                              for x in range(sample.left(), sample.right() + 1)
                              for y in range(sample.top(), sample.bottom() + 1))
                assert visible >= 4, f'{theme}: {arrow.name} has no visible glyph'
    finally:
        for widget, *_rest in controls:
            widget.close()
            widget.deleteLater()
        apply_theme(app)
