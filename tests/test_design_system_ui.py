"""Visual contracts and opt-in native font/layout checks; no backend or engine."""
from __future__ import annotations

import os

import pytest


def _contrast(left, right):
    def luminance(value):
        channels = [int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in channels]
        return sum(c * weight for c, weight in zip(linear, (.2126, .7152, .0722), strict=True))
    high, low = sorted((luminance(left), luminance(right)), reverse=True)
    return (high + .05) / (low + .05)


@pytest.mark.parametrize("theme", ["light", "dark", "minimal"])
def test_semantic_text_contrast_and_unadorned_surfaces(theme):
    from matwork.ui.style import stylesheet, theme_tokens

    tokens = theme_tokens(theme)
    for surface in (tokens.surface, tokens.background, tokens.raised, tokens.accent_soft):
        assert _contrast(tokens.text, surface) >= 4.5
        assert _contrast(tokens.muted, surface) >= 4.5
    assert _contrast(tokens.accent, tokens.on_accent) >= 4.5
    assert _contrast(tokens.control_border, tokens.surface) >= 3
    assert _contrast(tokens.focus, tokens.surface) >= 3
    assert "qlineargradient" not in stylesheet({"theme": theme})


native = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    from matwork.ui.style import apply_theme

    application = QApplication.instance() or QApplication([])
    yield application
    apply_theme(application)


@native
@pytest.mark.parametrize("theme", ["light", "dark", "minimal"])
@pytest.mark.parametrize("font_size", [11, 15])
def test_polished_native_fonts_and_theme_roles(app, theme, font_size):
    from PySide6.QtGui import QFontDatabase, QFontInfo, QPalette, QTextLayout
    from PySide6.QtWidgets import QLabel, QLineEdit, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

    from matwork.ui.style import apply_theme, theme_tokens

    apply_theme(app, {"theme": theme, "font_size": font_size})
    panel = QWidget()
    layout = QVBoxLayout(panel)
    widgets = [QLabel("结构 Structure"), QLineEdit("GaAs晶胞"), QPushButton("提交计算")]
    title = QLabel("计算设置")
    title.setProperty("role", "heading")
    code = QPlainTextEdit("calculation = 'scf'")
    code.setProperty("code", True)
    widgets += [title, code]
    for widget in widgets:
        layout.addWidget(widget)
    panel.show()
    app.processEvents()
    for widget in widgets:
        widget.ensurePolished()
    installed = set(QFontDatabase.families())
    expected_ui = next(f for f in ("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI") if f in installed)
    expected_code = next(f for f in ("Cascadia Code", "Consolas", "Courier New") if f in installed)
    actual = [QFontInfo(widget.font()).family() for widget in widgets]
    print({"theme": theme, "size": font_size, "resolved_families": actual})
    assert actual[:4] == [expected_ui] * 4
    assert actual[4] == expected_code
    text_layout = QTextLayout("结构 Structure", widgets[0].font())
    text_layout.beginLayout()
    text_layout.createLine()
    text_layout.endLayout()
    glyph_fonts = {run.rawFont().familyName() for run in text_layout.glyphRuns()}
    print({"actual_glyph_fonts": sorted(glyph_fonts)})
    assert glyph_fonts == {expected_ui}
    # Native point sizes round to physical pixels at the current screen DPI.
    assert QFontInfo(widgets[0].font()).pointSizeF() == pytest.approx(font_size, abs=.4)
    assert QFontInfo(title.font()).pointSizeF() > font_size
    assert widgets[0].palette().color(QPalette.ColorRole.WindowText).name() == theme_tokens(theme).text
    panel.close()
    panel.deleteLater()
    app.processEvents()


@native
@pytest.mark.parametrize("font_size,density", [(11, "comfortable"), (15, "comfortable"), (15, "compact")])
def test_sidebar_uses_content_height_and_preserves_navigation(app, font_size, density):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget

    from matwork.ui.navigation import ProjectSidebar
    from matwork.ui.style import apply_theme

    apply_theme(app, {"font_size": font_size, "density": density})
    host = QWidget()
    host.resize(300, 900)
    sidebar = ProjectSidebar(host)
    sidebar.resize(250, 900)
    projects = [{"id": "a", "name": "GaAs很长的项目名称用于核对完整提示和省略"},
                {"id": "b", "name": "InP"}]
    sidebar.set_projects(projects, "a")
    host.show()
    sidebar.show()
    app.processEvents()
    first = sidebar.projects.visualItemRect(sidebar.projects.item(0))
    assert first.height() >= sidebar.projects.fontMetrics().height() + 12
    assert sidebar.projects.height() <= first.height() * 2 + 8
    assert sidebar.projects.item(0).toolTip() == projects[0]["name"]
    selected = []
    sidebar.projectSelected.connect(selected.append)
    sidebar.search.setText("InP")
    app.processEvents()
    assert sidebar.projects.item(0).isHidden()
    assert sidebar.projects.currentItem().data(Qt.ItemDataRole.UserRole) == "a"
    assert selected == []
    assert sidebar.projects.height() <= first.height() + 8
    sidebar.set_collapsed(True)
    sidebar.resize(60, 900)
    app.processEvents()
    assert sidebar.minimumWidth() <= 60 and sidebar.width() <= 64
    assert sidebar.search.isHidden() and sidebar.projects.isHidden()
    assert all(button.accessibleName() and button.toolTip() for button in sidebar.modes.values())
    sidebar.set_collapsed(False)
    sidebar.search.clear()
    app.processEvents()
    assert sidebar.projects.currentItem().data(Qt.ItemDataRole.UserRole) == "a"
    assert not sidebar.projects.item(0).isHidden()
    assert selected == []
    apply_theme(app, {"font_size": 15, "density": density})
    app.processEvents()
    app.processEvents()
    assert sidebar.projects.visualItemRect(sidebar.projects.item(0)).height() >= sidebar.projects.fontMetrics().height() + 12
    host.close()
    host.deleteLater()
    app.processEvents()


@native
def test_applying_theme_repaints_existing_text_with_current_font(app):
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QLabel

    from matwork.ui.style import apply_theme

    app.setStyleSheet("")
    app.setFont(QFont("SimSun", 11))
    existing = QLabel("正文与输入 结构计算设置")
    existing.setFixedSize(400, 50)
    existing.show()
    app.processEvents()
    apply_theme(app)
    reference = QLabel(existing.text())
    reference.setFixedSize(existing.size())
    reference.show()
    app.processEvents()
    assert existing.font() == reference.font()
    assert existing.grab().toImage() == reference.grab().toImage()
    existing.close()
    reference.close()
    existing.deleteLater()
    reference.deleteLater()
