"""Complete native-widget themes with a shared semantic token contract."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

from matwork.ui.appearance import AppearanceSettings
from matwork.ui.design_tokens import font_family, typography

ACCENT = "#202329"
TEXT = "#202329"
MUTED = "#606773"
UI_ICON_DIR = Path(__file__).with_name('icons')


@dataclass(frozen=True)
class ThemeTokens:
    name: str
    background: str
    surface: str
    raised: str
    alternate: str
    text: str
    muted: str
    border: str
    accent: str
    accent_hover: str
    accent_soft: str
    accent_text: str
    disabled: str
    disabled_text: str
    danger: str
    warning: str
    warning_soft: str
    success: str
    scrollbar: str
    code_background: str
    code_text: str
    control_border: str
    focus: str
    on_accent: str


_TOKENS = {
    "light": ThemeTokens("light", "#f2f3f5", "#ffffff", "#e8ebef", "#f7f8fa", "#202329", "#606773",
                         "#dde1e6", "#202329", "#3b414b", "#e8ebef", "#202329", "#eff1f3", "#858c97",
                         "#a03941", "#795619", "#faf3e5", "#2e7055", "#aeb5bf", "#f7f8fa", "#303640",
                         "#858e9a", "#526579", "#ffffff"),
    "dark": ThemeTokens("dark", "#1b1e23", "#24282f", "#303640", "#292e36", "#edf0f4", "#b0b8c4",
                        "#3e4652", "#e1e6ed", "#ffffff", "#363e49", "#edf0f4", "#2c313a", "#858f9e",
                        "#f1a3aa", "#e8ca91", "#3d362a", "#96ceb1", "#667180", "#20242a", "#e0e6ef",
                        "#7a8799", "#b7c9df", "#202329"),
    "minimal": ThemeTokens("minimal", "#ffffff", "#ffffff", "#f0f2f4", "#fafbfc", "#202329", "#606773",
                           "#e2e5e9", "#202329", "#3b414b", "#e8ebef", "#202329", "#f2f3f5", "#858c97",
                           "#a03941", "#795619", "#faf3e5", "#2e7055", "#aeb5bf", "#fafbfc", "#303640",
                           "#858e9a", "#526579", "#ffffff"),
}


def theme_tokens(theme: str = "light") -> ThemeTokens:
    if theme not in _TOKENS:
        raise ValueError(f"未知主题：{theme}")
    return _TOKENS[theme]


def _form_arrow_styles(tokens: ThemeTokens) -> str:
    """Explicit vector glyphs for styled Qt subcontrols; native fallback if missing.

    Styling only the button suppresses Fusion's glyph on current Qt versions.
    Keep the tiny SVG files beside this module in both wheels and frozen builds.
    """
    tone = 'dark' if tokens.name == 'dark' else 'light'
    files = {name: UI_ICON_DIR / f'chevron-{name}.svg'
             for name in (f'up-{tone}', f'down-{tone}', 'up-muted', 'down-muted')}
    if not all(path.is_file() for path in files.values()):
        return ''
    up = files[f'up-{tone}'].as_posix()
    down = files[f'down-{tone}'].as_posix()
    muted_up, muted_down = files['up-muted'].as_posix(), files['down-muted'].as_posix()
    return f'''
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url("{down}"); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: url("{muted_down}"); }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 22px; border: none; background: transparent; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 22px; border: none; background: transparent; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{ background: {tokens.raised}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{up}"); width: 12px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{down}"); width: 12px; height: 10px; }}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{ image: url("{muted_up}"); }}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{ image: url("{muted_down}"); }}
'''


def stylesheet(settings: AppearanceSettings | dict | None = None) -> str:
    settings = AppearanceSettings.model_validate(settings or {})
    t = theme_tokens(settings.theme)
    compact = settings.density == "compact"
    p, v, row, radius = (4, 3, 4, 3) if compact else (6, 5, 6, 4)
    f = settings.font_size
    type_scale = typography(f)
    ui_family, code_family = font_family(), font_family(code=True)
    latin_family = font_family(latin=True)
    return f"""
QWidget {{ color: {t.text}; font-family: "{ui_family}"; font-size: {f}pt; }}
QMainWindow, QDialog {{ background: {t.background}; }}
QWidget#projectContent, QWidget#projectStart, QWidget#modelContent {{ background: {t.surface}; }}
QWidget#projectSidebar {{ background: {t.background}; border: none; }}
QWidget#sidebarBody {{ background: transparent; }}
QWidget#structureAssistant {{ background: {t.alternate}; border: none; border-top: 1px solid {t.border}; }}
QWidget#canvasResizeHandle {{ background: {t.surface}; border: none; border-bottom: 1px solid {t.border}; }}
QWidget#canvasResizeHandle:hover, QWidget#canvasResizeHandle:focus {{ background: {t.raised}; }}
QListWidget#projectRows {{ background: transparent; border: none; }}
QScrollArea {{ border: none; }}
QMainWindow#processWorkspace {{ background: {t.alternate}; }}
QLabel#sidebarBrand {{ font-family: "{latin_family}"; font-size: {f + 1}pt; font-weight: 600; padding: 0 4px; }}
QLabel#projectTitle {{ font-size: {f + 1}pt; font-weight: 600; }}
QLabel#projectStartTitle {{ font-size: {type_scale.title + 4}pt; font-weight: 500; }}
QListWidget#projectRows::item {{ border: none; border-left: 2px solid transparent; border-radius: 4px; padding: 0 8px; margin: 0; }}
QListWidget#projectRows::item:hover {{ background: {t.raised}; }}
QListWidget#projectRows::item:selected {{ background: {t.accent_soft}; color: {t.text}; border-left-color: {t.accent}; }}
QListWidget#projectRows::item:focus {{ border: 1px solid {t.focus}; border-left-width: 2px; }}
QToolButton#sidebarAction {{ border: 1px solid transparent; border-radius: 4px; background: transparent; text-align: left; padding: {v}px 8px; }}
QToolButton#sidebarAction:hover {{ background: {t.raised}; }}
QToolButton#sidebarAction:checked {{ background: {t.accent_soft}; color: {t.text}; font-weight: 500; }}
QToolButton#sidebarAction:focus {{ border: 1px solid {t.focus}; }}
QToolButton#sidebarAction:disabled, QToolButton#sidebarAction:checked:disabled {{ color: {t.disabled_text}; background: transparent; }}
QToolButton#sidebarAction[iconOnlyNavigation="true"] {{ padding: 4px 0; min-width: 30px; }}
QToolButton#sidebarAction[iconOnlyNavigation="true"]::menu-indicator {{ width: 0px; height: 0px; }}
QToolButton#sidebarToggle {{ border: 1px solid transparent; background: transparent; padding: 0; }}
QToolButton#sidebarToggle:hover {{ background: {t.raised}; }}
QToolButton#sidebarToggle:focus {{ border-color: {t.focus}; }}
QLineEdit#projectSearch {{ border: 1px solid {t.control_border}; border-radius: 4px; background: {t.surface}; padding: {v}px 8px; }}
QLineEdit#projectSearch:focus {{ border-color: {t.focus}; }}
QLineEdit#projectSearch:disabled {{ color: {t.disabled_text}; background: {t.disabled}; border-color: {t.border}; }}
QWidget#projectHeader {{ background: {t.surface}; border: none; border-bottom: 1px solid {t.border}; }}
QDockWidget {{ border: none; background: {t.surface}; }}
QWidget#dockTitle {{ background: {t.surface}; border: none; border-bottom: 1px solid {t.border}; }}
QWidget#dockTitle QToolButton {{ padding: 2px; border: 1px solid transparent; }}
QWidget#dockTitle QToolButton:focus {{ border-color: {t.focus}; }}
QLabel[role="section"] {{ font-weight: 500; color: {t.text}; }}
QLabel[role="brand"] {{ font-family: "{latin_family}"; font-size: {type_scale.heading}pt; font-weight: 600; padding: 0 12px 0 4px; }}
QDockWidget::title {{ background: {t.surface}; padding: 7px 10px; font-weight: 600; border-bottom: 1px solid {t.border}; }}
QMainWindow::separator {{ width: 7px; height: 6px; background: {t.raised}; }}
QMainWindow::separator:hover {{ background: {t.border}; }}
QMdiArea {{ background: {t.background}; border: none; }}
QMdiSubWindow {{ border: 1px solid {t.border}; background: {t.surface}; }}
QTabBar#structureDocumentTabs::tab {{ min-width: 100px; max-width: 260px; padding: 8px 12px; font-weight: 400; }}
QTabBar#structureDocumentTabs::tab:selected {{ font-weight: 500; }}
QPushButton[quiet="true"] {{ border: 1px solid transparent; background: transparent; color: {t.muted}; padding: 4px 9px; }}
QPushButton[quiet="true"]:hover {{ background: {t.raised}; color: {t.text}; }}
QPushButton[quiet="true"]:disabled {{ background: transparent; color: {t.disabled_text}; }}
QWidget:disabled {{ color: {t.disabled_text}; }}
QMenuBar {{ background: {t.surface}; border-bottom: 1px solid {t.border}; padding: 1px 8px; }}
QMenuBar::item {{ padding: 4px 9px; border-radius: 3px; }}
QMenuBar::item:selected, QMenu::item:selected {{ background: {t.accent_soft}; color: {t.accent_text}; }}
QMenu {{ background: {t.surface}; border: 1px solid {t.border}; padding: 5px; }}
QMenu::item {{ padding: 7px 28px 7px 12px; border-radius: 4px; }}
QMenu::item:disabled {{ color: {t.disabled_text}; }}
QMenu::separator {{ height: 1px; background: {t.border}; margin: 5px 7px; }}
QToolBar {{ background: {t.surface}; border: none; border-bottom: 1px solid {t.border}; spacing: 8px; padding: 6px 10px; }}
QToolBar::separator {{ background: {t.border}; width: 1px; margin: 7px 8px; }}
QWidget#structureViewToolbar {{ background: {t.surface}; border-bottom: 1px solid {t.border}; }}
QWidget#structureViewToolbar QComboBox {{ border: none; background: transparent; padding: 3px 6px; }}
QWidget#structureViewToolbar QToolButton {{ padding: 4px 6px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: {radius}px; padding: {v}px 8px; }}
QToolButton:hover {{ background: {t.raised}; border-color: {t.border}; }}
QToolButton:checked {{ background: {t.accent_soft}; color: {t.accent_text}; border-color: {t.border}; }}
QToolButton:pressed {{ background: {t.accent_soft}; }}
QToolButton[popupMode="2"] {{ padding-right: 17px; }}
QToolButton::menu-indicator {{ subcontrol-origin: padding; subcontrol-position: right center; width: 8px; height: 8px; right: 2px; }}
QPushButton {{ background: {t.surface}; border: 1px solid {t.control_border}; border-radius: {radius}px; padding: {v}px 12px; min-height: 20px; }}
QPushButton:hover {{ background: {t.raised}; border-color: {t.scrollbar}; }}
QPushButton:pressed {{ background: {t.accent_soft}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t.disabled_text}; background: {t.disabled}; border-color: {t.border}; }}
QPushButton[primary="true"], QPushButton[role="primary"], QToolButton[primary="true"] {{ background: {t.accent}; border-color: {t.accent}; color: {t.on_accent}; font-weight: 500; padding-left: 16px; padding-right: 16px; }}
QPushButton[primary="true"]:hover, QPushButton[role="primary"]:hover, QToolButton[primary="true"]:hover {{ background: {t.accent_hover}; }}
QPushButton[primary="true"]:pressed, QPushButton[role="primary"]:pressed, QToolButton[primary="true"]:pressed {{ background: {t.accent}; }}
QPushButton[primary="true"]:disabled, QPushButton[role="primary"]:disabled, QToolButton[primary="true"]:disabled {{ background: {t.disabled}; border-color: {t.border}; color: {t.disabled_text}; }}
QPushButton[danger="true"] {{ color: {t.danger}; }}
QPushButton:focus, QToolButton:focus, QCheckBox:focus, QRadioButton:focus {{ border: 1px solid {t.focus}; }}
QPushButton[primary="true"]:focus, QPushButton[role="primary"]:focus, QToolButton[primary="true"]:focus {{ border: 2px solid {t.focus}; padding: {v - 1}px 15px; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QDateEdit, QDateTimeEdit, QTimeEdit, QComboBox {{ background: {t.surface}; border: 1px solid {t.control_border}; border-radius: 4px; padding: {v}px 7px; min-height: 20px; selection-background-color: {t.accent}; selection-color: {t.on_accent}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QDateEdit:focus, QDateTimeEdit:focus, QTimeEdit:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {t.focus}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ background: {t.disabled}; color: {t.disabled_text}; }}
{_form_arrow_styles(t)}
QComboBox QAbstractItemView {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.border}; selection-background-color: {t.accent_soft}; selection-color: {t.accent_text}; outline: none; }}
QPlainTextEdit, QTextEdit {{ background: {t.surface}; border: 1px solid {t.control_border}; border-radius: 4px; padding: {p}px; selection-background-color: {t.accent}; selection-color: {t.on_accent}; }}
QPlainTextEdit[code="true"], QTextEdit[code="true"] {{ background: {t.code_background}; color: {t.code_text}; border-color: {t.border}; font-family: "{code_family}"; font-size: {type_scale.code}pt; }}
QPlainTextEdit[code="true"]:focus, QTextEdit[code="true"]:focus {{ border-color: {t.focus}; }}
QLabel[role="heading"] {{ font-size: {type_scale.heading}pt; font-weight: 600; color: {t.text}; }}
QLabel[role="title"] {{ font-size: {type_scale.title}pt; font-weight: 600; color: {t.text}; }}
QLabel[role="eyebrow"], QLabel[role="muted"] {{ color: {t.muted}; }}
QLabel[role="eyebrow"], QLabel[role="auxiliary"] {{ font-size: {type_scale.auxiliary}pt; color: {t.muted}; }}
QLabel[role="badge"] {{ color: {t.accent_text}; background: {t.accent_soft}; border-radius: 4px; padding: 3px 8px; font-size: {type_scale.auxiliary}pt; }}
QLabel[role="notice"] {{ color: {t.warning}; background: {t.warning_soft}; border: 1px solid {t.border}; border-radius: 5px; padding: 8px; }}
QLabel[status="success"] {{ color: {t.success}; }}
QLabel[status="warning"] {{ color: {t.warning}; }}
QLabel[status="error"] {{ color: {t.danger}; }}
QFrame[panel="true"] {{ background: {t.surface}; border: none; border-bottom: 1px solid {t.border}; border-radius: 0; }}
QGroupBox {{ background: transparent; border: none; border-radius: 0; margin-top: 20px; padding: 12px 0 10px; font-weight: 500; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 0; padding: 0; background: transparent; }}
QTabWidget::pane {{ border: none; background: {t.surface}; }}
QTabBar::tab {{ background: transparent; color: {t.muted}; padding: {v + 2}px 12px; border: none; border-bottom: 2px solid transparent; min-height: 18px; }}
QTabBar::tab:selected {{ background: {t.surface}; color: {t.accent}; border-bottom: 2px solid {t.accent}; font-weight: 500; }}
QTabBar::tab:hover {{ background: {t.accent_soft}; }}
QTreeView, QListView, QTableView {{ background: {t.surface}; alternate-background-color: {t.alternate}; border: 1px solid {t.border}; border-radius: 5px; outline: none; gridline-color: {t.border}; }}
QTreeView::item, QListView::item {{ padding: {row}px 4px; border-radius: 3px; }}
QTreeView::item:hover, QListView::item:hover {{ background: {t.raised}; }}
QTreeView::item:selected, QListView::item:selected, QTableView::item:selected {{ background: {t.accent_soft}; color: {t.accent_text}; }}
QTreeView::item:focus, QListView::item:focus, QTableView::item:focus {{ border: 1px solid {t.accent}; }}
QTableView::item {{ padding: {row}px; }}
QHeaderView::section {{ background: {t.alternate}; color: {t.muted}; border: none; border-bottom: 1px solid {t.border}; padding: {p + 1}px 8px; font-size: {type_scale.auxiliary}pt; font-weight: 400; }}
QTreeWidget#projectTree {{ border: none; background: transparent; }}
QTextBrowser#libraryDetail {{ border: none; border-left: 1px solid {t.border}; border-radius: 0; padding: 12px; }}
QAbstractScrollArea::corner {{ background: {t.surface}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: {t.background}; width: 10px; border: none; margin: 1px; }}
QScrollBar::handle:vertical {{ background: {t.scrollbar}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{ background: {t.muted}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical, QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}
QScrollBar:horizontal {{ height: 10px; background: {t.background}; margin: 1px; }}
QScrollBar::handle:horizontal {{ background: {t.scrollbar}; border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}
QSplitter::handle {{ background: {t.background}; }}
QSplitter::handle:hover {{ background: {t.border}; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}
QStatusBar {{ background: {t.surface}; border-top: 1px solid {t.border}; color: {t.muted}; }}
QStatusBar::item {{ border: none; }}
QProgressBar {{ min-height: 6px; border: none; border-radius: 3px; background: {t.raised}; text-align: center; color: {t.text}; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: 3px; }}
QCheckBox, QRadioButton {{ spacing: 7px; padding: 2px; border: 1px solid transparent; border-radius: 3px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; }}
QRadioButton::indicator {{ width: 16px; height: 16px; border: 1px solid {t.control_border}; border-radius: 8px; background: {t.surface}; }}
QRadioButton::indicator:checked {{ background: {t.accent}; border: 4px solid {t.surface}; }}
QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; margin: -5px 0; background: {t.accent}; border: 1px solid {t.accent}; border-radius: 7px; }}
QToolTip {{ color: {t.text}; background: {t.surface}; border: 1px solid {t.border}; padding: 7px; }}
"""


STYLE = stylesheet()


def apply_theme(app: QApplication, settings: AppearanceSettings | dict | None = None, **overrides) -> ThemeTokens:
    """Apply all widget roles; no animated transitions are introduced.

    ``matworkReducedMotion`` is available to optional future animation widgets.
    Existing code calling ``apply_theme(app)`` remains fully compatible.
    """
    preferences = AppearanceSettings.model_validate(settings or {})
    if overrides:
        preferences = preferences.updated(**overrides)
    t = theme_tokens(preferences.theme)
    if not getattr(app, '_workbench_style', None):
        from matwork.ui.chrome import WorkbenchStyle
        app._workbench_style = WorkbenchStyle()
        app.setStyle(app._workbench_style)
    font = QFont(font_family(), preferences.font_size)
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)
    palette = QPalette()
    colors = {
        QPalette.ColorRole.Window: t.background, QPalette.ColorRole.WindowText: t.text,
        QPalette.ColorRole.Base: t.surface, QPalette.ColorRole.AlternateBase: t.alternate,
        QPalette.ColorRole.Text: t.text, QPalette.ColorRole.PlaceholderText: t.muted,
        QPalette.ColorRole.Button: t.surface, QPalette.ColorRole.ButtonText: t.text,
        QPalette.ColorRole.ToolTipBase: t.surface, QPalette.ColorRole.ToolTipText: t.text,
        QPalette.ColorRole.Highlight: t.accent_soft, QPalette.ColorRole.HighlightedText: t.accent_text,
        QPalette.ColorRole.Link: t.accent, QPalette.ColorRole.LinkVisited: t.accent_hover,
        QPalette.ColorRole.Light: t.surface, QPalette.ColorRole.Midlight: t.raised,
        QPalette.ColorRole.Mid: t.border, QPalette.ColorRole.Dark: t.scrollbar,
        QPalette.ColorRole.Shadow: t.border, QPalette.ColorRole.BrightText: t.danger,
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(t.disabled_text))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor(t.disabled))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(t.border))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, QColor(t.disabled_text))
    app.setPalette(palette)
    app.setProperty("matworkTheme", preferences.theme)
    app.setProperty("matworkDensity", preferences.density)
    app.setProperty("matworkReducedMotion", preferences.reduced_motion)
    app.setProperty("matworkFontSize", preferences.font_size)
    app.setStyleSheet(stylesheet(preferences))
    return t
