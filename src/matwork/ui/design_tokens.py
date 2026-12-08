"""Shared typography and geometry for the native scientific workspace.

Points describe type; all dimensions are Qt logical pixels. No database,
scientific settings or application state is read by these helpers.
"""
from __future__ import annotations

from dataclasses import dataclass

UI_FAMILIES = ("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "Noto Sans CJK SC", "Arial")
LATIN_FAMILIES = ("Segoe UI", "Arial", "DejaVu Sans")
CODE_FAMILIES = ("Cascadia Code", "Consolas", "Courier New", "DejaVu Sans Mono")
SPACING = (4, 8, 12, 16, 24)
SIDEBAR_WIDTH = 224
SIDEBAR_RAIL_WIDTH = 60


@dataclass(frozen=True)
class Typography:
    body: float
    auxiliary: float
    heading: float
    title: float
    code: float


def typography(font_size: float = 11) -> Typography:
    return Typography(font_size, max(9.5, font_size - 1), font_size + 2,
                      font_size + 3, max(9.5, font_size - .5))


def font_family(*, code: bool = False, latin: bool = False) -> str:
    """Select one installed family instead of asking QSS to parse fallbacks.

    Pure stylesheet generation also works before QApplication exists; actual
    theme application resolves the installed fonts once Qt is available.
    """
    from PySide6.QtGui import QFontDatabase
    from PySide6.QtWidgets import QApplication

    candidates = CODE_FAMILIES if code else LATIN_FAMILIES if latin else UI_FAMILIES
    if QApplication.instance() is not None:
        installed = set(QFontDatabase.families())
        for family in candidates:
            if family in installed:
                return family
        role = QFontDatabase.SystemFont.FixedFont if code else QFontDatabase.SystemFont.GeneralFont
        return QFontDatabase.systemFont(role).family()
    return candidates[0]
