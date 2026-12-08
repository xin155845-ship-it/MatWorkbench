"""Validated, per-workspace appearance preferences, separate from scientific data.

Loading this module does not import Qt or VTK. It can therefore be used by
settings validation, the command-line application and portable backups alike.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

REPRESENTATIONS = {
    "ball_and_stick": "球棍模型",
    "space_filling": "空间填充",
    "sticks": "棒状模型",
    "wireframe": "线框模型",
}
COLOR_SCHEMES = {"studio": "工作台元素配色", "element": "Jmol元素配色", "monochrome": "统一颜色"}
QUALITY_PRESETS = {"scientific": "科研清晰", "presentation": "精细展示", "performance": "大体系流畅"}
THEMES = {"light": "浅色", "dark": "深色", "minimal": "极简"}
DENSITIES = {"comfortable": "舒适", "compact": "紧凑"}


class _Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    def updated(self, **changes):
        """Unlike model_copy(update=...), validate every edited value."""
        return type(self).model_validate({**self.model_dump(), **changes})


class ViewerAppearance(_Preferences):
    quality_preset: Literal["scientific", "presentation", "performance"] = "scientific"
    representation: Literal["ball_and_stick", "space_filling", "sticks", "wireframe"] = "ball_and_stick"
    color_scheme: Literal["studio", "element", "monochrome"] = "studio"
    atom_color: str = "#50c9bd"
    atom_scale: float = Field(default=1.0, ge=0.35, le=2.0, allow_inf_nan=False)
    bond_radius: float = Field(default=0.11, ge=0.02, le=0.35, allow_inf_nan=False)
    background_mode: Literal["solid", "gradient"] = "solid"
    background_color: str = "#ffffff"
    background_color2: str = "#ffffff"
    show_cell: bool = True
    show_bonds: bool = True
    show_periodic_bonds: bool = True
    show_axes: bool = True
    show_labels: bool = False
    parallel_projection: bool = True

    @field_validator("atom_color", "background_color", "background_color2")
    @classmethod
    def valid_hex_color(cls, value: str) -> str:
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            raise ValueError("颜色必须为#RRGGBB格式")
        return value.lower()


class AppearanceSettings(_Preferences):
    schema_version: Literal[1] = 1
    theme: Literal["light", "dark", "minimal"] = "light"
    font_size: int = Field(default=11, ge=9, le=15)
    density: Literal["comfortable", "compact"] = "comfortable"
    reduced_motion: bool = False
    viewer: ViewerAppearance = Field(default_factory=ViewerAppearance)


def appearance_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "appearance.json"


def load_appearance_with_status(data_dir: str | Path) -> tuple[AppearanceSettings, str | None]:
    """Return recoverable diagnostics without overwriting an unreadable file."""
    path = appearance_path(data_dir)
    try:
        if not path.exists():
            return AppearanceSettings(), None
        if path.stat().st_size > 64 * 1024:
            raise ValueError("外观配置超过64KiB限制")
        return AppearanceSettings.model_validate_json(path.read_text(encoding="utf-8-sig")), None
    except (OSError, ValueError) as error:
        return AppearanceSettings(), f"外观设置未能读取，暂用默认外观；原文件已保留：{error}"


def load_appearance(data_dir: str | Path) -> AppearanceSettings:
    return load_appearance_with_status(data_dir)[0]


def save_appearance(data_dir: str | Path, settings: AppearanceSettings | dict) -> Path:
    """Write only validated preferences, replacing the file atomically."""
    preferences = AppearanceSettings.model_validate(settings)
    path = appearance_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=".appearance-", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(preferences.model_dump(mode="json"), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return path
