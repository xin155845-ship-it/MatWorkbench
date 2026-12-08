"""Editable, explicitly confirmed parameters for underspecified build requests."""
from __future__ import annotations

import math
import re

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

GAAS_LATTICE = 5.65325
GAAS_REFERENCE = "https://www.ioffe.ru/SVA/NSM/Semicond/GaAs/basic.html"
CRYSTALS = {"diamond": "金刚石", "zincblende": "闪锌矿", "wurtzite": "纤锌矿"}
LABELS = {"a_angstrom": "晶格常数a（Å）", "c_angstrom": "晶格常数c（Å）", "u": "内部坐标u",
          "miller": "表面Miller指数", "layers": "等价晶面层数", "vacuum_gap_angstrom": "总真空间隙（Å）"}


class BuildGuidancePanel(QWidget):
    changed = Signal()

    def __init__(self, guidance, parent=None):
        super().__init__(parent)
        self.guidance = guidance
        self.fields = {}
        self.presets = {}
        layout = QVBoxLayout(self)
        title = QLabel("补齐参数，再生成结构")
        title.setProperty("role", "heading")
        layout.addWidget(title)
        kind = "表面" if guidance.is_surface else "体相"
        label = "3C-SiC" if guidance.material == "SiC" else guidance.material
        summary = QLabel(f"已识别：{label} · {CRYSTALS[guidance.crystal]}{kind}\n重复：{'×'.join(map(str, guidance.repeat))}")
        summary.setWordWrap(True)
        layout.addWidget(summary)
        note = QLabel("核对初值后，点击上方“确认参数并生成”。不会自动启动计算。")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        layout.addWidget(note)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(6)
        for name in guidance.missing_fields:
            if name == "miller":
                choices = QComboBox()
                choices.setEditable(True)
                choices.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
                choices.addItems(["0,0,1", "1,1,0", "1,1,1", "1,0,0"])
                choices.setAccessibleName("常用Miller指数或自定义")
                choices.setToolTip("选择常用晶面，或输入自定义的三个整数；预选不是收敛建议。")
                self.presets[name] = choices
                field = choices.lineEdit()
                field.setPlaceholderText("例如0,0,1或1,1,0")
                field.textChanged.connect(self.changed)
            elif name == "layers":
                field = QSpinBox()
                field.setRange(1, 40)
                field.setValue(6)
                field.valueChanged.connect(self.changed)
            else:
                field = QDoubleSpinBox()
                field.setDecimals(6 if name == "u" else 2 if name == "vacuum_gap_angstrom" else 5)
                field.setRange(0, {"a_angstrom": 15, "c_angstrom": 30, "u": .5,
                                   "vacuum_gap_angstrom": 100}[name])
                field.setSpecialValueText("请填写")
                field.setSingleStep(.001 if name == "u" else .01)
                value = 20 if name == "vacuum_gap_angstrom" else 0
                if name == "a_angstrom" and guidance.material == "GaAs":
                    value = GAAS_LATTICE
                field.setValue(value)
                field.valueChanged.connect(self.changed)
            field.setAccessibleName(LABELS[name])
            if isinstance(field, QAbstractSpinBox):
                # NoButtons collapses the embedded editor to 1px with the
                # Windows Qt stylesheet in this form. Keep the supported
                # button layout and use explicit +/- symbols instead of tiny
                # native arrows; values, validation and theme colors stay native.
                field.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
                field.setToolTip("直接输入数值，或使用加减按钮、键盘↑/↓调整。")
            self.fields[name] = field
            if name == "miller":
                form.addRow(LABELS[name], choices)
            elif name in {"layers", "vacuum_gap_angstrom"}:
                row = QHBoxLayout()
                row.addWidget(field, 1)
                choices = QComboBox()
                choices.addItem("常用值…", None)
                choices.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                choices.setMinimumContentsLength(4)
                options = (4, 6, 8, 12) if name == "layers" else (15, 20, 25, 30)
                for value in options:
                    choices.addItem(str(value) + ("等价层" if name == "layers" else "Å总真空"), value)
                choices.setAccessibleName(LABELS[name] + "常用选项")
                choices.setToolTip("可选初值；不代表已经通过收敛测试。")
                choices.currentIndexChanged.connect(lambda index, combo=choices, target=field: self._use_preset(combo, target, index))
                self.presets[name] = choices
                row.addWidget(choices)
                form.addRow(LABELS[name], row)
            else:
                form.addRow(LABELS[name], field)
        layout.addLayout(form)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        self.estimate.setProperty("role", "muted")
        layout.addWidget(self.estimate)
        self.changed.connect(self._update_estimate)
        self._update_estimate()
        if guidance.material == "GaAs" and "a_angstrom" in self.fields:
            reference = QLabel(f"a的初值5.65325Å来自<a href='{GAAS_REFERENCE}'>Ioffe数据库</a>（300K）。用于初始结构，不代表当前DFT方法的平衡晶格。")
            reference.setWordWrap(True)
            reference.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
            reference.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
            layout.addWidget(reference)
        if guidance.is_surface:
            boundary = QLabel("未指定时，预选(001)、6个等价层和20Å总真空，均为可修改的软件初值。等价层不等于原子平面；终止、极性、重构和尺寸收敛需另行核验。")
            boundary.setWordWrap(True)
            boundary.setProperty("role", "muted")
            layout.addWidget(boundary)
        if guidance.values:
            explicit = QLabel("原句已指定的参数保持不变：\n" + "\n".join(f"{LABELS[k]}：{v}" for k, v in guidance.values.items()))
            explicit.setWordWrap(True)
            explicit.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(explicit)
        layout.addStretch()

    @staticmethod
    def _use_preset(combo, field, index):
        value = combo.itemData(index)
        if value is not None:
            field.setValue(value)
            combo.setCurrentIndex(0)

    def _update_estimate(self):
        base = 4 if self.guidance.crystal == "wurtzite" else 2 if self.guidance.primitive else 8
        layers = (self.fields["layers"].value() if "layers" in self.fields else self.guidance.values.get("layers", 1))
        count = base * math.prod(self.guidance.repeat) * (layers if self.guidance.is_surface else 1)
        self.estimate.setText(f"预计{count}个原子 · 预览上限5000。规模会影响后续计算耗时。")

    def values(self):
        values = {}
        for name, field in self.fields.items():
            if name == "miller":
                text = field.text().strip().strip("()（）")
                parts = re.split(r"[,，\s]+", text)
                if len(parts) != 3 or not all(re.fullmatch(r"[+-]?\d+", p) for p in parts):
                    raise ValueError("Miller指数请填三个整数，例如0,0,1。")
                values[name] = [int(p) for p in parts]
            else:
                values[name] = field.value()
        return values

    def signature(self):
        return tuple((name, field.text() if isinstance(field, QLineEdit) else field.value())
                     for name, field in self.fields.items())

    def sources(self, values):
        sources = []
        for name, value in values.items():
            source = {"field": name, "value": value, "origin": "用户确认的建模参数"}
            if name == "a_angstrom" and self.guidance.material == "GaAs" and math.isclose(value, GAAS_LATTICE, abs_tol=1e-9):
                source.update(origin="Ioffe NSM · 300K参考晶格常数", url=GAAS_REFERENCE,
                              notice="仅作为未优化初态，不是当前计算方法的平衡晶格")
            sources.append(source)
        return sources
