"""Native, preview-first forms for the same finite operations used by AI."""
from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from matwork.ui.workflows import ReviewDialog

OPERATIONS = [
    ("创建晶体", "crystal"), ("自定义晶体 / 空间群", "definition"), ("切割晶体表面", "cleave"), ("建立超胞", "supercell"),
    ("替换元素 · 替位种子", "substitute"), ("删除原子 · 空位种子", "delete"),
    ("平移原子", "translate"), ("晶格应变", "strain"), ("调整表面真空", "vacuum"),
    ("固定 / 释放原子", "fix"), ("折回周期晶胞", "wrap"),
    ("添加原子 / 吸附物", "add_atom"), ("旋转原子", "rotate"),
    ("复制原子", "copy_atoms"), ("精确坐标", "set_position"), ("编辑晶胞", "set_cell"),
]
MATERIALS = {"Si": "diamond", "Ge": "diamond", "C": "diamond", "GaAs": "zincblende",
             "SiC": "zincblende", "AlAs": "zincblende", "InP": "zincblende",
             "GaN": "wurtzite", "AlN": "wurtzite"}
CRYSTAL_NAMES = {"diamond": "金刚石", "zincblende": "闪锌矿", "wurtzite": "纤锌矿"}


def _spin(value, low, high, *, decimals=None, suffix=""):
    field = QSpinBox() if decimals is None else QDoubleSpinBox()
    if decimals is not None:
        field.setDecimals(decimals)
        field.setSingleStep(.01)
    field.setRange(low, high)
    field.setValue(value)
    field.setSuffix(suffix)
    return field


def _vector(form, label, fields, axes="abc"):
    for axis, field in zip(axes, fields):
        form.addRow(f"{label} · {axis}", field)


class ModelingDialog(ReviewDialog):
    def __init__(self, window, operation="crystal"):
        super().__init__("结构工具", window)
        self.resize(1160, 790)
        source = getattr(window, "_structure", None)
        self.source = source.model_copy(deep=True) if source else None
        self.structure = None
        self._ready = False
        selected = getattr(window.viewer, "selected_ids", set())
        self.selected_indices = [i + 1 for i, site in enumerate(source.sites) if site.atom_id in selected] if source else []
        self._controls = []
        context = QLabel(f"源版本：{source.name} · {len(source.sites)}原子 · 所有修改另存为新版本" if source else "创建未优化的初始晶体，预览后加入项目。")
        context.setTextFormat(Qt.TextFormat.PlainText)
        context.setWordWrap(True)
        context.setProperty("role", "muted")
        self.body.addWidget(context)
        split = QSplitter()
        self.controls = QWidget()
        left = QVBoxLayout(self.controls)
        left.setContentsMargins(0, 0, 8, 0)
        self.operation = QComboBox()
        for label, key in OPERATIONS:
            if self.source or key in {"crystal", "definition"}:
                self.operation.addItem(label, key)
        left.addWidget(self.operation)
        self.pages = QStackedWidget()
        self.page_indices = {}
        for _, key in OPERATIONS:
            widget = QWidget()
            form = QFormLayout(widget)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setVerticalSpacing(12)
            self.page_indices[key] = self.pages.addWidget(widget)
            getattr(self, "_form_" + key)(form)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidget(self.pages)
        left.addWidget(self.scroll, 1)
        self.selection_panel = QWidget()
        selection_form = QFormLayout(self.selection_panel)
        self.selector = QComboBox()
        for label, key in ((f"当前选中 · {len(self.selected_indices)}个", "selected"), ("全部原子", "all"),
                           ("指定原子序号", "indices"), ("指定元素", "element"),
                           ("表面顶部原子平面", "top"), ("表面底部原子平面", "bottom")):
            self.selector.addItem(label, key)
        self.indices = QLineEdit()
        self.indices.setPlaceholderText("序号从1开始，例如1,3,5-8")
        self.element_selector = QLineEdit("Si")
        self.layer_selector = _spin(2, 1, 100)
        selection_form.addRow("作用于", self.selector)
        selection_form.addRow("原子序号", self.indices)
        selection_form.addRow("元素符号", self.element_selector)
        selection_form.addRow("原子平面数", self.layer_selector)
        selection_note = QLabel("按层选择适用于二维周期表面，沿表面法向分层，层间容差0.15Å。原子序号可在“视图→显示原子表”查看。")
        selection_note.setWordWrap(True)
        selection_note.setProperty("role", "muted")
        selection_form.addRow(selection_note)
        left.addWidget(self.selection_panel)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setMaximumHeight(170)
        self.notes.setPlainText("先填写参数，再生成三维预览。所有操作均在本机执行。\n替位、空位及切面结果仅为几何初态；需另行检查电荷、赝势、终止面并进行结构优化。")
        left.addWidget(self.notes)
        split.addWidget(self.controls)
        from matwork.ui.viewer import StructureViewer
        self.viewer = StructureViewer()
        self.viewer.set_appearance(window.appearance.viewer)
        if source:
            self.viewer.set_structure(source)
        split.addWidget(self.viewer)
        split.setSizes([420, 720])
        self.body.addWidget(split, 1)
        self.preview_button = QPushButton("生成预览")
        self.preview_button.clicked.connect(self.preview)
        self.footer.insertWidget(1, self.preview_button)
        self.apply_button = QPushButton("加入当前项目")
        self.apply_button.setProperty("primary", True)
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.accept)
        self.footer.insertWidget(2, self.apply_button)
        self.body.addLayout(self.footer)
        for control in self.controls.findChildren(QLineEdit):
            control.textChanged.connect(self._invalidate)
        self.basis_input.textChanged.connect(self._invalidate)
        for control in self.controls.findChildren(QComboBox):
            control.currentIndexChanged.connect(self._invalidate)
        for control in self.controls.findChildren(QSpinBox) + self.controls.findChildren(QDoubleSpinBox):
            control.valueChanged.connect(self._invalidate)
        for control in self.controls.findChildren(QCheckBox):
            control.toggled.connect(self._invalidate)
        self.operation.currentIndexChanged.connect(self._operation_changed)
        self.selector.currentIndexChanged.connect(self._selector_changed)
        self.operation.setCurrentIndex(max(0, self.operation.findData(operation)))
        self._operation_changed()
        self._selector_changed()
        self._ready = True

    def _note(self, form, text):
        note = QLabel(text)
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        form.addRow(note)

    def _form_crystal(self, form):
        self.material = QComboBox()
        for material, crystal in MATERIALS.items():
            self.material.addItem(f"{material} · {CRYSTAL_NAMES[crystal]}", material)
        self.lattice_a = _spin(5.43, 0, 15, decimals=5)
        self.lattice_c = _spin(0, 0, 30, decimals=5)
        self.internal_u = _spin(0, 0, .5, decimals=6)
        for field in (self.lattice_a, self.lattice_c, self.internal_u):
            field.setSpecialValueText("请填写")
        self.cubic = QCheckBox("常规立方晶胞")
        self.cubic.setChecked(True)
        self.crystal_repeat = [_spin(1, 1, 40) for _ in range(3)]
        for label, field in (("材料 / 晶型", self.material), ("a（Å）", self.lattice_a),
                             ("c（Å）· 纤锌矿", self.lattice_c), ("u · 纤锌矿", self.internal_u)):
            form.addRow(label, field)
        form.addRow(self.cubic)
        _vector(form, "重复次数", self.crystal_repeat)
        self._note(form, "Si的5.43Å仅是初始猜测。其他材料请使用有依据的晶格参数；纤锌矿还须填写c和内部坐标u。所有参数均可修改。")
        self.material.currentIndexChanged.connect(self._material_changed)
        self._material_changed()

    def _material_changed(self):
        material = self.material.currentData()
        hexagonal = MATERIALS[material] == "wurtzite"
        self.lattice_a.setValue(5.43 if material == "Si" else 0)
        self.lattice_c.setValue(0)
        self.internal_u.setValue(0)
        self.lattice_c.setEnabled(hexagonal)
        self.internal_u.setEnabled(hexagonal)
        self.cubic.setEnabled(not hexagonal)
        self.cubic.setChecked(not hexagonal)

    def _form_cleave(self, form):
        self.miller = [_spin(v, -3, 3) for v in (1, 1, 1)]
        _vector(form, "Miller指标", self.miller, "hkl")
        self.cleave_layers = _spin(6, 1, 40)
        self.cleave_vacuum = _spin(20, 2, 100, decimals=2)
        form.addRow("等价晶面层数", self.cleave_layers)
        form.addRow("总真空间隙（Å）", self.cleave_vacuum)
        self._note(form, "指标相对于输入晶胞，需使用常规晶胞。这里的层数是ASE等价层，并非实际原子平面数。真空表示上下周期镜像间的总间隙。切面未经重构、极性和终止面验证。")

    def _form_definition(self, form):
        self.crystal_name = QLineEdit("自定义晶体")
        self.spacegroup = _spin(1, 1, 230)
        self.spacegroup_setting = _spin(1, 1, 2)
        form.addRow("名称", self.crystal_name)
        form.addRow("空间群编号", self.spacegroup)
        form.addRow("空间群设置", self.spacegroup_setting)
        self.cell_parameters = [_spin(v, .001, 200 if i < 3 else 179.999, decimals=5)
                                for i, v in enumerate((5, 5, 5, 90, 90, 90))]
        for label, field in zip(("a（Å）", "b（Å）", "c（Å）", "α（°）", "β（°）", "γ（°）"), self.cell_parameters):
            form.addRow(label, field)
        self.basis_input = QPlainTextEdit("Si 0 0 0")
        self.basis_input.setPlaceholderText("每行：元素 分数坐标x y z")
        self.basis_input.setMaximumHeight(130)
        form.addRow("不等价原子", self.basis_input)


    def _form_supercell(self, form):
        self.repeat = [_spin(v, 1, 40) for v in (2, 2, 1)]
        _vector(form, "重复次数", self.repeat)
        self._note(form, "原子约束随复制保留。新复制原子获得独立ID，最多5000原子。")

    def _form_substitute(self, form):
        self.target_element = QLineEdit("P")
        form.addRow("替换为元素", self.target_element)
        self._note(form, "替位保留所选原子的坐标、稳定ID和约束。此操作不设置电荷态，也不推断缺陷稳定性。")

    def _form_delete(self, form):
        self._note(form, "从新版本中删除所选原子，可用于空位初态。原版本保留，可用Ctrl+Z撤销。不能删除所有原子。")

    def _form_translate(self, form):
        self.delta = [_spin(0, -100, 100, decimals=4) for _ in range(3)]
        _vector(form, "位移（Å）", self.delta, "xyz")
        self._note(form, "按笛卡尔坐标平移所选原子；晶胞保持原样。重叠几何会被检查。")

    def _form_strain(self, form):
        self.strain = [_spin(0, -20, 20, decimals=3, suffix="%") for _ in range(3)]
        _vector(form, "工程应变", self.strain)
        self._note(form, "分别缩放a、b、c晶格矢量，并保持原子的分数坐标。这里的轴是晶格矢量轴，不一定与笛卡尔xyz重合。")

    def _form_vacuum(self, form):
        self.vacuum_gap = _spin(20, 2, 100, decimals=2)
        form.addRow("总真空间隙（Å）", self.vacuum_gap)
        self._note(form, "适用于a、b周期、c非周期的表面。沿表面法向重新居中，不改变原子间距离。")

    def _form_fix(self, form):
        self.fixed = QCheckBox("固定所选原子（取消为释放）")
        self.fixed.setChecked(True)
        form.addRow(self.fixed)

    def _form_wrap(self, form):
        self._note(form, "仅沿已启用的周期方向，将原子折回晶胞。非周期表面法向不会被折回。")

    def _form_add_atom(self, form):
        self.add_element = QLineEdit("Al")
        form.addRow("元素", self.add_element)
        self.add_position = [_spin(0, -1000, 1000, decimals=5) for _ in range(3)]
        _vector(form, "位置（Å）", self.add_position, "xyz")

    def _form_rotate(self, form):
        self.rotation_axis = [_spin(v, -100, 100, decimals=4) for v in (0, 0, 1)]
        self.rotation_center = [_spin(0, -1000, 1000, decimals=5) for _ in range(3)]
        self.rotation_angle = _spin(90, -360, 360, decimals=3)
        form.addRow("角度（°）", self.rotation_angle)
        _vector(form, "旋转轴", self.rotation_axis, "xyz")
        _vector(form, "旋转中心（Å）", self.rotation_center, "xyz")

    def _form_copy_atoms(self, form):
        self.copy_delta = [_spin(v, -1000, 1000, decimals=5) for v in (0, 0, 3)]
        _vector(form, "位移（Å）", self.copy_delta, "xyz")

    def _form_set_position(self, form):
        self.position_index = _spin(1, 1, max(1, len(self.source.sites) if self.source else 1))
        form.addRow("原子序号", self.position_index)
        self.precise_position = [_spin(0, -1000, 1000, decimals=6) for _ in range(3)]
        _vector(form, "坐标（Å）", self.precise_position, "xyz")
        def load_position():
            if self.source:
                for field, value in zip(self.precise_position, self.source.sites[self.position_index.value() - 1].position):
                    field.setValue(value)
        self.position_index.valueChanged.connect(load_position)
        load_position()

    def _form_set_cell(self, form):
        cell = self.source.cell if self.source else ((5, 0, 0), (0, 5, 0), (0, 0, 5))
        self.cell_fields = []
        for name, row in zip("abc", cell):
            fields = [_spin(v, -1000, 1000, decimals=6) for v in row]
            self.cell_fields.append(fields)
            _vector(form, f"{name}矢量（Å）", fields, "xyz")
        self.cell_scale = QCheckBox("保持分数坐标")
        self.cell_scale.setChecked(True)
        form.addRow(self.cell_scale)

    def _operation_changed(self):
        op = self.operation.currentData()
        self.pages.setCurrentIndex(self.page_indices[op])
        self.selection_panel.setVisible(op in {"substitute", "delete", "translate", "fix", "rotate", "copy_atoms"})
        if hasattr(self, "apply_button"):
            self.apply_button.setText("加入当前项目" if op in {"crystal", "definition"} else "保存为新版本")

    def _selector_changed(self):
        mode = self.selector.currentData()
        self.indices.setEnabled(mode == "indices")
        self.element_selector.setEnabled(mode == "element")
        self.layer_selector.setEnabled(mode in {"top", "bottom"})

    def _invalidate(self, *_):
        if self._ready:
            self.apply_button.setEnabled(False)
            self.status.setText("参数已修改，请重新生成预览。已有预览保留供对照。")

    def _selection(self):
        mode = self.selector.currentData()
        if mode == "selected":
            if not self.selected_indices:
                raise ValueError("没有选中原子。请选择指定序号、元素或平面，或返回三维视图选择原子。")
            return {"mode": "indices", "indices": self.selected_indices}
        if mode == "indices":
            values = []
            for token in re.split(r"[,，\s]+", self.indices.text().strip()):
                if re.fullmatch(r"[1-9]\d*", token):
                    values.append(int(token))
                elif re.fullmatch(r"[1-9]\d*-[1-9]\d*", token):
                    start, end = map(int, token.split("-"))
                    if end < start or end - start > 5000:
                        raise ValueError("原子序号范围无效或过大。")
                    values.extend(range(start, end + 1))
                else:
                    raise ValueError("请输入从1开始的序号，例如1,3,5-8。")
            return {"mode": "indices", "indices": sorted(set(values))}
        if mode == "element":
            return {"mode": mode, "element": self.element_selector.text().strip()}
        if mode in {"top", "bottom"}:
            return {"mode": mode, "layers": self.layer_selector.value()}
        return {"mode": "all"}

    def plan(self):
        from matwork.science.modeling import StructurePlan
        key = self.operation.currentData()
        if key == "definition":
            basis = []
            for line in self.basis_input.toPlainText().splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 4:
                    raise ValueError("每行须为：元素 分数坐标x y z")
                basis.append({"element": parts[0], "fractional": [float(v) for v in parts[1:]]})
            return StructurePlan.model_validate({"source": "definition", "definition": {
                "name": self.crystal_name.text(), "spacegroup": self.spacegroup.value(),
                "setting": self.spacegroup_setting.value(),
                "cell_parameters": [v.value() for v in self.cell_parameters], "basis": basis}})
        if key == "crystal":
            material = self.material.currentData()
            recipe = {"kind": "bulk", "material": material, "crystal": MATERIALS[material],
                      "a_angstrom": self.lattice_a.value(), "cubic": self.cubic.isChecked(),
                      "repeat": [field.value() for field in self.crystal_repeat]}
            if MATERIALS[material] == "wurtzite":
                recipe.update(c_angstrom=self.lattice_c.value(), u=self.internal_u.value())
            return StructurePlan.model_validate({"source": "recipe", "recipe": recipe, "operations": []})
        operation = {"op": key}
        if key in {"substitute", "delete", "translate", "fix", "rotate", "copy_atoms"}:
            operation["selection"] = self._selection()
        if key == "cleave":
            operation.update(miller=[v.value() for v in self.miller], layers=self.cleave_layers.value(),
                             vacuum_gap_angstrom=self.cleave_vacuum.value())
        elif key == "supercell":
            operation["repeat"] = [v.value() for v in self.repeat]
        elif key == "substitute":
            operation["element"] = self.target_element.text().strip()
        elif key == "translate":
            operation["delta_angstrom"] = [v.value() for v in self.delta]
        elif key == "strain":
            operation["percent"] = [v.value() for v in self.strain]
        elif key == "vacuum":
            operation["gap_angstrom"] = self.vacuum_gap.value()
        elif key == "fix":
            operation["fixed"] = self.fixed.isChecked()
        elif key == "add_atom":
            operation.update(element=self.add_element.text().strip(), position_angstrom=[v.value() for v in self.add_position])
        elif key == "rotate":
            operation.update(axis=[v.value() for v in self.rotation_axis], angle_degrees=self.rotation_angle.value(),
                             center_angstrom=[v.value() for v in self.rotation_center])
        elif key == "copy_atoms":
            operation["delta_angstrom"] = [v.value() for v in self.copy_delta]
        elif key == "set_position":
            operation.update(index=self.position_index.value(), position_angstrom=[v.value() for v in self.precise_position])
        elif key == "set_cell":
            operation.update(cell_angstrom=[[v.value() for v in row] for row in self.cell_fields], scale_atoms=self.cell_scale.isChecked())
        return StructurePlan.model_validate({"source": "current", "operations": [operation]})

    def preview(self):
        from matwork.science.modeling import describe_plan, execute_plan
        try:
            plan = self.plan()
        except (ValueError, TypeError) as error:
            self.apply_button.setEnabled(False)
            self.status.setText("请检查参数：" + str(error))
            return
        def work(event):
            return execute_plan(plan, current=self.source)
        def loaded(structure):
            self.structure = structure
            self.viewer.set_structure(structure)
            self.notes.setPlainText("\n".join(describe_plan(plan)) +
                                   f"\n\n结果：{len(structure.sites)}原子；固定{sum(all(s.fixed) for s in structure.sites)}个。\n几何构建完成，尚未进行能量优化。")
            for step in structure.metadata.get("modeling_steps", []):
                self.notes.appendPlainText(f"影响{step['affected_atoms']}个原子；原子总数{step['before_atoms']}→{step['after_atoms']}")
            for check in structure.metadata.get("geometry_checks", []):
                if check["level"] == "warning":
                    self.notes.appendPlainText(check["message"])
            self.status.setText("预览已更新。确认后保存，原版本保留。")
            self.apply_button.setEnabled(True)
        self.start_job(work, loaded, "构建并检查几何", (self.controls, self.preview_button, self.apply_button))

    def done(self, result):
        embedded = getattr(self, "_embedded", False)
        super().done(result)
        if not embedded:
            self.viewer.close()
