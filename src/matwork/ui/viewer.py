"""GPU-instanced atomic models, stable selection and explicit display semantics.

Display preferences never modify positions, cell vectors, constraints or bonds in
the scientific structure. Neighbour sticks are a distance-based illustration,
not a calculated bond order or an electronic-density isosurface.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import vtkmodules.vtkInteractionStyle  # noqa: F401
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonCore import vtkPoints, vtkStringArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkTubeFilter
from vtkmodules.vtkFiltersSources import vtkCubeSource, vtkSphereSource
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkIOImage import vtkPNGWriter
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkActor2D,
    vtkGlyph3DMapper,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkWindowToImageFilter,
)
from vtkmodules.vtkRenderingLabel import vtkLabeledDataMapper

from matwork.models import Structure
from matwork.ui.appearance import COLOR_SCHEMES, QUALITY_PRESETS, REPRESENTATIONS, ViewerAppearance
from matwork.ui.design_tokens import typography

COLORS = {
    "Si": (0.28, 0.80, 0.75), "C": (0.43, 0.50, 0.60), "O": (0.98, 0.36, 0.38),
    "H": (0.92, 0.96, 1.0), "N": (0.35, 0.58, 0.98), "Ga": (0.71, 0.53, 0.94),
    "Al": (0.75, 0.80, 0.88), "As": (0.96, 0.66, 0.34), "Ge": (0.55, 0.72, 0.96),
}

REPRESENTATION_HELP = {
    "ball_and_stick": "按共价半径缩小绘制原子，圆柱表示共价半径阈值内的近邻。",
    "space_filling": "按ASE范德华半径绘制示意球，缺失时用1.5倍共价半径；不是电子密度或定量分子表面。",
    "sticks": "小原子结点与等半径圆柱突出近邻连接，适合查看晶格网络。",
    "wireframe": "以稀疏原子轮廓和细线绘制近邻，适合观察内部结构。",
}

QUALITY_HELP = {
    "scientific": "柔和高光与平滑球面，保留元素颜色，适合日常观察。",
    "presentation": "提高球面和连接杆精度，增加轻度环境遮蔽；大体系自动降低细节。",
    "performance": "降低几何细节，关闭环境遮蔽，优先保证大体系交互。",
}

# (sphere longitude, latitude, tube sides, specular strength, exponent).
# Resolution changes only the tessellation: atom radii and connectivity are untouched.
_QUALITY_GEOMETRY = {
    "scientific": (36, 28, 16, 0.16, 22),
    "presentation": (48, 40, 24, 0.21, 28),
    "performance": (16, 12, 8, 0.08, 16),
}


def _rgb(value: str) -> tuple[float, float, float]:
    return tuple(int(value[i:i + 2], 16) / 255 for i in (1, 3, 5))


def atom_display_radii(symbols: list[str], settings: ViewerAppearance) -> np.ndarray:
    """Schematic radii in Å, independent of structure and force-field data."""
    from ase.data import atomic_numbers, covalent_radii, vdw_radii

    numbers = np.asarray([atomic_numbers[symbol] for symbol in symbols], dtype=int)
    covalent = np.asarray(covalent_radii[numbers], dtype=float)
    covalent = np.where(np.isfinite(covalent) & (covalent > 0), covalent, 1.0)
    if settings.representation == "space_filling":
        vdw = np.asarray(vdw_radii[numbers], dtype=float)
        radii = np.where(np.isfinite(vdw) & (vdw > 0), vdw, covalent * 1.5)
    elif settings.representation == "sticks":
        radii = np.full(len(symbols), settings.bond_radius * 1.16)
    elif settings.representation == "wireframe":
        radii = np.maximum(0.16, covalent * 0.30)
    else:
        radii = np.maximum(0.22, covalent * 0.45)
    return radii * settings.atom_scale


def atom_display_colors(symbols: list[str], settings: ViewerAppearance) -> np.ndarray:
    from ase.data import atomic_numbers
    from ase.data.colors import jmol_colors

    if settings.color_scheme == "monochrome":
        colors = [_rgb(settings.atom_color)] * len(symbols)
    else:
        colors = [COLORS.get(symbol, jmol_colors[atomic_numbers[symbol]])
                  if settings.color_scheme == "studio" else jmol_colors[atomic_numbers[symbol]] for symbol in symbols]
    return np.rint(np.clip(np.asarray(colors, dtype=float).reshape(-1, 3), 0, 1) * 255).astype(np.uint8)


class DisplaySettingsDialog(QDialog):
    """A reversible live preview. Only acceptance persists through the viewer."""
    previewChanged = Signal(dict)

    def __init__(self, settings: ViewerAppearance, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("模型显示与背景")
        self.setMinimumWidth(440)
        self._settings = settings.model_copy(deep=True)
        self._colors = {name: getattr(settings, name) for name in ("atom_color", "background_color", "background_color2")}
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        model = QWidget()
        form = QFormLayout(model)
        form.setContentsMargins(18, 18, 18, 18)
        form.setVerticalSpacing(12)
        self.quality = QComboBox()
        self.quality.setAccessibleName("结构显示质量预设")
        for key, label in QUALITY_PRESETS.items():
            self.quality.addItem(label, key)
            self.quality.setItemData(self.quality.count() - 1, QUALITY_HELP[key], Qt.ItemDataRole.ToolTipRole)
        self.quality.setCurrentIndex(self.quality.findData(settings.quality_preset))
        form.addRow("显示预设", self.quality)
        self.representation = QComboBox()
        for key, label in REPRESENTATIONS.items():
            self.representation.addItem(label, key)
            self.representation.setItemData(self.representation.count() - 1, REPRESENTATION_HELP[key], Qt.ItemDataRole.ToolTipRole)
        self.representation.setCurrentIndex(self.representation.findData(settings.representation))
        form.addRow("显示方式", self.representation)
        self.scheme = QComboBox()
        for key, label in COLOR_SCHEMES.items():
            self.scheme.addItem(label, key)
        self.scheme.setCurrentIndex(self.scheme.findData(settings.color_scheme))
        form.addRow("原子颜色", self.scheme)
        self.atom_color_button = self._color_button("atom_color", "选择统一颜色")
        form.addRow("统一颜色", self.atom_color_button)
        self.atom_scale = QDoubleSpinBox()
        self.atom_scale.setRange(0.35, 2.0)
        self.atom_scale.setSingleStep(0.05)
        self.atom_scale.setValue(settings.atom_scale)
        self.atom_scale.setSuffix("×")
        form.addRow("原子显示半径", self.atom_scale)
        self.bond_radius = QDoubleSpinBox()
        self.bond_radius.setRange(0.02, 0.35)
        self.bond_radius.setSingleStep(0.01)
        self.bond_radius.setDecimals(2)
        self.bond_radius.setValue(settings.bond_radius)
        self.bond_radius.setSuffix("Å")
        form.addRow("圆柱显示半径", self.bond_radius)
        self.periodic = QComboBox()
        self.periodic.addItem("含周期连接", True)
        self.periodic.addItem("仅当前晶胞", False)
        self.periodic.setCurrentIndex(self.periodic.findData(settings.show_periodic_bonds))
        self.periodic.setToolTip("控制跨晶胞的近邻连接示意；不创建镜像原子，不修改周期边界或计算数据。")
        form.addRow("近邻范围", self.periodic)
        self.checks = {}
        for name, label in (("show_cell", "晶胞边界"), ("show_bonds", "近邻连接"), ("show_axes", "坐标方向"),
                            ("show_labels", "元素与序号标签"), ("parallel_projection", "正交投影")):
            field = QCheckBox(label)
            field.setChecked(getattr(settings, name))
            self.checks[name] = field
            form.addRow("", field)
            field.toggled.connect(self._preview)
        self.model_hint = QLabel()
        self.model_hint.setProperty("role", "muted")
        self.model_hint.setWordWrap(True)
        form.addRow(self.model_hint)
        tabs.addTab(model, "模型")
        background = QWidget()
        bg_form = QFormLayout(background)
        bg_form.setContentsMargins(18, 18, 18, 18)
        bg_form.setVerticalSpacing(14)
        self.background_mode = QComboBox()
        self.background_mode.addItem("纯色", "solid")
        self.background_mode.addItem("柔和渐变", "gradient")
        self.background_mode.setCurrentIndex(self.background_mode.findData(settings.background_mode))
        bg_form.addRow("背景类型", self.background_mode)
        bg_form.addRow("底部／纯色", self._color_button("background_color", "选择背景颜色"))
        self.background2_button = self._color_button("background_color2", "选择顶部颜色")
        bg_form.addRow("顶部", self.background2_button)
        note = QLabel("背景仅影响显示。晶胞线和标签会根据背景自动调整配色。")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        bg_form.addRow(note)
        tabs.addTab(background, "背景")
        layout.addWidget(tabs)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
                                  | QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("应用显示")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).setText("恢复显示默认值")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self._restore_defaults)
        layout.addWidget(buttons)
        for combo in (self.quality, self.representation, self.scheme, self.background_mode, self.periodic):
            combo.currentIndexChanged.connect(self._preview)
        self.atom_scale.valueChanged.connect(self._preview)
        self.bond_radius.valueChanged.connect(self._preview)
        self._preview()

    def _color_button(self, name: str, title: str) -> QPushButton:
        button = QPushButton(self._colors[name].upper())
        button.setAccessibleName(title)
        self._style_color_button(button, self._colors[name])

        def choose():
            color = QColorDialog.getColor(QColor(self._colors[name]), self, title,
                                          QColorDialog.ColorDialogOption.DontUseNativeDialog)
            if color.isValid():
                self._colors[name] = color.name()
                self._style_color_button(button, color.name())
                self._preview()

        button.clicked.connect(choose)
        setattr(self, f"{name}_swatch", button)
        return button

    @staticmethod
    def _style_color_button(button: QPushButton, color: str):
        r, g, b = _rgb(color)
        foreground = "#162638" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else "#ffffff"
        button.setText(color.upper())
        button.setStyleSheet(f"QPushButton {{ background: {color}; color: {foreground}; border: 1px solid #8396aa; }}")

    def value(self) -> ViewerAppearance:
        return ViewerAppearance(quality_preset=self.quality.currentData(),
                                show_periodic_bonds=self.periodic.currentData(),
                                representation=self.representation.currentData(), color_scheme=self.scheme.currentData(),
                                atom_scale=self.atom_scale.value(), bond_radius=self.bond_radius.value(),
                                background_mode=self.background_mode.currentData(), **self._colors,
                                **{name: field.isChecked() for name, field in self.checks.items()})

    def _preview(self, *_):
        self.atom_color_button.setEnabled(self.scheme.currentData() == "monochrome")
        self.background2_button.setEnabled(self.background_mode.currentData() == "gradient")
        self.model_hint.setText(QUALITY_HELP[self.quality.currentData()] + " "
                               + REPRESENTATION_HELP[self.representation.currentData()]
                               + " 近邻按距离判断，不表示键级；标签最多显示200个原子。")
        self.previewChanged.emit(self.value().model_dump(mode="json"))

    def _restore_defaults(self):
        defaults = ViewerAppearance()
        for combo, value in ((self.quality, defaults.quality_preset),
                             (self.representation, defaults.representation), (self.scheme, defaults.color_scheme),
                             (self.background_mode, defaults.background_mode), (self.periodic, defaults.show_periodic_bonds)):
            combo.setCurrentIndex(combo.findData(value))
        self.atom_scale.setValue(defaults.atom_scale)
        self.bond_radius.setValue(defaults.bond_radius)
        for name, field in self.checks.items():
            field.setChecked(getattr(defaults, name))
        for name in self._colors:
            self._colors[name] = getattr(defaults, name)
            self._style_color_button(getattr(self, f"{name}_swatch"), self._colors[name])
        self._preview()


class _StructureCanvas(QVTKRenderWindowInteractor):
    """Do not let an empty or hidden native child paint over Qt controls.

    QVTK's paintEvent invokes the interactor directly, independently of the
    viewer's coalesced render queue. Keep that path disabled until the visible
    canvas has been bound to its final native window and initialized.
    """

    becameVisible = Signal()

    def __init__(self, parent):
        self.render_ready = False
        # Keep the native ancestor chain: scrolling and MDI need its clipping
        # and stacking. Only prevent unrelated sibling controls from becoming
        # HWNDs, which adds synchronous Windows work to every resize.
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontCreateNativeWidgetSiblings)
        super().__init__(parent)
        self._paint_timer = QTimer(self)
        self._paint_timer.setSingleShot(True)
        self._paint_timer.setInterval(16)
        self._paint_timer.timeout.connect(self._paint_frame)

    def paintEvent(self, event):
        # Native resizing can request several paints in one layout step. Merge
        # them into one frame without restarting the deadline during a drag.
        # Direct VTK interaction and scientific image export remain immediate.
        if self.render_ready and not self._paint_timer.isActive():
            self._paint_timer.start()

    def _paint_frame(self):
        if self.render_ready and self.isVisible():
            self.GetRenderWindow().GetInteractor().Render()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.becameVisible.emit)

    def hideEvent(self, event):
        self._paint_timer.stop()
        self.render_ready = False
        self.GetRenderWindow().GetInteractor().EnableRenderOff()
        super().hideEvent(event)


class StructureViewer(QWidget):
    selectionChanged = Signal(list)
    message = Signal(str)
    appearanceChanged = Signal(dict)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.structure: Structure | None = None
        self.selected_ids: set[str] = set()
        self.appearance = ViewerAppearance()
        self._actors = []
        self._selection_actor = None
        self._atom_actor = None
        self._constraint_actor = None
        self._label_mapper = None
        self._positions = np.empty((0, 3))
        self._radii = np.empty(0)
        self._initialized = False
        self._closed = False
        self._compact = False
        self._press_position = (0, 0)
        self._render_pending = False
        self._bond_geometry = None
        self._bond_note = ""
        self._base_footer_text = ""
        self._scene_dirty = False
        self._camera_fit_pending = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = QWidget()
        bar.setObjectName("structureViewToolbar")
        tools = QHBoxLayout(bar)
        tools.setContentsMargins(8, 4, 8, 4)
        tools.setSpacing(4)
        self.title = QLabel("三维结构")
        self.title.setProperty("role", "heading")
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.title.setMinimumWidth(60)
        tools.addWidget(self.title, 1)
        self.representation_combo = QComboBox()
        self.representation_combo.setAccessibleName("原子模型显示方式")
        self.representation_combo.setMaximumWidth(132)
        self.representation_combo.setToolTip("仅更改显示，不修改结构或计算参数")
        for key, label in REPRESENTATIONS.items():
            self.representation_combo.addItem(label, key)
            self.representation_combo.setItemData(self.representation_combo.count() - 1, REPRESENTATION_HELP[key], Qt.ItemDataRole.ToolTipRole)
        self.representation_combo.currentIndexChanged.connect(self._representation_changed)
        tools.addWidget(self.representation_combo)
        tools.addStretch(1)
        fit = QToolButton()
        self._fit_button = fit
        fit.setText("适应原子")
        fit.setToolTip("适应原子范围，恢复默认观察方向；忽略晶胞真空")
        fit.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        fit_menu = QMenu(fit)
        fit_menu.addAction("适应原子", self.reset_camera)
        fit_menu.addAction("适应完整晶胞", self.fit_cell)
        fit.setMenu(fit_menu)
        fit.clicked.connect(self.reset_camera)
        tools.addWidget(fit)
        view_button = QToolButton()
        self._view_button = view_button
        view_button.setText("视角")
        view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        view_menu = QMenu(view_button)
        view_menu.setTitle("观察方向")
        for label, axis in (("沿X轴观察", 0), ("沿Y轴观察", 1), ("沿Z轴观察（顶视）", 2)):
            action = view_menu.addAction(label)
            action.triggered.connect(lambda _checked=False, direction=axis: self.view_axis(direction))
        view_button.setMenu(view_menu)
        tools.addWidget(view_button)
        self.cell_button = self._legacy_toggle("晶胞", True, self._display_changed, bar)
        self.bonds_button = self._legacy_toggle("近邻连接", True, self._display_changed, bar)
        self.projection_button = self._legacy_toggle("正交", True, self._set_projection, bar)
        display = QToolButton()
        display.setText("显示")
        display.setAccessibleName("显示选项与背景设置")
        display.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.display_menu = QMenu(display)
        quality_menu = self.display_menu.addMenu("显示预设")
        quality_group = QActionGroup(quality_menu)
        quality_group.setExclusive(True)
        self._quality_actions = {}
        for key, label in QUALITY_PRESETS.items():
            action = quality_menu.addAction(label)
            action.setCheckable(True)
            action.setToolTip(QUALITY_HELP[key])
            quality_group.addAction(action)
            action.triggered.connect(lambda _checked, value=key: self.set_appearance(
                self.appearance.updated(quality_preset=value), emit=True))
            self._quality_actions[key] = action
        periodic_menu = self.display_menu.addMenu("近邻范围")
        periodic_group = QActionGroup(periodic_menu)
        periodic_group.setExclusive(True)
        self._periodic_actions = {}
        for value, label in ((True, "含周期连接"), (False, "仅当前晶胞")):
            action = periodic_menu.addAction(label)
            action.setCheckable(True)
            periodic_group.addAction(action)
            action.triggered.connect(lambda _checked, enabled=value: self.set_appearance(
                self.appearance.updated(show_periodic_bonds=enabled), emit=True))
            self._periodic_actions[value] = action
        self.display_menu.addSeparator()
        self._display_actions = {}
        for name, label in (("show_cell", "显示晶胞"), ("show_bonds", "显示近邻连接"), ("show_axes", "显示坐标方向"),
                            ("show_labels", "显示元素与序号"), ("parallel_projection", "使用正交投影")):
            action = QAction(label, self.display_menu)
            action.setCheckable(True)
            action.setChecked(getattr(self.appearance, name))
            action.toggled.connect(lambda value, key=name: self.set_appearance(self.appearance.updated(**{key: value}), emit=True))
            self.display_menu.addAction(action)
            self._display_actions[name] = action
        self.display_menu.addSeparator()
        self._compact_views_action = self.display_menu.addMenu(view_menu)
        self._compact_views_action.setVisible(False)
        self.display_menu.addAction("模型与背景设置…", self.show_display_settings)
        display.setMenu(self.display_menu)
        tools.addWidget(display)
        self.info_button = QToolButton()
        self.info_button.setText("信息")
        self.info_button.setAccessibleName("结构图例、约束与显示限制")
        self.info_button.clicked.connect(self.show_view_info)
        tools.addWidget(self.info_button)
        layout.addWidget(bar)
        self.viewport = QStackedWidget()
        self.viewport.setObjectName("structureViewViewport")
        self.empty_state = QWidget()
        self.empty_state.setObjectName("structureViewEmptyState")
        self.empty_state.setMinimumSize(280, 140)
        empty_layout = QVBoxLayout(self.empty_state)
        empty_layout.setContentsMargins(24, 24, 24, 24)
        empty_layout.addStretch()
        empty_title = QLabel("等待结构预览")
        empty_title.setProperty("role", "heading")
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_title.setWordWrap(True)
        empty_layout.addWidget(empty_title)
        empty_hint = QLabel("导入或创建结构")
        empty_hint.setProperty("role", "muted")
        empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_hint.setWordWrap(True)
        empty_layout.addWidget(empty_hint)
        empty_layout.addStretch()
        self.viewport.addWidget(self.empty_state)
        self.vtk = _StructureCanvas(self.viewport)
        self.vtk.setMinimumSize(280, 220)
        self.viewport.addWidget(self.vtk)
        self.viewport.setCurrentWidget(self.empty_state)
        self.vtk.becameVisible.connect(self._initialize)
        layout.addWidget(self.viewport, 1)
        self.renderer = vtkRenderer()
        self.vtk.GetRenderWindow().AddRenderer(self.renderer)
        self.vtk.GetRenderWindow().SetMultiSamples(4)
        self.interactor = self.vtk.GetRenderWindow().GetInteractor()
        self.interactor.EnableRenderOff()
        self.interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
        self.interactor.AddObserver("LeftButtonPressEvent", self._press)
        self.interactor.AddObserver("LeftButtonReleaseEvent", self._release)
        self.axes = vtkAxesActor()
        self.axes.SetTotalLength(1, 1, 1)
        self.orientation = vtkOrientationMarkerWidget()
        self.orientation.SetOrientationMarker(self.axes)
        self.orientation.SetInteractor(self.interactor)
        self.orientation.SetViewport(0, 0, 0.13, 0.19)
        self.footer = QLabel()
        self.footer.setObjectName("structureViewFooter")
        self.footer.setProperty("role", "muted")
        self.footer.setWordWrap(True)
        self.footer.setContentsMargins(11, 7, 11, 7)
        self.footer.hide()
        layout.addWidget(self.footer)
        self._structure_controls = (self.representation_combo, fit, view_button, display, self.info_button)
        for control in self._structure_controls:
            control.setEnabled(False)
        self.set_appearance(self.appearance)
        QApplication.instance().installEventFilter(self)

    @property
    def compact(self):
        return self._compact

    @compact.setter
    def compact(self, value):
        self._compact = bool(value)
        self.title.setVisible(not self._compact)
        self._fit_button.setText("适应" if self._compact else "适应原子")
        self._view_button.setVisible(not self._compact)
        self._compact_views_action.setVisible(self._compact)
        self.footer.setVisible(self.structure is not None and not self._compact)

    @staticmethod
    def _legacy_toggle(text, checked, callback, parent):
        """Keep the original public toggle API while its actions live in a menu."""
        button = QToolButton(parent)
        button.setText(text)
        button.setCheckable(True)
        button.setChecked(checked)
        button.toggled.connect(callback)
        button.hide()
        return button

    def _initialize(self):
        if self._closed or self.structure is None or not self.vtk.isVisible():
            return
        if not self._initialized:
            # QVTK creates a native window during construction, before a caller
            # embeds this viewer in its splitter/dialog. Rebind after embedding
            # so a changed HWND cannot receive frames at the old coordinates.
            self.vtk.GetRenderWindow().SetWindowInfo(str(int(self.vtk.winId())))
            self.vtk.Initialize()
            self._initialized = True
        if self._scene_dirty:
            self._build_scene()
        if self._camera_fit_pending:
            target = self._camera_fit_pending
            self._camera_fit_pending = None
            self._fit_camera(target)
        self.vtk.render_ready = True
        self.interactor.EnableRenderOn()
        self.orientation.SetEnabled(self.appearance.show_axes)
        if self.orientation.GetEnabled():
            self.orientation.InteractiveOff()
        self.render()

    def display_settings(self) -> dict:
        return self.appearance.model_dump(mode="json")

    def _label_font_pixels(self):
        points = QApplication.font().pointSizeF()
        return round(typography(points if points > 0 else 11).auxiliary * self.logicalDpiY() / 72)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in {QEvent.Type.FontChange, QEvent.Type.ApplicationFontChange}:
            self._refresh_label_font()

    def eventFilter(self, watched, event):
        if watched is QApplication.instance() and event.type() == QEvent.Type.ApplicationFontChange:
            self._refresh_label_font()
        return super().eventFilter(watched, event)

    def _refresh_label_font(self):
        mapper = getattr(self, "_label_mapper", None)
        if mapper is not None:
            mapper.GetLabelTextProperty().SetFontSize(self._label_font_pixels())
            self.render()

    def set_appearance(self, settings: ViewerAppearance | dict, *, emit: bool = False):
        """Apply validated view preferences, preserving camera, IDs and structure.

        Caller-owned persistence is intentional: temporary dialog previews never
        overwrite the workspace file. ``emit=True`` is used for accepted edits.
        """
        previous = self.appearance
        self.appearance = ViewerAppearance.model_validate(settings).model_copy(deep=True)
        for button, checked in ((self.cell_button, self.appearance.show_cell), (self.bonds_button, self.appearance.show_bonds),
                                (self.projection_button, self.appearance.parallel_projection)):
            with QSignalBlocker(button):
                button.setChecked(checked)
        with QSignalBlocker(self.representation_combo):
            self.representation_combo.setCurrentIndex(self.representation_combo.findData(self.appearance.representation))
        for name, action in self._display_actions.items():
            with QSignalBlocker(action):
                action.setChecked(getattr(self.appearance, name))
        for key, action in self._quality_actions.items():
            with QSignalBlocker(action):
                action.setChecked(key == self.appearance.quality_preset)
        for value, action in self._periodic_actions.items():
            with QSignalBlocker(action):
                action.setChecked(value == self.appearance.show_periodic_bonds)
        if previous.show_periodic_bonds != self.appearance.show_periodic_bonds:
            self._bond_geometry = None
            self._bond_note = ""
        self.renderer.SetBackground(*_rgb(self.appearance.background_color))
        self.renderer.SetBackground2(*_rgb(self.appearance.background_color2))
        self.renderer.SetGradientBackground(self.appearance.background_mode == "gradient")
        self.renderer.GetActiveCamera().SetParallelProjection(self.appearance.parallel_projection)
        if self._initialized:
            self.orientation.SetEnabled(self.appearance.show_axes and self.structure is not None
                                        and self.vtk.isVisible() and self.vtk.render_ready)
            if self.orientation.GetEnabled():
                self.orientation.InteractiveOff()
        if self.structure:
            geometry_fields = ("quality_preset", "show_periodic_bonds",
                               "representation", "color_scheme", "atom_color", "atom_scale", "bond_radius", "show_cell",
                               "show_bonds", "show_labels", "background_color", "background_color2", "background_mode")
            if any(getattr(previous, field) != getattr(self.appearance, field) for field in geometry_fields):
                self._scene_dirty = True
                if self.vtk.isVisible():
                    self._build_scene()
        self.render()
        if emit and previous != self.appearance:
            self.appearanceChanged.emit(self.display_settings())

    def show_display_settings(self):
        initial = self.appearance.model_copy(deep=True)
        dialog = DisplaySettingsDialog(initial, self)
        dialog.previewChanged.connect(lambda value: self.set_appearance(value))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            accepted = dialog.value()
            # Compare against the pre-preview settings to emit one acceptance.
            self.set_appearance(accepted)
            if accepted != initial:
                self.appearanceChanged.emit(self.display_settings())
        else:
            self.set_appearance(initial)
        dialog.deleteLater()

    def show_view_info(self):
        """The scientific legend remains available even in a compact monitor."""
        QMessageBox.information(self, "结构显示信息", self.info_button.toolTip())

    def _representation_changed(self, *_):
        self.set_appearance(self.appearance.updated(representation=self.representation_combo.currentData()), emit=True)

    def _set_projection(self, parallel: bool):
        self.set_appearance(self.appearance.updated(parallel_projection=parallel), emit=True)

    def _display_changed(self, *_):
        self.set_appearance(self.appearance.updated(show_cell=self.cell_button.isChecked(), show_bonds=self.bonds_button.isChecked()), emit=True)

    def _clear_actors(self):
        for actor in self._actors:
            self.renderer.RemoveViewProp(actor)
        self._actors.clear()
        self._selection_actor = None
        self._atom_actor = None
        self._constraint_actor = None
        self._label_mapper = None

    def clear_structure(self):
        """A project switch must never leave another project's atoms visible."""
        self.vtk.render_ready = False
        self.interactor.EnableRenderOff()
        if self._initialized:
            self.orientation.SetEnabled(0)
        self.viewport.setCurrentWidget(self.empty_state)
        self._clear_actors()
        self.structure = None
        self.selected_ids.clear()
        self._positions = np.empty((0, 3))
        self._radii = np.empty(0)
        self._bond_geometry = None
        self._bond_note = ""
        self._scene_dirty = False
        self._camera_fit_pending = None
        self._base_footer_text = ""
        self.title.setText("三维结构")
        self.title.setToolTip("")
        self.footer.clear()
        self.footer.setToolTip("")
        self.footer.hide()
        self.info_button.setToolTip("")
        for control in self._structure_controls:
            control.setEnabled(False)
        self.selectionChanged.emit([])

    def _press(self, *_):
        self._press_position = self.interactor.GetEventPosition()

    def _release(self, *_):
        current = self.interactor.GetEventPosition()
        if np.linalg.norm(np.subtract(current, self._press_position)) < 5:
            self.pick_at(*current, additive=bool(self.interactor.GetControlKey() or self.interactor.GetShiftKey()))

    def pick_at(self, x: float, y: float, additive: bool = False):
        """Project atom centers and display radii; retain stable scientific IDs."""
        if not self.structure or not len(self._positions):
            return
        width, height = self.vtk.GetRenderWindow().GetSize()
        if min(width, height) <= 0:
            return
        camera = self.renderer.GetActiveCamera()
        matrix = camera.GetCompositeProjectionTransformMatrix(width / height, -1, 1)
        transform = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
        clip = np.column_stack((self._positions, np.ones(len(self._positions)))) @ transform.T
        good = clip[:, 3] > 0
        ndc = clip[:, :3] / np.maximum(clip[:, 3:4], 1e-12)
        screen = (ndc[:, :2] + 1) * np.array((width, height)) / 2
        if camera.GetParallelProjection():
            tolerance = np.maximum(10.0, self._radii * height / (2 * camera.GetParallelScale()) + 4)
        else:
            view = np.asarray(camera.GetDirectionOfProjection())
            depth = (self._positions - np.asarray(camera.GetPosition())) @ view
            scale = height / (2 * np.tan(np.deg2rad(camera.GetViewAngle()) / 2))
            tolerance = np.maximum(10.0, self._radii * scale / np.maximum(depth, 1e-6) + 4)
        distance = np.linalg.norm(screen - (x, y), axis=1)
        candidates = np.flatnonzero(good & (distance < tolerance) & (np.abs(ndc[:, 2]) <= 1.01))
        if not additive:
            self.selected_ids.clear()
        if candidates.size:
            index = int(candidates[np.argmin(ndc[candidates, 2] + distance[candidates] * 0.0001)])
            atom_id = self.structure.sites[index].atom_id
            if additive and atom_id in self.selected_ids:
                self.selected_ids.remove(atom_id)
            else:
                self.selected_ids.add(atom_id)
        self._update_selection()
        self.selectionChanged.emit(sorted(self.selected_ids))

    @staticmethod
    def _polydata(positions: np.ndarray):
        points = vtkPoints()
        points.SetData(numpy_to_vtk(np.ascontiguousarray(positions, dtype=float).reshape(-1, 3), deep=True))
        data = vtkPolyData()
        data.SetPoints(points)
        return data

    def _glyph(self, positions, source, color=None, scales=None, colors=None):
        data = self._polydata(np.asarray(positions).reshape(-1, 3))
        mapper = vtkGlyph3DMapper()
        mapper.SetInputData(data)
        mapper.SetSourceConnection(source.GetOutputPort())
        mapper.OrientOff()
        if scales is not None:
            values = numpy_to_vtk(np.asarray(scales, dtype=float), deep=True)
            values.SetName("radius")
            data.GetPointData().AddArray(values)
            mapper.SetScaleArray("radius")
            mapper.SetScaleModeToScaleByMagnitude()
            mapper.SetScaleFactor(1.0)
        else:
            mapper.ScalingOff()
        if colors is not None:
            values = numpy_to_vtk(np.asarray(colors, dtype=np.uint8), deep=True)
            values.SetName("color")
            data.GetPointData().SetScalars(values)
            mapper.SetColorModeToDirectScalars()
            mapper.ScalarVisibilityOn()
        else:
            mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        if color is not None:
            actor.GetProperty().SetColor(*color)
        self.renderer.AddActor(actor)
        self._actors.append(actor)
        return actor

    def set_structure(self, structure: Structure, reset_camera: bool = True, preserve_selection: bool = False):
        self.structure = structure
        valid_ids = {site.atom_id for site in structure.sites}
        self.selected_ids = self.selected_ids & valid_ids if preserve_selection else set()
        self._positions = np.asarray([site.position for site in structure.sites], dtype=float).reshape(-1, 3)
        self._bond_geometry = None  # New structure/version invalidates cached neighbour geometry.
        self._bond_note = ""
        self._scene_dirty = True
        if reset_camera:
            self._camera_fit_pending = "atoms"
        self.viewport.setCurrentWidget(self.vtk)
        if self.vtk.isVisible():
            self._build_scene()
        self.footer.setVisible(not self.compact)
        for control in self._structure_controls:
            control.setEnabled(True)
        if reset_camera and self.vtk.isVisible():
            self.reset_camera()
        QTimer.singleShot(0, self._initialize)
        self.render()
        self.selectionChanged.emit(sorted(self.selected_ids))

    def _contrast_colors(self):
        first = np.asarray(_rgb(self.appearance.background_color))
        second = np.asarray(_rgb(self.appearance.background_color2)) if self.appearance.background_mode == "gradient" else first
        bright = np.dot((first + second) / 2, (0.2126, 0.7152, 0.0722)) > 0.55
        return ((0.30, 0.38, 0.47), (0.12, 0.18, 0.26)) if bright else ((0.52, 0.66, 0.79), (0.88, 0.94, 1.0))

    def _build_scene(self):
        self._clear_actors()
        structure = self.structure
        if not structure:
            return
        symbols = [site.symbol for site in structure.sites]
        self._radii = atom_display_radii(symbols, self.appearance)
        colors = atom_display_colors(symbols, self.appearance)
        sphere = vtkSphereSource()
        sphere.SetRadius(1)
        quality = self.appearance.quality_preset
        if len(structure.sites) >= 10000:
            quality = "performance"
        elif len(structure.sites) >= 2000 and quality == "presentation":
            quality = "scientific"
        self._effective_quality = quality
        longitude, latitude, _, specular, power = _QUALITY_GEOMETRY[quality]
        sphere.SetThetaResolution(longitude)
        sphere.SetPhiResolution(latitude)
        # SSAO is a display-only cue, scaled to atom radii instead of slab vacuum.
        # It stays off for wireframe and bounded detail modes.
        self.renderer.SetUseSSAO(quality == "presentation" and self.appearance.representation != "wireframe")
        self.renderer.SetSSAORadius(float(np.median(self._radii)) * 0.55)
        self.renderer.SetSSAOBias(float(np.median(self._radii)) * 0.025)
        self.renderer.SetSSAOKernelSize(24)
        self.renderer.SetSSAOBlur(True)
        self.renderer.SetUseFXAA(quality != "performance")
        self._atom_actor = self._glyph(self._positions, sphere, scales=self._radii, colors=colors)
        material = self._atom_actor.GetProperty()
        material.SetInterpolationToPhong()
        material.SetAmbient(0.25)
        material.SetDiffuse(0.75)
        material.SetSpecular(specular)
        material.SetSpecularPower(power)
        if self.appearance.representation == "wireframe":
            # Fewer meridians make the interior readable, rather than a dense mesh.
            sphere.SetThetaResolution(10)
            sphere.SetPhiResolution(8)
            material.SetRepresentationToWireframe()
            material.SetLineWidth(1.2)
            material.LightingOff()
        line_color, text_color = self._contrast_colors()
        if self.appearance.show_cell:
            self._build_cell(line_color)
        bonds_note = ""
        if self.appearance.show_bonds and self.appearance.representation != "space_filling":
            if len(structure.sites) <= 5000:
                geometry, bonds_note = self._neighbour_geometry()
                if geometry is not None:
                    endpoints, lines = geometry
                    if self.appearance.representation == "wireframe":
                        self._line_actor(endpoints, lines, line_color, 1.2)
                    else:
                        self._tube_actor(endpoints, lines, colors)
            else:
                bonds_note = " · 超过5,000原子，仅显示原子"
        fixed = [i for i, site in enumerate(structure.sites) if any(site.fixed)]
        if fixed:
            cube = vtkCubeSource()
            cube.SetXLength(2)
            cube.SetYLength(2)
            cube.SetZLength(2)
            constraint_color = (0.72, 0.35, 0.03) if text_color[0] < 0.5 else (1.0, 0.64, 0.19)
            self._constraint_actor = self._glyph(self._positions[fixed], cube, color=constraint_color,
                                                  scales=self._radii[fixed] * 1.13)
            self._constraint_actor.GetProperty().SetRepresentationToWireframe()
            self._constraint_actor.GetProperty().SetLineWidth(2)
            self._constraint_actor.GetProperty().LightingOff()
        labels_note = ""
        if self.appearance.show_labels:
            if len(structure.sites) <= 200:
                self._build_labels(text_color)
            else:
                labels_note = " · 超过200原子，已隐藏标签"
        self.title.setText(structure.name)
        self.title.setToolTip(structure.name)
        mode = REPRESENTATIONS[self.appearance.representation]
        element_text = " · ".join(sorted(set(symbols)))
        self._base_footer_text = (f"{len(structure.sites):,}原子  ·  {element_text}  ·  {mode}  ·  Å{bonds_note}{labels_note}"
                                  + (" · 自动降低细节" if quality != self.appearance.quality_preset else "")
                                  + (f"  |  橙框：{len(fixed)}个受约束原子" if fixed else ""))
        scope = "含周期连接" if self.appearance.show_periodic_bonds else "仅当前晶胞"
        self.footer.setToolTip(REPRESENTATION_HELP[self.appearance.representation]
                               + f" 显示预设：{QUALITY_PRESETS[self.appearance.quality_preset]}；实际细节：{QUALITY_PRESETS[quality]}。"
                               + f" 近邻范围：{scope}，按1.13倍共价半径之和判断，不表示键级。"
                               + "跨晶胞连接不额外绘制镜像原子。橙框表示至少一个方向被固定；方向详见原子表。")
        self.info_button.setToolTip(self._base_footer_text + "\n" + self.footer.toolTip())
        for caption in (self.axes.GetXAxisCaptionActor2D(), self.axes.GetYAxisCaptionActor2D(), self.axes.GetZAxisCaptionActor2D()):
            caption.GetCaptionTextProperty().SetColor(*text_color)
            caption.GetCaptionTextProperty().ShadowOff()
        self._scene_dirty = False
        self._update_selection()
        self.renderer.ResetCameraClippingRange()

    def _build_cell(self, color):
        cell = np.asarray(self.structure.cell)
        corners = np.array([np.asarray(bits) @ cell for bits in product((0, 1), repeat=3)])
        lines = vtkCellArray()
        for i, bits in enumerate(product((0, 1), repeat=3)):
            for axis in range(3):
                if bits[axis] == 0:
                    other = list(bits)
                    other[axis] = 1
                    j = other[0] * 4 + other[1] * 2 + other[2]
                    lines.InsertNextCell(2)
                    lines.InsertCellPoint(i)
                    lines.InsertCellPoint(j)
        self._line_actor(corners, lines, color, 1.3)

    def _neighbour_geometry(self):
        if self._bond_geometry is not None:
            return self._bond_geometry, self._bond_note
        try:
            from ase import Atoms
            from ase.data import atomic_numbers, covalent_radii
            from ase.neighborlist import neighbor_list

            structure = self.structure
            atoms_ase = Atoms([site.symbol for site in structure.sites], positions=self._positions,
                              cell=structure.cell, pbc=structure.pbc)
            cutoff = [covalent_radii[atomic_numbers[site.symbol]] * 1.13 for site in structure.sites]
            ii, jj, shifts = neighbor_list("ijS", atoms_ase, cutoff, self_interaction=False)
            endpoints, pairs = [], []
            lines = vtkCellArray()
            for i, j, shift in zip(ii, jj, shifts):
                if not self.appearance.show_periodic_bonds and np.any(shift):
                    continue
                if i > j or (i == j and tuple(shift) <= (0, 0, 0)):
                    continue
                if len(endpoints) >= 40000:
                    self._bond_note = " · 近邻显示已限量"
                    break
                start = len(endpoints)
                midpoint = (self._positions[i] + self._positions[j] + shift @ np.asarray(structure.cell)) / 2
                # Split every connection at its midpoint to retain both element colours.
                endpoints.extend((self._positions[i], midpoint, midpoint,
                                  self._positions[j] + shift @ np.asarray(structure.cell)))
                pairs.extend((int(i), int(i), int(j), int(j)))
                for offset in (0, 2):
                    lines.InsertNextCell(2)
                    lines.InsertCellPoint(start + offset)
                    lines.InsertCellPoint(start + offset + 1)
            self._bond_pairs = np.asarray(pairs, dtype=int)
            self._bond_geometry = (np.asarray(endpoints, dtype=float).reshape(-1, 3), lines)
            return self._bond_geometry, self._bond_note
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            self._bond_note = " · 近邻关系无法生成"
            self._bond_geometry = (np.empty((0, 3)), vtkCellArray())
            self._bond_pairs = np.empty(0, dtype=int)
            return self._bond_geometry, self._bond_note

    def _tube_actor(self, positions, lines, atom_colors):
        if not len(positions):
            return
        data = self._polydata(positions)
        data.SetLines(lines)
        colors = numpy_to_vtk(np.asarray(atom_colors[self._bond_pairs], dtype=np.uint8), deep=True)
        colors.SetName("element_color")
        data.GetPointData().SetScalars(colors)
        tube = vtkTubeFilter()
        tube.SetInputData(data)
        tube.SetRadius(self.appearance.bond_radius)
        tube.SetNumberOfSides(_QUALITY_GEOMETRY[self._effective_quality][2])
        tube.CappingOn()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(tube.GetOutputPort())
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetInterpolationToPhong()
        actor.GetProperty().SetAmbient(0.25)
        actor.GetProperty().SetDiffuse(0.75)
        actor.GetProperty().SetSpecular(_QUALITY_GEOMETRY[self._effective_quality][3] * 0.75)
        actor.GetProperty().SetSpecularPower(20)
        self.renderer.AddActor(actor)
        self._actors.append(actor)

    def _build_labels(self, color):
        data = self._polydata(self._positions + np.column_stack((np.zeros(len(self._radii)), np.zeros(len(self._radii)), self._radii * 1.15)))
        labels = vtkStringArray()
        labels.SetName("labels")
        for index, site in enumerate(self.structure.sites, start=1):
            labels.InsertNextValue(f"{site.symbol}{index}")
        data.GetPointData().AddArray(labels)
        mapper = vtkLabeledDataMapper()
        self._label_mapper = mapper
        mapper.SetInputData(data)
        mapper.SetLabelModeToLabelFieldData()
        mapper.SetFieldDataName("labels")
        prop = mapper.GetLabelTextProperty()
        prop.SetColor(*color)
        prop.SetFontSize(self._label_font_pixels())
        prop.BoldOff()
        prop.ShadowOff()
        prop.SetBackgroundColor(*((0.95, 0.97, 0.99) if color[0] < 0.5 else (0.05, 0.09, 0.14)))
        prop.SetBackgroundOpacity(0.72)
        actor = vtkActor2D()
        actor.SetMapper(mapper)
        self.renderer.AddViewProp(actor)
        self._actors.append(actor)

    def _line_actor(self, positions, lines, color, width):
        data = self._polydata(positions)
        data.SetLines(lines)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(data)
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetLineWidth(width)
        actor.GetProperty().LightingOff()
        self.renderer.AddActor(actor)
        self._actors.append(actor)
        return actor

    def select_ids(self, atom_ids):
        if self.structure:
            self.selected_ids = set(atom_ids) & {site.atom_id for site in self.structure.sites}
            self._update_selection()
            self.selectionChanged.emit(sorted(self.selected_ids))

    def _update_selection(self):
        if self._selection_actor:
            self.renderer.RemoveActor(self._selection_actor)
            if self._selection_actor in self._actors:
                self._actors.remove(self._selection_actor)
            self._selection_actor = None
        if self.structure and self.selected_ids and not self._scene_dirty:
            indexes = [i for i, site in enumerate(self.structure.sites) if site.atom_id in self.selected_ids]
            source = vtkSphereSource()
            source.SetRadius(1)
            source.SetThetaResolution(16)
            source.SetPhiResolution(12)
            text_color = self._contrast_colors()[1]
            selection_color = (0.05, 0.32, 0.78) if text_color[0] < 0.5 else (0.44, 0.74, 1.0)
            self._selection_actor = self._glyph(self._positions[indexes], source, color=selection_color,
                                                scales=np.maximum(0.24, self._radii[indexes] * 1.19))
            self._selection_actor.GetProperty().SetRepresentationToWireframe()
            self._selection_actor.GetProperty().SetLineWidth(2)
            self._selection_actor.GetProperty().SetOpacity(0.90)
            self._selection_actor.GetProperty().LightingOff()
        if self.structure:
            self.footer.setText(self._base_footer_text
                                + (f"  |  已选{len(self.selected_ids)}个" if self.selected_ids else "  |  Ctrl+单击多选"))
        self.render()

    def _fit_bounds(self, target="atoms"):
        """Fit scientific atoms separately from a potentially very large cell."""
        radii = atom_display_radii([site.symbol for site in self.structure.sites], self.appearance)
        low = (self._positions - radii[:, None]).min(axis=0)
        high = (self._positions + radii[:, None]).max(axis=0)
        if target == "cell":
            corners = np.array([np.asarray(bits) @ np.asarray(self.structure.cell) for bits in product((0, 1), repeat=3)])
            low = np.minimum(low, corners.min(axis=0))
            high = np.maximum(high, corners.max(axis=0))
        return (low[0], high[0], low[1], high[1], low[2], high[2])

    def _fit_camera(self, target="atoms"):
        if not self.structure or not len(self._positions):
            return
        bounds = self._fit_bounds(target)
        center = np.array([(bounds[i] + bounds[i + 1]) / 2 for i in (0, 2, 4)])
        radius = max(4.0, float(np.ptp(self._positions, axis=0).max()))
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + radius * np.array((1.3, -1.8, 1.2))))
        camera.SetViewUp(0, 0, 1)
        self.renderer.ResetCamera(bounds)
        camera.Zoom(0.95)
        self.renderer.ResetCameraClippingRange()
        self.render()

    def reset_camera(self):
        """Restore default direction and fit the atom cloud, excluding vacuum."""
        self._camera_fit_pending = "atoms"
        if self.structure is not None and self.vtk.isVisible():
            self._camera_fit_pending = None
            self._fit_camera("atoms")

    def fit_cell(self):
        """Fit atoms and all cell corners, including slab vacuum."""
        self._camera_fit_pending = "cell"
        if self.structure is not None and self.vtk.isVisible():
            self._camera_fit_pending = None
            self._fit_camera("cell")

    def view_axis(self, axis: int):
        if not self.structure or not len(self._positions):
            return
        if axis not in (0, 1, 2):
            raise ValueError("视角轴必须为0、1或2")
        center = self._positions.mean(axis=0)
        delta = np.zeros(3)
        delta[axis] = max(10, float(np.ptp(self._positions, axis=0).max()) * 3)
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + delta))
        camera.SetViewUp(0, 1, 0) if axis == 2 else camera.SetViewUp(0, 0, 1)
        self.renderer.ResetCamera(self._fit_bounds("atoms"))
        self.render()

    def save_image(self, path: str | Path):
        # Coalesced screen paints must be flushed before a scientific screenshot.
        if self._closed:
            raise ValueError("三维结构视图已关闭，请重新打开后再导出截图。")
        if self.structure is None:
            raise ValueError("当前没有可导出的结构，请先创建或加载结构。")
        if not self.vtk.isVisible():
            raise ValueError("请先打开三维结构视图，再导出截图。")
        self._initialize()
        self.vtk.GetRenderWindow().Render()
        capture = vtkWindowToImageFilter()
        capture.SetInput(self.vtk.GetRenderWindow())
        capture.ReadFrontBufferOff()
        capture.Update()
        writer = vtkPNGWriter()
        writer.SetFileName(str(path))
        writer.SetInputConnection(capture.GetOutputPort())
        writer.Write()

    def render(self):
        """Coalesce scene edits into one frame, without a busy animation timer."""
        if (self._initialized and not self._closed and self.structure is not None
                and self.vtk.isVisible() and self.vtk.render_ready and not self._render_pending):
            self._render_pending = True
            QTimer.singleShot(0, self._render_now)

    def _render_now(self):
        self._render_pending = False
        if (self._initialized and not self._closed and self.structure is not None
                and self.vtk.isVisible() and self.vtk.render_ready):
            self.vtk.GetRenderWindow().Render()

    def closeEvent(self, event):
        if not self._closed:
            self._closed = True
            self.vtk.render_ready = False
            self.interactor.EnableRenderOff()
            if self._initialized:
                self.orientation.SetEnabled(0)
            self.vtk.Finalize()
        super().closeEvent(event)
