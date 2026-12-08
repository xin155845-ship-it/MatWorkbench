"""A reviewable, asynchronous publication figure editor for parsed result data."""
from __future__ import annotations

import copy
import json
import math
import threading
from concurrent.futures import CancelledError
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from matwork.science.plotting import PlotSettings, available_plots, export_plot, render_preview_png


def _preview_dpi(settings, physical_width, physical_height):
    """Fit the physical viewport with bounded raster cost, independent of export DPI."""
    width_inches, height_inches = settings.width_mm / 25.4, settings.height_mm / 25.4
    fitted_dpi = min(physical_width / width_inches, physical_height / height_inches)
    # At most 4096 pixels per edge / 16 megapixels, even for a 300mm figure.
    limit = min(600, 4096 / max(width_inches, height_inches),
                math.sqrt(16_000_000 / (width_inches * height_inches)))
    return max(300, min(math.floor(limit), math.ceil(fitted_dpi * 1.08)))


class _Signals(QObject):
    finished = Signal(object, str, bool)


class _PlotJob(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = _Signals()

    def run(self):
        try:
            self.signals.finished.emit(self.function(), "", False)
        except CancelledError:
            self.signals.finished.emit(None, "", True)
        except Exception as error:
            self.signals.finished.emit(None, str(error), False)


class _FigurePreview(QLabel):
    """Scale a real rendered figure without growing the dialog's minimum size."""
    viewport_changed = Signal()

    def __init__(self):
        super().__init__("正在准备图像预览…")
        self.image = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(220, 200)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet("background: #ffffff; color: #627081; border: 1px solid #d7e0ea; border-radius: 4px;")

    def set_image(self, content):
        image = QPixmap()
        if not image.loadFromData(content, "PNG"):
            raise ValueError("图像预览未能读取；请重试。")
        self.image = image
        self._fit()

    def _fit(self):
        if not self.image.isNull():
            ratio = self.devicePixelRatioF()
            rectangle = self.contentsRect()
            target = QSize(max(1, int(rectangle.width() * ratio)), max(1, int(rectangle.height() * ratio)))
            fitted = self.image.scaled(target, Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
            fitted.setDevicePixelRatio(ratio)
            self.setPixmap(fitted)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()
        self.viewport_changed.emit()

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.DevicePixelRatioChange and hasattr(self, "image"):
            self._fit()
            self.viewport_changed.emit()
        return result


class PublicationPlotDialog(QDialog):
    """Snapshot input data; preferences never overwrite an exported figure."""
    def __init__(self, result, parent=None, *, settings=None, context=None):
        super().__init__(parent)
        self.setWindowTitle("科研绘图")
        self.resize(1120, 740)
        self.setMinimumSize(800, 550)
        self.result = copy.deepcopy(result.model_dump() if hasattr(result, "model_dump") else result or {})
        self.context = copy.deepcopy(context or {})
        self.preferences = settings
        self.descriptors = available_plots(self.result)
        self._pending = False
        self._mode = ""
        self._job = None
        self._cancel_event = threading.Event()
        self._rerun = False
        self._closing = False
        self._loading = True
        self._preview_settings = None
        self._preview_render_dpi = 0
        self.last_export = None

        body = QVBoxLayout(self)
        body.setContentsMargins(18, 16, 18, 16)
        body.setSpacing(12)
        heading = QLabel("科研绘图")
        heading.setProperty("role", "heading")
        body.addWidget(heading)
        subtitle = QLabel("从当前计算的真实数值生成图像。预览后导出图像、原始绘图数据和来源记录。")
        subtitle.setWordWrap(True)
        subtitle.setProperty("role", "muted")
        body.addWidget(subtitle)

        splitter = QSplitter()
        self.controls = QWidget()
        controls_layout = QVBoxLayout(self.controls)
        controls_layout.setContentsMargins(0, 0, 12, 0)
        controls_layout.setSpacing(12)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.plot_kind = QComboBox()
        for descriptor in self.descriptors:
            self.plot_kind.addItem(descriptor.label, descriptor.key)
        form.addRow("图种", self.plot_kind)
        self.size_preset = QComboBox()
        self.size_preset.addItem("单栏 · 85×65mm", "single")
        self.size_preset.addItem("双栏 · 180×110mm", "double")
        self.size_preset.addItem("自定义尺寸", "custom")
        form.addRow("图像版面", self.size_preset)
        dimensions = QHBoxLayout()
        self.width_mm = self._number(60, 300, 85, 1, "mm")
        self.height_mm = self._number(45, 300, 65, 1, "mm")
        self.width_mm.setAccessibleName("图像宽度")
        self.height_mm.setAccessibleName("图像高度")
        dimensions.addWidget(self.width_mm)
        dimensions.addWidget(QLabel("×"))
        dimensions.addWidget(self.height_mm)
        form.addRow("宽×高", dimensions)
        self.language = QComboBox()
        self.language.addItem("English · 英文标注", "en")
        self.language.addItem("中文标注", "zh")
        form.addRow("标注语言", self.language)
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("可选；论文图题也可在正文中添加")
        self.title_edit.setMaxLength(180)
        form.addRow("图内标题", self.title_edit)
        controls_layout.addLayout(form)

        self.advanced_toggle = QToolButton()
        self.advanced_toggle.setText("高级 · 标签与样式")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_toggle.setArrowType(Qt.ArrowType.RightArrow)
        controls_layout.addWidget(self.advanced_toggle)
        self.advanced = QWidget()
        advanced_form = QFormLayout(self.advanced)
        advanced_form.setContentsMargins(0, 0, 0, 0)
        advanced_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.x_label = QLineEdit()
        self.y_label = QLineEdit()
        self.x_label.setMaxLength(180)
        self.y_label.setMaxLength(180)
        advanced_form.addRow("横轴标签", self.x_label)
        advanced_form.addRow("纵轴标签", self.y_label)
        self.unit_notice = QLabel()
        self.unit_notice.setWordWrap(True)
        self.unit_notice.setProperty("role", "muted")
        advanced_form.addRow(self.unit_notice)
        self.font_size = self._number(6, 24, 9, 1, "pt")
        self.line_width = self._number(.4, 4, 1.2, 1, "pt")
        advanced_form.addRow("字号", self.font_size)
        advanced_form.addRow("线宽", self.line_width)
        self.palette = QComboBox()
        self.palette.addItem("科研配色 · 蓝与橙", "scientific")
        self.palette.addItem("色觉友好", "colorblind")
        self.palette.addItem("黑白印刷", "monochrome")
        advanced_form.addRow("曲线配色", self.palette)
        self.y_scale = QComboBox()
        self.y_scale.addItem("自动 · 按数据选择", "auto")
        self.y_scale.addItem("线性", "linear")
        self.y_scale.addItem("对数 · 仅正数", "log")
        advanced_form.addRow("纵轴尺度", self.y_scale)
        self.grid = QCheckBox("显示浅色网格")
        self.markers = QCheckBox("显示数据点")
        self.markers.setChecked(True)
        advanced_form.addRow(self.grid)
        advanced_form.addRow(self.markers)
        controls_layout.addWidget(self.advanced)
        self.advanced.hide()
        export_form = QFormLayout()
        export_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.format_combo = QComboBox()
        self.format_combo.addItem("PDF · 矢量图", "pdf")
        self.format_combo.addItem("SVG · 可编辑矢量图", "svg")
        self.format_combo.addItem("PNG · 位图", "png")
        self.dpi_combo = QComboBox()
        self.dpi_combo.addItem("300dpi", 300)
        self.dpi_combo.addItem("600dpi", 600)
        self.dpi_combo.setToolTip("控制PNG的像素分辨率；PDF与SVG中的曲线和文字保持矢量。")
        export_form.addRow("导出格式", self.format_combo)
        export_form.addRow("位图分辨率", self.dpi_combo)
        controls_layout.addLayout(export_form)
        self.reset_button = QPushButton("恢复绘图默认值")
        controls_layout.addWidget(self.reset_button)
        controls_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(self.controls)
        # setWidget enables autoFillBackground; that leaves a white rectangle
        # behind pale theme text on Windows dark mode unless reset explicitly.
        self.controls.setAutoFillBackground(False)
        scroll.viewport().setAutoFillBackground(False)
        scroll.setMinimumWidth(260)
        splitter.addWidget(scroll)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        preview_heading = QHBoxLayout()
        preview_heading.addWidget(QLabel("图像预览 · 白底论文版式"), 1)
        self.preview_button = QPushButton("更新预览")
        preview_heading.addWidget(self.preview_button)
        right_layout.addLayout(preview_heading)
        self.preview = _FigurePreview()
        right_layout.addWidget(self.preview, 1)
        self.source_summary = QLabel(self._source_summary())
        self.source_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.source_summary.setWordWrap(True)
        self.source_summary.setProperty("role", "muted")
        right_layout.addWidget(self.source_summary)
        self.data_notice = QLabel()
        self.data_notice.setWordWrap(True)
        self.data_notice.setProperty("role", "muted")
        self.data_notice.hide()
        right_layout.addWidget(self.data_notice)
        self.source_toggle = QToolButton()
        self.source_toggle.setText("查看来源与适用范围")
        self.source_toggle.setCheckable(True)
        right_layout.addWidget(self.source_toggle)
        self.source_details = QPlainTextEdit(self._source_details())
        self.source_details.setReadOnly(True)
        self.source_details.setMaximumHeight(135)
        self.source_details.hide()
        right_layout.addWidget(self.source_details)
        splitter.addWidget(right)
        splitter.setSizes([310, 740])
        splitter.setStretchFactor(1, 1)
        body.addWidget(splitter, 1)

        self.error_details = QPlainTextEdit()
        self.error_details.setReadOnly(True)
        self.error_details.setMaximumHeight(75)
        self.error_details.hide()
        body.addWidget(self.error_details)
        footer = QHBoxLayout()
        self.status = QLabel("准备预览…")
        self.status.setWordWrap(True)
        self.status.setMaximumHeight(58)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        footer.addWidget(self.status, 1)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.hide()
        self.export_button = QPushButton("导出图像＋数据…")
        self.export_button.setProperty("primary", True)
        self.export_button.setEnabled(False)
        self.close_button = QPushButton("关闭")
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.export_button)
        footer.addWidget(self.close_button)
        body.addLayout(footer)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self.render_preview)
        self.preview.viewport_changed.connect(self._preview_resized)
        self._load_preferences()
        self.size_preset.currentIndexChanged.connect(self._preset_changed)
        self.width_mm.valueChanged.connect(self._dimensions_changed)
        self.height_mm.valueChanged.connect(self._dimensions_changed)
        for widget in (self.plot_kind, self.language, self.palette, self.y_scale, self.dpi_combo):
            widget.currentIndexChanged.connect(self._changed)
        for widget in (self.title_edit, self.x_label, self.y_label):
            widget.textChanged.connect(self._changed)
        for widget in (self.font_size, self.line_width):
            widget.valueChanged.connect(self._changed)
        self.grid.toggled.connect(self._changed)
        self.markers.toggled.connect(self._changed)
        self.plot_kind.currentIndexChanged.connect(self._plot_changed)
        self.language.currentIndexChanged.connect(self._labels_changed)
        self.advanced_toggle.toggled.connect(self._toggle_advanced)
        self.source_toggle.toggled.connect(self.source_details.setVisible)
        self.reset_button.clicked.connect(self.restore_defaults)
        self.preview_button.clicked.connect(self.render_preview)
        self.cancel_button.clicked.connect(self.cancel_pending)
        self.export_button.clicked.connect(self.choose_export)
        self.close_button.clicked.connect(self.reject)
        self.format_combo.currentIndexChanged.connect(self._format_changed)
        self._loading = False
        self._format_changed()
        self._labels_changed()
        if self.descriptors:
            QTimer.singleShot(0, self.render_preview)
        else:
            self.controls.setEnabled(False)
            self.preview_button.setEnabled(False)
            self.preview.setText("当前结果没有可绘制的数值序列。\n请先完成计算，或导入含数值序列的引擎输出。")
            self.status.setText("暂无可绘图数据")

    @staticmethod
    def _number(minimum, maximum, value, decimals, suffix):
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setValue(value)
        widget.setSuffix(suffix)
        widget.setSingleStep(.1 if decimals else 1)
        widget.setMinimumWidth(100)
        widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.PlusMinus)
        return widget

    def _source_summary(self):
        engine = str(self.result.get("engine") or "未知引擎").upper()
        status = {"passed": "求解终止检查通过", "warning": "存在待核查项", "failed": "求解检查未通过",
                  "not_checked": "尚未检查求解状态"}.get(self.result.get("scientific_status"), "未提供求解状态")
        complete = "计算已结束" if self.result.get("execution_complete") else "未确认计算完整结束"
        return f"来源：{engine}解析结果 · {complete} · {status}"

    def _source_details(self):
        lines = [self._source_summary()]
        for key, value in self.context.items():
            lines.append(f"{key}：{value}")
        metadata = self.result.get("metadata") or {}
        for key in ("source_name", "source_sha256", "energy_definition", "unit_style"):
            if metadata.get(key):
                lines.append(f"{key}：{metadata[key]}")
        lines.extend(["", "图像使用当前解析结果的快照，不平滑或补造数值；按可核实的计算阶段分段。",
                      "求解终止通过不代表参数收敛、基态或模型适用性已验证。",
                      "此入口仅绘制已有数值序列；能带、态密度等需要相应计算和解析数据。",
                      "修改轴标签只改变显示文字，不换算数值单位。导出记录保留原始单位与求解状态。"])
        lines.extend(str(item) for item in self.result.get("warnings", []))
        return "\n".join(lines)

    def _toggle_advanced(self, checked):
        self.advanced.setVisible(checked)
        self.advanced_toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

    def _format_changed(self, *_):
        self.export_button.setText(f"导出{self.format_combo.currentData().upper()}＋数据…")

    def _labels_changed(self, *_):
        descriptor = next((item for item in self.descriptors if item.key == self.plot_kind.currentData()), None)
        if descriptor:
            chinese = self.language.currentData() == "zh"
            self.x_label.setPlaceholderText(descriptor.x_label_zh if chinese else descriptor.x_label)
            self.y_label.setPlaceholderText(descriptor.y_label_zh if chinese else descriptor.y_label)
            unit = descriptor.unit or "原始单位待核实"
            self.unit_notice.setText(f"数据原始单位：{unit}。自定义标签不换算数值；请保留正确单位。")

    def _plot_changed(self, *_):
        # Never carry a custom energy label into a temperature or SCF figure.
        self.x_label.clear()
        self.y_label.clear()
        self._labels_changed()

    def _preset_changed(self, *_):
        size = {"single": (85, 65), "double": (180, 110)}.get(self.size_preset.currentData())
        if size:
            self._loading = True
            self.width_mm.setValue(size[0])
            self.height_mm.setValue(size[1])
            self._loading = False
        self._changed()

    def _dimensions_changed(self, *_):
        if self._loading:
            return
        preset = {(85., 65.): "single", (180., 110.): "double"}.get((self.width_mm.value(), self.height_mm.value()), "custom")
        self.size_preset.blockSignals(True)
        self.size_preset.setCurrentIndex(self.size_preset.findData(preset))
        self.size_preset.blockSignals(False)
        self._changed()

    def plot_settings(self):
        return PlotSettings(plot_key=self.plot_kind.currentData(), width_mm=self.width_mm.value(),
                            height_mm=self.height_mm.value(), dpi=self.dpi_combo.currentData(),
                            language=self.language.currentData(), font_size=self.font_size.value(),
                            line_width=self.line_width.value(), title=self.title_edit.text().strip(),
                            x_label=self.x_label.text().strip(), y_label=self.y_label.text().strip(),
                            palette=self.palette.currentData(), show_grid=self.grid.isChecked(),
                            show_markers=self.markers.isChecked(), y_scale=self.y_scale.currentData())

    def _load_preferences(self):
        if self.preferences is None or not self.descriptors:
            return
        try:
            raw = json.loads(str(self.preferences.value("publication/style", "{}")))
            raw["plot_key"] = self.descriptors[0].key
            validated = PlotSettings(**raw)
        except (ValueError, TypeError):
            return
        self.width_mm.setValue(validated.width_mm)
        self.height_mm.setValue(validated.height_mm)
        self.font_size.setValue(validated.font_size)
        self.line_width.setValue(validated.line_width)
        for widget, value in ((self.language, validated.language), (self.palette, validated.palette),
                              (self.y_scale, validated.y_scale), (self.dpi_combo, validated.dpi)):
            widget.setCurrentIndex(widget.findData(value))
        self.grid.setChecked(validated.show_grid)
        self.markers.setChecked(validated.show_markers)
        self.size_preset.setCurrentIndex(self.size_preset.findData(
            {(85., 65.): "single", (180., 110.): "double"}.get((validated.width_mm, validated.height_mm), "custom")))
        export_format = str(self.preferences.value("publication/format", "pdf"))
        if self.format_combo.findData(export_format) >= 0:
            self.format_combo.setCurrentIndex(self.format_combo.findData(export_format))

    def _save_preferences(self, settings, path=None):
        if self.preferences is None:
            return
        # A new figure must not inherit another result's title, axes or data key.
        style = settings.model_dump(exclude={"plot_key", "title", "x_label", "y_label"})
        self.preferences.setValue("publication/style", json.dumps(style, ensure_ascii=False))
        self.preferences.setValue("publication/format", Path(path).suffix.lstrip(".") if path is not None
                                  else self.format_combo.currentData())
        if path is not None:
            self.preferences.setValue("publication/directory", str(Path(path).parent))
        self.preferences.sync()

    def restore_defaults(self):
        if self._pending and self._mode == "export":
            return
        self._loading = True
        self.width_mm.setValue(85)
        self.height_mm.setValue(65)
        self.size_preset.setCurrentIndex(0)
        self.language.setCurrentIndex(0)
        self.title_edit.clear()
        self.x_label.clear()
        self.y_label.clear()
        self.font_size.setValue(9)
        self.line_width.setValue(1.2)
        self.palette.setCurrentIndex(0)
        self.y_scale.setCurrentIndex(0)
        self.grid.setChecked(False)
        self.markers.setChecked(True)
        self.format_combo.setCurrentIndex(0)
        self.dpi_combo.setCurrentIndex(0)
        self._loading = False
        self._changed()

    def _changed(self, *_):
        if self._loading or not self.descriptors:
            return
        self.export_button.setEnabled(False)
        self.status.setText("设置已修改，即将更新预览…")
        if self._pending:
            self._rerun = True
            self._cancel_event.set()
        else:
            self._timer.start()

    def _start(self, mode, function, settings):
        if self._pending:
            return
        self._timer.stop()
        self._pending = True
        self._mode = mode
        self._active_settings = settings
        self._cancel_event = threading.Event()
        event = self._cancel_event
        self._rerun = False
        self.error_details.hide()
        self.error_details.clear()
        self.export_button.setEnabled(False)
        self.preview_button.setEnabled(False)
        # Preview is interruptible: typing must retain its focus and newer
        # edits supersede the in-flight result. Export freezes its snapshot.
        self.controls.setEnabled(mode != "export")
        self.cancel_button.setText("取消导出" if mode == "export" else "取消预览")
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.status.setText("正在导出图像、CSV和来源记录…" if mode == "export" else "正在绘制真实数据…")
        self._job = _PlotJob(lambda: function(event))
        self._job.signals.finished.connect(self._finished)
        QThreadPool.globalInstance().start(self._job)

    def render_preview(self):
        if self._pending or not self.descriptors or self._closing:
            return
        try:
            settings = self.plot_settings()
        except ValueError as error:
            self._error(error)
            return
        result = self.result
        ratio = self.preview.devicePixelRatioF()
        dpi = _preview_dpi(settings, self.preview.width() * ratio, self.preview.height() * ratio)

        def render(event):
            image, info = render_preview_png(result, settings, dpi=dpi, cancel_event=event, include_info=True)
            return {"image": image, "info": info, "preview_dpi": dpi}

        self._start("preview", render, settings)

    def _preview_resized(self):
        if self._loading or self._pending or self._closing or self._preview_settings is None:
            return
        ratio = self.preview.devicePixelRatioF()
        settings = PlotSettings(**self._preview_settings)
        wanted = _preview_dpi(settings, self.preview.width() * ratio, self.preview.height() * ratio)
        if wanted > self._preview_render_dpi + 20:
            self._timer.start()

    def _error(self, error):
        self.status.setText("操作未完成；设置与已有预览已保留，可重试。")
        self.error_details.setPlainText(str(error))
        self.error_details.show()

    def _finished(self, value, error, cancelled):
        mode, settings = self._mode, self._active_settings
        self._pending = False
        self._job = None
        self.controls.setEnabled(True)
        self.preview_button.setEnabled(bool(self.descriptors))
        self.cancel_button.hide()
        if mode == "export" and value is not None and not error:
            self.last_export = value
            self._save_preferences(settings, value.image)
            self.status.setText(f"已导出3个文件：{value.image.name}、数据CSV及来源JSON。")
            self.status.setToolTip("\n".join(str(path) for path in value.paths))
        elif cancelled:
            self.status.setText("已取消；设置与已有预览已保留。")
        elif error:
            self._error(error)
        elif mode == "preview" and not self._closing and not self._rerun:
            try:
                self.preview.set_image(value["image"])
                self._preview_render_dpi = value["preview_dpi"]
                info = value["info"]
                extra = []
                if info.get("points_only"):
                    extra.append("阶段或缺失记录边界不完整：本图仅显示数据点。")
                if info.get("descriptor", {}).get("unit_trust") != "verified":
                    extra.append("原始单位未核实，数值未作单位换算。")
                if any("Nonpositive records" in note for note in info.get("notes", [])):
                    extra.append("对数轴不显示非正数；这些记录仍保留在CSV中。")
                self.data_notice.setText("\n".join(extra))
                self.data_notice.setVisible(bool(extra))
                self.source_details.setPlainText(self._source_details() + "\n\n当前图像的数据说明：\n"
                                                 + "\n".join(info.get("notes", [])))
                self._preview_settings = settings.model_dump()
                self._save_preferences(settings)
                self.status.setText(f"预览已更新 · {settings.width_mm:g}×{settings.height_mm:g}mm · 未平滑数据")
            except ValueError as exc:
                self._error(exc)
        try:
            preview_current = self._preview_settings is not None and self._preview_settings == self.plot_settings().model_dump()
        except ValueError:
            preview_current = False
        self.export_button.setEnabled(preview_current)
        if self._closing:
            super().done(QDialog.DialogCode.Rejected)
        elif self._rerun:
            self._timer.start()
        else:
            self._preview_resized()

    def cancel_pending(self):
        if self._pending:
            self._cancel_event.set()
            self._rerun = False
            self.cancel_button.setEnabled(False)
            self.status.setText("正在取消；导出若已进入文件提交阶段，将先完成该次提交。")

    def choose_export(self):
        if self._pending or not self.export_button.isEnabled():
            return
        suffix = self.format_combo.currentData()
        directory = str(self.preferences.value("publication/directory", "")) if self.preferences is not None else ""
        suggested = Path(directory) / f"{self.plot_kind.currentData()}.{suffix}"
        path, _ = QFileDialog.getSaveFileName(self, "导出科研图像、数据与来源记录", str(suggested),
                                            f"{suffix.upper()}文件 (*.{suffix})",
                                            options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != f".{suffix}":
            destination = destination.with_suffix(f".{suffix}")
        files = (destination, destination.with_suffix(".csv"), destination.with_suffix(".plot.json"))
        existing = [item for item in files if item.exists()]
        if existing:
            message = "将导出以下3个文件：\n" + "\n".join(str(item) for item in files)
            message += "\n\n其中将覆盖：\n" + "\n".join(item.name for item in existing)
            message += "\n\n只有确认后才会替换；取消不会改变这些文件。"
            reply = QMessageBox.question(self, "确认导出覆盖范围", message,
                                         QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                         QMessageBox.StandardButton.No)
            if reply != QMessageBox.StandardButton.Yes:
                return
        self.export_to(destination)

    def export_to(self, path):
        """Run after the UI has selected a path and reviewed any overwrite."""
        if self._pending or not self.export_button.isEnabled():
            return
        settings = self.plot_settings()
        result, context = self.result, self.context
        self._start("export", lambda event: export_plot(result, settings, path, context=context,
                                                        cancel_event=event), settings)

    def done(self, result):
        self._timer.stop()
        if self._pending:
            self._closing = True
            self.close_button.setEnabled(False)
            self.cancel_pending()
            return
        if self._preview_settings is not None:
            self._save_preferences(PlotSettings(**self._preview_settings))
        super().done(result)

    def closeEvent(self, event):
        if self._pending:
            event.ignore()
            self.done(QDialog.DialogCode.Rejected)
        else:
            super().closeEvent(event)
