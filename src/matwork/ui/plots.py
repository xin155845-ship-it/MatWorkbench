"""Plots only parsed scientific data; empty results stay visibly empty."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from matplotlib import rcParams
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from matwork.ui.plot_canvas import ResponsiveFigureCanvas

LABELS = {
    "energy_ev": "能量（eV）", "energy": "能量（引擎原始单位）", "temperature_k": "温度（K）",
    "temperature": "温度（K）", "pressure_bar": "压力（bar）", "pressure": "压力（引擎原始单位）",
    "scf_accuracy_ry": "SCF残差（Ry）", "scf_error_ry": "SCF残差（Ry）", "scf_iterations": "SCF迭代数",
    "max_force_ev_a": "最大受力（eV/Å）", "potential_energy_ev": "势能（eV）", "total_energy_ev": "总能量（eV）",
    "step": "步数", "steps": "步数", "time_ps": "时间（ps）", "iteration": "迭代步", "volume_a3": "体积（Å³）",
    "Temp": "温度（K）", "TotEng": "总能量（原始单位）", "PotEng": "势能（原始单位）", "Press": "压力（原始单位）", "Step": "步数",
}


class ResultsPlot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        rcParams['font.family'] = ['Microsoft YaHei', 'Microsoft YaHei UI', 'DejaVu Sans']
        rcParams['axes.unicode_minus'] = False
        self.series: dict[str, list[float]] = {}
        from matwork.ui.style import theme_tokens
        self.theme = theme_tokens()
        self.payload = {}
        self.plot_context = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 8)
        top = QHBoxLayout()
        self.summary = QLabel("尚无结果 · 运行计算或导入已有计算输出后显示")
        self.summary.setWordWrap(True)
        self.summary.setProperty("role", "muted")
        top.addWidget(self.summary, 1)
        export = QPushButton("导出数据CSV")
        export.clicked.connect(self.export_csv)
        top.addWidget(export)
        self.publication_button = QPushButton("科研绘图…")
        self.publication_button.setProperty("primary", True)
        self.publication_button.setToolTip("预览论文版式，导出PDF、SVG或PNG及数据与来源记录")
        self.publication_button.setEnabled(False)
        self.publication_button.clicked.connect(self.open_publication_plot)
        top.addWidget(self.publication_button)
        layout.addLayout(top)
        selectors = QHBoxLayout()
        selectors.addWidget(QLabel("横轴"))
        self.x_combo = QComboBox()
        selectors.addWidget(self.x_combo)
        selectors.addWidget(QLabel("纵轴"))
        self.y_combo = QComboBox()
        selectors.addWidget(self.y_combo, 1)
        self.notice = QLabel()
        self.notice.setProperty("role", "muted")
        selectors.addWidget(self.notice)
        layout.addLayout(selectors)
        self.figure = Figure(figsize=(8, 3), dpi=100, facecolor="#ffffff", layout="constrained")
        self.canvas = ResponsiveFigureCanvas(self.figure)
        layout.addWidget(self.canvas, 1)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        translated = {"Home": ("适应图像", "恢复初始视图"), "Back": ("后退", "返回上一视图"), "Forward": ("前进", "转到下一视图"), "Pan": ("平移", "拖动平移；右键可调整比例"), "Zoom": ("缩放", "框选需要放大的区域"), "Subplots": ("子图布局", "调整子图边距与间距"), "Customize": ("曲线设置", "调整轴与曲线显示"), "Save": ("保存图像", "保存当前图像文件")}
        for action in self.toolbar.actions():
            if action.text() in translated:
                label, tooltip = translated[action.text()]
                action.setText(label)
                action.setToolTip(tooltip)
        layout.addWidget(self.toolbar)
        self.x_combo.currentIndexChanged.connect(self.draw)
        self.y_combo.currentIndexChanged.connect(self.draw)
        self.draw()

    def _energy_name(self):
        definition = str(self.payload.get("metadata", {}).get("energy_definition") or "").lower()
        if "potential energy" in definition:
            return "势能"
        if "total energy" in definition:
            return "总能量"
        if not definition:
            return {"qe": "总能量", "lammps": "势能"}.get(self.payload.get("engine"), "能量")
        return "能量"

    def _series_label(self, key):
        return self._energy_name() + "（eV）" if key == "energy_ev" else LABELS.get(key, key)

    def set_result(self, result, *, context=None):
        if hasattr(result, "model_dump"):
            result = result.model_dump()
        result = result or {}
        self.plot_context = {key: result[key] for key in ("project_id", "structure_id", "source_id")
                             if result.get(key) is not None}
        if result.get("run_id") or result.get("id"):
            self.plot_context["run_id"] = result.get("run_id") or result["id"]
        self.plot_context.update({key: value for key, value in (context or {}).items()
                                  if key in {"run_id", "source_id", "project_id", "structure_id"}
                                  and value is not None})
        nested = result.get("parsed_result") or result.get("result") or result.get("parsed")
        if isinstance(nested, dict):
            result = nested
        self.payload = result
        from matwork.science.plotting import available_plots
        self.publication_button.setEnabled(bool(available_plots(result)))
        self.series = {}
        for key, values in result.get("series", {}).items():
            if isinstance(values, (list, tuple)) and values:
                try:
                    array = np.asarray(values, dtype=float)
                    if array.ndim == 1:
                        self.series[key] = array.tolist()
                except (ValueError, TypeError):
                    pass
        energy = result.get("energy_ev")
        status = {"not_checked": "尚未求解检查", "passed": "求解终止通过", "warning": "有待核查", "failed": "求解检查未通过"}.get(result.get("scientific_status"), "已解析")
        summary = f"{result.get('engine', '').upper()}  ·  {status}"
        if energy is not None:
            summary += f"  ·  {self._energy_name()} {energy:.8g}eV"
        if result.get("max_force_ev_a") is not None:
            summary += f"  ·  最大受力 {result['max_force_ev_a']:.5g}eV/Å"
        self.summary.setText(summary if result else "尚无结果 · 运行计算或导入已有计算输出后显示")
        self.summary.setToolTip("求解终止通过不代表参数收敛、基态或模型适用性已验证。\n" + "\n".join(str(w) for w in result.get("warnings", [])))
        self.x_combo.blockSignals(True)
        self.y_combo.blockSignals(True)
        self.x_combo.clear()
        self.y_combo.clear()
        self.x_combo.addItem("数据序号", "__index__")
        for key in self.series:
            label = self._series_label(key)
            self.x_combo.addItem(label, key)
            self.y_combo.addItem(label, key)
        y_keys = list(self.series)
        desired = next((key for key in ("scf_accuracy_ry", "scf_error_ry", "energy_ev", "temperature_k", "TotEng") if key in self.series), None)
        if desired:
            self.y_combo.setCurrentIndex(y_keys.index(desired))
        self.x_combo.blockSignals(False)
        self.y_combo.blockSignals(False)
        self.draw()

    def draw(self, *_):
        t = self.theme
        self.figure.clear()
        self.figure.set_facecolor(t.surface)
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(t.surface)
        for spine in ax.spines.values():
            spine.set_color(t.border)
        ax.tick_params(colors=t.muted, labelsize=8)
        ax.grid(True, color=t.border, linewidth=0.6, alpha=.65)
        key = self.y_combo.currentData()
        if key not in self.series:
            ax.text(0.5, 0.55, "还没有计算数据", transform=ax.transAxes, ha="center", va="center", fontsize=13, color="#9bafbf")
            ax.text(0.5, 0.40, "运行计算或导入已有引擎日志后显示", transform=ax.transAxes, ha="center", color="#a7b8c6", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            self.notice.setText("仅显示真实解析数据")
        else:
            y = np.asarray(self.series[key], dtype=float)
            x_key = self.x_combo.currentData()
            x = np.asarray(self.series.get(x_key, []), dtype=float)
            if len(x) != len(y):
                x = np.arange(1, len(y) + 1)
                xlabel = "数据序号"
                self.notice.setText(f"{len(y)}个数据点 · 数据序号")
            else:
                xlabel = self._series_label(x_key)
                self.notice.setText(f"{len(y)}个数据点")
            mask = np.isfinite(x) & np.isfinite(y)
            phase_rows = np.asarray(self.series.get("phase_index", []), dtype=float)
            if (len(phase_rows) == len(y) and np.isfinite(phase_rows).all()
                    and (phase_rows == np.floor(phase_rows)).all()):
                # Split contiguous blocks, so reset_timestep and phase changes
                # never create a scientific curve between unrelated stages.
                boundaries = np.r_[0, np.flatnonzero(np.diff(phase_rows) != 0) + 1, len(y)]
                phases = self.payload.get("metadata", {}).get("phases", [])
                phase_labels = {"minimize": "最小化", "nvt": "NVT", "nve": "NVE", "npt": "NPT"}
                colors = ("#bd8735", "#087f8c", "#4267b2", "#8553a4")
                seen = set()
                for start, stop in zip(boundaries[:-1], boundaries[1:]):
                    phase = int(phase_rows[start])
                    name = phases[phase] if 0 <= phase < len(phases) else ""
                    label = phase_labels.get(name, name or (f"阶段{phase + 1}" if phase >= 0 else "未标记阶段"))
                    indices = np.arange(start, stop)[mask[start:stop]]
                    if not len(indices):
                        continue
                    ax.plot(x[indices], y[indices], color=colors[phase % len(colors)], linewidth=1.8,
                            marker="o" if len(y) < 70 else None, markersize=3,
                            label=label if label not in seen else "_nolegend_")
                    seen.add(label)
                if seen:
                    ax.legend(fontsize=8, frameon=False, loc="best", labelcolor=t.text)
                self.notice.setText(self.notice.text() + " · 按计算阶段分段")
            else:
                ax.plot(x[mask], y[mask], color=t.accent, linewidth=1.8, marker="o" if len(y) < 70 else None, markersize=3)
            if "scf" in str(key).lower() and mask.any() and (y[mask] > 0).all():
                ax.set_yscale("log")
            ax.set_xlabel(xlabel, fontsize=9, color=t.text)
            ax.set_ylabel(self._series_label(key), fontsize=9, color=t.text)
        self.canvas.draw_idle()

    def set_theme(self, tokens):
        self.theme = tokens
        self.draw()

    def export_csv(self):
        if not self.series:
            QMessageBox.information(self, "暂无数据", "请先运行计算或导入包含数值序列的输出文件。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出真实数值数据", "calculation-series.csv", "CSV文件 (*.csv)")
        if path:
            try:
                keys = list(self.series)
                with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(keys)
                    for index in range(max(map(len, self.series.values()))):
                        writer.writerow([self.series[key][index] if index < len(self.series[key]) else "" for key in keys])
            except OSError as exc:
                QMessageBox.warning(self, "导出失败", str(exc))

    def open_publication_plot(self):
        from matwork.science.plotting import available_plots
        from matwork.ui.publication_plot import PublicationPlotDialog

        if not available_plots(self.payload):
            QMessageBox.information(self, "暂无可绘图数据", "请先完成计算，或导入包含数值序列的引擎输出。")
            return
        window = self.window()
        dialog = PublicationPlotDialog(self.payload, window, settings=getattr(window, "settings", None),
                                       context=self.plot_context)
        dialog.exec()
