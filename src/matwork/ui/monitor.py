"""Compact real-output monitors; no interpolated atoms or invented percentages."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from matwork.models import Structure
from matwork.science.telemetry import energy_export
from matwork.ui.design_tokens import typography
from matwork.ui.plot_canvas import ResponsiveFigureCanvas
from matwork.ui.style import theme_tokens
from matwork.ui.viewer import StructureViewer


def replace_text(editor, text, *, follow=None):
    """Refresh a read-only view without stealing selection, scroll or focus.

    ``follow=None`` follows only when already at the end. Explicit follow still
    yields to a selection or an upward scroll; readers control their position.
    Qt cursor offsets count UTF-16 units, rather than Python characters.
    """
    if editor.toPlainText() == text:
        return
    scroll = editor.verticalScrollBar()
    position, end = scroll.value(), scroll.value() >= scroll.maximum() - 3
    cursor = editor.textCursor()
    end = end and not cursor.hasSelection() and follow is not False
    anchor, point = cursor.anchor(), cursor.position()
    horizontal = editor.horizontalScrollBar().value()
    editor.setPlainText(text)
    limit = editor.document().characterCount() - 1
    cursor.setPosition(min(anchor, limit))
    cursor.setPosition(min(point, limit), cursor.MoveMode.KeepAnchor)
    editor.setTextCursor(cursor)
    scroll.setValue(scroll.maximum() if end else position)
    editor.horizontalScrollBar().setValue(horizontal)


class RunMonitor(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.run_id = None
        self.fingerprint = None
        self.observed_at = None
        self.frame_available = False
        self._frame_signature = None
        self._pending_frame = None
        self._frame_visible = False
        self._run_state = None
        self._engine = None
        self._series_signature = None
        self._has_chart_data = False
        self.tokens = theme_tokens()
        self.latest = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        self.state = QLabel("选择任务")
        self.state.setTextFormat(Qt.TextFormat.PlainText)
        self.state.setWordWrap(True)
        layout.addWidget(self.state)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.detail = QLabel("—")
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setProperty("role", "muted")
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        self.viewer = StructureViewer()
        self.viewer.compact = True
        self.viewer.title.hide()
        self.viewer.setMinimumSize(280, 180)
        self.viewer.vtk.setMinimumHeight(130)
        self.frame_label = QLabel("等待结构帧")
        self.frame_label.setProperty("role", "muted")
        self.frame_panel = QWidget()
        self.frame_panel.installEventFilter(self)
        frame_layout = QVBoxLayout(self.frame_panel)
        frame_layout.setContentsMargins(0, 0, 0, 0)
        frame_layout.addWidget(self.frame_label)
        frame_layout.addWidget(self.viewer, 1)
        self.chart_panel = QWidget()
        chart_layout = QVBoxLayout(self.chart_panel)
        chart_layout.setContentsMargins(4, 4, 4, 4)
        self.energy_tabs = QTabWidget()
        plot_panel = QWidget()
        plot_layout = QVBoxLayout(plot_panel)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        self.metric_selector = QComboBox()
        self.metric_selector.addItem("总能量（eV）", "energy_ev")
        self.metric_selector.addItem("SCF残差（Ry）", "scf_error_ry")
        self.metric_selector.addItem("温度（K）", "temperature_k")
        self.metric_selector.currentIndexChanged.connect(self.draw)
        plot_layout.addWidget(self.metric_selector)
        self.chart_empty = QLabel()
        self.chart_empty.setProperty("role", "muted")
        self.chart_empty.setWordWrap(True)
        self.chart_empty.setContentsMargins(8, 12, 8, 12)
        plot_layout.addWidget(self.chart_empty)
        self.figure = Figure(figsize=(3.4, 2), dpi=100, layout="constrained")
        self.canvas = ResponsiveFigureCanvas(self.figure)
        self.canvas.setMinimumSize(240, 150)
        plot_layout.addWidget(self.canvas, 1)
        self.energy_text = QPlainTextEdit()
        self.energy_text.setPlaceholderText("等待实际迭代输出")
        self.energy_tabs.addTab(plot_panel, "曲线")
        self.energy_tabs.addTab(self.energy_text, "迭代数据")
        chart_layout.addWidget(self.energy_tabs, 1)
        actions = QHBoxLayout()
        copy = QPushButton("复制数据")
        copy.setProperty('quiet', True)
        copy.clicked.connect(lambda: QApplication.clipboard().setText(energy_export(self.latest)))
        export = QPushButton("导出…")
        export.setProperty('quiet', True)
        export.clicked.connect(self.export_energy)
        actions.addStretch(1)
        actions.addWidget(copy)
        actions.addWidget(export)
        chart_layout.addLayout(actions)
        self.chart_note = QLabel("等待输出")
        self.chart_note.setProperty("role", "muted")
        chart_layout.addWidget(self.chart_note)
        self.files = QTabWidget()
        self.follow_output = QCheckBox("跟随输出")
        self.follow_output.setChecked(True)
        self.follow_output.setToolTip("位于末尾时跟随新输出；选中文本或向上滚动时保持阅读位置")
        self.files.setCornerWidget(self.follow_output, Qt.Corner.TopRightCorner)
        input_panel = QWidget()
        input_layout = QVBoxLayout(input_panel)
        input_layout.setContentsMargins(4, 4, 4, 4)
        self.file_selector = QComboBox()
        self.file_selector.currentTextChanged.connect(self._file_changed)
        input_layout.addWidget(self.file_selector)
        self.code = QPlainTextEdit()
        self.data = QPlainTextEdit()
        self.raw_output = QPlainTextEdit()
        self.errors = QPlainTextEdit()
        for editor in (self.code, self.data, self.raw_output, self.energy_text, self.errors):
            editor.setReadOnly(True)
            editor.setProperty("code", True)
            editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.errors.setPlaceholderText("暂无错误")
        input_layout.addWidget(self.code, 1)
        self.files.addTab(input_panel, "提交输入")
        self.files.addTab(self.data, "实时数据")
        self.files.addTab(self.raw_output, "原始输出")
        self._input_files = {}
        self._application_errors = []
        self.age_timer = QTimer(self)
        self.age_timer.setInterval(1000)
        self.age_timer.timeout.connect(self._age)
        self.age_timer.start()
        self.chart_panel.installEventFilter(self)
        self.energy_tabs.currentChanged.connect(self._update_chart_height)
        QApplication.instance().installEventFilter(self)
        self.draw()

    def bind(self, run, original=None):
        previous_identity = (self.run_id, self._run_state, self._engine)
        if run["id"] != self.run_id:
            self.reset()
            self.run_id = run["id"]
            if original:
                self._queue_frame(original, "提交初态")
        self._engine = run.get("engine")
        self._input_files = (run.get("bundle") or {}).get("files", {})
        selected = self.file_selector.currentText()
        if list(self._input_files) != [self.file_selector.itemText(i) for i in range(self.file_selector.count())]:
            self.file_selector.blockSignals(True)
            self.file_selector.clear()
            self.file_selector.addItems(list(self._input_files))
            if selected in self._input_files:
                self.file_selector.setCurrentText(selected)
            self.file_selector.blockSignals(False)
        self._file_changed(self.file_selector.currentText())
        self._state(run["state"])
        if previous_identity != (self.run_id, self._run_state, self._engine) and not self._has_chart_data:
            self.draw()

    def eventFilter(self, watched, event):
        if watched is QApplication.instance() and event.type() == QEvent.Type.ApplicationFontChange:
            self.draw()
        if watched is getattr(self, "chart_panel", None) and event.type() == QEvent.Type.Resize:
            self._update_chart_height()
        if watched is self.frame_panel:
            if event.type() == QEvent.Type.Show:
                self.set_frame_visible(True)
            elif event.type() == QEvent.Type.Hide:
                self.set_frame_visible(False)
        return super().eventFilter(watched, event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in {QEvent.Type.FontChange, QEvent.Type.ApplicationFontChange} and hasattr(self, "chart_note"):
            self.draw()

    def set_frame_visible(self, visible: bool):
        """Dock/page integration hook: hidden views keep only the newest frame."""
        self._frame_visible = bool(visible)
        if self._frame_visible and self._pending_frame is not None:
            structure, signature, label = self._pending_frame
            self._pending_frame = None
            if signature != self._frame_signature:
                self.viewer.set_structure(Structure.model_validate(structure), reset_camera=not self.frame_available)
                self._frame_signature = signature
                self.frame_available = label != "提交初态"
                self.frame_label.setText(label)

    def _queue_frame(self, structure, label="最近完整结构帧"):
        payload = structure.model_dump(mode="json") if isinstance(structure, Structure) else structure
        signature = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        if signature == self._frame_signature:
            self._pending_frame = None
            return
        self._pending_frame = (payload, signature, label)
        if self._frame_visible:
            self.set_frame_visible(True)

    def _file_changed(self, name):
        replace_text(self.code, str(self._input_files.get(name, "")))

    def _state(self, state):
        from matwork.ui.window import STATES
        self.state.setText(STATES.get(state, state))
        self._run_state = state
        active = state in {"RUNNING", "PARSING", "SUBMITTED", "SUBMITTING", "VALIDATING"}
        self.progress.setRange(0, 0 if active else 1)
        if not active:
            self.progress.setValue(1 if state == "SUCCEEDED" else 0)
        self.progress.setToolTip("当前阶段；优化没有预先已知的总迭代数")

    def update_snapshot(self, value):
        if value.get("run_id") != self.run_id:
            return
        self.latest = value
        self.observed_at = value.get("observed_at")
        self._state(value.get("state", "UNKNOWN"))
        self._age()
        if value.get("fingerprint") != self.fingerprint:
            self.fingerprint = value.get("fingerprint")
            if value.get("structure"):
                self._queue_frame(value["structure"])
            series_signature = json.dumps([value.get("series"), value.get("truncated")], sort_keys=True)
            if series_signature != self._series_signature:
                self._series_signature = series_signature
                self.draw()
            replace_text(self.energy_text, energy_export(value))
            replace_text(self.raw_output, value.get("log", ""), follow=self.follow_output.isChecked())
            replace_text(self.errors, "\n\n".join(self._application_errors + value.get("errors", [])))
        data = {k: v for k, v in value.items() if k not in {"structure", "log", "fingerprint"}}
        replace_text(self.data, json.dumps(data, ensure_ascii=False, indent=2))
        if self.canvas.isHidden():
            self.draw()

    def disconnected(self, message):
        self.latest = {**self.latest, "stale": True, "message": message}
        self._age()
        self.draw()

    def add_application_error(self, message):
        self._application_errors = (self._application_errors + [message])[-100:]
        replace_text(self.errors, '\n\n'.join(self._application_errors + self.latest.get('errors', [])))

    def export_energy(self):
        if not self.latest.get("energy_rows"):
            self.chart_note.setText("尚无可导出的能量记录")
            return
        name, selected = QFileDialog.getSaveFileName(
            self, "导出当前能量快照", f"energy-{self.run_id}.csv",
            "CSV数据 (*.csv);;JSON数据 (*.json);;文本记录 (*.txt)")
        if not name:
            return
        suffix = Path(name).suffix.lower()
        if not suffix:
            suffix = ".json" if selected.startswith("JSON") else ".txt" if selected.startswith("文本") else ".csv"
            name += suffix
        try:
            Path(name).write_text(energy_export(self.latest, {".csv": "csv", ".json": "json"}.get(suffix, "text")),
                                  encoding="utf-8-sig" if suffix == ".csv" else "utf-8")
        except OSError as error:
            QMessageBox.warning(self, "导出失败", str(error))
            return
        self.chart_note.setText(f"已导出{len(self.latest['energy_rows'])}条记录")

    def _age(self):
        age = None
        try:
            if self.observed_at:
                age = max(0, int((datetime.now(timezone.utc) - datetime.fromisoformat(self.observed_at)).total_seconds()))
        except (ValueError, TypeError):
            pass
        active = self.latest.get("state") in {"RUNNING", "PARSING", "SUBMITTED", "SUBMITTING", "VALIDATING"}
        if self.latest.get("stale") or (active and age is not None and age > 30):
            text = "连接待恢复 · 保留最后数据"
        elif self.latest.get("available"):
            step = self.latest.get("iteration")
            text = (f"当前步 {step} · " if step is not None else "") + f"{age or 0}秒前读取"
        else:
            text = self.latest.get("message") or "等待输出"
        self.detail.setText(text)
        self.detail.setToolTip(self.latest.get("message", "") + "\n" + str(self.observed_at or ""))

    def draw(self, *_):
        self.figure.clear()
        tokens = self.tokens
        self.figure.set_facecolor(tokens.surface)
        key = self.metric_selector.currentData()
        values = (self.latest.get("series") or {}).get(key, [])
        font = QApplication.font()
        font_size = typography(font.pointSizeF() if font.pointSizeF() > 0 else 11).auxiliary
        try:
            y = np.asarray(values, dtype=float)
            y = np.where(np.isfinite(y), y, np.nan)
            if key == "scf_error_ry":
                y = np.where(y > 0, y, np.nan)
            valid = y.ndim == 1 and bool(np.isfinite(y).any())
        except (ValueError, TypeError):
            valid = False
        self.canvas.setVisible(valid)
        self.chart_empty.setVisible(not valid)
        self._has_chart_data = valid
        if not valid:
            if values:
                message = ("残差记录中无可绘制的正值，无法使用对数坐标；请查看原始数据。"
                           if key == "scf_error_ry" else "指标记录中无可绘制的有限数值；请查看原始数据。")
            else:
                message = self._empty_metric_message(key)
            self.chart_empty.setText(message)
            self.chart_note.setText("未绘制数据 · 可查看原始输出")
            self._update_chart_height()
            self.canvas.draw_idle()
            return
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(tokens.surface)
        ax.tick_params(colors=tokens.muted, labelsize=font_size)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(font.family())
        for spine in ax.spines.values():
            spine.set_color(tokens.border)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if values:
            if key == "scf_error_ry":
                ax.set_yscale("log")
            phases = (self.latest.get("series") or {}).get("phase_index", [])
            if len(phases) == len(y):
                boundaries = [0, *[i for i in range(1, len(y)) if phases[i] != phases[i-1]], len(y)]
                for start, end in zip(boundaries, boundaries[1:]):
                    ax.plot(np.arange(start + 1, end + 1), y[start:end], color=tokens.accent, linewidth=1.6, marker="o", markersize=3)
            else:
                ax.plot(np.arange(1, len(y) + 1), y, color=tokens.accent, linewidth=1.6, marker="o", markersize=3)
            ax.grid(alpha=.15)
            ax.set_xlabel("Sample", color=tokens.muted, fontsize=font_size, fontfamily=font.family())
            ax.set_ylabel({"energy_ev": "Energy (eV)", "scf_error_ry": "SCF error (Ry)",
                           "temperature_k": "Temperature (K)"}.get(key, key),
                          color=tokens.muted, fontsize=font_size, fontfamily=font.family())
        self.chart_note.setText(("近期输出 · " if self.latest.get("truncated") else "已读取输出 · ") + f"{len(values)}点")
        self.chart_note.setToolTip("实际输出采样顺序；SCF内迭代能量不是已收敛离子步能量")
        self._update_chart_height()
        self.canvas.draw_idle()

    def _update_chart_height(self, *_):
        if self._has_chart_data or self.energy_tabs.currentIndex() != 0:
            self.energy_tabs.setMaximumHeight(16777215)
            self.chart_panel.setMaximumHeight(16777215)
            return
        # Size the empty message from real text metrics, including font scaling,
        # rather than inheriting the hidden canvas/editor's large size hint.
        width = max(180, self.chart_panel.width() - 24)
        message_height = max(self.chart_empty.minimumSizeHint().height(), self.chart_empty.heightForWidth(width))
        tab_height = self.metric_selector.sizeHint().height() + message_height + self.energy_tabs.tabBar().sizeHint().height() + 20
        self.energy_tabs.setMaximumHeight(tab_height)
        layout = self.chart_panel.layout()
        margins = layout.contentsMargins()
        extra = sum(layout.itemAt(i).sizeHint().height() for i in range(1, layout.count()))
        self.chart_panel.setMaximumHeight(tab_height + extra + margins.top() + margins.bottom() + 2 * layout.spacing())

    def _empty_metric_message(self, key):
        engine = self.latest.get("engine") or self._engine
        if self.run_id is None:
            return "选择任务后显示实际输出。"
        if (key == "temperature_k" and engine == "qe") or (key == "scf_error_ry" and engine == "lammps"):
            return "此指标不适用于当前引擎；请选择其他指标。"
        if engine and engine not in {"qe", "lammps"}:
            return "当前引擎尚不支持此监控指标；请查看原始输出。"
        if self.latest.get("stale"):
            return "连接待恢复，暂未读取到可绘制数据。"
        state = self.latest.get("state") or self._run_state
        if state in {"FAILED", "CANCELLED", "CANCELED"}:
            return "任务失败或已取消，未读取到此指标；请查看错误与原始输出。"
        if state in {"SUCCEEDED", "COMPLETED"}:
            return "任务已结束，未解析到此指标；请检查原始输出。"
        if self.latest.get("available") and self.latest.get("log"):
            return "已有输出，尚无此指标的可绘制记录；可查看原始输出。"
        return "等待实际迭代输出后显示曲线。"

    def reset(self):
        self.run_id, self.fingerprint, self.observed_at = None, None, None
        self._frame_signature = self._series_signature = None
        self._pending_frame = None
        self._run_state = self._engine = None
        self.latest, self._input_files = {}, {}
        self.frame_available = False
        self.viewer.clear_structure()
        self.frame_label.setText("等待结构帧")
        for editor in (self.code, self.data, self.raw_output, self.energy_text, self.errors):
            editor.clear()
        replace_text(self.errors, '\n\n'.join(self._application_errors))
        self.file_selector.clear()
        self.state.setText("选择任务")
        self.detail.setText("—")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.draw()
