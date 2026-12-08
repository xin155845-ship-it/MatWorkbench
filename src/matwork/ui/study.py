"""Explicit-budget convergence studies and their actual persisted evidence."""
from __future__ import annotations

import json
from uuid import uuid4

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
)

from matwork.backend.studies import StudyRequest
from matwork.ui.workflows import ReviewDialog

STUDY_STATES = {"RUNNING": "进行中", "SUCCEEDED": "能量差满足条件", "EXHAUSTED": "计划点用完 · 未满足条件",
                "FAILED": "失败", "CANCELLED": "已请求停止", "NEEDS_ATTENTION": "待核对", "RESTORED": "恢复历史 · 只读"}


class ConvergenceStudyDialog(ReviewDialog):
    def __init__(self, window):
        super().__init__("自动参数收敛测试", window)
        self.service = window.service
        self.request = window._request()
        self.structure = window._structure.model_copy(deep=True)
        self.project_id = self.request.project_id
        self.records = []
        self.selected_id = None
        self.submitting_study_id = None
        self.body.addWidget(QLabel("固定结构与物理条件，逐项执行真实SCF；连续两次每原子能量差小于阈值时提前停止。"))
        note = QLabel("此处验证能量差条件。受力、带隙、表面能等目标性质仍须单独验证；不代表已训练参数预测器或保证更少SCF迭代。")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        self.body.addWidget(note)
        form = QFormLayout()
        self.variable = QComboBox()
        for text, name in (("波函数截断（同步保持电荷密度截断比例）", "ecutwfc_ry"),
                           ("电荷密度截断", "ecutrho_ry"), ("k点网格", "kpoints")):
            self.variable.addItem(text, name)
        form.addRow("扫描变量", self.variable)
        self.values = QLineEdit()
        self.values.setPlaceholderText("例如：40, 50, 60, 70 或 2x2x2, 4x4x4, 6x6x6")
        form.addRow("3—8个候选值", self.values)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(.000001, 1)
        self.tolerance.setDecimals(6)
        self.tolerance.setValue(.001)
        self.tolerance.setSuffix("eV/atom")
        form.addRow("能量差阈值", self.tolerance)
        self.budget = QLabel()
        self.budget.setWordWrap(True)
        self.budget.setProperty("role", "muted")
        form.addRow(self.budget)
        self.body.addLayout(form)
        self.variable.currentIndexChanged.connect(self.suggest_values)
        self.values.textChanged.connect(self.update_budget)
        self.suggest_values()
        actions = QHBoxLayout()
        self.start_button = QPushButton("预检并开始计算序列")
        self.start_button.setProperty("primary", True)
        self.start_button.clicked.connect(self.start_study)
        actions.addWidget(self.start_button)
        actions.addStretch()
        refresh = QPushButton("刷新记录")
        refresh.clicked.connect(self.refresh)
        actions.addWidget(refresh)
        self.stop_button = QPushButton("停止选中实验")
        self.stop_button.setProperty("danger", True)
        self.stop_button.clicked.connect(self.stop_study)
        actions.addWidget(self.stop_button)
        export = QPushButton("导出证据JSON…")
        export.clicked.connect(self.export)
        actions.addWidget(export)
        self.body.addLayout(actions)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["实验", "状态", "实际完成 / 计划上限", "更新时间"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.itemSelectionChanged.connect(self.select)
        self.body.addWidget(self.table, 1)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(190)
        self.body.addWidget(self.details)
        self.body.addLayout(self.footer)
        self.timer = QTimer(self)
        self.timer.setInterval(5000)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self._restore_form()
        self.variable.currentIndexChanged.connect(self._save_form)
        self.values.textChanged.connect(self._save_form)
        self.tolerance.valueChanged.connect(self._save_form)
        QTimer.singleShot(0, self.refresh)

    def _save_form(self, *_):
        self.save_draft("study", "form", json.dumps({"variable": self.variable.currentData(),
            "values": self.values.text(), "tolerance": self.tolerance.value()}, ensure_ascii=False))

    def _restore_form(self):
        try:
            values = json.loads(str(self.draft_value("study", "form", "{}")))
            if not isinstance(values, dict):
                raise ValueError("实验草稿应为对象")
            if not values:
                return
            self.variable.setCurrentIndex(max(0, self.variable.findData(values.get("variable"))))
            self.values.setText(str(values.get("values", self.values.text())))
            self.tolerance.setValue(float(values.get("tolerance", .001)))
        except (ValueError, TypeError):
            self.save_draft("study", "form_recovery", self.draft_value("study", "form"))
            self.status.setText("实验草稿无法读取；原始草稿已保留，请重新核对候选值。")

    def suggest_values(self, *_):
        variable = self.variable.currentData()
        if variable == "kpoints":
            mesh = self.request.qe.kpoints
            values = ["x".join(str(v + step if self.structure.pbc[i] else 1)
                                 for i, v in enumerate(mesh)) for step in (0, 2, 4, 6)]
        else:
            base = getattr(self.request.qe, variable)
            step = 10 if variable == "ecutwfc_ry" else 80
            values = [f"{base + i * step:g}" for i in range(4)]
        self.values.setText(", ".join(values))

    def parsed_values(self):
        tokens = [s.strip() for s in self.values.text().replace("，", ",").split(",") if s.strip()]
        if self.variable.currentData() == "kpoints":
            return [[int(v.strip()) for v in token.lower().replace("×", "x").split("x")] for token in tokens]
        return [float(token) for token in tokens]

    def update_budget(self):
        try:
            count = len(self.parsed_values())
            hours = count * self.request.resources.max_attempt_seconds / 3600
            text = f"计划上限{count}次计算 · 串行执行 · 每次最多{self.request.resources.max_attempt_seconds / 3600:g}小时 · 合计预算上限{hours:g}小时（非耗时预测）"
        except ValueError:
            text = "候选值格式尚未完成。"
        self.budget.setText(text + "\n关闭此窗口不会停止实验；使用“停止选中实验”可停止继续提交。")

    def start_study(self):
        try:
            payload = StudyRequest(workflow=self.request, variable=self.variable.currentData(),
                                   values=self.parsed_values(), energy_tolerance_ev_atom=self.tolerance.value())
            identity = payload.model_dump(mode="json", exclude={"study_id"})
            identity["workflow"].pop("submission_id", None)
            fingerprint = json.dumps(identity, sort_keys=True, ensure_ascii=False)
            settings = self.owner_window.settings
            references = json.loads(settings.value("pending_studies", "{}"))
            ids = references.setdefault(fingerprint, {"study_id": str(uuid4()), "submission_id": str(uuid4())})
            raw = payload.model_dump()
            raw["study_id"] = ids["study_id"]
            raw["workflow"]["submission_id"] = ids["submission_id"]
            payload = StudyRequest.model_validate(raw)
            settings.setValue("pending_studies", json.dumps(references, ensure_ascii=False))
            settings.sync()
            self.submitting_study_id = payload.study_id
        except Exception as error:
            self.status.setText("实验未启动：" + str(error))
            return
        def done(record):
            self.selected_id = record["id"]
            self.status.setText(record["message"])
            # Keep the request ID across repeated clicks, transport loss and reopening.
            self.refresh()
        self.start_job(lambda event: self.service.create_study(payload), done, "预检并提交实验", (self.start_button,), retain_result=True)

    def refresh(self):
        if self._pending:
            return
        self.start_job(lambda event: self.service.list_studies(self.project_id), self.show_records, "读取实际实验记录")

    def show_records(self, records):
        self.records = records
        self.table.blockSignals(True)
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            completed = sum(p.get("energy_ev") is not None for p in record["points"])
            values = (record["request"]["title"], STUDY_STATES.get(record["state"], record["state"]),
                      f"{completed} / {len(record['request']['values'])}", record["updated_at"][:19].replace("T", " "))
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, record["id"])
                self.table.setItem(row, column, item)
            if record["id"] == self.selected_id:
                self.table.selectRow(row)
        self.table.blockSignals(False)
        if self.selected_id is None and records:
            self.table.selectRow(0)
        self.select()
        self.status.setText(f"当前项目共{len(records)}个实验 · 显示来自实际记录")

    def select(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.records):
            self.stop_button.setEnabled(False)
            return
        record = self.records[row]
        self.selected_id = record["id"]
        self.stop_button.setEnabled(record["state"] in {"RUNNING", "NEEDS_ATTENTION"} and not record.get("read_only"))
        lines = [record["message"], f"实验ID：{record['id']}"]
        for point in record["points"]:
            energy = "尚无有效能量" if point.get("energy_ev") is None else f"{point['energy_ev']:.10f}eV"
            lines.append(f"点{point['index'] + 1} · {point['value']} · {point['state']} · {energy}\n任务ID：{point.get('run_id') or '待提交'}")
        assessment = record.get("assessment")
        if assessment:
            lines.append("相邻能量差（eV/atom）：" + str(assessment.get("deltas_ev_atom", [])))
            lines.append(assessment.get("reason", ""))
        self.details.setPlainText("\n".join(lines))

    def stop_study(self):
        if self.selected_id:
            selected = self.selected_id
            self.start_job(lambda event: self.service.cancel_study(selected), lambda _: self.refresh(), "停止实验扩展", (self.stop_button,))

    def export(self):
        if not self.selected_id:
            self.status.setText("请先选择一个实验。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出实际收敛证据", "convergence-study.json", "JSON文件 (*.json)")
        if path:
            selected = self.selected_id
            self.start_job(lambda event: self.service.export_study(selected, path),
                           lambda _: self.status.setText("已导出实验记录与实际任务证据。"), "导出证据")

    def done(self, result):
        self.timer.stop()
        self._save_form()
        super().done(result)

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()
        QTimer.singleShot(0, self.refresh)

    def cancel_pending(self):
        was_pending = self._pending
        super().cancel_pending()
        if was_pending:
            self.status.setText("已停止等待响应，后台实验可能已创建并继续运行。请刷新记录，选中实验后点击“停止选中实验”。" +
                                (f"\n本次实验ID：{self.submitting_study_id}" if self.submitting_study_id else ""))
