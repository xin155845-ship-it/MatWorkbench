"""One sentence, explicit visible budget, persistent research execution."""
from __future__ import annotations

import json
import re
from pathlib import Path

from PySide6.QtCore import QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from matwork.backend.research import ResearchRequest
from matwork.ui.workflows import ReviewDialog, active_client

STATES = {"RUNNING": "进行中", "SUCCEEDED": "计划内验证完成", "FAILED": "未通过 · 已停止",
          "CANCELLED": "已请求停止", "NEEDS_ATTENTION": "需要核对", "RESTORED": "恢复历史 · 只读"}
STAGES = {"cutoff": "截断能扫描", "kpoints": "k点扫描", "calculation": "最终计算", "md_halfstep": "MD半时间步对照"}


class ResearchDialog(ReviewDialog):
    research_created = Signal(object)

    def __init__(self, window, *, qe=None, md=None, resources=None, use_current_structure=None):
        super().__init__("一句话研究", window)
        self.service = window.service
        self.project_id = window._project_id
        self.current_structure = window._structure.model_copy(deep=True) if window._structure else None
        inherited = window._request() if (self.current_structure is not None
            and any(value is None for value in (qe, md, resources))) else None
        self._qe = (qe or (inherited.qe if inherited else None))
        self._md = (md or (inherited.md if inherited else None))
        self._resources = (resources or (inherited.resources if inherited else None))
        self._qe = self._qe.model_copy(deep=True) if self._qe else None
        self._md = self._md.model_copy(deep=True) if self._md else None
        self._resources = self._resources.model_copy(deep=True) if self._resources else None
        self.submitting_research_id = None
        self._submitting = False
        self.plan = None
        self.record = None
        self._polling = False
        self._interpretation = None
        self._accepted_interpretation = None
        self._asset_choices = {}
        self._asset_selectors = []
        note = QLabel("描述研究需求，自动串起结构、参数测试、真实计算和报告。默认不调用外部AI或联网调研。")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        self.body.addWidget(note)
        row = QHBoxLayout()
        self.question = QLineEdit()
        self.question.setPlaceholderText("例如：研究Si体相的截断能和k点收敛；或研究Si在300K的分子动力学")
        self.bind_prompt_draft(self.question, "research", "draft/research_question", "研究Si体相的截断能与k点收敛")
        self.question.setClearButtonEnabled(True)
        self.question.textChanged.connect(self._invalidate)
        row.addWidget(self.question, 1)
        self.interpret_button = QPushButton("整理研究需求")
        self.interpret_button.clicked.connect(self.interpret)
        row.addWidget(self.interpret_button)
        self.start_button = QPushButton("开始研究")
        self.start_button.setProperty("primary", True)
        self.start_button.clicked.connect(self.start_research)
        row.addWidget(self.start_button)
        self.body.addLayout(row)
        self.interpretation_text = QPlainTextEdit()
        self.interpretation_text.setReadOnly(True)
        self.interpretation_text.setMaximumHeight(90)
        self.interpretation_text.hide()
        self.body.addWidget(self.interpretation_text)
        self.accept_intent = QPushButton("采用这份专业表述")
        self.accept_intent.clicked.connect(self.adopt_interpretation)
        self.accept_intent.hide()
        self.body.addWidget(self.accept_intent)
        form = QFormLayout()
        self.kind = QComboBox()
        for label, value in (("按需求自动选择", "auto"), ("QE：截断与k点测试→SCF／弛豫", "qe_convergence"),
                             ("MD：纯Si的SW势检查", "md_check")):
            self.kind.addItem(label, value)
        form.addRow("研究流程", self.kind)
        self.use_current = QCheckBox("使用当前选中结构，保留其尺寸、坐标和约束")
        self.use_current.setEnabled(self.current_structure is not None)
        self.use_current.setChecked(self.current_structure is not None and use_current_structure is not False)
        form.addRow(self.use_current)
        self.parameter_context = QLabel("参数来源：" + ("当前计算设置快照" if inherited else "显式传入设置或研究默认起点") +
            "；仅所选引擎的设置进入计划，请在开始前核对预览。" +
            (f"\n运行资源：{self._resources.mpi_ranks}个MPI进程，{self._resources.omp_threads}个线程／进程，"
             f"单次上限{self._resources.max_attempt_seconds}秒。" if self._resources else ""))
        self.parameter_context.setWordWrap(True)
        self.parameter_context.setProperty("role", "muted")
        form.addRow(self.parameter_context)
        self.minutes = QSpinBox()
        self.minutes.setRange(1, 1440)
        self.minutes.setValue(30)
        self.minutes.setSuffix("分钟")
        form.addRow("研究总时间预算", self.minutes)
        self.md_check = QCheckBox("MD附加半时间步对照，保持相同物理时长、初始随机种子和采样间隔")
        self.md_check.setChecked(True)
        self.md_check.toggled.connect(self._invalidate)
        form.addRow(self.md_check)
        self.kind.currentIndexChanged.connect(self._invalidate)
        self.use_current.toggled.connect(self._invalidate)
        self.minutes.valueChanged.connect(self._invalidate)
        self.body.addLayout(form)
        self.asset_box = QGroupBox("资产选择 · 多个候选时请明确选择")
        self.asset_form = QFormLayout(self.asset_box)
        self.asset_box.hide()
        self.body.addWidget(self.asset_box)
        actions = QHBoxLayout()
        self.preview_button = QPushButton("仅预览计划")
        self.preview_button.clicked.connect(self.preview)
        self.refresh_button = QPushButton("刷新研究记录")
        self.refresh_button.clicked.connect(self.refresh)
        self.stop_button = QPushButton("停止所选研究")
        self.stop_button.clicked.connect(self.stop)
        self.report_button = QPushButton("打开报告与数据")
        self.report_button.clicked.connect(self.open_report)
        self.retry_report_button = QPushButton("重新生成报告")
        self.retry_report_button.clicked.connect(self.retry_report)
        for button in (self.preview_button, self.refresh_button, self.stop_button, self.report_button, self.retry_report_button):
            actions.addWidget(button)
        self.body.addLayout(actions)
        split = QSplitter()
        self.history = QTreeWidget()
        self.history.setHeaderLabels(["研究与状态"])
        self.history.currentItemChanged.connect(self._selection)
        self.history.setMinimumWidth(200)
        split.addWidget(self.history)
        right = QWidget()
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName("研究计划、真实进展与证据范围")
        layout.addWidget(self.details)
        split.addWidget(right)
        split.setSizes([260, 650])
        self.body.addWidget(split, 1)
        self.body.addLayout(self.footer)
        self.timer = QTimer(self)
        self.timer.setInterval(4000)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self._restore_form()
        self._restore_submission()
        self._controls()
        self.refresh()

    def _save_form(self):
        if not hasattr(self, "md_check") or getattr(self, "_restoring_form", False):
            return
        self.save_draft("research", "form", json.dumps({
            "kind": self.kind.currentData(), "minutes": self.minutes.value(),
            "use_current": self.use_current.isChecked(), "md_check": self.md_check.isChecked(),
            "asset_choices": self._asset_choices}, ensure_ascii=False))

    def _restore_form(self):
        self._restoring_form = True
        try:
            values = json.loads(str(self.draft_value("research", "form", "{}")))
            if not isinstance(values, dict):
                raise ValueError("研究草稿应为对象")
            minutes = int(values.get("minutes", 30))
            assets = dict(values.get("asset_choices", {}))
            self.kind.setCurrentIndex(max(0, self.kind.findData(values.get("kind", "auto"))))
            self.minutes.setValue(minutes)
            self.use_current.setChecked(bool(values.get("use_current", self.use_current.isChecked())) and self.current_structure is not None)
            self.md_check.setChecked(bool(values.get("md_check", True)))
            self._asset_choices = assets
        except (ValueError, TypeError):
            self.save_draft("research", "form_recovery", self.draft_value("research", "form"))
            self.status.setText("已保留原草稿；研究选项无法读取，请重新核对。")
        finally:
            self._restoring_form = False

    def _restore_submission(self):
        try:
            plan = json.loads(str(self.draft_value("research", "submission", "{}")))
            self.submitting_research_id = plan.get("id")
            if plan.get("request") == self._request().model_dump(mode="json"):
                self.plan = plan
        except (ValueError, TypeError, AttributeError):
            self.status.setText("提交跟踪草稿无法读取；请在研究记录中核对实际状态。")

    def _request(self):
        interpreted = self._accepted_interpretation
        # Match the service's supported automatic selection, passing only the
        # settings of that engine. Supplying both would request a mixed study.
        kind = self.kind.currentData()
        md_flow = kind == "md_check" or kind == "auto" and bool(re.search(
            r"分子动力学|(?<![A-Za-z])MD(?![A-Za-z])|LAMMPS|NVT|NVE", self.question.text(), re.I))
        inherited = dict(md=self._md) if md_flow else dict(qe=self._qe)
        if self._resources is not None:
            inherited["resources"] = self._resources
        return ResearchRequest(question=self.question.text().strip(), project_id=self.project_id,
            original_question=interpreted.original_question if interpreted else None, interpretation=interpreted,
            kind=self.kind.currentData(), max_total_seconds=self.minutes.value() * 60,
            md_timestep_check=self.md_check.isChecked(),
            asset_choices=dict(self._asset_choices),
            structure_id=self.current_structure.id if self.use_current.isChecked() and self.current_structure else None,
            **inherited)

    def _invalidate(self):
        self.plan = None
        if self._accepted_interpretation and self.question.text().strip() != self._accepted_interpretation.professional_question:
            self._accepted_interpretation = None
        self._save_form()

    def _inputs(self):
        return (self.question, self.kind, self.use_current, self.minutes, self.md_check, self.start_button, self.preview_button, self.interpret_button, self.accept_intent, *self._asset_selectors)

    def interpret(self):
        if self._pending:
            return
        from matwork.ai.intent import interpret_intent
        try:
            client = active_client(self.owner_window)
            if client and client.profile.provider == "deepseek":
                import copy
                client = copy.copy(client)
                client.profile = client.profile.model_copy(update={
                    "max_output_tokens": max(16384, client.profile.max_output_tokens),
                    "timeout_seconds": max(240, client.profile.timeout_seconds)})
            original = self.question.text().strip()
            self.start_job(lambda event: interpret_intent(original, purpose="research", client=client, cancel_event=event),
                           self._interpreted, "整理研究目标；沿用当前AI连接与发送权限", self._inputs())
        except ValueError as exc:
            self.show_error("需求整理未完成；仍可直接使用本机研究流程", exc)

    def _interpreted(self, result):
        self._interpretation = result
        self.interpretation_text.setPlainText("专业表述：" + result.professional_question + "\n" + result.summary
            + "\n" + "；".join(result.assumptions + result.unresolved + result.warnings))
        self.interpretation_text.show()
        self.accept_intent.show()
        self.status.setText("已整理需求，尚未采用或启动计算；核对后可采用专业表述。")

    def adopt_interpretation(self):
        if self._interpretation and not self._pending:
            self.question.setText(self._interpretation.professional_question)
            self._accepted_interpretation = self._interpretation
            self.plan = None
            self.accept_intent.hide()

    def _controls(self):
        active = self.record is not None and self.record["state"] in {"RUNNING", "NEEDS_ATTENTION"}
        self.stop_button.setEnabled(active)
        self.report_button.setEnabled(bool(self.record and self.record.get("output_directory")))
        self.retry_report_button.setEnabled(bool(self.record and (self.record.get("report_error")
            or self.record["state"] == "RESTORED" and not self.record.get("output_directory"))))

    def preview(self):
        self._prepare(False)

    def start_research(self):
        if self._pending:
            return
        if self.plan is not None and self.plan["request"] == self._request().model_dump(mode="json"):
            self._submit(self.plan)
        else:
            self._prepare(True)

    def _prepare(self, start):
        if self._pending:
            return
        try:
            request = self._request()
        except ValueError as exc:
            self.show_error("请检查研究需求", exc)
            return
        self.start_job(lambda _: self.service.preview_research(request), lambda plan: self._previewed(plan, start),
                       "生成研究计划并检查已登记资产", self._inputs())

    def _previewed(self, plan, start):
        self.plan = plan
        self.details.setPlainText(self._plan_text(plan))
        errors = [c["message"] for c in plan["checks"] if c["level"] == "error"]
        self._show_asset_choices(plan)
        if errors:
            self.status.setText("计划有待解决的问题，未启动计算。")
        elif start:
            self._submit(plan)
        else:
            self.status.setText("计划可执行；尚未启动计算。")

    def _show_asset_choices(self, plan):
        while self.asset_form.rowCount():
            self.asset_form.removeRow(0)
        self._asset_selectors = []
        grouped = {}
        for asset in plan["asset_candidates"]:
            grouped.setdefault(asset["kind"] + ":" + asset["element"], []).append(asset)
        for key, options in grouped.items():
            if len(options) < 2 and key not in self._asset_choices:
                continue
            combo = QComboBox()
            combo.addItem("自动选择唯一匹配项", None)
            for asset in options:
                combo.addItem(asset["filename"] + " · " + asset["sha256"][:12], asset["id"])
            combo.setCurrentIndex(max(0, combo.findData(self._asset_choices.get(key))))
            combo.currentIndexChanged.connect(lambda _, k=key, c=combo: self._asset_selected(k, c.currentData()))
            self.asset_form.addRow(key.split(":", 1)[1] + ("赝势" if key.startswith("pseudopotential") else "势函数"), combo)
            self._asset_selectors.append(combo)
        self.asset_box.setVisible(bool(self._asset_selectors))

    def _asset_selected(self, key, identity):
        if identity:
            self._asset_choices[key] = identity
        else:
            self._asset_choices.pop(key, None)
        self._invalidate()
        self.status.setText("资产选择已改变；重新预览或点击开始研究以核对新计划。")

    def _submit(self, plan):
        if self._pending:
            return
        self.submitting_research_id = plan["id"]
        self.save_draft("research", "submission", json.dumps(plan, ensure_ascii=False))
        self.owner_window.settings.sync()
        self._submitting = True
        self.start_job(lambda _: self.service.create_research(plan), self._created,
                       "保存稳定研究编号并启动有限计算流程", self._inputs(), retain_result=True)

    def _created(self, record):
        self.record = record
        self._submitting = False
        self.research_created.emit(record)
        self.status.setText("研究已持久化；关闭此窗口后仍由后台继续，停止请使用“停止所选研究”。")
        self.details.setPlainText(self._record_text(record))
        self._controls()
        self.refresh()

    @staticmethod
    def _plan_text(plan):
        request = plan["request"]
        structure = plan["structure"]
        lines = ["研究需求", request["question"], "", "执行计划",
            " → ".join(STAGES[x] for x in plan["stages"]),
            f"结构：{structure['name']}；{len(structure['sites'])}原子",
            f"最多{plan['max_calculations']}次真实计算；总预算{request['max_total_seconds']}秒；单次上限{request['resources']['max_attempt_seconds']}秒。",
            "", "模型选择与假设", *plan["assumptions"], ""]
        if plan["kind"] == "qe_convergence":
            lines.extend([f"截断能候选（Ry）：{', '.join(str(v) for v in plan['cutoff_values'])}",
                "k点候选：" + "；".join("×".join(map(str, v)) for v in plan["kpoint_values"]),
                f"连续两次每原子能量差阈值：{request['energy_tolerance_ev_atom']}eV/atom。未通过则停止。"])
        else:
            md = plan["md"]
            lines.extend([f"温度：{md['temperature_k']}K；时间步：{md['timestep_fs']}fs。",
                          f"平衡段：{md['equilibration_steps']}步；生产段：{md['production_steps']}步。"])
        levels = {"error": "需处理", "warning": "需核对", "info": "提示"}
        lines.extend(["", "预检与未满足项", *[f"{levels.get(c['level'], c['level'])}：{c['message']}" for c in plan["checks"]],
            *plan["unmet_requirements"], "", "范围", "这是有预算的初步研究流程；不证明完整科学问题已解决。未自动联网或调用云模型。"])
        return "\n".join(lines)

    def _record_text(self, record):
        lines = [STATES.get(record["state"], record["state"]), record["message"], "",
            *[f"{STAGES[c['stage']]}：{STATES.get(c.get('state'), c.get('state', '已保存提交意图'))}"
              + (f"；已核验{c['completed_points']}个点，最多{c['maximum_points']}点" if 'completed_points' in c else '') for c in record["children"]],
            "", self._plan_text(record["plan"])]
        if record.get("output_directory"):
            lines.extend(["", "结果目录", record["output_directory"], "包含报告、实际任务证据、CSV、科研绘图与哈希清单。"])
        if record.get("report_error"):
            lines.extend(["", "报告未生成；原计算记录保留", record["report_error"]])
        return "\n".join(lines)

    def refresh(self):
        if self._pending or self._polling or not self.isVisible():
            return
        self._polling = True
        self.start_job(lambda _: self.service.list_research(self.project_id), self._listed,
                       "刷新研究状态", (self.refresh_button,))

    def _listed(self, records):
        self._polling = False
        selected = self.record["id"] if self.record else self.submitting_research_id
        self.history.blockSignals(True)
        self.history.clear()
        for record in records:
            item = QTreeWidgetItem([record["plan"]["request"]["question"] + "\n" + STATES.get(record["state"], record["state"])])
            item.setData(0, 256, record)
            self.history.addTopLevelItem(item)
            if record["id"] == selected:
                self.history.setCurrentItem(item)
                self.record = record
        self.history.blockSignals(False)
        if selected and self.record:
            self.details.setPlainText(self._record_text(self.record))
        self.status.setText(f"研究记录已更新，共{len(records)}条；选择左侧记录查看实际进展与报告。" +
                            ("\n最近提交研究ID：" + self.submitting_research_id if self.submitting_research_id else ""))
        self._controls()

    def _job_done(self, generation, result, error):
        self._polling = False
        submitting = self._submitting and generation == self._generation
        super()._job_done(generation, result, error)
        if submitting and error:
            self._submitting = False
            self.status.setText("研究提交响应未确认；后台可能已创建。请先刷新研究记录，重试将沿用同一编号。\n研究ID：" + self.submitting_research_id)

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start()
        QTimer.singleShot(0, self.refresh)

    def _selection(self, item, _previous):
        if item:
            self.record = item.data(0, 256)
            self.details.setPlainText(self._record_text(self.record))
            self._controls()

    def stop(self):
        if self.record and not self._pending:
            identity = self.record["id"]
            self.start_job(lambda _: self.service.cancel_research(identity), self._created, "停止后续阶段并请求取消实际任务", (self.stop_button,))

    def retry_report(self):
        if self.record and not self._pending:
            identity = self.record["id"]
            self.start_job(lambda _: self.service.retry_research_report(identity), self._created, "从已有证据重新生成报告", (self.retry_report_button,))

    def open_report(self):
        if self.record and self.record.get("output_directory"):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.record["output_directory"]).resolve())))

    def done(self, result):
        self.timer.stop()
        self.save_draft("research", "prompt", self.question.text())
        self._save_form()
        self.owner_window.settings.sync()
        super().done(result)

    def cancel_pending(self):
        was_pending = self._pending
        super().cancel_pending()
        if was_pending:
            self._polling = False
            self.status.setText("已停止等待响应；后台研究未因此停止。请刷新记录，选中研究后使用“停止所选研究”。" +
                                ("\n本次研究ID：" + self.submitting_research_id if self.submitting_research_id else ""))
