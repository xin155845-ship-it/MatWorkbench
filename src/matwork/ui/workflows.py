"""Reviewable scientific AI actions. No generated text is executed as code."""
from __future__ import annotations

import json
import threading
from html import escape
from pathlib import Path
from urllib.parse import quote

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


def active_client(window):
    from matwork.ai.connections import AIClient, ProfileStore, profile_from_preset
    from matwork.ai.secrets import DPAPISecretStore
    mode = window.ai_mode.currentData()
    if mode == "rules":
        return None
    if mode == "ollama":
        config = window._ai_config
        profile = profile_from_preset("ollama", model=config.get("model", ""),
                                      base_url=config.get("base_url", "http://127.0.0.1:11434"),
                                      timeout_seconds=max(5, int(config.get("timeout_seconds", 90))),
                                      allowed_scopes=["question", "structure_summary", "parameters", "log_excerpt", "research_metadata"])
    else:
        document = ProfileStore(window._data_directory() / "ai-connections.json").load()
        profile = next((p for p in document.profiles if p.id == document.active_profile_id), None)
        if profile is None:
            raise ValueError("请先在“AI与连接”中添加并启用一个连接。")
    if not profile.model:
        raise ValueError("请先在“AI与连接”中选择模型。")
    return AIClient(profile, key_store=DPAPISecretStore(window._data_directory() / "ai-secrets"))


def client_caption(client):
    if client is None:
        return "科研规则 · 无大模型调用 · 结构与日志留在本机"
    profile = client.profile
    return f"{profile.name} · {profile.model} · {profile.destination} · 发送范围受连接设置限制"


class _JobSignals(QObject):
    finished = Signal(int, object, str)


class _Job(QRunnable):
    def __init__(self, generation, function):
        super().__init__()
        self.generation, self.function = generation, function
        self.signals = _JobSignals()

    def run(self):
        try:
            self.signals.finished.emit(self.generation, self.function(), "")
        except Exception as error:
            # Credentials and response bodies are redacted at the provider boundary.
            self.signals.finished.emit(self.generation, None, str(error))


class ReviewDialog(QDialog):
    """Single in-flight request, explicit cancellation, retained draft and result."""
    progress_received = Signal(int, str)

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.owner_window = parent
        self.project_id = getattr(parent, "_project_id", None)
        source = getattr(parent, "_structure", None)
        self.context_structure_id = getattr(source, "id", None)
        self.setWindowTitle(title)
        self.resize(1100, 760)
        self.setMinimumSize(760, 530)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 16, 18, 16)
        self.body.setSpacing(12)
        heading = QLabel(title)
        heading.setProperty("role", "heading")
        self.body.addWidget(heading)
        self.status = QLabel("就绪")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setProperty("role", "muted")
        self.status.setMaximumHeight(58)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.error_details = QPlainTextEdit()
        self.error_details.setReadOnly(True)
        self.error_details.setAccessibleName("请求错误详情")
        self.error_details.setMaximumHeight(100)
        self.error_details.hide()
        self.footer = QHBoxLayout()
        self.footer.addWidget(self.status, 1)
        self.cancel_request = QPushButton("停止等待")
        self.cancel_request.setToolTip("停止应用本次在途响应；后台请求或已提交计算需单独核对和停止。")
        self.cancel_request.setVisible(False)
        self.cancel_request.clicked.connect(self.cancel_pending)
        self.footer.addWidget(self.cancel_request)
        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.reject)
        self.footer.addWidget(self.close_button)
        self._generation = 0
        self._jobs = {}
        self._cancel_event = threading.Event()
        self._pending = False
        self.progress_received.connect(self._show_progress)

    def draft_key(self, function, field):
        """Capture stable context at construction, never the owner's later selection."""
        parts = (self.project_id or "no-project", self.context_structure_id or "new-structure", function, field)
        return "draft/v2/" + "/".join(quote(str(part), safe="") for part in parts)

    def draft_value(self, function, field, default=""):
        return self.owner_window.settings.value(self.draft_key(function, field), default)

    def save_draft(self, function, field, value):
        self.owner_window.settings.setValue(self.draft_key(function, field), value)

    def bind_prompt_draft(self, widget, function, legacy_key, default=""):
        widget.setText(str(self.draft_value(function, "prompt", default)))
        widget.textChanged.connect(lambda text: self.save_draft(function, "prompt", text))
        legacy = str(self.owner_window.settings.value(legacy_key, ""))
        self.restore_legacy_draft = QPushButton("恢复旧版全局草稿")
        self.restore_legacy_draft.setToolTip("仅在点击后把旧版输入复制到当前项目与结构；不会发送请求。")
        self.restore_legacy_draft.setVisible(bool(legacy))
        self.restore_legacy_draft.clicked.connect(lambda: widget.setText(legacy))
        self.footer.insertWidget(1, self.restore_legacy_draft)

    def save_review_record(self, function, record):
        self.save_draft(function, "review_record", json.dumps(record, ensure_ascii=False))
        self.owner_window.settings.sync()

    def restore_review_record(self, function, tabs):
        """Recover evidence for inspection; never reactivate old AI acceptance."""
        self.recovered_review = None
        raw = str(self.draft_value(function, "review_record", ""))
        if not raw:
            return
        self.recovered_review = QPlainTextEdit()
        self.recovered_review.setReadOnly(True)
        self.recovered_review.setAccessibleName("上次审阅记录，只读恢复，不会自动应用")
        try:
            record = json.loads(raw)
            content = json.dumps(record, ensure_ascii=False, indent=2)
            if isinstance(record, dict):
                sections = []
                for key, title in (("input", "上次输入"), ("result_input", "结果对应需求"),
                                   ("notes", "分析与执行说明"), ("recommendations", "理论起点与推荐"),
                                   ("plan", "保存的计划")):
                    if record.get(key):
                        sections.append(title + "\n" + str(record[key]))
                content = "\n\n".join(sections + ["完整保存记录\n" + content])
        except (ValueError, TypeError):
            content = raw
        self.recovered_review.setPlainText("已恢复当前项目与结构的上次审阅记录，仅供核对。\n"
            "原计划、结果和来源保留；请重新预览或生成后再接受，不会自动发送或应用。\n\n" + content)
        tabs.addTab(self.recovered_review, "上次审阅（只读）")

    def _show_progress(self, generation, message):
        if self._pending and generation == self._generation:
            self.status.setText(message)

    def show_error(self, summary, detail):
        """Keep failure details scrollable so native viewports retain their space."""
        if self.body.indexOf(self.error_details) < 0:
            self.body.insertWidget(max(0, self.body.count() - 1), self.error_details)
        self.error_details.setPlainText(str(detail))
        self.error_details.show()
        self.status.setText(summary)

    def clear_error(self):
        self.error_details.clear()
        self.error_details.hide()

    def start_job(self, function, callback, title="处理中", buttons=(), *, retain_result=False):
        if self._pending:
            return
        self._generation += 1
        generation = self._generation
        self._cancel_event = threading.Event()
        event = self._cancel_event
        self._pending = True
        self.clear_error()
        self.status.setText(title + "…输入和已有结果将保留。")
        self.cancel_request.show()
        prior_states = [(button, button.isEnabled()) for button in buttons]
        for button in buttons:
            button.setEnabled(False)
        job = _Job(generation, lambda: function(event))
        self._jobs[generation] = (job, callback, prior_states, retain_result)
        job.signals.finished.connect(self._job_done)
        QThreadPool.globalInstance().start(job)

    def _job_done(self, generation, result, error):
        record = self._jobs.pop(generation, None)
        if generation != self._generation or not record:
            return
        self._pending = False
        self.cancel_request.hide()
        for button, enabled in record[2]:
            button.setEnabled(enabled)
        if error:
            self.show_error("请求未完成；输入和已有结果已保留，可重试。", error)
            return
        try:
            record[1](result)
        except Exception as exc:
            self.show_error("结果未应用；输入和已有结果已保留。", exc)

    def cancel_pending(self):
        if not self._pending:
            return
        self._cancel_event.set()
        old = self._jobs.get(self._generation)
        if old and old[3]:
            self.cancel_request.hide()
            self.status.setText("已停止等待；后台操作尚未确认结束，返回的任务记录仍会保留。")
            return
        self._generation += 1
        self._pending = False
        self.cancel_request.hide()
        if old:
            for button, enabled in old[2]:
                button.setEnabled(enabled)
        self.status.setText("已停止等待；输入和已有预览已保留。在途请求可能仍在处理，其结果不会应用。")

    def done(self, result):
        self.cancel_pending()
        if self.owner_window is not None and hasattr(self.owner_window, "settings"):
            self.owner_window.settings.sync()
        super().done(result)


class StructureBuilderDialog(ReviewDialog):
    def __init__(self, window, client=None, *, use_current_structure=False):
        super().__init__("一句话搭建结构", window)
        self.client, self.structure = client, None
        self._proposal = None
        self._preview_text = ""
        self._preview_query = ""
        self._preview_request_signature = None
        self._guidance = None
        self._guidance_panel = None
        self._guidance_scroll = None
        self._preview_guidance = None
        self._intent = None
        self._intent_panel = None
        self._intent_scroll = None
        self._confirmed_intent = None
        self._confirmed_intent_signature = None
        self._preview_intent = None
        self._research_dossier = None
        self._research_reference_dossier = None
        self._research_panel = self._research_scroll = None
        self._preview_research = None
        self._research_choices = {}
        self._research_base_structure = None
        self._research_variants = []
        self._research_question = ""
        self._research_intent_record = None
        self._auto_result = None
        self._auto_question = ""
        self._auto_intent_record = None
        source = getattr(window, "_structure", None)
        self.source_structure = source.model_copy(deep=True) if source else None
        selected = getattr(getattr(window, "viewer", None), "selected_ids", set())
        self.selected_indices = [i + 1 for i, site in enumerate(source.sites) if site.atom_id in selected] if source else []
        caption = QLabel(client_caption(client))
        caption.setWordWrap(True)
        caption.setTextFormat(Qt.TextFormat.PlainText)
        caption.setProperty("role", "muted")
        self.body.addWidget(caption)
        context = QHBoxLayout()
        context.addWidget(QLabel("操作对象"))
        self.source_mode = QComboBox()
        self.source_mode.addItem("新建结构", "recipe")
        if source:
            self.source_mode.addItem(f"基于当前结构 · {source.name}", "current")
            if use_current_structure is not False:
                self.source_mode.setCurrentIndex(self.source_mode.findData("current"))
        self.source_mode.setMinimumWidth(200)
        self.source_mode.currentIndexChanged.connect(self._context_changed)
        context.addWidget(self.source_mode, 1)
        self.examples = QComboBox()
        self.examples.addItem("选择一个例子…", None)
        self.examples.addItem("Si体相超胞", ("recipe", "Si金刚石体相，晶格常数5.43Å，2×2×2超胞"))
        self.examples.addItem("Si(111)表面与固定层", ("recipe", "构建Si(111)表面，晶格常数5.43Å，6个晶面层，真空20Å，固定底部2层"))
        self.examples.addItem("GaAs表面 · 参数引导", ("recipe", "构建GaAs表面，3×3"))
        self.examples.addItem("硅表面 · 调研建模", ("recipe", "搭建Si(001)表面，晶格常数5.43Å，用于表面弛豫研究"))
        if source:
            self.examples.addItem("当前结构建立超胞", ("current", "当前结构扩成2×2×1超胞"))
            self.examples.addItem("替位掺杂种子", ("current", "当前结构，将第1个原子替换为P"))
            self.examples.addItem("沿a轴施加应变", ("current", "当前结构，沿a方向施加2%应变"))
        self.examples.currentIndexChanged.connect(self._use_example)
        context.addWidget(self.examples)
        self.body.addLayout(context)
        execution = QHBoxLayout()
        execution.addWidget(QLabel("执行方式"))
        self.execution_mode = QComboBox()
        self.execution_mode.addItem("自动搭建 · 理论起点与推荐参数", "auto")
        self.execution_mode.addItem("当前AI解析", "ai")
        self.execution_mode.addItem("逐项确认参数", "guided")
        self.execution_mode.setAccessibleName("建模执行方式")
        self.execution_mode.setToolTip("自动方式直接给可编辑起点；缺省选择、未满足要求和试算参数均说明依据。逐项确认保留原参数引导。")
        self.execution_mode.currentIndexChanged.connect(self._execution_changed)
        execution.addWidget(self.execution_mode, 1)
        self.execution_notice = QLabel("模糊描述也先给候选；不要求调研时采用本地理论推荐。")
        self.execution_notice.setProperty("role", "muted")
        self.execution_notice.setWordWrap(True)
        execution.addWidget(self.execution_notice, 1)
        self.body.addLayout(execution)
        self.query = QLineEdit()
        self.query.setPlaceholderText("描述材料与用途，例如：搭建Si表面，用于弛豫计算")
        self.bind_prompt_draft(self.query, "structure", "draft/structure_prompt")
        self.query.setClearButtonEnabled(True)
        self.query.textChanged.connect(self._query_changed)
        row = QHBoxLayout()
        row.addWidget(self.query, 1)
        self.normalize = QPushButton("整理为专业表述")
        self.normalize.setToolTip("将日常描述整理为可审阅的专业表述；原话保留，确认后才继续。")
        self.normalize.clicked.connect(self.interpret)
        self.generate = QPushButton("一键生成并预览")
        self.generate.setProperty("primary", True)
        self.generate.clicked.connect(self.propose)
        self.query.returnPressed.connect(self.propose)
        row.addWidget(self.generate)
        self.body.addLayout(row)
        actions = QHBoxLayout()
        self.research_build_button = QPushButton("调研并搭建")
        self.research_build_button.setToolTip("围绕研究目的检索资料、选择参数，并自动生成有来源与适用范围说明的候选结构。")
        self.research_build_button.clicked.connect(self.research_build)
        actions.addWidget(self.research_build_button)
        actions.addWidget(self.normalize)
        from matwork.ai.connections import ProfileStore
        self.profile_store = ProfileStore(window._data_directory() / "ai-connections.json")
        self.research_network = QCheckBox("允许联网调研")
        self.research_network.setToolTip("向Crossref发送研究检索词，读取arXiv及内置材料资料网站；大模型另按当前连接的发送范围工作。")
        self.research_network.setChecked(self.profile_store.load().research_network_enabled)
        self.research_network.toggled.connect(self._research_changed)
        actions.addWidget(self.research_network)
        actions.addStretch()
        self.body.addLayout(actions)
        scope_row = QHBoxLayout()
        self.research_ai_scope = QCheckBox("本次允许向AI发送公开文献摘要和当前需求")
        profile = getattr(client, "profile", None)
        existing_scope = profile is not None and {"question", "research_metadata"} <= set(profile.allowed_scopes)
        self.research_ai_scope.setChecked(existing_scope)
        self.research_ai_scope.setVisible(client is not None)
        self.research_ai_scope.setToolTip("仅本次窗口生效，不改写连接权限、不上传坐标或项目文件；外部网络仍受AI连接设置限制。")
        self.research_ai_scope.toggled.connect(self._research_changed)
        scope_row.addWidget(self.research_ai_scope)
        self.research_scope_notice = QLabel("沿用连接已授权范围" if existing_scope else "需主动勾选；仅本次窗口生效")
        self.research_scope_notice.setProperty("role", "muted")
        self.research_scope_notice.setVisible(client is not None)
        scope_row.addWidget(self.research_scope_notice)
        scope_row.addStretch()
        self.body.addLayout(scope_row)
        budget_row = QHBoxLayout()
        deepseek = profile is not None and profile.provider == "deepseek"
        self._session_tokens = max(16384 if deepseek else 8192, profile.max_output_tokens) if profile else 8192
        self._session_timeout = max(240 if deepseek else 180, profile.timeout_seconds) if profile else 180
        self.research_extended_budget = QCheckBox(f"本次AI预算：{self._session_tokens}token／{self._session_timeout}秒")
        self.research_extended_budget.setChecked(deepseek)
        show_budget = profile is not None and (profile.max_output_tokens < 8192 or profile.timeout_seconds < 180)
        show_budget = show_budget or deepseek
        self.research_extended_budget.setVisible(show_budget)
        self.research_extended_budget.setToolTip("用于本窗口的专业整理、AI建模与调研；取消勾选即沿用连接预算，不修改已保存的连接。")
        self.research_extended_budget.toggled.connect(self._research_changed)
        budget_row.addWidget(self.research_extended_budget)
        self.research_budget_notice = QLabel("可能增加API用量；仅本窗口生效，取消勾选沿用连接设置")
        self.research_budget_notice.setProperty("role", "muted")
        self.research_budget_notice.setVisible(show_budget)
        budget_row.addWidget(self.research_budget_notice)
        budget_row.addStretch()
        self.body.addLayout(budget_row)
        self.variant_row = QHBoxLayout()
        self.variant_label = QLabel("预览结构")
        self.variant_selector = QComboBox()
        self.variant_selector.setAccessibleName("调研候选与对照结构")
        self.variant_selector.currentIndexChanged.connect(self._select_research_variant)
        self.variant_notice = QLabel("未优化初态对照；不代表已形成稳定核")
        self.variant_notice.setProperty("role", "muted")
        self.variant_notice.setWordWrap(True)
        self.variant_row.addWidget(self.variant_label)
        self.variant_row.addWidget(self.variant_selector, 1)
        self.variant_row.addWidget(self.variant_notice, 1)
        for widget in (self.variant_label, self.variant_selector, self.variant_notice):
            widget.hide()
        self.body.addLayout(self.variant_row)
        split = QSplitter()
        self.tabs = QTabWidget()
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setPlainText("写下想做的材料或用途，默认直接给出可编辑的结构起点和理论试算参数；缺省选择与尚未满足的要求会明确说明。\n\n需要逐项核对时切换“逐项确认参数”，或主动整理为专业表述。需要检索公开资料时使用“调研并搭建”并开启相应联网权限。\n\n支持体相、按Miller指标切面、超胞、替位、空位、应变、真空和平面约束。生成结果是未优化初始模型；成核、表面重构与生长机制需要后续实际模拟验证。")
        self.tabs.addTab(self.notes, "步骤与说明")
        self.auto_notes = QPlainTextEdit()
        self.auto_notes.setReadOnly(True)
        self.auto_notes.setAccessibleName("结构起点与理论推荐参数")
        self.auto_notes.setPlaceholderText("自动搭建后显示结构选择、缺省假设、未满足要求与理论试算参数；推荐值尚未收敛验证。")
        self.tabs.addTab(self.auto_notes, "起点与推荐参数")
        self.recipe = QPlainTextEdit()
        self.recipe.setProperty("code", True)
        self.recipe.textChanged.connect(self._recipe_changed)
        self.tabs.addTab(self.recipe, "高级 · 编辑计划")
        split.addWidget(self.tabs)
        from matwork.ui.viewer import StructureViewer
        self.viewer = StructureViewer()
        if hasattr(window, "appearance"):
            self.viewer.set_appearance(window.appearance.viewer)
        split.addWidget(self.viewer)
        split.setSizes([360, 650])
        self.body.addWidget(split, 1)
        self.update_preview = QPushButton("更新预览")
        self.update_preview.setEnabled(False)
        self.update_preview.clicked.connect(self.rebuild)
        self.footer.insertWidget(1, self.update_preview)
        self.accept_structure = QPushButton("加入当前项目")
        self.accept_structure.setProperty("primary", True)
        self.accept_structure.setEnabled(False)
        self.accept_structure.clicked.connect(self.accept)
        self.footer.insertWidget(2, self.accept_structure)
        self.export_research_button = QPushButton("导出结构与依据")
        self.export_research_button.setEnabled(False)
        self.export_research_button.setToolTip("导出CIF、POSCAR、完整结构JSON与调研说明；有初态对照时一并导出。")
        self.export_research_button.clicked.connect(self.export_research)
        self.footer.insertWidget(2, self.export_research_button)
        self.body.addLayout(self.footer)
        self._refresh_generate_label()
        self.restore_review_record("structure", self.tabs)

    def _save_review(self):
        if self.structure is None and not self.recipe.toPlainText().strip():
            return
        self.save_review_record("structure", {
            "input": self.query.text(), "result_input": self._preview_query,
            "source_structure_id": self.context_structure_id,
            "source_mode": self.source_mode.currentData(), "execution_mode": self.execution_mode.currentData(),
            "plan": self.recipe.toPlainText(), "notes": self.notes.toPlainText(),
            "recommendations": self.auto_notes.toPlainText(),
            "structure": self.structure.model_dump(mode="json") if self.structure else None,
            "research": self._research_dossier.model_dump(mode="json") if self._research_dossier else None,
            "research_reference": self._research_reference_dossier.model_dump(mode="json") if self._research_reference_dossier else None})

    def _context_changed(self):
        if not hasattr(self, "accept_structure"):
            return
        self._proposal = None
        if self._pending:
            self.cancel_pending()
        self._clear_intent()
        self._clear_guidance()
        self._clear_research()
        self._clear_auto()
        self._refresh_generate_label()
        self.update_preview.setEnabled(False)
        self.accept_structure.setEnabled(False)
        self.export_research_button.setEnabled(False)
        self.status.setText("操作对象已切换，请重新生成预览。")

    def _execution_changed(self):
        if not hasattr(self, "accept_structure"):
            return
        if self._pending:
            self.cancel_pending()
        self._recipe_changed()
        self._refresh_generate_label()
        self.execution_notice.setText({
            "auto": "模糊描述也先给候选；不要求调研时采用本地理论推荐。",
            "ai": "使用当前AI解析建模指令；连接权限与本次预算仍生效。",
            "guided": "先核对专业理解和缺失参数；完整明确的指令仍优先本地生成。",
        }[self.execution_mode.currentData()])
        self.status.setText("执行方式已切换，请重新生成对应预览。")

    def _request_signature(self):
        """Bind every editable preview to its input, context and reviewed choices."""
        return (self.query.text(), self.source_mode.currentData(), self.execution_mode.currentData(),
                self._guidance_signature(), self._intent_signature(), self._research_signature(),
                self.research_network.isChecked(), self.research_ai_scope.isChecked(),
                self.research_extended_budget.isChecked())

    def _request_matches_preview(self):
        return (self._preview_request_signature is not None and
                self._preview_request_signature == self._request_signature() and
                self._intent_is_confirmed() and
                (self._research_dossier is None or self._research_dossier.status == "candidate"))

    def _effective_question(self):
        if self._intent_panel is not None and self._intent_is_confirmed():
            return self._confirmed_intent["professional_question"]
        if (self._research_dossier is not None or self._research_reference_dossier is not None) and self._research_question:
            return self._research_question
        if self._auto_result is not None and self._auto_question:
            return self._auto_question
        return self.query.text().strip()

    def _clear_auto(self):
        self._auto_result = None
        self._auto_question = ""
        self._auto_intent_record = None

    def _retained_intent(self):
        return self._confirmed_intent or self._auto_intent_record or self._research_intent_record

    def _local_proposal(self, question):
        from matwork.ai.modeling import propose_modeling
        current = self._current_source()
        if current is not None and not question.startswith("当前结构"):
            question = "当前结构，" + question
        return propose_modeling(question, current=current,
            selected_indices=self.selected_indices if current else None, client=None)

    def _should_research(self, question):
        import re

        from matwork.ai.research_modeling import looks_like_research_modeling
        if (self._current_source() is not None or not self.research_network.isChecked() or
                not looks_like_research_modeling(question) or
                not re.search(r"调研|检索|查(?:找|阅)?(?:文献|资料)|literature\s+(?:search|review)|search\s+(?:papers|literature)", question, re.I)):
            return False
        # Recognize the complete request, never strip an unsupported scientific
        # objective just to obtain a local recipe.
        try:
            self._local_proposal(question)
        except ValueError:
            return True
        return False

    def _session_ai_client(self, *, research=False):
        """Copy session limits and an explicit research grant without persisting them."""
        from copy import copy

        from matwork.ai.connections import ConnectionProfile
        client = self.client
        if client is None or getattr(client, "profile", None) is None:
            return client
        settings = client.profile.model_dump()
        if research:
            if not self.research_ai_scope.isChecked():
                raise ValueError("尚未授权向AI发送本次调研资料。请勾选上方“本次允许向AI发送公开文献摘要和当前需求”，"
                    "或在AI与连接→联网与数据中授权调研题录/摘要。尚未发送检索请求，也没有修改连接权限。")
            settings["allowed_scopes"] = sorted(set(client.profile.allowed_scopes) | {"question", "research_metadata"})
        if self.research_extended_budget.isChecked():
            settings.update(max_output_tokens=self._session_tokens, timeout_seconds=self._session_timeout)
        session = copy(client)
        session.profile = ConnectionProfile.model_validate(settings)
        if research:
            session._check_access({"question", "research_metadata"})
        return session

    def _use_example(self):
        value = self.examples.currentData()
        if value and hasattr(self, "query"):
            mode, text = value
            self.source_mode.setCurrentIndex(self.source_mode.findData(mode))
            self.query.setText(text)

    def _current_source(self):
        return self.source_structure if self.source_mode.currentData() == "current" else None

    def _clear_guidance(self):
        if self._guidance_scroll is not None:
            self.tabs.removeTab(self.tabs.indexOf(self._guidance_scroll))
            self._guidance_scroll.deleteLater()
        self._guidance = self._guidance_panel = self._guidance_scroll = None
        self.generate.setText("一键生成并预览")

    def _query_changed(self):
        if self._pending:
            self.cancel_pending()
        self._clear_intent()
        self._clear_research()
        self._clear_auto()
        if self._guidance is not None and self.query.text().strip() != self._guidance.original_question:
            self._clear_guidance()
        self._recipe_changed()
        self._refresh_generate_label()
        if self.structure is not None and not self._request_matches_preview():
            self.status.setText("输入已修改；旧预览仅供查看，请重新搭建后再保存或导出。")

    def _refresh_generate_label(self):
        if not hasattr(self, "generate"):
            return
        if self._guidance_panel is not None:
            self.generate.setText("确认参数并生成")
        elif self._intent_panel is not None:
            self.generate.setText("确认理解并继续")
        else:
            self.generate.setText("调研并搭建" if self._should_research(self._effective_question()) else
                "一键搭建并推荐" if self.execution_mode.currentData() == "auto" else "一键生成并预览")

    def _clear_research(self):
        if self._research_scroll is not None:
            self.tabs.removeTab(self.tabs.indexOf(self._research_scroll))
            self._research_scroll.deleteLater()
        self._research_dossier = None
        self._research_reference_dossier = None
        self._research_panel = self._research_scroll = None
        self._research_choices = {}
        self._research_base_structure = None
        self._research_variants = []
        self._research_question = ""
        self._research_intent_record = None
        if hasattr(self, "variant_selector"):
            self.variant_selector.blockSignals(True)
            self.variant_selector.clear()
            self.variant_selector.blockSignals(False)
            for widget in (self.variant_label, self.variant_selector, self.variant_notice):
                widget.hide()
        if hasattr(self, "export_research_button"):
            self.export_research_button.setEnabled(False)

    def _research_signature(self):
        if self._research_panel is None:
            return None
        return (self.research_network.isChecked(), self.research_ai_scope.isChecked(),
                self.research_extended_budget.isChecked(), self._research_panel.signature())

    def _research_changed(self):
        if self._pending:
            self.cancel_pending()
        if hasattr(self, "accept_structure"):
            self._recipe_changed()
            self._refresh_generate_label()
            self.status.setText("请求条件已改变；已有预览保留，请重新生成后再加入项目或导出。")

    def show_error(self, summary, detail):
        text = str(detail)
        if (hasattr(self, "research_extended_budget") and self.research_extended_budget.isVisible() and
                not self.research_extended_budget.isChecked() and
                any(word in text.casefold() for word in ("截断", "输出上限", "超时", "timed out", "timeout"))):
            text += "\n可勾选上方“本次AI预算”后重试，增加输出额度与等待时间；适用于整理、建模和调研，可能增加API用量，原连接设置不会被改写。"
        super().show_error(summary, text)

    def research_build(self):
        if self._pending:
            return
        question = self._effective_question()
        if not question:
            self.status.setText("请描述材料与研究目的，例如：搭建Si表面，用于弛豫计算。")
            return
        if self._current_source() is not None:
            if self.execution_mode.currentData() == "auto":
                self._build_automatic(question, theoretical_only=True, research_status="unsupported_context",
                    research_error="调研并搭建目前面向新建结构；本次按当前结构提供可验证的理论编辑起点，尚未开展调研。")
                return
            self.show_error("当前操作对象是已有结构。",
                "调研并搭建目前用于新建结构；请切换“新建结构”后调研。修改当前结构可直接使用“一键生成并预览”，当前结构不会被替换为新基底。")
            return
        if self._intent_panel is not None and not self._intent_is_confirmed():
            self.status.setText("请先确认专业理解，再根据确认后的需求调研。")
            return
        from matwork.ai.provider import AIProviderError
        try:
            client = self._session_ai_client(research=True)
        except (ValueError, AIProviderError) as error:
            if self.execution_mode.currentData() == "auto":
                self._build_automatic(question, theoretical_only=True, research_error=str(error),
                    research_status="not_authorized")
                return
            self.show_error("尚未授权向AI发送本次调研资料。" if not self.research_ai_scope.isChecked()
                else "请检查当前AI连接的外部网络设置。", error)
            return
        confirmed_intent = self._retained_intent()
        if not self.research_network.isChecked() and self.execution_mode.currentData() == "auto":
            self._build_automatic(question, theoretical_only=True,
                research_error="尚未允许联网调研；没有发出公开资料检索请求，也没有改动联网权限。",
                research_status="offline")
            return
        choices = dict(self._research_choices)
        if self._research_panel is not None:
            try:
                for name in self._research_panel.answers:
                    choices.pop(name, None)
                choices.update(self._research_panel.selected_answers())
            except ValueError as error:
                self._research_panel.feedback.setText(str(error))
                self.status.setText("请确定影响结构的必要条件。")
                return
        from matwork.ai.research import ResearchClient
        from matwork.ai.research_modeling import research_modeling
        self.save_draft("structure", "prompt", self.query.text())
        document = self.profile_store.load()
        self.profile_store.save(document.profiles, document.active_profile_id,
                                research_network_enabled=self.research_network.isChecked())
        current = self._current_source()
        allow_theoretical_fallback = self.execution_mode.currentData() == "auto"
        network_enabled = self.research_network.isChecked()
        generation = self._generation + 1
        self.accept_structure.setEnabled(False)
        self.export_research_button.setEnabled(False)
        self.update_preview.setEnabled(False)
        def work(event):
            from matwork.ai.connections import AICancelled
            dossier = None
            try:
                dossier = research_modeling(question, client=client,
                    research_client=ResearchClient(network_enabled=network_enabled), current=current,
                    choices=choices, cancel_event=event,
                    progress=lambda message: self.progress_received.emit(generation, str(message)))
                structure = dossier.build(current=current, cancel_event=event) if dossier.status == "candidate" else None
                if structure is not None and confirmed_intent:
                    structure.metadata["intent_interpretation"] = confirmed_intent
                variants = []
                return dossier, structure, variants, ""
            except AICancelled:
                raise
            except Exception as error:
                if not allow_theoretical_fallback:
                    raise
                return dossier, None, [], str(error)
        def loaded(value):
            from matwork.ui.research_modeling import ResearchModelingPanel
            dossier, structure, variants, error = value
            if dossier is None:
                self._build_automatic(question, theoretical_only=True, research_error=error, research_status="failed")
                return
            self._clear_guidance()
            self._clear_intent()
            self._clear_research()
            self._clear_auto()
            self._research_choices = choices
            self._research_dossier = dossier
            self._research_question = question
            self._research_intent_record = confirmed_intent
            self._research_base_structure = structure
            self._research_variants = variants
            self._research_panel = ResearchModelingPanel(dossier)
            for name, field in self._research_panel.answers.items():
                if name in choices:
                    field.setCurrentText(choices[name])
            self._research_panel.changed.connect(self._research_changed)
            self._research_panel.continue_requested.connect(self.research_build)
            self._research_scroll = QScrollArea()
            self._research_scroll.setWidgetResizable(True)
            self._research_scroll.setWidget(self._research_panel)
            self.tabs.insertTab(0, self._research_scroll, "调研与结构方案")
            self._proposal = None
            self.notes.setPlainText(dossier.summary + "\n\n" + dossier.model_scope + "\n\n" +
                                   "\n".join(dossier.limitations) + "\n\n下一步：\n" + "\n".join(dossier.next_steps))
            if structure is not None:
                self.recipe.setReadOnly(False)
                self.recipe.setPlainText(dossier.candidate_plan.model_dump_json(indent=2))
                self._show_structure(structure)
                if variants:
                    self.variant_selector.blockSignals(True)
                    for variant in variants:
                        self.variant_selector.addItem(variant.title, variant.key)
                    self.variant_selector.setCurrentIndex(0)
                    self.variant_selector.blockSignals(False)
                    for widget in (self.variant_label, self.variant_selector, self.variant_notice):
                        widget.show()
                    self._select_research_variant()
                self.status.setText(f"调研方案已生成 · {len(structure.sites)}原子候选 · 核对适用范围后可加入项目")
            else:
                self.accept_structure.setEnabled(False)
                self.update_preview.setEnabled(False)
                self.status.setText("调研结果已保留；请补充左侧必要条件后继续搭建。")
                if self.execution_mode.currentData() == "auto":
                    reason = error or "检索资料尚不足以确定完整结构方案；关键条件仍待补充，已有资料仅供查阅。"
                    self._build_automatic(question, theoretical_only=True, research_reference=dossier,
                        research_error=reason, research_status="failed" if error else "needs_input")
                    return
            self.tabs.setCurrentWidget(self._research_scroll)
            self._refresh_generate_label()
        self.start_job(work, loaded, "理解研究目标", self._edit_controls())

    def _select_research_variant(self):
        index = self.variant_selector.currentIndex()
        if not 0 <= index < len(self._research_variants) or self._pending:
            return
        if (not self._request_matches_preview() or self.recipe.toPlainText() != self._preview_text or
                "research_modeling_reference" in self.structure.metadata):
            self.accept_structure.setEnabled(False)
            self.export_research_button.setEnabled(False)
            self.status.setText("条件或计划已修改，请重新生成后切换对照结构。")
            return
        variant = self._research_variants[index]
        self._show_structure(variant.structure)
        self.viewer.select_ids(variant.structure.metadata.get("research_comparison", {}).get("added_atom_ids", []))
        scope = self._research_dossier.model_scope
        self._research_panel.scope.setText("当前预览：" + variant.title + "\n" + scope)
        geometry = variant.structure.metadata.get("research_comparison", {}).get("geometry", {})
        details = [f"{len(variant.structure.sites)}原子"]
        if "atomic_planes" in geometry:
            details.append(f"{geometry['atomic_planes']}个原子平面（含添加原子）")
        if "vacuum_gap_angstrom" in geometry:
            details.append(f"当前有效总真空{geometry['vacuum_gap_angstrom']:.4g}Å")
        self._research_panel.geometry.setText("当前几何：" + " · ".join(details))
        self._research_panel.geometry.show()
        self._research_panel.feedback.setText("\n".join(variant.assumptions))
        self.status.setText(f"{variant.title} · {len(variant.structure.sites)}原子 · 未优化初态，可加入项目或导出全部对照")

    def export_research(self):
        self._recipe_changed()
        if self._pending or not self.export_research_button.isEnabled():
            self.status.setText("请先生成与当前条件一致的调研结构；手工修改后需重新核对调研方案。")
            return
        directory = QFileDialog.getExistingDirectory(self, "选择结构与调研依据的输出目录",
            str(self.owner_window.settings.value("export/research_directory", "")))
        if not directory:
            self.status.setText("已取消选择输出目录；调研结果和预览已保留。")
            return
        from matwork.science.research_outputs import export_research_bundle
        dossier, base, variants = self._research_dossier, self._research_base_structure, list(self._research_variants)
        def loaded(result):
            self.owner_window.settings.setValue("export/research_directory", directory)
            self.owner_window.settings.sync()
            self.status.setText("结构与调研依据已导出至所选目录的新子目录。")
            self.notes.appendPlainText("\n导出记录：\n" + json.dumps(result, ensure_ascii=False, indent=2, default=str))
            self._research_panel.show_export(str(result["directory"]))
        self.start_job(lambda event: export_research_bundle(dossier, base, directory,
            comparisons=variants or None, cancel_event=event), loaded, "导出结构与调研依据", self._edit_controls())

    def _clear_intent(self):
        if self._intent_scroll is not None:
            self.tabs.removeTab(self.tabs.indexOf(self._intent_scroll))
            self._intent_scroll.deleteLater()
        self._intent = self._intent_panel = self._intent_scroll = None
        self._confirmed_intent = self._confirmed_intent_signature = None
        if hasattr(self, "generate"):
            self.generate.setText("一键生成并预览")

    def _intent_signature(self):
        return self._intent_panel.signature() if self._intent_panel is not None else None

    def _intent_is_confirmed(self):
        return self._intent_panel is None or (self._confirmed_intent is not None and
            self._confirmed_intent_signature == self._intent_signature())

    def _intent_changed(self):
        if self._pending:
            self.cancel_pending()
        self._confirmed_intent = self._confirmed_intent_signature = None
        self._clear_guidance()
        self.generate.setText("确认理解并继续")
        self._intent_panel.feedback.setText("专业理解已修改；请重新确认后继续。")
        self.update_preview.setEnabled(False)
        self.accept_structure.setEnabled(False)
        self.export_research_button.setEnabled(False)

    def interpret(self):
        if self._pending:
            return
        question = self.query.text().strip()
        if not question:
            self.status.setText("请先描述想搭建的材料或需要怎样修改结构，可以使用日常语言。")
            return
        from matwork.ai.intent import interpret_intent
        client = self._session_ai_client()
        self.save_draft("structure", "prompt", question)
        current = self._current_source()
        self._confirmed_intent = self._confirmed_intent_signature = None
        self.accept_structure.setEnabled(False)
        self.update_preview.setEnabled(False)
        self.export_research_button.setEnabled(False)
        if self._intent_panel is not None:
            self._intent_panel.feedback.setText("正在重新整理；原理解已保留，之后仍需确认。")
            self.generate.setText("确认理解并继续")
        def loaded(interpretation):
            from matwork.ui.intent_review import IntentReviewPanel
            self._clear_guidance()
            self._clear_intent()
            self._clear_research()
            self._clear_auto()
            self._intent = interpretation
            self._intent_panel = IntentReviewPanel(interpretation)
            self._intent_panel.changed.connect(self._intent_changed)
            self._intent_panel.confirmed.connect(self.confirm_intent)
            self._intent_panel.retry_requested.connect(self.interpret)
            self._intent_scroll = QScrollArea()
            self._intent_scroll.setWidgetResizable(True)
            self._intent_scroll.setWidget(self._intent_panel)
            self.tabs.insertTab(0, self._intent_scroll, "专业理解")
            self.tabs.setCurrentWidget(self._intent_scroll)
            self.generate.setText("确认理解并继续")
            self.status.setText("已整理专业表述；请核对左侧理解与选项，原始输入已保留。")
        self.start_job(lambda event: interpret_intent(question, purpose="modeling", current=current,
                       client=client, cancel_event=event), loaded, "整理专业理解", self._edit_controls())

    def confirm_intent(self):
        if self._pending or self._intent_panel is None:
            return
        try:
            self._confirmed_intent = self._intent_panel.resolve()
        except ValueError as error:
            self._intent_panel.feedback.setText(str(error))
            self.status.setText("请补充专业理解中的必填选项；尚未生成结构。")
            return
        self._confirmed_intent_signature = self._intent_signature()
        self._intent_panel.feedback.setText("已由用户确认；修改表述或选项后需要重新确认。")
        self.propose()

    def _guidance_signature(self):
        return self._guidance_panel.signature() if self._guidance_panel is not None else None

    def _show_guidance(self, guidance):
        from matwork.ui.modeling_guidance import BuildGuidancePanel
        self._clear_guidance()
        self._guidance = guidance
        self._guidance_panel = BuildGuidancePanel(guidance)
        self._guidance_panel.changed.connect(self._recipe_changed)
        self._guidance_scroll = QScrollArea()
        self._guidance_scroll.setWidgetResizable(True)
        self._guidance_scroll.setWidget(self._guidance_panel)
        self.tabs.insertTab(0, self._guidance_scroll, "补齐参数")
        self.tabs.setCurrentIndex(0)
        self.generate.setText("确认参数并生成")
        self.accept_structure.setEnabled(False)
        self.update_preview.setEnabled(False)
        self.clear_error()
        self.status.setText("已识别材料与尺寸；请核对左侧参数，再确认生成。")

    def _recipe_changed(self):
        if hasattr(self, "accept_structure"):
            valid = not self._pending and self.structure is not None and self._request_matches_preview()
            self.update_preview.setEnabled(valid and bool(self.recipe.toPlainText().strip()))
            self.accept_structure.setEnabled(valid and self.recipe.toPlainText() == self._preview_text)
            if hasattr(self, "export_research_button"):
                self.export_research_button.setEnabled(self.accept_structure.isEnabled() and
                    self._research_dossier is not None and self._research_base_structure is not None and
                    "research_modeling_reference" not in self.structure.metadata)
                self.variant_selector.setEnabled(self.export_research_button.isEnabled())

    def propose(self):
        if self._pending:
            return
        question = self.query.text().strip()
        if not question:
            self.status.setText("请描述材料、晶型或表面，以及需要的尺寸。")
            return
        self.save_draft("structure", "prompt", question)
        if self._intent_panel is not None:
            if self._confirmed_intent is None or self._confirmed_intent_signature != self._intent_signature():
                self.confirm_intent()
                return
            question = self._confirmed_intent["professional_question"]
        elif self._research_dossier is not None:
            question = self._effective_question()
        elif self._auto_result is not None:
            question = self._effective_question()
        if self._should_research(question):
            self.research_build()
            return
        if self.execution_mode.currentData() == "auto":
            self._build_automatic(question)
            return
        from matwork.ai.modeling import propose_modeling
        from matwork.ai.modeling_guidance import inspect_build_request
        current = self._current_source()
        automatic = self.execution_mode.currentData() == "guided"
        if not automatic and self.client is None:
            self.show_error("尚未选择AI连接。", "请选择可用AI连接，或将执行方式切换为“自动选择”以使用本地科研规则。")
            return
        guidance_record = None
        try:
            guidance = inspect_build_request(question, current=current)
            if guidance is not None:
                if guidance.missing_fields and self._guidance is None:
                    self._show_guidance(guidance)
                    return
                values = self._guidance_panel.values() if self._guidance_panel else {}
                resolved = guidance.resolved_question(values)
                if self._guidance_panel:
                    guidance_record = {
                        "original_question": question, "resolved_question": resolved,
                        "crystal": guidance.crystal,
                        "confirmed_parameters": values,
                        "parameter_sources": self._guidance_panel.sources(values),
                        "notice": "用户确认的初始建模参数；尚未进行结构优化或尺寸收敛验证。",
                    }
                question = resolved
            elif automatic and self._confirmed_intent is None:
                # Only use the local parser to recognize precise requests. It
                # does not build coordinates, invoke a model or run an engine.
                try:
                    self._local_proposal(question)
                except ValueError:
                    self.interpret()
                    return
        except ValueError as error:
            if automatic and self._confirmed_intent is None and self._guidance_panel is None:
                # Everyday wording or convertible units may need interpretation
                # before the deliberately strict geometry grammar can consume it.
                self.interpret()
                return
            if automatic or self._guidance_panel is not None:
                self.accept_structure.setEnabled(False)
                self.show_error("请检查建模参数；输入和已有预览已保留。", error)
                return
        if current and not question.startswith("当前结构"):
            question = "当前结构，" + question
        confirmed_intent = self._retained_intent()
        client = self._session_ai_client()
        def work(event):
            proposal = None
            if automatic:
                try:
                    proposal = propose_modeling(question, current=current,
                        selected_indices=self.selected_indices if current else None, client=None, cancel_event=event)
                except ValueError:
                    if client is None:
                        raise
            if proposal is None:
                proposal = propose_modeling(question, current=current,
                    selected_indices=self.selected_indices if current else None, client=client, cancel_event=event)
            structure = proposal.build(current=current, cancel_event=event)
            if guidance_record:
                structure.metadata["modeling_guidance"] = guidance_record
            if confirmed_intent:
                structure.metadata["intent_interpretation"] = confirmed_intent
            return proposal, structure
        def loaded(value):
            from matwork.science.modeling import describe_plan
            proposal, structure = value
            self._clear_research()
            self._clear_auto()
            self._proposal = proposal
            editable = proposal.plan.recipe if proposal.plan.source == "recipe" and not proposal.plan.operations else proposal.plan
            self.recipe.setReadOnly(False)
            self.recipe.setPlainText(editable.model_dump_json(indent=2))
            route = "自动选择：完整明确指令由本地科研规则解析" if automatic and proposal.mode == "deterministic_rule" else (
                "自动选择：有限规则无法完整解析，使用当前AI" if automatic and client is not None else
                "执行方式：当前AI解析" if not automatic else "执行方式：本地科研规则")
            self.notes.setPlainText(route + f"\n来源：{proposal.mode} · {proposal.model or '科研规则'}\n\n" +
                                   "\n".join([*describe_plan(proposal.plan), "", *proposal.assumptions, *proposal.warnings]))
            if guidance_record:
                from matwork.ui.modeling_guidance import LABELS
                self.notes.appendPlainText("\n已确认参数：\n" + guidance_record["resolved_question"] + "\n" +
                                           "\n".join(f"{LABELS[s['field']]}：{s['value']} · {s['origin']}" for s in guidance_record["parameter_sources"]))
                self.tabs.setTabText(self.tabs.indexOf(self._guidance_scroll), "建模参数")
            self._show_structure(structure)
            self.tabs.setCurrentWidget(self.notes)
        self.start_job(work, loaded, "生成并校验结构", self._edit_controls())

    def _build_automatic(self, question, *, theoretical_only=False, research_reference=None, research_error="",
                         research_status=""):
        from matwork.ai.build_assistant import auto_build
        current = self._current_source()
        client = None if theoretical_only else self._session_ai_client()
        confirmed_intent = self._retained_intent()
        generation = self._generation + 1
        self.accept_structure.setEnabled(False)
        self.update_preview.setEnabled(False)
        self.export_research_button.setEnabled(False)
        def work(event):
            result = auto_build(question, client=client, current=current,
                selected_indices=self.selected_indices if current else None, cancel_event=event,
                progress=lambda message: self.progress_received.emit(generation, str(message)))
            if confirmed_intent:
                result.structure.metadata["intent_interpretation"] = confirmed_intent
            if research_status:
                evidence = research_reference.research_bundle.evidence if research_reference is not None else []
                result.structure.metadata["auto_build"].update({
                    "research_attempt_status": research_status, "research_failure_reason": research_error,
                    "source_summary": [{"source_id": item.source_id, "title": item.title, "url": item.url,
                                        "scope": "本次检索所得资料仅供查阅；未用作理论候选的数值来源。"} for item in evidence],
                })
                if research_reference is not None:
                    result.structure.metadata["research_modeling_reference"] = {
                        "dossier": research_reference.model_dump(mode="json"), "applies_to_current_geometry": False,
                        "notice": "调研未形成完整可执行方案；当前预览来自独立本地理论候选，不能称为调研完成。",
                    }
            return result
        def loaded(result):
            self._clear_guidance()
            self._clear_intent()
            if research_reference is None:
                self._clear_research()
            else:
                self._research_reference_dossier = research_reference
                self._research_dossier = None
                self._research_base_structure = None
                self._research_variants = []
            self._auto_result = result
            self._auto_question = question
            self._auto_intent_record = confirmed_intent
            self._proposal = result.proposal
            self.recipe.setReadOnly(result.proposal is None)
            if result.proposal is None:
                self.recipe.clear()
            else:
                plan = result.proposal.plan
                editable = plan.recipe if plan.source == "recipe" and not plan.operations else plan
                self.recipe.setPlainText(editable.model_dump_json(indent=2))
            self.notes.setPlainText(result.summary + "\n\n" + "\n".join(result.assumptions))
            self._show_structure(result.structure)
            self.tabs.setCurrentWidget(self.auto_notes)
            self._refresh_generate_label()
            if research_status:
                self.status.setText("调研尚未完成；已提供本地理论起点与推荐参数，失败原因与已有资料已保留。")
            elif result.proposal is None:
                self.status.setText("当前结构保留为新版本；所需编辑尚未执行，请查看未满足要求。")
            elif result.ai_error:
                self.status.setText("AI不可用，已显示理论起点；错误摘要、候选范围及推荐参数见左侧。")
            elif result.unmet_requirements:
                self.status.setText(f"已给出{len(result.structure.sites)}原子起点；部分要求未满足，请核对左侧说明。")
            else:
                self.status.setText(f"已生成{len(result.structure.sites)}原子起点与推荐参数；未优化、未进行计算。")
        self.start_job(work, loaded, "生成结构起点与理论推荐", self._edit_controls())

    def _show_auto_recommendations(self, structure):
        record = structure.metadata.get("auto_build")
        if not record:
            return
        modes = {"strict_local": "完整明确指令由本地科研规则解析", "local_theory": "本地理论候选",
                 "ai_assisted_theory": "AI辅助理解与本地理论候选", "current_reference": "保留当前几何作为参考",
                 "manual_theory": "手工编辑后的几何与重新估算参数"}
        research_notice = ("当前候选参数来自理论；研究尝试与已有资料见下方参考，尚未运行科学计算或验证收敛。"
                           if record.get("research_attempt_status") else
                           "本次未联网调研、未运行科学计算；参数尚未验证收敛。")
        lines = [str(record.get("summary", "")), "来源：" + modes.get(record.get("mode"), str(record.get("mode", ""))),
                 research_notice]
        if record.get("model"):
            lines.append("语义模型：" + str(record["model"]))
        if record.get("research_attempt_status"):
            lines.extend(["", "【调研尚未完成；当前为独立理论起点】", str(record.get("research_failure_reason", "")),
                          "没有自动修改联网权限；以下参数不冒充检索所得的已验证数值。"])
            for item in record.get("source_summary", []):
                lines.extend(["已取得资料（仅供参考）：" + str(item.get("title", "")),
                              str(item.get("url", "")), str(item.get("scope", ""))])
        if record.get("ai_error"):
            lines.extend(["", "【AI不可用，已显示理论起点】", str(record["ai_error"])])
        unmet = record.get("unmet_requirements", [])
        if unmet:
            lines.extend(["", "【尚未满足的要求；不能视为已完成】", *("• " + str(item) for item in unmet)])
        actual_summary = structure.metadata.get("modeling_summary", [])
        if not actual_summary and structure.metadata.get("recipe"):
            from matwork.science.modeling import StructurePlan, describe_plan
            actual_summary = describe_plan(StructurePlan(source="recipe", recipe=structure.metadata["recipe"]))
        lengths = [sum(float(value) ** 2 for value in vector) ** .5 for vector in structure.cell]
        lines.extend(["", "当前实际结构", *map(str, actual_summary), f"原子数：{len(structure.sites)}",
                      "周期边界：" + "，".join(f"{axis}={'周期' if periodic else '非周期'}"
                                               for axis, periodic in zip("abc", structure.pbc)),
                      "当前晶胞向量长度：" + "，".join(f"{axis}={length:.6g}Å"
                                                       for axis, length in zip("abc", lengths))])
        lines.extend(["", "专业理解", str(record.get("professional_question", self._effective_question())),
                      "", "结构选择与假设", *("• " + str(item) for item in record.get("assumptions", [])),
                      "", "理论试算参数（尚未应用到计算任务）"])
        labels = {"kpoints": "k点网格", "cutoff_trials": "截断能扫描", "mixing_beta": "SCF混合系数",
                  "conv_thr_ry": "电子SCF阈值", "validation_sequence": "验证顺序"}
        bases = {"geometry_estimate": "晶胞几何估算", "engineering_trials": "待验证的试算扫描",
                 "engineering_start": "工程初值", "method_plan": "验证方法建议"}
        for item in record.get("parameter_recommendations", []):
            name = str(item.get("parameter", "参数"))
            value = json.dumps(item.get("value"), ensure_ascii=False)
            lines.extend(["", f"{labels.get(name, name)}：{value}{item.get('unit', '')}",
                          "依据：" + bases.get(item.get("basis"), str(item.get("basis", ""))),
                          str(item.get("reason", ""))])
            if item.get("formula"):
                lines.append("公式：" + str(item["formula"]))
            lines.extend("注意：" + str(issue) for issue in item.get("issues", []))
            lines.extend("方法来源：" + str(url) for url in item.get("source_urls", []))
        lines.extend(["", "参考来源（内置已核对资料；本次没有重新检索）"])
        for source in record.get("sources", []):
            lines.extend([str(source.get("title", "")), str(source.get("url", "")), str(source.get("scope", "")), ""])
        self.auto_notes.setPlainText("\n".join(lines))

    def _edit_controls(self):
        controls = (self.generate, self.normalize, self.research_build_button, self.research_network,
                    self.research_ai_scope, self.research_extended_budget,
                    self.update_preview, self.accept_structure, self.export_research_button, self.variant_selector,
                    self.recipe, self.query,
                    self.source_mode, self.examples, self.execution_mode)
        return controls + tuple(panel for panel in (self._guidance_panel, self._intent_panel, self._research_panel) if panel is not None)

    def rebuild(self):
        from matwork.science.modeling import StructurePlan, execute_plan
        from matwork.science.recipes import StructureRecipe, build_recipe
        if self._pending or not self._request_matches_preview() or not self.recipe.toPlainText().strip():
            self.accept_structure.setEnabled(False)
            self.update_preview.setEnabled(False)
            self.export_research_button.setEnabled(False)
            self.status.setText("建模指令或参数已修改，请点击上方生成按钮重新解析。")
            return
        text = self.recipe.toPlainText()
        question = self.query.text()
        original = self._proposal.model_dump() if self._proposal else None
        research_reference = self._research_dossier.model_dump(mode="json") if self._research_dossier else None
        auto_reference = self.structure.metadata.get("auto_build") if self.structure is not None else None
        confirmed_intent = self._retained_intent()
        current = self._current_source()
        def work(event):
            value = json.loads(text)
            if isinstance(value, dict) and "source" in value:
                plan = StructurePlan.model_validate(value)
                if (plan.source == "current") != (current is not None):
                    raise ValueError("计划来源与上方操作对象不一致，请切换操作对象后重新生成。")
                structure = execute_plan(plan, current=current)
            else:
                if current is not None:
                    raise ValueError("当前结构编辑需要含source和operations的操作计划。")
                structure = build_recipe(StructureRecipe.model_validate_json(text))
            structure.metadata["recipe_provenance"] = {
                "mode": "user_edit", "question": question,
                "original_proposal": original,
                "notice": "用户手工编辑配方；原模型说明与假设可能不再适用于新结构，尚未优化。"}
            if confirmed_intent:
                structure.metadata["intent_interpretation"] = confirmed_intent
            if research_reference:
                structure.metadata["research_modeling_reference"] = {
                    "dossier": research_reference, "applies_to_current_geometry": False,
                    "notice": "用户手工编辑了结构计划；原调研参数及说明只作参考，需要重新核对。",
                }
            if auto_reference:
                from matwork.ai.build_assistant import theoretical_parameters
                structure.metadata["auto_build_reference"] = {
                    "original": auto_reference, "applies_to_current_geometry": False}
                structure.metadata["auto_build"] = {
                    **auto_reference, "mode": "manual_theory", "model": None, "ai_error": "",
                    "summary": "已按手工计划重建，并根据新晶胞重新估算理论试算参数。",
                    "assumptions": ["已手工编辑；请重新核对原结构选择与假设。原记录保存在auto_build_reference中。"],
                    "parameter_recommendations": theoretical_parameters(structure),
                    "sources": [{"title": item.get("title", ""), "url": item.get("url", ""),
                                 "scope": "原方案参考来源；手工修改后须重新核对其适用范围。"}
                                for item in auto_reference.get("sources", [])],
                    "plan": value,
                }
            return structure
        self.notes.appendPlainText("\n正在按手工配方重建：原AI说明与假设可能不适用于修改后的结构。")
        self.start_job(work, self._show_structure, "按编辑后的计划重建", self._edit_controls())

    def _show_structure(self, structure):
        self.structure = structure
        self._preview_text = self.recipe.toPlainText()
        self._preview_query = self.query.text()
        self._preview_guidance = self._guidance_signature()
        self._preview_intent = self._intent_signature()
        self._preview_research = self._research_signature()
        self._preview_request_signature = self._request_signature()
        self.viewer.set_structure(structure)
        if self._research_panel is not None and "research_modeling_reference" in structure.metadata:
            if structure.metadata.get("auto_build", {}).get("research_attempt_status"):
                self._research_panel.scope.setText("当前输出范围：独立理论候选。调研尚未完成；已有资料仅供参考。")
                self._research_panel.feedback.setText("可继续补充调研条件；理论候选的数值参数并非取自这些题录。")
            else:
                self._research_panel.scope.setText("当前输出范围：手工修改后的结构。原调研参数及说明只作参考，需要重新核对。")
                self._research_panel.feedback.setText("当前预览来自手工编辑的计划；原调研结论不自动适用于修改后的结构。")
        self.update_preview.setEnabled(bool(self.recipe.toPlainText().strip()) and not self.recipe.isReadOnly())
        self.accept_structure.setEnabled(True)
        self.export_research_button.setEnabled(self._research_dossier is not None and
            self._research_base_structure is not None and "research_modeling_reference" not in structure.metadata)
        self.variant_selector.setEnabled(self.export_research_button.isEnabled())
        self.status.setText(f"已生成{len(structure.sites)}原子 · 未优化初始结构 · 确认后加入项目")
        steps = structure.metadata.get("modeling_steps", [])
        if steps:
            self.notes.appendPlainText("\n执行记录：\n" + "\n".join(
                f"{step['step']}. {step['summary']} · 影响{step['affected_atoms']}个原子"
                for step in steps))
        checks = structure.metadata.get("geometry_checks", [])
        if checks:
            self.notes.appendPlainText("\n几何检查：\n" + "\n".join(str(c.get("message", c)) for c in checks))
        self._show_auto_recommendations(structure)
        self._save_review()

    def accept(self):
        self._recipe_changed()
        if self._pending or not self.accept_structure.isEnabled():
            self.status.setText("请先确认当前理解与参数，并生成对应的新预览。")
            return
        super().accept()

    def done(self, result):
        self.save_draft("structure", "prompt", self.query.text())
        self._save_review()
        self.owner_window.settings.sync()
        embedded = getattr(self, "_embedded", False)
        super().done(result)
        if not embedded:
            self.viewer.close()


PARAMETER_NAMES = {
    "ecutwfc_ry": "波函数截断（Ry）", "ecutrho_ry": "电荷密度截断（Ry）", "kpoints": "k点网格",
    "mixing_beta": "密度混合系数", "electron_maxstep": "最大SCF步数",
}


class ParameterAdviceDialog(ReviewDialog):
    sources_received = Signal(int, object)

    def __init__(self, window, *, client=None, diagnosis=False):
        super().__init__("SCF收敛辅助" if diagnosis else "调研与参数建议", window)
        self.body.setSpacing(8)
        self.client, self.diagnosis = client, diagnosis
        self.request = window._request()
        self.structure = window._structure.model_copy(deep=True)
        self.advice = None
        self.bundle = None
        self.accepted_settings = None
        self._intent = None
        self._intent_panel = None
        self._intent_scroll = None
        self._confirmed_intent = None
        self._confirmed_intent_signature = None
        self._advice_input_signature = None
        self._bundle_signature = None
        self._advice_error = ""
        self._source_records = []
        self._bundle_question = ""
        self._last_advice = None
        self.trial_plan = None
        self._trial_key = None
        self.sources_received.connect(self._receive_sources)
        self.context = QLabel(client_caption(client).replace(" · 发送范围受连接设置限制", ""))
        self.context.setWordWrap(True)
        self.context.setTextFormat(Qt.TextFormat.PlainText)
        self.context.setProperty("role", "muted")
        self.body.addWidget(self.context)
        row = QHBoxLayout()
        self.query = QLineEdit()
        from matwork.ai.parameter_research import parameter_query
        self.bind_prompt_draft(self.query, "diagnosis" if diagnosis else "parameters", "draft/research_prompt",
                               parameter_query("截断能和k点收敛", self.structure))
        self.query.setPlaceholderText("例如：帮我查一下这块材料怎么选截断能和k点，算得稳一些")
        self.query.setMaxLength(2000)
        self.query.textChanged.connect(self._research_input_changed)
        row.addWidget(self.query, 1)
        self.normalize = QPushButton("整理为专业表述")
        self.normalize.clicked.connect(self.interpret)
        self.normalize.setVisible(not diagnosis)
        row.addWidget(self.normalize)
        self.literature_button = QPushButton("仅查文献")
        self.literature_button.setVisible(not diagnosis)
        self.literature_button.setToolTip("独立检索文献及官方资料，不调用AI。")
        self.literature_button.clicked.connect(lambda: self.propose(literature_only=True))
        row.addWidget(self.literature_button)
        self.generate = QPushButton("分析当前日志" if diagnosis else "调研并建议参数")
        self.generate.setProperty("primary", True)
        self.generate.clicked.connect(self.propose)
        row.addWidget(self.generate)
        self.body.addLayout(row)
        self.network = QCheckBox("允许向Crossref和官方手册网站发送确认后的检索词")
        from matwork.ai.connections import ProfileStore
        self.profile_store = ProfileStore(window._data_directory() / "ai-connections.json")
        self.network.setChecked(self.profile_store.load().research_network_enabled)
        self.network.setVisible(not diagnosis)
        self.network.toggled.connect(self._research_input_changed)
        self.query.setVisible(not diagnosis)
        self.body.addWidget(self.network)
        self.search_preview = QLabel()
        self.search_preview.setWordWrap(True)
        self.search_preview.setTextFormat(Qt.TextFormat.PlainText)
        self.search_preview.setProperty("role", "muted")
        self.search_preview.setVisible(not diagnosis)
        self.body.addWidget(self.search_preview)
        self.parameter_ai_scope = QCheckBox("向AI发送文献与计算摘要")
        self.parameter_ai_scope.setToolTip("只在本次窗口使用这些数据；不发送原子坐标、文件路径或API密钥，不改写已保存连接权限。")
        profile = getattr(client, "profile", None)
        from matwork.ai.parameter_research import PARAMETER_SCOPES
        self.parameter_ai_scope.setChecked(profile is not None and PARAMETER_SCOPES <= set(profile.allowed_scopes))
        self.parameter_ai_scope.setVisible(client is not None and not diagnosis)
        self.parameter_ai_scope.toggled.connect(self._research_input_changed)
        budget_row = QHBoxLayout()
        budget_row.addWidget(self.parameter_ai_scope)
        self.response_budget = QComboBox()
        self.response_budget.setAccessibleName("AI回答长度")
        tokens = profile.max_output_tokens if profile else 4096
        timeout = profile.timeout_seconds if profile else 90
        self.response_budget.addItem(f"沿用连接：{tokens}token／{timeout}秒", "saved")
        self.response_budget.addItem(f"长调研：{max(16384, tokens)}token／{max(240, timeout)}秒", "extended")
        if profile is not None and profile.provider == "deepseek":
            self.response_budget.setCurrentIndex(1)
        self.response_budget.setVisible(client is not None)
        self.response_budget.setToolTip("本次请求使用可见上限，不改连接设置或思考模式；提高上限可能增加API用量。")
        self.response_budget.currentIndexChanged.connect(self._research_input_changed)
        budget_row.addWidget(self.response_budget)
        self.budget_note = QLabel("仅本次；可能增加用量")
        self.budget_note.setProperty("role", "muted")
        self.budget_note.setWordWrap(False)
        self.budget_note.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.budget_note.setVisible(client is not None)
        budget_row.addWidget(self.budget_note)
        budget_row.addStretch()
        self.body.addLayout(budget_row)
        locks = QHBoxLayout()
        locks.addWidget(QLabel("锁定参数"))
        self.locks = {}
        for name, label in PARAMETER_NAMES.items():
            check = QCheckBox(label.split("（")[0])
            check.setChecked(bool(window.settings.value(f"ai/locked/{name}", False, type=bool)))
            self.locks[name] = check
            check.toggled.connect(self._research_input_changed)
            locks.addWidget(check)
        locks.addStretch()
        self.body.addLayout(locks)
        note = QLabel("仅勾选的建议会回填；可编辑建议初值，赝势、泛函及精度目标保持当前设置。")
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        self.body.addWidget(note)
        self.tabs = QTabWidget()
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["接受 / 参数", "当前值", "建议初值（待验证）", "依据", "查看依据"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setWordWrap(True)
        self.tabs.addTab(self.table, "参数差异")
        self.table.setColumnWidth(4, 140)
        self.trial_panel = QWidget()
        trial_layout = QVBoxLayout(self.trial_panel)
        self.trial_notice = QLabel("本地规则生成的收敛试算组合；不是论文报告的已收敛值，也未运行或回填。")
        self.trial_notice.setWordWrap(True)
        self.trial_notice.setTextFormat(Qt.TextFormat.PlainText)
        trial_layout.addWidget(self.trial_notice)
        self.trial_table = QTableWidget(0, 4)
        self.trial_table.setHorizontalHeaderLabels(["阶段", "波函数截断（Ry）", "密度截断（Ry）", "k点网格"])
        self.trial_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.trial_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.trial_table.verticalHeader().hide()
        self.trial_table.setMinimumHeight(120)
        trial_layout.addWidget(self.trial_table, 1)
        self.trial_explain = QPushButton("查看测试方法与注意事项")
        self.trial_explain.setCheckable(True)
        trial_layout.addWidget(self.trial_explain)
        self.trial_details = QPlainTextEdit()
        self.trial_details.setReadOnly(True)
        self.trial_details.setMaximumHeight(95)
        self.trial_details.hide()
        self.trial_explain.toggled.connect(self.trial_details.setVisible)
        trial_layout.addWidget(self.trial_details)
        self.tabs.addTab(self.trial_panel, "收敛试算（规则）")
        self.tabs.setTabVisible(self.tabs.indexOf(self.trial_panel), not diagnosis)
        self.sources = QTableWidget(0, 4)
        self.sources.setHorizontalHeaderLabels(["编号", "来源 / 标题", "证据类型", "查看来源"])
        self.sources.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.sources.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.sources.verticalHeader().hide()
        self.sources.setWordWrap(True)
        self.sources.setColumnWidth(0, 80)
        self.sources.setColumnWidth(2, 125)
        self.sources.setColumnWidth(3, 280)
        self.sources.cellDoubleClicked.connect(self.open_source)
        self.tabs.addTab(self.sources, "来源依据")
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setPlainText("SCF辅助仅调整数值求解策略；需要再次实际计算评估迭代数与耗时。" if diagnosis else
                                "检索题录、摘要与官方手册；不会把题录误当作已阅读全文。数值建议需要实际收敛测试。")
        self.tabs.addTab(self.notes, "分析说明")
        self.body.addWidget(self.tabs, 1)
        self.source_status = QLabel("检索完成后直接显示论文链接；AI失败不影响已取得的文献。")
        self.source_status.setWordWrap(True)
        self.source_status.setTextFormat(Qt.TextFormat.PlainText)
        self.source_status.setProperty("role", "muted")
        self.source_status.setVisible(not diagnosis)
        self.body.addWidget(self.source_status)
        self.export_research = QPushButton("导出调研记录")
        self.export_research.setToolTip("导出原始建议、文献链接及引用；AI建议失败时也能导出已经取得的文献。")
        self.export_research.setEnabled(False)
        self.export_research.setVisible(not diagnosis)
        self.export_research.clicked.connect(self.export_record)
        self.footer.insertWidget(1, self.export_research)
        self.apply_button = QPushButton("应用勾选项")
        self.apply_button.setProperty("primary", True)
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.apply_selected)
        self.footer.insertWidget(1, self.apply_button)
        self.body.addLayout(self.footer)
        self.log = window.log_text.toPlainText()
        self.asset_records = list(window._asset_records)
        selected = next((r for r in window._runs if r.get("id") == window._selected_run), None)
        if diagnosis and selected:
            self.context.setText(self.context.text() + f"\n日志任务：{selected['id']}。建议将以当前编辑参数为基准，请核对与原任务设置的差异。")
        self._update_search_preview()
        self._refresh_trials()
        self.restore_review_record("diagnosis" if self.diagnosis else "parameters", self.tabs)

    def _save_review(self):
        if self.bundle is None and self.advice is None and self._last_advice is None:
            return
        self.save_review_record("diagnosis" if self.diagnosis else "parameters", {
            "input": self.query.text(), "result_input": self._bundle_question,
            "structure_id": self.structure.id, "parameters": self.request.qe.model_dump(mode="json"),
            "advice": self.advice.model_dump(mode="json") if self.advice else None,
            "previous_advice": self._last_advice.model_dump(mode="json") if self._last_advice else None,
            "literature": self.bundle.model_dump(mode="json") if self.bundle else None,
            "notes": self.notes.toPlainText(), "error": self._advice_error,
            "edited_suggestions": [[self.table.item(row, col).text() if self.table.item(row, col) else ""
                for col in range(self.table.columnCount())] for row in range(self.table.rowCount())]})

    def _refresh_trials(self):
        if not hasattr(self, "trial_table"):
            return
        key = tuple(self.locked_fields())
        if self.trial_plan is not None and self._trial_key == key:
            return
        from matwork.ai.parameter_research import convergence_trials
        self._trial_key = key
        self._set_trials(convergence_trials(self.request.qe, self.structure, locked_fields=key))

    def _set_trials(self, plan):
        self.trial_plan = plan
        self.trial_table.setRowCount(len(plan["rows"]))
        for index, row in enumerate(plan["rows"]):
            values = ("1 · 截断能" if row["phase"] == "cutoff" else "2 · k网格（截断能待阶段1选定）",
                      str(row["ecutwfc_ry"]), str(row["ecutrho_ry"]), "×".join(map(str, row["kpoints"])))
            for column, text in enumerate(values):
                self.trial_table.setItem(index, column, QTableWidgetItem(text))
        self.trial_table.resizeRowsToContents()
        self.trial_details.setPlainText(plan["protocol"] + "\n\n" + plan["evaluation"] + "\n\n" + "\n".join(plan["issues"]))

    def _query_for_research(self):
        if self._confirmed_intent is not None and self._intent_panel is not None:
            if self._confirmed_intent_signature == self._intent_panel.signature():
                return self._confirmed_intent["research_query"]
        from matwork.ai.parameter_research import parameter_query
        return parameter_query(self.query.text(), self.structure)

    def _update_search_preview(self):
        if not hasattr(self, "search_preview"):
            return
        try:
            query = self._query_for_research()
            self.search_preview.setText("将检索：" + query)
            self.search_preview.setVisible(not self.diagnosis and query != self.query.text().strip())
        except ValueError:
            self.search_preview.setText("请输入研究目标；检索词会在这里显示。")

    def locked_fields(self):
        return [name for name, check in self.locks.items() if check.isChecked()]

    def _research_signature(self):
        return (self.query.text(), self.network.isChecked(),
                self._intent_panel.signature() if self._intent_panel is not None else None,
                self.parameter_ai_scope.isChecked(), self.response_budget.currentData(), tuple(self.locked_fields()))

    def _research_input_changed(self):
        if not hasattr(self, "apply_button"):
            return
        if self._pending:
            self.cancel_pending()
        if self._intent is not None and self._intent.original_question != self.query.text().strip():
            self.tabs.removeTab(self.tabs.indexOf(self._intent_scroll))
            self._intent_scroll.deleteLater()
            self._intent = self._intent_panel = self._intent_scroll = None
            self._confirmed_intent = self._confirmed_intent_signature = None
            self.generate.setText("调研并建议参数")
        self.apply_button.setEnabled(False)
        self._advice_input_signature = None
        self._update_search_preview()
        self._refresh_trials()
        if self.advice is not None:
            self.status.setText("输入或检索范围已改变；已有建议保留供查看，请重新生成后再应用。")

    def _research_intent_changed(self):
        if self._pending:
            self.cancel_pending()
        self._confirmed_intent = self._confirmed_intent_signature = None
        self.apply_button.setEnabled(False)
        self._advice_input_signature = None
        self.generate.setText("确认理解并调研")
        self._intent_panel.feedback.setText("专业理解或检索词已修改；请重新确认。")
        self._update_search_preview()

    def _research_controls(self):
        return (self.generate, self.normalize, self.apply_button, self.query, self.network,
                self.literature_button, self.parameter_ai_scope, self.response_budget, self.export_research,
                *self.locks.values(), *((self._intent_panel,) if self._intent_panel else ()))

    def _request_client(self, *, interpretation=False):
        from copy import copy

        from matwork.ai.connections import ConnectionProfile
        from matwork.ai.parameter_research import scoped_parameter_client
        extended = self.response_budget.currentData() == "extended"
        if not self.diagnosis and not interpretation:
            return scoped_parameter_client(self.client, allow_data=self.parameter_ai_scope.isChecked(), extended=extended)
        client = self.client
        if extended and getattr(client, "profile", None) is not None:
            client = copy(client)
            client.profile = ConnectionProfile.model_validate({**client.profile.model_dump(),
                "max_output_tokens": max(16384, client.profile.max_output_tokens),
                "timeout_seconds": max(240, client.profile.timeout_seconds)})
        return client

    def interpret(self):
        if self.diagnosis or self._pending:
            return
        question = self.query.text().strip()
        if not question:
            self.status.setText("请先用日常语言描述想了解的计算方法或参数。")
            return
        from matwork.ai.intent import interpret_intent
        self.save_draft("diagnosis" if self.diagnosis else "parameters", "prompt", question)
        self._confirmed_intent = self._confirmed_intent_signature = None
        self.apply_button.setEnabled(False)
        if self._intent_panel is not None:
            self._intent_panel.feedback.setText("正在重新整理；原理解与检索词已保留，之后仍需确认。")
        def loaded(interpretation):
            from matwork.ui.intent_review import IntentReviewPanel
            if self._intent_scroll is not None:
                self.tabs.removeTab(self.tabs.indexOf(self._intent_scroll))
                self._intent_scroll.deleteLater()
            self._intent = interpretation
            self._intent_panel = IntentReviewPanel(interpretation)
            self._intent_panel.changed.connect(self._research_intent_changed)
            self._intent_panel.confirmed.connect(self.confirm_intent)
            self._intent_panel.retry_requested.connect(self.interpret)
            self._intent_scroll = QScrollArea()
            self._intent_scroll.setWidgetResizable(True)
            self._intent_scroll.setWidget(self._intent_panel)
            self.tabs.insertTab(0, self._intent_scroll, "专业理解与检索词")
            self.tabs.setCurrentWidget(self._intent_scroll)
            self.generate.setText("确认理解并调研")
            self.status.setText("已整理专业理解与检索词；确认后按联网设置调研，当前尚未检索。")
        client = self._request_client(interpretation=True)
        self.start_job(lambda event: interpret_intent(question, purpose="research", current=self.structure,
                       client=client, cancel_event=event), loaded, "整理研究目标与检索词", self._research_controls())

    def confirm_intent(self):
        if self._pending or self._intent_panel is None:
            return
        try:
            self._confirmed_intent = self._intent_panel.resolve()
        except ValueError as error:
            self._intent_panel.feedback.setText(str(error))
            self.status.setText("请核对研究目标和检索词中的必填选项；尚未检索。")
            return
        self._confirmed_intent_signature = self._intent_panel.signature()
        from matwork.ai.operations import research_goal_locks
        explicit_locks = research_goal_locks(self.query.text(), self._confirmed_intent["professional_question"])
        for name in explicit_locks:
            self.locks[name].setChecked(True)
        feedback = "已由用户确认；将按当前联网选项使用上方检索词。"
        if explicit_locks:
            feedback += "\n已按原话或确认表述勾选锁定：" + "、".join(PARAMETER_NAMES[name] for name in sorted(explicit_locks))
        self._intent_panel.feedback.setText(feedback)
        self._update_search_preview()
        self.propose()

    def propose(self, checked=False, *, literature_only=False):
        if self._pending:
            return
        if not self.diagnosis:
            if not self.query.text().strip():
                self.status.setText("请输入材料或研究目标；可以只查文献，也可以同时获取参数建议。")
                return
            if self._intent_panel is not None and (self._confirmed_intent is None or
                    self._confirmed_intent_signature != self._intent_panel.signature()):
                self.confirm_intent()
                return
        from matwork.ai.connections import _check_cancel
        from matwork.ai.operations import diagnose_qe_convergence
        from matwork.ai.parameter_research import retrieve_parameter_sources
        from matwork.ai.provider import AIProviderError
        from matwork.ai.research import ResearchClient
        locked = self.locked_fields()
        original_question = self.query.text().strip()
        professional = self._confirmed_intent["professional_question"] if self._confirmed_intent else original_question
        goal = None if self.diagnosis else ("用户原始目标：" + original_question + "\n研究目标：" + professional)
        if not self.diagnosis:
            from matwork.ai.operations import research_goal_locks
            for name in research_goal_locks(original_question, professional):
                self.locks[name].setChecked(True)
            locked = self.locked_fields()
        network_enabled = self.network.isChecked()
        self.save_draft("diagnosis" if self.diagnosis else "parameters", "prompt", original_question)
        query = "" if self.diagnosis else self._query_for_research()
        bundle_key = (query, network_enabled)
        cached = (self.bundle.model_copy(deep=True) if not literature_only and self.bundle is not None and self.bundle.evidence
                  and self._bundle_signature is not None and self._bundle_signature[0] == query else None)
        generation = self._generation + 1
        # Snapshot all request choices on the GUI thread. Workers never read
        # QWidget values; a changed generation discards their late output.
        allow_ai = self.parameter_ai_scope.isChecked()
        extended = self.response_budget.currentData() == "extended"
        source_client = self.client
        diagnosis_client = self._request_client() if self.diagnosis else None
        for name, check in self.locks.items():
            self.owner_window.settings.setValue(f"ai/locked/{name}", check.isChecked())
        if not self.diagnosis:
            document = self.profile_store.load()
            self.profile_store.save(document.profiles, document.active_profile_id,
                                    research_network_enabled=self.network.isChecked())
        def work(event):
            if self.diagnosis:
                return None, diagnose_qe_convergence(self.request.qe, self.log, client=diagnosis_client,
                                                     locked_fields=locked, cancel_event=event)
            bundle = cached or retrieve_parameter_sources(query, ResearchClient(network_enabled=network_enabled), cancel_event=event)
            _check_cancel(event)
            self.sources_received.emit(generation, (bundle, bundle_key, original_question))
            if literature_only:
                return bundle, None, "", True
            from matwork.ai.parameter_research import scoped_parameter_client
            try:
                client = scoped_parameter_client(source_client, allow_data=allow_ai, extended=extended)
                if not bundle.evidence and client is not None:
                    raise AIProviderError("没有取得可核对的来源；请调整检索词或检查网络。未请求AI编造参数或论文。")
                advice, plan = self._generate_parameter_advice(bundle, client, goal, locked, event)
                return bundle, advice, "", False, plan
            except AIProviderError as error:
                if event.is_set():
                    raise
                return bundle, None, str(error)
            except ValueError as error:
                return bundle, None, str(error)
        self.apply_button.setEnabled(False)
        self._advice_error = ""
        self._advice_input_signature = None
        self._update_search_preview()
        self.start_job(work, self.show_advice, "检索文献与官方参数资料" if cached is None else "使用已取得文献生成参数建议",
                       self._research_controls())

    def _generate_parameter_advice(self, bundle, client, goal, locked, event):
        from matwork.ai.operations import suggest_qe_parameters
        from matwork.science.assets import inspect_model_asset
        metadata = {}
        elements = {site.species_label or site.symbol: site.symbol for site in self.structure.sites}
        for element, reference in self.request.qe.pseudopotentials.items():
            asset = next((a for a in self.asset_records if a.get("id") == reference), None)
            path = Path(asset["path"]) if asset else Path(reference)
            if not path.is_absolute():
                path = Path(self.request.qe.pseudo_dir) / path
            if path.is_file():
                symbol = elements.get(element, element)
                inspected = inspect_model_asset(path, "pseudopotential", symbol)
                if symbol not in metadata:
                    metadata[symbol] = inspected
                else:
                    combined = metadata[symbol]
                    for key in ('wfc_cutoff_ry', 'rho_cutoff_ry'):
                        values = [value for value in (combined.get(key), inspected.get(key)) if isinstance(value, (float, int))]
                        if values:
                            combined[key] = max(values)
                    for key in ('z_valence', 'pseudo_type'):
                        if combined.get(key) != inspected.get(key):
                            combined.pop(key, None)
                    combined.pop('builtin_library_id', None)
                    combined['cutoff_source'] = 'Maximum of inspected cutoffs across same-element species; includes separately labelled passivation'
        from matwork.ai.parameter_research import convergence_trials
        plan = convergence_trials(self.request.qe, self.structure, metadata, locked_fields=locked)
        return suggest_qe_parameters(bundle, self.request.qe, self.structure, metadata,
            client=client, locked_fields=locked, goal=goal, cancel_event=event), plan

    def _job_done(self, generation, result, error):
        super()._job_done(generation, result, error)
        if generation == self._generation and not self._pending and hasattr(self, "export_research"):
            self.export_research.setEnabled(self.bundle is not None)
            if error and self.bundle is not None:
                self._advice_error = error
                self.advice = None
                self._advice_input_signature = None
                self.apply_button.setEnabled(False)
                if self._last_advice is not None:
                    self.tabs.setTabText(self.tabs.indexOf(self.table), "上次参数（仅供参考）")
                self.status.setText("请求未完成；已取得的文献和链接保留，可重试或导出。")
                self._save_review()

    def _receive_sources(self, generation, payload):
        if generation != self._generation or not self._pending:
            return
        bundle, signature, question = payload
        self.bundle = bundle.model_copy(deep=True)
        self._bundle_signature, self._bundle_question = signature, question
        self._fill_sources(self.bundle.evidence)
        self.tabs.setCurrentWidget(self.sources)
        self.status.setText(f"已取得{len(bundle.evidence)}条来源，可直接打开文献；正在处理参数建议。")
        self._save_review()

    def _fill_sources(self, records):
        from matwork.ai.parameter_research import safe_source_url
        self._source_records = list(records)
        self.sources.setRowCount(0)
        self.sources.setRowCount(len(records))
        papers = sum(source.doi is not None for source in records)
        kinds = {"metadata": "题录（未取摘要）", "abstract": "已取得摘要", "official_manual": "官方手册原文", "full_text": "已取得正文"}
        for row, source in enumerate(records):
            identifier = f"文献{row + 1}" if source.doi else f"资料{row + 1}"
            year = f" · {source.year}" if source.year else ""
            for column, text in enumerate((identifier, source.title + year, kinds[source.kind], source.url)):
                item = QTableWidgetItem("" if column == 3 else text)
                item.setToolTip("<p>" + escape(source.source_id + "\n" + (source.excerpt or source.provenance)) + "</p>")
                item.setData(Qt.ItemDataRole.UserRole, source.source_id)
                if column == 3:
                    item.setData(Qt.ItemDataRole.UserRole + 1, source.url)
                self.sources.setItem(row, column, item)
            actions = QWidget()
            layout = QHBoxLayout(actions)
            layout.setContentsMargins(2, 2, 2, 2)
            layout.setSpacing(4)
            for title, function in (("打开链接", lambda checked=False, index=row: self.open_source(index, 3)),
                                    ("复制链接", lambda checked=False, index=row: self.copy_source(index)),
                                    ("复制引用", lambda checked=False, index=row: self.copy_source(index, citation=True))):
                button = QPushButton(title)
                button.setAccessibleName(title + "：" + source.title)
                button.setToolTip(source.url)
                button.setEnabled(safe_source_url(source.url))
                button.clicked.connect(function)
                layout.addWidget(button)
            self.sources.setCellWidget(row, 3, actions)
        self.sources.resizeRowsToContents()
        for row in range(len(records)):
            self.sources.setRowHeight(row, max(46, self.sources.rowHeight(row)))
        self.tabs.setTabText(self.tabs.indexOf(self.sources), f"文献与依据（{papers}篇）")
        if not self.diagnosis:
            self.source_status.setText(f"{papers}篇论文 · {len(records) - papers}条资料；题录/摘要不代表已读全文。")

    def copy_source(self, row, *, citation=False):
        from PySide6.QtWidgets import QApplication

        from matwork.ai.parameter_research import source_citation
        if 0 <= row < len(self._source_records):
            source = self._source_records[row]
            QApplication.clipboard().setText(source_citation(source) if citation else source.url)
            self.status.setText("已复制文献引用。" if citation else "已复制来源链接。")

    def focus_sources(self, source_ids):
        library_ids = {source.split(':')[1] for source in source_ids if source.startswith('Library:')}
        if library_ids:
            from PySide6.QtWidgets import QTextBrowser

            from matwork.science.library import catalog
            dialog = QDialog(self)
            dialog.setWindowTitle('赝势参数来源')
            dialog.resize(760, 420)
            layout = QVBoxLayout(dialog)
            browser = QTextBrowser()
            browser.setOpenExternalLinks(True)
            records = [item for item in catalog()['items'] if item['id'] in library_ids]
            browser.setHtml(''.join(
                f"<h3>{escape(item['name'])}</h3><p>波函数建议值：{escape(str(item.get('cutoff_hints_ry', {})))}Ry；"
                f"来源单位：{escape(item.get('cutoff_source_unit', 'Ry'))}；"
                f"密度截断：{item.get('rho_cutoff_ry', 'NC波函数4倍初始估计')}。均需当前体系收敛测试。</p>"
                f"<p><a href=\"{escape(item['report_url'], quote=True)}\">上游验证报告</a> · "
                f"<a href=\"{escape(item['citation_url'], quote=True)}\">方法文献</a></p>" for item in records))
            layout.addWidget(browser)
            close = QPushButton('关闭')
            close.clicked.connect(dialog.accept)
            layout.addWidget(close)
            dialog.exec()
            return
        self.tabs.setCurrentWidget(self.sources)
        self.sources.clearSelection()
        for row, source in enumerate(self._source_records):
            if source.source_id in source_ids:
                self.sources.selectRow(row)
                self.sources.scrollToItem(self.sources.item(row, 1))

    def export_record(self):
        if self._pending or self.bundle is None:
            return
        filename, _ = QFileDialog.getSaveFileName(self, "导出参数调研与文献",
            str(self.owner_window.settings.value("export/parameter_research", "参数调研与文献.md")),
            "Markdown (*.md);;JSON (*.json)")
        if not filename:
            self.status.setText("已取消导出；建议与文献保留。")
            return
        if not Path(filename).suffix:
            filename += ".md"
        from matwork.ai.parameter_research import export_parameter_record
        question, bundle, advice, error = self._bundle_question or self.query.text(), self.bundle, self.advice, self._advice_error
        plan = self.trial_plan
        def saved(result):
            self.owner_window.settings.setValue("export/parameter_research", filename)
            self.owner_window.settings.sync()
            self.status.setText("调研记录已导出：" + result["path"])
        self.start_job(lambda event: export_parameter_record(question, bundle, advice, filename,
            error=error, trial_plan=plan, cancel_event=event), saved, "导出参数建议与文献链接", self._research_controls())

    def show_advice(self, value):
        self.bundle, self.advice = value[:2]
        if len(value) > 4 and value[4] is not None:
            self._set_trials(value[4])
        self._advice_input_signature = self._research_signature() if self.advice is not None else None
        if self.bundle is not None:
            self._fill_sources(self.bundle.evidence)
            self.export_research.setEnabled(True)
            if not self._bundle_question:
                self._bundle_question = self.query.text()
        if self.advice is None:
            self._advice_error = value[2] if len(value) > 2 else ""
            literature_only = len(value) > 3 and value[3] is True
            if self._last_advice is None:
                self.table.setRowCount(0)
            else:
                self.tabs.setTabText(self.tabs.indexOf(self.table), "上次参数（仅供参考）")
            self.apply_button.setEnabled(False)
            self.notes.setPlainText(("文献检索完成；未请求AI参数建议。" if literature_only else
                "已保留实际检索取得的来源；本次参数建议未完成。") + "\n" + self._advice_error +
                ("\n\n上一次建议仅供参考：\n" + self._last_advice.summary if self._last_advice else ""))
            if self._advice_error:
                detail = self._advice_error
                if any(term in detail for term in ("截断", "输出上限", "超时", "timeout")):
                    detail += "\n可在本窗口“AI回答长度”选择长调研后重试；将复用已取得的文献，不重复检索。"
                self.show_error("文献链接已保留；参数建议未完成。", detail)
            self.tabs.setCurrentWidget(self.sources)
            self.generate.setText("用现有文献建议参数" if literature_only else "重试参数建议")
            self.status.setText("文献检索完成，可直接打开或复制链接。" if literature_only else
                                "文献链接已保留；请查看原因后重试参数建议。")
            self._save_review()
            return
        advice = self.advice
        self._last_advice = advice
        self._advice_error = ""
        self.tabs.setTabText(self.tabs.indexOf(self.table), "参数差异")
        self.table.setRowCount(0)
        self.table.setRowCount(len(advice.suggestions))
        for row, suggestion in enumerate(advice.suggestions):
            items = [PARAMETER_NAMES.get(suggestion.field, suggestion.field),
                     json.dumps(suggestion.before, ensure_ascii=False), json.dumps(suggestion.after, ensure_ascii=False),
                     suggestion.reason, ", ".join(suggestion.source_ids)]
            for column, text in enumerate(items):
                item = QTableWidgetItem("" if column == 4 else text)
                item.setToolTip("<p>" + escape(text) + "</p>")
                if column != 2:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if column == 0:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Unchecked)
                    item.setData(Qt.ItemDataRole.UserRole, suggestion.field)
                self.table.setItem(row, column, item)
            if suggestion.source_ids:
                source_button = QPushButton(f"查看依据（{len(suggestion.source_ids)}）")
                source_button.setToolTip("\n".join(suggestion.source_ids))
                source_button.clicked.connect(lambda checked=False, ids=tuple(suggestion.source_ids): self.focus_sources(ids))
                self.table.setCellWidget(row, 4, source_button)
        self.table.resizeRowsToContents()
        self.notes.setPlainText(f"来源：{advice.mode} · {advice.model or '科研规则'}\n\n{advice.summary}\n\n" + "\n".join(advice.warnings))
        for suggestion in advice.suggestions:
            self.notes.appendPlainText("\n" + PARAMETER_NAMES.get(suggestion.field, suggestion.field) +
                                       f" · 建议来源：{suggestion.origin}\n{suggestion.reason}")
            for source_id, excerpt in zip(suggestion.source_ids, suggestion.evidence_quotes):
                self.notes.appendPlainText(f"[{source_id}] 原文摘录：\n{excerpt}")
        if self.diagnosis:
            self.notes.appendPlainText("\n官方定义：\n" + "\n".join(advice.official_urls))
            self.sources.setRowCount(len(advice.official_urls))
            for row, url in enumerate(advice.official_urls):
                for col, text in enumerate(("qe_input_pw_manual", "QE INPUT_PW参数定义（规则依据，未在线取全文）", "规则参考", url)):
                    self.sources.setItem(row, col, QTableWidgetItem(text))
        self.apply_button.setEnabled(bool(advice.suggestions))
        if self._confirmed_intent is not None:
            self.notes.appendPlainText("\n用户确认的研究目标：\n" + self._confirmed_intent["professional_question"] +
                                       "\n实际检索词：\n" + self._confirmed_intent["research_query"])
        self.status.setText(f"已生成{len(advice.suggestions)}项待审阅建议，尚未修改当前参数。")
        self.generate.setText("重新建议参数")
        self._save_review()
        if not advice.suggestions:
            if self.diagnosis:
                self.tabs.setCurrentWidget(self.notes)
            else:
                self.tabs.setCurrentWidget(self.trial_panel)
                self.status.setText("AI未确认可回填数值；已提供本地收敛试算组合和文献，数值仍需实际验证。")
        else:
            self.tabs.setCurrentWidget(self.table)

    def open_source(self, row, column):
        from matwork.ai.parameter_research import safe_source_url
        if 0 <= row < self.sources.rowCount() and self.sources.item(row, 3):
            item = self.sources.item(row, 3)
            url = QUrl(item.data(Qt.ItemDataRole.UserRole + 1) or item.text())
            if safe_source_url(url.toString()):
                QDesktopServices.openUrl(url)

    def apply_selected(self):
        if not self.advice:
            return
        if not self.diagnosis and self._research_signature() != self._advice_input_signature:
            self.apply_button.setEnabled(False)
            self.status.setText("研究目标、锁定参数或检索范围已改变，请重新生成建议后再应用。")
            return
        from matwork.ai.operations import apply_qe_advice
        try:
            data = self.advice.model_dump()
            accepted = []
            for row, suggestion in enumerate(self.advice.suggestions):
                if self.table.item(row, 0).checkState() == Qt.CheckState.Checked:
                    edited = json.loads(self.table.item(row, 2).text())
                    data["suggestions"][row]["after"] = edited
                    if edited != suggestion.after:
                        data["suggestions"][row].update(original_after=suggestion.after, origin="user_edit",
                            reason="用户手动修改；原引用仅关联原始建议，不能直接支持新值。" + suggestion.reason)
                    accepted.append(suggestion.field)
            if not accepted:
                raise ValueError("请勾选至少一项参数修改。")
            current = self.owner_window._request().qe
            advice = type(self.advice).model_validate(data)
            # Snapshot validation also protects concurrent or programmatic edits.
            self.accepted_settings = apply_qe_advice(current, advice, accepted,
                                                     locked_fields=self.locked_fields(), structure=self.owner_window._structure)
        except Exception as error:
            self.status.setText("未应用任何修改：" + str(error))
            return
        self.accept()

    def done(self, result):
        self._save_review()
        if not self.diagnosis:
            self.save_draft("parameters", "prompt", self.query.text())
            self.owner_window.settings.sync()
        super().done(result)
