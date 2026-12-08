"""Native AI connection management with explicit scopes and DPAPI credentials."""
from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

from filelock import FileLock
from pydantic import ValidationError
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from matwork.ai.connections import (
    PRESETS,
    PROVIDER_PRESETS,
    AIClient,
    ConnectionProfile,
    ProfileStore,
    profile_from_preset,
)
from matwork.ai.provider import AIProviderError
from matwork.ai.secrets import DPAPISecretStore, SecretStoreError

SCOPE_LABELS = {
    "question": "输入的问题与建模指令",
    "structure_summary": "结构摘要：组成、原子数、晶胞、周期方向与约束数量",
    "parameters": "所选计算参数及其数值",
    "research_metadata": "调研查询词、取得的题录、摘要和官方手册摘录",
    "log_excerpt": "所选真实日志片段（可能含材料名称和计算路径）",
    "coordinates": "完整原子坐标（一般方案与结构指令默认不发送）",
}
PROTOCOL_LABELS = {
    "openai_responses": "OpenAI Responses",
    "openai_chat": "OpenAI兼容 Chat Completions",
    "anthropic": "Anthropic Messages",
    "gemini": "Gemini generateContent",
    "ollama": "Ollama本机原生协议",
}


def _safe_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        errors = exc.errors(include_input=False, include_url=False)
        return "；".join(str(item["msg"]) for item in errors[:4])
    if isinstance(exc, (AIProviderError, SecretStoreError)):
        return str(exc)
    return "操作未完成；配置与输入保留。请检查存储权限或服务协议后重试。"


class _RequestSignals(QObject):
    finished = Signal(str, object, str)


class _Request(QRunnable):
    def __init__(self, token: str, function):
        super().__init__()
        self.token, self.function = token, function
        self.signals = _RequestSignals()

    @Slot()
    def run(self):
        try:
            result = self.function()
            self.signals.finished.emit(self.token, result, "")
        except Exception as exc:
            # No traceback/request/header logging: credentials can be present
            # in the exception context of lower-level HTTP libraries.
            self.signals.finished.emit(self.token, None, _safe_error(exc))


class AIConnectionsDialog(QDialog):
    settingsSaved = Signal()

    def __init__(self, data_dir: Path | str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI与连接")
        self.resize(990, 790)
        self.setMinimumSize(760, 590)
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.profile_store = ProfileStore(self.data_dir / "ai-connections.json")
        self.secret_store = DPAPISecretStore(self.data_dir / "ai-secrets")
        self.pool = QThreadPool.globalInstance()
        self._drafts: dict[str, dict] = {}
        self._original: dict[str, ConnectionProfile] = {}
        self._pending_keys: dict[str, str] = {}
        self._clear_keys: set[str] = set()
        self._deleted: dict[str, ConnectionProfile] = {}
        self._current_id: str | None = None
        self._active_id: str | None = None
        self._loading = False
        self._closing = False
        self._current_request: str | None = None
        self._current_kind: str | None = None
        self._cancel_event: threading.Event | None = None
        self._requests: dict[str, _Request] = {}
        # Catalogue entries and attempt markers are session-only. No credentials
        # or catalogue claims are persisted, and failures never retry in a loop.
        self._catalogs: dict[str, list[str]] = {}
        self._auto_attempted: set[str] = set()
        self._discovery_timer = QTimer(self)
        self._discovery_timer.setSingleShot(True)
        self._discovery_timer.setInterval(750)
        self._discovery_timer.timeout.connect(self._discover_models)
        self._read_error = ""
        self._initial_config = None
        try:
            document = self.profile_store.load()
            self._initial_config = self.profile_store.path.read_bytes() if self.profile_store.path.exists() else None
            self._original = {profile.id: profile for profile in document.profiles}
            self._drafts = {profile.id: profile.model_dump() for profile in document.profiles}
            self._active_id = document.active_profile_id
            research_enabled = document.research_network_enabled
        except (AIProviderError, OSError, ValueError) as exc:
            self._read_error = _safe_error(exc)
            research_enabled = False
        if not self._drafts:
            profile = profile_from_preset("ollama")
            self._drafts[profile.id] = profile.model_dump()
            self._active_id = profile.id
        self._build(research_enabled)
        self._refresh_profiles(next(iter(self._drafts)))
        if self._read_error:
            self.status.setText(self._read_error + "。为保护原配置，本窗口暂不允许覆盖保存。")
            self.save_button.setEnabled(False)

    def _build(self, research_enabled):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        title = QLabel("AI连接")
        title.setProperty("role", "heading")
        layout.addWidget(title)
        note = QLabel("服务商、模型与访问权限")
        note.setToolTip("选择厂商并允许连接，粘贴API密钥后自动读取模型；生成测试由你手动发起。")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        layout.addWidget(note)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.addWidget(QLabel("连接配置"))
        self.profile_list = QListWidget()
        self.profile_list.setAccessibleName("AI连接配置列表")
        self.profile_list.setMinimumWidth(170)
        self.profile_list.currentItemChanged.connect(self._select_profile)
        left_layout.addWidget(self.profile_list, 1)
        actions = QHBoxLayout()
        for label, callback in (("新建", self.add_profile), ("复制", self.copy_profile), ("删除", self.delete_profile)):
            button = QPushButton(label)
            button.clicked.connect(callback)
            actions.addWidget(button)
        left_layout.addLayout(actions)
        splitter.addWidget(left)
        tabs = QTabWidget()
        tabs.addTab(self._connection_page(), "连接与模型")
        tabs.addTab(self._privacy_page(research_enabled), "联网与数据")
        splitter.addWidget(tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([210, 730])
        layout.addWidget(splitter, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(5)
        self.progress.hide()
        layout.addWidget(self.progress)
        status_row = QHBoxLayout()
        self.status = QLabel("未执行网络测试。保存配置不会发出模型请求，也不会修改计算任务。")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        status_row.addWidget(self.status, 1)
        self.cancel_request = QPushButton("取消请求")
        self.cancel_request.clicked.connect(self.cancel_network_request)
        self.cancel_request.hide()
        status_row.addWidget(self.cancel_request)
        layout.addLayout(status_row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.save_button.setText("保存设置")
        self.save_button.setProperty("primary", True)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.save_settings)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _scroll(widget):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(widget)
        return scroll

    def _connection_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(13)
        form = QFormLayout()
        form.setSpacing(11)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(100)
        self.name_edit.setAccessibleName("连接名称")
        self.provider_combo = QComboBox()
        for preset in PROVIDER_PRESETS:
            self.provider_combo.addItem(preset.name, preset.id)
        self.provider_combo.setAccessibleName("AI服务厂商")
        self.provider_combo.activated.connect(self._preset_selected)
        self.protocol_combo = QComboBox()
        for key, label in PROTOCOL_LABELS.items():
            self.protocol_combo.addItem(label, key)
        self.protocol_combo.setAccessibleName("API协议")
        self.address_edit = QLineEdit()
        self.address_edit.setMaxLength(512)
        self.address_edit.setPlaceholderText("填写完整API根地址；不包含/chat/completions等生成接口")
        self.address_edit.setAccessibleName("API根地址")
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_combo.lineEdit().setMaxLength(200)
        self.model_combo.lineEdit().setPlaceholderText("填写密钥后自动读取；也可手动填写模型ID")
        self.model_combo.setAccessibleName("可用模型，可选择或手动填写模型ID")
        self.model_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.model_combo.setToolTip("选择真实目录中的模型，或输入控制台提供的模型ID；Alt+↓可展开列表。")
        self.choose_model_button = QPushButton("选择模型 ▾")
        self.choose_model_button.setAccessibleName("展开可用模型列表")
        self.choose_model_button.clicked.connect(self.model_combo.showPopup)
        self.choose_model_button.setEnabled(False)
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(5, 300)
        self.timeout_spin.setSuffix("秒")
        self.tokens_spin = QSpinBox()
        self.tokens_spin.setRange(128, 16384)
        self.tokens_spin.setSingleStep(512)
        self.format_combo = QComboBox()
        for label, value in (("按预设：提示词JSON", "prompt_json"), ("JSON对象模式", "json_object"), ("JSON Schema模式", "json_schema")):
            self.format_combo.addItem(label, value)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setMaxLength(8192)
        self.key_edit.setAccessibleName("API密钥，安全输入")
        key_row = QHBoxLayout()
        key_row.addWidget(self.key_edit, 1)
        self.clear_key_button = QPushButton("清除已存密钥")
        self.clear_key_button.clicked.connect(self.toggle_clear_key)
        key_row.addWidget(self.clear_key_button)
        self.key_status = QLabel()
        self.key_status.setWordWrap(True)
        self.key_status.setProperty("role", "muted")
        self.key_status.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.active_check = QCheckBox("保存后使用此连接")
        self.active_check.toggled.connect(self._activate)
        for label, control in (("连接名称", self.name_edit), ("服务厂商", self.provider_combo),
                               ("API根地址", self.address_edit)):
            form.addRow(label, control)
        self.network_check = QCheckBox("允许连接此AI服务，并自动读取模型目录")
        self.network_check.setAccessibleName("允许外部网络并自动读取模型")
        self.network_check.toggled.connect(self._form_changed)
        self.network_check.toggled.connect(self._schedule_model_discovery)
        form.addRow("外部连接", self.network_check)
        form.addRow("API密钥", key_row)
        form.addRow("", self.key_status)
        model_row = QHBoxLayout()
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(self.choose_model_button)
        form.addRow("可用模型", model_row)
        self.catalog_status = QLabel("填写密钥后自动读取；可保留或更换自动选择的模型。")
        self.catalog_status.setWordWrap(True)
        self.catalog_status.setTextFormat(Qt.TextFormat.PlainText)
        self.catalog_status.setProperty("role", "muted")
        form.addRow("", self.catalog_status)
        form.addRow("", self.active_check)
        layout.addLayout(form)
        self.provider_note = QLabel()
        self.provider_note.setWordWrap(True)
        self.provider_note.setProperty("role", "muted")
        layout.addWidget(self.provider_note)
        self.destination_label = QLabel()
        self.destination_label.setTextFormat(Qt.TextFormat.PlainText)
        self.destination_label.setWordWrap(True)
        layout.addWidget(self.destination_label)
        action_row = QHBoxLayout()
        self.models_button = QPushButton("刷新模型")
        self.connection_button = QPushButton("连接测试")
        self.generation_button = QPushButton("生成测试")
        self.models_button.clicked.connect(lambda: self._test("models"))
        self.connection_button.clicked.connect(lambda: self._test("connection"))
        self.generation_button.clicked.connect(lambda: self._test("generation"))
        for button in (self.models_button, self.connection_button, self.generation_button):
            action_row.addWidget(button)
        layout.addLayout(action_row)
        note = QLabel("自动读取只请求模型目录，不发送项目数据。目录可见不代表生成可用；生成测试可能计费。保存设置后才保存密钥与模型选择。")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        layout.addWidget(note)
        docs = QPushButton("查看所选厂商官方接口文档 ↗")
        docs.clicked.connect(self.open_documentation)
        layout.addWidget(docs)
        self.advanced_group = QGroupBox("高级选项 · 协议、超时与输出")
        self.advanced_group.setCheckable(True)
        self.advanced_group.setChecked(False)
        advanced_layout = QVBoxLayout(self.advanced_group)
        advanced_body = QWidget()
        advanced_form = QFormLayout(advanced_body)
        advanced_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        for label, control in (("调用协议", self.protocol_combo), ("超时", self.timeout_spin),
                               ("最大输出token", self.tokens_spin), ("结构化输出", self.format_combo)):
            advanced_form.addRow(label, control)
        advanced_layout.addWidget(advanced_body)
        advanced_body.hide()
        self.advanced_group.toggled.connect(advanced_body.setVisible)
        layout.addWidget(self.advanced_group)
        layout.addStretch()
        for edit in (self.name_edit, self.address_edit, self.model_combo.lineEdit(), self.key_edit):
            edit.textEdited.connect(self._form_changed)
        self.key_edit.textEdited.connect(self._key_edited)
        self.protocol_combo.activated.connect(self._form_changed)
        self.format_combo.activated.connect(self._form_changed)
        self.model_combo.activated.connect(self._form_changed)
        self.timeout_spin.valueChanged.connect(self._form_changed)
        self.tokens_spin.valueChanged.connect(self._form_changed)
        return self._scroll(page)

    def _privacy_page(self, research_enabled):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(15)
        info = QLabel("外部连接开关位于“连接与模型”页。启用后，填写密钥会自动读取目录；AI任务仍只发送下方授权的数据，不会自动下载模型权重。")
        info.setWordWrap(True)
        layout.addWidget(info)
        group = QGroupBox("当前连接可发送的数据范围")
        group_layout = QVBoxLayout(group)
        self.scope_checks = {}
        for key, label in SCOPE_LABELS.items():
            check = QCheckBox(label)
            check.toggled.connect(self._form_changed)
            group_layout.addWidget(check)
            self.scope_checks[key] = check
        layout.addWidget(group)
        protection = QLabel("软件只发送当前功能需要且已授权的数据。一般方案只用结构摘要；坐标不会随摘要隐式上传。模型建议仍需预览与审阅，不会自动执行命令或放宽科研精度。")
        protection.setWordWrap(True)
        protection.setProperty("role", "muted")
        layout.addWidget(protection)
        research_group = QGroupBox("联网调研 · 独立开关")
        research_layout = QVBoxLayout(research_group)
        self.research_check = QCheckBox("允许主动调研访问Crossref与计算引擎官方手册")
        self.research_check.setChecked(research_enabled)
        self.research_check.toggled.connect(self._form_changed)
        research_layout.addWidget(self.research_check)
        research_note = QLabel("只在点击调研时向Crossref发送查询词，并读取固定官方手册。题录、摘要、手册分开标识；不会声称已读论文全文。若再让AI总结，还需上方“调研元数据”授权。")
        research_note.setWordWrap(True)
        research_layout.addWidget(research_note)
        layout.addWidget(research_group)
        secret_note = QLabel("API密钥按当前Windows用户使用DPAPI加密；配置文件不含密钥。修改地址或协议后需重新填写密钥。密钥不随项目导出，也不写入诊断日志。")
        secret_note.setWordWrap(True)
        secret_note.setProperty("role", "muted")
        layout.addWidget(secret_note)
        layout.addStretch()
        return self._scroll(page)

    def _capture(self):
        if not self._current_id or self._loading:
            return
        previous = self._drafts[self._current_id]
        endpoint_changed = (previous["base_url"].rstrip("/") != self.address_edit.text().strip().rstrip("/")
                            or previous["protocol"] != self.protocol_combo.currentData()
                            or previous["provider"] != self.provider_combo.currentData())
        if endpoint_changed:
            # Session keys need the same destination protection as DPAPI keys.
            # A changed endpoint requires re-entry, never an automatic forward.
            if self.key_edit.text():
                self.status.setText("服务地址或协议已改变，未保存的密钥已清除；请为新地址重新填写密钥。")
            self.key_edit.clear()
            self._pending_keys.pop(self._current_id, None)
            self._invalidate_catalog()
        self._drafts[self._current_id] = {"id": self._current_id, "name": self.name_edit.text().strip(),
            "provider": self.provider_combo.currentData(), "protocol": self.protocol_combo.currentData(),
            "base_url": self.address_edit.text().strip(), "model": self.model_combo.currentText().strip(),
            "timeout_seconds": self.timeout_spin.value(), "max_output_tokens": self.tokens_spin.value(),
            "json_mode": self.format_combo.currentData(), "external_network_enabled": self.network_check.isChecked(),
            "allowed_scopes": [scope for scope, check in self.scope_checks.items() if check.isChecked()]}
        if self.key_edit.text():
            self._pending_keys[self._current_id] = self.key_edit.text()
            self._clear_keys.discard(self._current_id)
        else:
            self._pending_keys.pop(self._current_id, None)

    def _refresh_profiles(self, selected_id):
        self._loading = True
        self.profile_list.clear()
        for profile_id, draft in self._drafts.items():
            item = QListWidgetItem(("● " if profile_id == self._active_id else "") + (draft.get("name") or "未命名连接"))
            item.setData(Qt.ItemDataRole.UserRole, profile_id)
            item.setToolTip("保存后使用的连接" if profile_id == self._active_id else str(draft.get("base_url", "")))
            self.profile_list.addItem(item)
            if profile_id == selected_id:
                self.profile_list.setCurrentItem(item)
        self._loading = False
        self._load_profile(selected_id)

    def _select_profile(self, current, previous):
        if self._loading or current is None:
            return
        self._capture()
        self.cancel_network_request(silent=True)
        self._load_profile(current.data(Qt.ItemDataRole.UserRole))

    def _load_profile(self, profile_id):
        self._loading = True
        self._current_id = profile_id
        draft = self._drafts[profile_id]
        self.name_edit.setText(draft["name"])
        self.provider_combo.setCurrentIndex(self.provider_combo.findData(draft["provider"]))
        self.protocol_combo.setCurrentIndex(self.protocol_combo.findData(draft["protocol"]))
        self.address_edit.setText(draft["base_url"])
        self.model_combo.clear()
        self.model_combo.addItems(self._catalogs.get(profile_id, []))
        self.model_combo.setEditText(draft["model"])
        self.timeout_spin.setValue(draft["timeout_seconds"])
        self.tokens_spin.setValue(draft["max_output_tokens"])
        self.format_combo.setCurrentIndex(self.format_combo.findData(draft["json_mode"]))
        self.key_edit.setText(self._pending_keys.get(profile_id, ""))
        self.active_check.setChecked(profile_id == self._active_id)
        self.network_check.setChecked(draft["external_network_enabled"])
        for scope, check in self.scope_checks.items():
            check.setChecked(scope in draft["allowed_scopes"])
        self._loading = False
        self._refresh_description()
        self._catalog_hint()
        self._schedule_model_discovery()

    def _refresh_description(self):
        preset = PRESETS[self.provider_combo.currentData()]
        self.provider_note.setText(preset.note)
        draft = self._drafts[self._current_id]
        original = self._original.get(self._current_id)
        has_stored = original is not None and self.secret_store.has(original)
        changed = original is not None and (draft["base_url"] != original.base_url or draft["protocol"] != original.protocol)
        if self._current_id in self._clear_keys:
            key_status = "保存后清除已存密钥；取消窗口会保留原密钥。"
        elif self.key_edit.text():
            key_status = "新密钥仅在内存中，保存时按Windows当前用户加密。"
        elif has_stored and changed:
            key_status = "地址或协议已改变，请重新填写密钥；旧密钥不会发送至新地址。"
        elif has_stored:
            key_status = "已安全保存密钥；输入留空保留，不回显原密钥。"
        elif not preset.key_required:
            key_status = "该预设可不填密钥；本地服务如需要鉴权，可填写。"
        else:
            key_status = "尚未保存密钥；可先保存连接，生成前再填写。"
        self.key_status.setText(key_status)
        self.key_edit.setPlaceholderText("留空保留现有凭据" if has_stored else "填写厂商提供的API密钥")
        self.clear_key_button.setText("撤销清除" if self._current_id in self._clear_keys else "清除已存密钥")
        self.clear_key_button.setEnabled(has_stored or bool(self.key_edit.text()) or self._current_id in self._clear_keys)
        try:
            profile = ConnectionProfile.model_validate(draft)
            self.destination_label.setText(("外部服务" if profile.is_external else "本机服务") + " · " + profile.destination
                + (" · 已允许外部访问" if profile.external_network_enabled else " · 外部访问关闭"))
        except ValueError:
            self.destination_label.setText("地址或连接参数待校验")

    def _form_changed(self, *_):
        if self._loading or not self._current_id:
            return
        previous = self._drafts[self._current_id]
        catalogue_changed = (
            previous["provider"] != self.provider_combo.currentData()
            or previous["protocol"] != self.protocol_combo.currentData()
            or previous["base_url"] != self.address_edit.text().strip()
            or previous["external_network_enabled"] != self.network_check.isChecked()
            or previous["model"] != self.model_combo.currentText().strip()
            or self._pending_keys.get(self._current_id, "") != self.key_edit.text())
        if self._current_request and (self._current_kind == "generation" or catalogue_changed):
            self.cancel_network_request(silent=True)
            self.status.setText("配置已变化；旧请求结果不会覆盖当前输入。")
        self._capture()
        item = self.profile_list.currentItem()
        if item:
            item.setText(("● " if self._current_id == self._active_id else "") + (self.name_edit.text() or "未命名连接"))
        self._refresh_description()
        self._catalog_hint()

    def _invalidate_catalog(self):
        self._discovery_timer.stop()
        if not self._current_request:
            self._set_idle()
        self._catalogs.pop(self._current_id, None)
        self._auto_attempted.discard(self._current_id)
        selected = self.model_combo.currentText()
        self.model_combo.clear()
        self.model_combo.setEditText(selected)

    def _key_edited(self, *_):
        if self._loading or self._closing:
            return
        self._invalidate_catalog()
        self._schedule_model_discovery()

    def _catalog_hint(self):
        preset = PRESETS[self.provider_combo.currentData()]
        self.choose_model_button.setEnabled(self.model_combo.count() > 0)
        if self._current_request and self._current_kind in {"models", "connection"}:
            self.catalog_status.setText("正在读取真实模型目录…")
        elif not preset.models_path and self.protocol_combo.currentData() != "ollama":
            self.catalog_status.setText("此厂商使用控制台模型ID或部署ID，暂不支持自动目录；请填写ID，再做生成测试。")
        elif self._current_id in self._catalogs:
            count = len(self._catalogs[self._current_id])
            self.catalog_status.setText(f"已读取{count}个模型；可从下拉列表选择，也可手填其他账户可用ID。"
                                        if count else "目录返回成功，但没有可用模型；请检查账户权限，或手填控制台提供的ID。")
        elif not self.network_check.isChecked() and self.address_edit.text().startswith("https://"):
            self.catalog_status.setText("勾选上方“允许连接此AI服务”后，填写密钥即可自动读取模型。")
        else:
            self.catalog_status.setText("填写密钥后自动读取模型；已有选择会保留。")

    def _schedule_model_discovery(self, *_):
        self._discovery_timer.stop()
        if self._loading or self._closing or not self._current_id:
            return
        if not self._current_request:
            self.save_button.setEnabled(not self._read_error)
        self._catalog_hint()
        if _ and _[0] is True and self._current_id not in self._catalogs:
            self._auto_attempted.discard(self._current_id)
        if self._current_id in self._auto_attempted:
            return
        try:
            profile = ConnectionProfile.model_validate(self._drafts[self._current_id])
        except ValueError:
            return
        preset = PRESETS[profile.provider]
        if (profile.is_external and not profile.external_network_enabled
                or not preset.models_path and profile.protocol != "ollama"):
            return
        # No surprise local-server request on opening an empty initial profile.
        # Local services are discoverable through the explicit Refresh action.
        has_key = bool(self._pending_keys.get(profile.id)) or (
            profile.id not in self._clear_keys and self.secret_store.has(profile))
        if not has_key:
            return
        original = self._original.get(profile.id)
        if not self._pending_keys.get(profile.id) and original is not None and (
                original.base_url != profile.base_url or original.protocol != profile.protocol):
            self.catalog_status.setText("服务地址或协议已改变，请重新填写密钥后读取模型。")
            return
        self.catalog_status.setText("准备读取模型目录…")
        self.save_button.setEnabled(False)
        self._discovery_timer.start()

    def _discover_models(self):
        if self._closing or self._current_request or not self._current_id:
            return
        self._auto_attempted.add(self._current_id)
        self._test("models")

    def _preset_selected(self, *_):
        self._capture()
        self.cancel_network_request(silent=True)
        self._invalidate_catalog()
        preset_id = self.provider_combo.currentData()
        old = self._drafts[self._current_id]
        preset = profile_from_preset(preset_id, id=self._current_id)
        self._drafts[self._current_id] = preset.model_dump()
        if old["name"] and old["name"] not in {p.name for p in PROVIDER_PRESETS}:
            self._drafts[self._current_id]["name"] = old["name"]
        self._pending_keys.pop(self._current_id, None)
        self._clear_keys.discard(self._current_id)
        self._refresh_profiles(self._current_id)
        self.status.setText("已载入厂商地址与协议；允许连接并填写API密钥后，将自动读取模型。")

    def _activate(self, enabled):
        if self._loading:
            return
        self._active_id = self._current_id if enabled else None
        self._form_changed()
        for index in range(self.profile_list.count()):
            item = self.profile_list.item(index)
            identifier = item.data(Qt.ItemDataRole.UserRole)
            item.setText(("● " if identifier == self._active_id else "") + (self._drafts[identifier]["name"] or "未命名连接"))

    def add_profile(self):
        self._capture()
        profile = profile_from_preset("openai")
        self._drafts[profile.id] = profile.model_dump()
        if self._active_id is None:
            self._active_id = profile.id
        self.cancel_network_request(silent=True)
        self._refresh_profiles(profile.id)

    def copy_profile(self):
        self._capture()
        identifier = uuid.uuid4().hex
        old = self._drafts[self._current_id]
        self._drafts[identifier] = {**old, "id": identifier, "name": old["name"][:95] + " 副本",
                                    "external_network_enabled": False}
        self.cancel_network_request(silent=True)
        self._refresh_profiles(identifier)
        self.status.setText("已复制连接配置；密钥未复制，新连接外部网络默认关闭。")

    def delete_profile(self):
        self._capture()
        identifier = self._current_id
        title = self._drafts[identifier]["name"] or "未命名连接"
        if QMessageBox.question(self, "删除连接配置", f"删除“{title}”？\n保存后会移除该连接及其凭据，不影响项目或计算记录。") != QMessageBox.StandardButton.Yes:
            return
        self.cancel_network_request(silent=True)
        if identifier in self._original:
            self._deleted[identifier] = self._original[identifier]
        del self._drafts[identifier]
        self._pending_keys.pop(identifier, None)
        self._clear_keys.discard(identifier)
        if self._active_id == identifier:
            self._active_id = None
        self._current_id = None
        if not self._drafts:
            profile = profile_from_preset("ollama")
            self._drafts[profile.id] = profile.model_dump()
        self._refresh_profiles(next(iter(self._drafts)))
        self.status.setText("连接已从草稿列表移除；保存后生效，取消仍保留原配置。")

    def toggle_clear_key(self):
        identifier = self._current_id
        if identifier in self._clear_keys:
            self._clear_keys.remove(identifier)
        else:
            self._clear_keys.add(identifier)
            self._pending_keys.pop(identifier, None)
            self.key_edit.clear()
        self._form_changed()
        self._invalidate_catalog()
        self._schedule_model_discovery()

    def _test(self, kind):
        self._discovery_timer.stop()
        self._capture()
        try:
            profile = ConnectionProfile.model_validate(self._drafts[self._current_id])
            if profile.id in self._clear_keys:
                key = ""
            elif profile.id in self._pending_keys:
                key = self._pending_keys[profile.id]
            else:
                key = None
            client = AIClient(profile, key_store=self.secret_store, api_key=key)
            # All errors, including missing permission, are reported inline.
            client._check_access(set())
            if kind == "generation" and not profile.model:
                raise AIProviderError("请先填写或选择模型ID，再执行生成测试")
        except (AIProviderError, ValidationError, ValueError) as exc:
            self._set_idle()
            self.status.setText(_safe_error(exc))
            if kind in {"models", "connection"}:
                self.catalog_status.setText(_safe_error(exc))
            return
        self.cancel_network_request(silent=True)
        if kind in {"models", "connection"}:
            self._auto_attempted.add(profile.id)
            self.catalog_status.setText("正在读取真实模型目录…")
        token = uuid.uuid4().hex
        event = threading.Event()
        self._current_request, self._cancel_event = token, event
        self._current_kind = kind
        function = {"models": client.list_models, "connection": client.test_connection,
                    "generation": client.test_generation}[kind]
        request = _Request(token, lambda: {"kind": kind, "value": function(cancel_event=event)})
        request.signals.finished.connect(self._request_finished)
        self._requests[token] = request
        for button in (self.models_button, self.connection_button, self.generation_button):
            button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.progress.show()
        self.cancel_request.show()
        self.status.setText(("正在发送固定生成测试文本" if kind == "generation" else "正在读取真实模型目录")
                            + f" · {profile.destination} · {profile.model or '未选择模型'}")
        self.pool.start(request)

    @Slot(str, object, str)
    def _request_finished(self, token, result, error):
        self._requests.pop(token, None)
        if self._closing or token != self._current_request:
            return
        kind = self._current_kind
        self._current_request = None
        self._current_kind = None
        self._cancel_event = None
        self._set_idle()
        if error:
            self.status.setText(error)
            if kind in {"models", "connection"}:
                self.catalog_status.setText(error + "；输入保留，可点击“刷新模型”重试。")
            return
        kind, value = result["kind"], result["value"]
        if kind in {"models", "connection"}:
            models = value if kind == "models" else value["models"]
            self._loading = True
            selected = self.model_combo.currentText()
            self.model_combo.clear()
            self.model_combo.addItems(models)
            self.model_combo.setEditText(selected or (models[0] if models else ""))
            self._loading = False
            self._catalogs[self._current_id] = list(models)
            self._capture()
            self._catalog_hint()
            if not selected and models:
                self.catalog_status.setText(f"已读取{len(models)}个模型，自动选择{models[0]}；可在下拉列表更换。")
            self.status.setText(f"已收到真实目录响应，取得{len(models)}个模型。目录可能只含当前分页；可手填其他账户可用ID。生成能力尚未测试。")
        else:
            self.status.setText(f"真实生成测试通过 · {value.model} · {value.destination} · {value.elapsed_seconds:.1f}秒。此测试不证明科研建议质量或加速收益。")

    def _set_idle(self):
        for button in (self.models_button, self.connection_button, self.generation_button):
            button.setEnabled(True)
        self.progress.hide()
        self.cancel_request.hide()
        self.save_button.setEnabled(not self._read_error)

    def cancel_network_request(self, *_args, silent=False):
        self._discovery_timer.stop()
        if self._cancel_event is not None:
            self._cancel_event.set()
        had_request = self._current_request is not None
        self._current_request = None
        self._current_kind = None
        self._cancel_event = None
        self._set_idle()
        if had_request and not silent:
            self.status.setText("已取消采用本次响应；输入保留。服务端可能仍在处理，不能据此保证停止计费。")

    def save_settings(self):
        if self._read_error:
            return
        self.cancel_network_request(silent=True)
        self._capture()
        try:
            profiles = [ConnectionProfile.model_validate(draft) for draft in self._drafts.values()]
            if self._active_id is not None and self._active_id not in {profile.id for profile in profiles}:
                raise AIProviderError("当前连接不存在，请重新选择")
            prepared = [(profile, self.secret_store.prepare(profile, self._pending_keys[profile.id]))
                        for profile in profiles if self._pending_keys.get(profile.id)]
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(str(self.data_dir / ".ai-settings.lock"), timeout=3):
                current = self.profile_store.path.read_bytes() if self.profile_store.path.exists() else None
                if current != self._initial_config:
                    raise AIProviderError("AI配置已在另一个窗口变更；请关闭并重新打开设置，当前输入尚未覆盖新配置")
                touched = {profile.id: profile for profile, _ in prepared}
                touched.update({profile.id: profile for profile in profiles if profile.id in self._clear_keys})
                touched.update(self._deleted)
                snapshots = {self.secret_store._path(profile): self.secret_store._path(profile).read_bytes()
                             if self.secret_store._path(profile).exists() else None for profile in touched.values()}
                snapshots[self.profile_store.path] = current
                try:
                    for profile, ciphertext in prepared:
                        self.secret_store.write_prepared(profile, ciphertext)
                    self.profile_store.save(profiles, self._active_id,
                                            research_network_enabled=self.research_check.isChecked())
                    for profile in profiles:
                        if profile.id in self._clear_keys and profile.id not in self._pending_keys:
                            self.secret_store.delete(profile)
                    for profile in self._deleted.values():
                        self.secret_store.delete(profile)
                except Exception:
                    for path, original in snapshots.items():
                        self._restore_bytes(path, original)
                    raise
        except Exception as exc:
            self.status.setText("设置未全部保存：" + _safe_error(exc))
            return
        self.settingsSaved.emit()
        self.accept()

    @staticmethod
    def _restore_bytes(path, original):
        if original is None:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.rollback")
        try:
            temporary.write_bytes(original)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def open_documentation(self):
        QDesktopServices.openUrl(QUrl(PRESETS[self.provider_combo.currentData()].documentation_url))

    def done(self, result):
        self._closing = True
        self.cancel_network_request(silent=True)
        self._pending_keys.clear()
        self.key_edit.clear()
        super().done(result)
