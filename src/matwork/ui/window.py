"""Native project-oriented desktop interface for MatWorkbench.

UI operations delegate science and execution to the shared service. Blocking
environment checks, file parsing and calculations never execute on the GUI thread.
"""
from __future__ import annotations

import json
import os
import tempfile
import traceback
from collections import Counter
from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSettings, QSignalBlocker, Qt, QThreadPool, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QColor, QDesktopServices, QImage, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from matwork.models import InputBundle, MDSettings, QESettings, Resources, Structure, WorkflowRequest
from matwork.ui.context import WorkspaceContext
from matwork.ui.workbench import WorkbenchMixin
from matwork.ui.workflow_routes import WorkflowRoutesMixin

STATES = {
    "CREATED": "已创建", "DRAFT": "草稿", "QUEUED": "排队中", "SUBMITTED": "已提交",
    "SUBMITTING": "正在提交", "RUNNING": "计算中", "PARSING": "解析中", "VALIDATING": "核查中", "FINISHED": "已结束",
    "COMPLETED": "已完成", "SUCCEEDED": "已完成", "SUCCESS": "已完成", "FAILED": "失败",
    "BLOCKED": "未启动 · 待处理", "CANCELLED": "已取消", "CANCELED": "已取消", "CANCELLING": "正在取消",
    "IMPORTED": "已导入", "UNKNOWN": "待核对", "RECOVERING": "恢复中",
}
ACTIVE_STATES = {"CREATED", "QUEUED", "SUBMITTING", "SUBMITTED", "RUNNING", "PARSING", "VALIDATING", "CANCELLING", "UNKNOWN"}
SCIENTIFIC = {"not_checked": "待核查", "passed": "求解终止通过", "warning": "需检查", "failed": "求解检查未通过"}


def as_dict(value):
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value if isinstance(value, dict) else {}


def readable_error(exc: str) -> str:
    text = str(exc)
    if "Connection refused" in text or "ConnectError" in text:
        return "暂时无法连接本地计算服务，请打开“环境管理”检查服务状态。\n\n" + text
    return text


class _Signals(QObject):
    completed = Signal(str, object)
    failed = Signal(str, str, str)


class _Worker(QRunnable):
    def __init__(self, token, function):
        super().__init__()
        self.token, self.function = token, function
        self.signals = _Signals()

    @Slot()
    def run(self):
        try:
            self.signals.completed.emit(self.token, self.function())
        except Exception as exc:
            self.signals.failed.emit(self.token, str(exc), traceback.format_exc())


class _FormDialog(QDialog):
    """Compact labelled fields shared by modelling dialogs."""
    def __init__(self, title, parent=None, description=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(470)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(22, 20, 22, 18)
        self.layout.setSpacing(13)
        heading = QLabel(title)
        heading.setProperty("role", "heading")
        self.layout.addWidget(heading)
        if description:
            notice = QLabel(description)
            notice.setWordWrap(True)
            notice.setProperty("role", "muted")
            self.layout.addWidget(notice)
        self.form = QFormLayout()
        self.form.setSpacing(12)
        self.layout.addLayout(self.form)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setProperty("primary", True)
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.layout.addWidget(self.buttons)


class InputPreviewDialog(QDialog):
    def __init__(self, bundle: InputBundle, parent=None, *, export_callback=None):
        super().__init__(parent)
        self.bundle = bundle
        self.export_callback = export_callback
        self.setWindowTitle("计算输入 · 生成与校验")
        self.resize(1050, 750)
        layout = QVBoxLayout(self)
        top = QLabel("计算输入预览")
        top.setProperty("role", "heading")
        layout.addWidget(top)
        note = QLabel("下方文件由当前结构和参数生成。预览不代表已启动计算；校验提示会随输入一并保存。")
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        tabs = QTabWidget()
        for name, content in bundle.files.items():
            editor = QPlainTextEdit()
            editor.setReadOnly(True)
            editor.setProperty("code", True)
            editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            editor.setPlainText(content)
            tabs.addTab(editor, name)
        layout.addWidget(tabs, 1)
        checks = QPlainTextEdit()
        checks.setReadOnly(True)
        checks.setMaximumHeight(145)
        checks.setPlainText("\n".join(f"{'错误' if c.level == 'error' else '注意' if c.level == 'warning' else '检查'} · {c.message}" for c in bundle.checks) or "输入生成完成。最终结果仍需按科学目标核查。")
        layout.addWidget(checks)
        row = QHBoxLayout()
        row.addWidget(QLabel(f"{bundle.engine.upper()} · {len(bundle.files)}个文件"))
        row.addStretch()
        export = QPushButton("导出完整输入包…" if export_callback else "导出输入文本…")
        export.setEnabled(bool(bundle.files) and not any(c.level == "error" for c in bundle.checks))
        export.clicked.connect(self.export_files)
        row.addWidget(export)
        close = QPushButton("关闭")
        close.setProperty("primary", True)
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)

    def export_files(self):
        directory = QFileDialog.getExistingDirectory(self, "选择空目录保存输入包" if self.export_callback else "选择输入文本导出目录")
        if not directory:
            return
        root = Path(directory).resolve()
        if self.export_callback:
            self.export_callback(root, self)
            return
        try:
            targets = []
            for name, content in self.bundle.files.items():
                target = (root / name).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("输入文件名称包含不允许的路径。")
                targets.append((target, content))
            existing = [str(p.name) for p, _ in targets if p.exists()]
            if existing and QMessageBox.question(self, "覆盖已有输入", "以下文件已存在，是否覆盖？\n" + "\n".join(existing)) != QMessageBox.StandardButton.Yes:
                return
            for target, content in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            QMessageBox.information(self, "已导出", f"已导出{len(targets)}个输入文件到：\n{root}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))


class MainWindow(WorkflowRoutesMixin, WorkbenchMixin, QMainWindow):
    def __init__(self, service, *, settings=None):
        super().__init__()
        self.context = WorkspaceContext()
        self._workflow_cache = {}
        self.service = service
        if settings is not None:
            self.settings = settings
        else:
            data_dir = Path(service.data_dir).expanduser().resolve()
            data_dir.mkdir(parents=True, exist_ok=True)
            self.settings = QSettings(str(data_dir / "ui.ini"), QSettings.Format.IniFormat)
        self.pool = QThreadPool.globalInstance()
        self._tasks = {}
        self._busy_count = 0
        self._project_id: str | None = None
        self._structure: Structure | None = None
        self._parameter_structure_id = None
        self._structures: dict[str, Structure] = {}
        self._projects = []
        self._runs = []
        self._redo_targets: dict[str, str] = {}
        self._selected_run: str | None = None
        self._poll_pending = False
        self._detail_pending = False
        self._monitor_pending = False
        self._submission_pending = False
        try:
            self._submission_references = json.loads(self.settings.value("pending_submissions", "{}"))
            if not isinstance(self._submission_references, dict):
                self._submission_references = {}
        except (TypeError, ValueError):
            self._submission_references = {}
        self._closing = False
        self._health = {}
        self._asset_records = []
        self._install_poll_pending = False
        self._install_start_pending = False
        self._install_generation = 0
        self._install_dialog = None
        self._installation = {}
        self._management_expanded = False
        self._workspace_split_sizes = None
        self._ai_pending = False
        self._ai_generation = 0
        self._ai_cancel_event = None
        self._ai_previous_output = ""
        self._parameters_ready = False
        self.parameter_save_timer = QTimer(self)
        self.parameter_save_timer.setSingleShot(True)
        self.parameter_save_timer.setInterval(650)
        self.parameter_save_timer.timeout.connect(self._autosave_parameters)
        from matwork.ui.appearance import load_appearance_with_status
        self.appearance, appearance_warning = load_appearance_with_status(self._data_directory())
        try:
            from matwork.ai.provider import AISettings
            self._ai_config = AISettings.model_validate(json.loads(self.settings.value("ai/config", "{}"))).model_dump()
        except (ValueError, TypeError):
            self._ai_config = {"base_url": "http://127.0.0.1:11434", "model": "", "timeout_seconds": 90}
        self.setWindowTitle("MatWorkbench 材料计算工作台")
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen else None
        self.resize(min(1600, int(available.width() * .96)) if available else 1600,
                    min(1040, int(available.height() * .95)) if available else 1040)
        self.setMinimumSize(1000, 650)
        self.setAcceptDrops(True)
        self._build_actions()
        self._build_toolbar()
        self._build_layout()
        self.assistant_host.workflow_closed.connect(self._workflow_finished)
        from matwork.ui.controls import install_parameter_wheel_guard
        self._parameter_wheel_guard = install_parameter_wheel_guard(self.docks["parameters"])
        self._build_statusbar()
        self._connect_dirty_inputs()
        self._parameter_defaults = self._capture_parameters()
        self._parameters_ready = True
        self.viewer.set_appearance(self.appearance.viewer)
        self.workspace.appearanceChanged.connect(self._viewer_appearance_changed)
        self.apply_appearance(self.appearance, persist=False)
        geometry = self.settings.value("window_geometry")
        if geometry and self.settings.value("general/restore_workspace", True, type=bool):
            self.restoreGeometry(geometry)
        self._recover_window_bounds()
        self._restore_workbench_layout()
        self._recover_dock_bounds()
        if appearance_warning:
            self.statusBar().showMessage(appearance_warning, 15000)
        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(2500)
        self.poll_timer.timeout.connect(self.refresh_runs)
        self.poll_timer.start()
        self.monitor_timer = QTimer(self)
        self.monitor_timer.setInterval(4000)
        self.monitor_timer.timeout.connect(self._refresh_monitor)
        self.monitor_timer.start()
        self.install_timer = QTimer(self)
        self.install_timer.setInterval(3000)
        self.install_timer.timeout.connect(self.refresh_installation_status)
        QTimer.singleShot(80, self.refresh_projects)
        QTimer.singleShot(350, self.check_environment)
        QTimer.singleShot(600, self.refresh_installation_status)

    @property
    def _project_id(self):
        return self.context.project_id

    @_project_id.setter
    def _project_id(self, value):
        self.context.project_id = value

    @property
    def _selected_run(self):
        return self.context.viewed_run_id

    @_selected_run.setter
    def _selected_run(self, value):
        self.context.viewed_run_id = value

    @property
    def _structure(self):
        return getattr(self, '_structure_value', None)

    @_structure.setter
    def _structure(self, value):
        self._structure_value = value
        self.context.editing_structure_id = value.id if value else None

    def _action(self, text, callback, shortcut=None, icon=None):
        action = QAction(text, self)
        if icon:
            action.setIcon(self.style().standardIcon(icon))
        if shortcut:
            action.setShortcut(shortcut)
            self.addAction(action)
        action.triggered.connect(lambda checked=False: callback())
        return action

    def _build_actions(self):
        file_menu = self.menuBar().addMenu("项目(&F)")
        self.new_project_action = self._action("新建项目…", self.new_project, QKeySequence.StandardKey.New, QStyle.StandardPixmap.SP_FileDialogNewFolder)
        self.import_action = self._action("导入结构…", self.import_structure, QKeySequence.StandardKey.Open, QStyle.StandardPixmap.SP_DialogOpenButton)
        self.export_structure_action = self._action("导出当前结构…", self.export_structure)
        self.export_project_action = self._action("导出项目包…", self.export_project, "Ctrl+Shift+S")
        self.restore_project_action = self._action("从备份恢复项目…", self.restore_project)
        self.save_action = self._action("保存工作区", self.save_workspace, QKeySequence.StandardKey.Save, QStyle.StandardPixmap.SP_DialogSaveButton)
        for action in (self.new_project_action, self.import_action, self.save_action, self.export_structure_action, self.export_project_action, self.restore_project_action):
            file_menu.addAction(action)
        file_menu.addSeparator()
        file_menu.addAction(self._action("打开用户数据目录", self.open_data_directory))
        file_menu.addAction(self._action("设置…", self.open_settings, "Ctrl+,"))
        file_menu.addAction(self._action("退出", self.close, QKeySequence.StandardKey.Quit))
        edit = self.menuBar().addMenu("编辑(&E)")
        self.undo_action = self._action("撤销结构修改", self.undo, QKeySequence.StandardKey.Undo)
        self.redo_action = self._action("重做结构修改", self.redo, QKeySequence.StandardKey.Redo)
        edit.addActions([self.undo_action, self.redo_action])
        edit.addSeparator()
        edit.addAction(self._action("选择全部原子", self.select_all, QKeySequence.StandardKey.SelectAll))
        edit.addAction(self._action("清空原子选择", lambda: self.viewer.select_ids([]), "Esc"))
        edit.addAction(self._action("固定选中原子", lambda: self.fix_selected(True)))
        edit.addAction(self._action("释放选中原子", lambda: self.fix_selected(False)))
        edit.addAction(self._action("移动选中原子…", self.translate_selected))
        edit.addAction(self._action("旋转选中原子…", lambda: self.open_modeling_tools("rotate")))
        edit.addAction(self._action("复制选中原子…", lambda: self.open_modeling_tools("copy_atoms")))
        edit.addAction(self._action("精确坐标…", lambda: self.open_modeling_tools("set_position")))
        edit.addAction(self._action("测量选中原子", self.measure_atoms, "Ctrl+M"))
        edit.addAction(self._action("删除选中原子…", self.delete_selected, "Delete"))
        build = self.menuBar().addMenu("建模(&B)")
        self.bulk_action = self._action("Si金刚石体相…", self.create_bulk)
        self.slab_action = self._action("Si(001)表面…", self.create_slab)
        self.supercell_action = self._action("建立超胞…", self.create_supercell)
        self.modeling_action = self._action("结构工具 · 晶体、切面与缺陷…", self.open_modeling_tools, "Ctrl+Shift+M")
        self.sentence_action = self._action("一句话搭建结构…", self.build_with_ai, "Ctrl+Shift+B")
        build.addAction(self.sentence_action)
        build.addAction(self.modeling_action)
        build.addAction(self._action("自定义晶体 / 空间群…", lambda: self.open_modeling_tools("definition")))
        build.addAction(self._action("添加原子…", lambda: self.open_modeling_tools("add_atom")))
        build.addAction(self._action("编辑晶胞…", lambda: self.open_modeling_tools("set_cell")))
        build.addActions([self.bulk_action, self.slab_action, self.supercell_action])
        build.addSeparator()
        build.addAction(self._action("检查结构", self.check_structure))
        calc = self.menuBar().addMenu("计算(&C)")
        self.research_action = self._action("一句话研究…", self.open_research, "Ctrl+Shift+R")
        calc.addAction(self.research_action)
        self.preview_action = self._action("生成并预览输入", self.preview_inputs, "Ctrl+Return")
        self.submit_action = self._action("提交计算", self.submit_calculation, "Ctrl+Shift+Return", QStyle.StandardPixmap.SP_MediaPlay)
        calc.addActions([self.preview_action, self.submit_action])
        calc.addAction(self._action("取消选中任务", self.cancel_run))
        calc.addSeparator()
        calc.addAction(self._action("导入已有计算结果…", self.import_result))
        calc.addAction(self._action("检查运行环境", self.check_environment))
        calc.addAction(self._action("调研与参数建议…", self.research_parameters))
        calc.addAction(self._action("SCF收敛辅助…", self.convergence_advice))
        calc.addAction(self._action("自动参数收敛测试…", self.open_convergence_study))
        calc.addAction(self._action("科研绘图…", self.open_scientific_plot, "Ctrl+Shift+P"))
        ai = self.menuBar().addMenu("AI助手(&A)")
        ai.addAction(self.research_action)
        ai.addAction(self.sentence_action)
        ai.addAction(self._action("调研与参数建议…", self.research_parameters))
        ai.addAction(self._action("AI与API连接…", self.configure_ai))
        view = self.menuBar().addMenu("视图(&V)")
        self.view_menu = view
        view.addAction(self._action("适应三维视图", lambda: self.viewer.reset_camera(), "F"))
        view.addAction(self._action("导出三维截图…", self.export_view))
        view.addAction(self._action("导出工作区截图…", self.export_workspace_view))
        view.addAction(self._action("显示原子表", self.show_atom_table))
        help_menu = self.menuBar().addMenu("帮助(&H)")
        help_menu.addAction(self._action("开始使用…", self.show_onboarding))
        help_menu.addAction(self._action("使用说明", self.show_help, "F1"))
        help_menu.addAction(self._action("诊断与环境信息", lambda: self.show_bottom("环境管理")))
        help_menu.addAction(self._action("关于MatWorkbench", self.show_about))

    def _build_toolbar(self):
        from matwork.ui.navigation import ProjectHeader
        bar = ProjectHeader(self)
        self.project_title = bar.title
        self.page_label = QLabel('结构', bar)
        self.page_label.setProperty('role', 'muted')
        self.page_label.hide()
        self.preview_action.setText("预览输入")
        bar.add_action(self.preview_action)
        self.submit_action.setText("检查并提交")
        bar.add_action(self.submit_action)
        bar.widgetForAction(self.submit_action).setProperty('primary', True)
        self.primary_toolbar = bar
        self.environment_badge = QPushButton("检查环境…")
        self.environment_badge.setProperty('quiet', True)
        self.environment_badge.clicked.connect(self.check_environment)

    def _build_sidebar_actions(self):
        footer = QHBoxLayout()
        self.sidebar_footer_row = footer
        library = self.sidebar.button('材料库', 'folder')
        library.clicked.connect(lambda: self.open_library())
        self.sidebar.actions_layout.addWidget(library)
        settings = self.sidebar.button('设置', 'settings')
        settings.clicked.connect(self.open_settings)
        footer.addWidget(settings)
        more = self.sidebar.button('更多', 'grid')
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more_menu = QMenu(more)
        for action in self.menuBar().actions():
            if action.menu():
                more_menu.addMenu(action.menu())
        more.setMenu(more_menu)
        footer.addWidget(more)
        self.sidebar.footer.addLayout(footer)
        self.sidebar.footer.addWidget(self.environment_badge)
        self.menuBar().hide()


    def _navigate_project(self, identity):
        index = self.project_combo.findData(identity)
        if index >= 0:
            self.project_combo.setCurrentIndex(index)
            self._apply_work_mode('model')










    def _build_project_panel(self):
        panel = QWidget()
        panel.setMinimumWidth(200)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 12, 8, 8)
        layout.setSpacing(9)
        title = QLabel("项目")
        title.setProperty("role", "heading")
        title.hide()
        self.project_combo = QComboBox()
        self.project_combo.setMinimumContentsLength(12)
        self.project_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.project_combo.currentIndexChanged.connect(self._project_changed)
        self.project_combo.hide()
        self.project_caption = QLabel("项目自动保存 · 每次修改保留结构版本")
        self.project_caption.setWordWrap(True)
        self.project_caption.setProperty("role", "muted")
        layout.addWidget(self.project_caption)
        self.project_caption.hide()
        self.structure_search = QLineEdit()
        self.structure_search.setPlaceholderText("搜索结构或元素")
        self.structure_search.setClearButtonEnabled(True)
        self.structure_search.setAccessibleName("搜索当前项目结构")
        self.structure_filter_timer = QTimer(self)
        self.structure_filter_timer.setSingleShot(True)
        self.structure_filter_timer.setInterval(180)
        self.structure_filter_timer.timeout.connect(self._filter_structures)
        self.structure_search.textChanged.connect(lambda: self.structure_filter_timer.start())
        layout.addWidget(self.structure_search)
        self.structure_tree = QTreeWidget()
        self.structure_tree.setObjectName('projectTree')
        self.structure_tree.setHeaderHidden(True)
        self.structure_tree.setIndentation(14)
        self.structure_tree.itemClicked.connect(self._tree_clicked)
        layout.addWidget(self.structure_tree, 1)
        self.empty_projects = QLabel("导入或创建结构")
        self.empty_projects.setWordWrap(True)
        self.empty_projects.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_projects.setProperty("role", "muted")
        layout.addWidget(self.empty_projects)
        selection_group = QGroupBox("原子选择")
        selected_layout = QVBoxLayout(selection_group)
        self.selection_label = QLabel("未选择原子")
        self.selection_label.setWordWrap(True)
        self.selection_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.selection_label.setStyleSheet("font-size: 9pt;")
        selected_layout.addWidget(self.selection_label)
        select_row = QHBoxLayout()
        atom_table = QPushButton("原子表")
        atom_table.clicked.connect(self.show_atom_table)
        select_row.addWidget(atom_table)
        all_button = QPushButton("全选")
        all_button.clicked.connect(self.select_all)
        select_row.addWidget(all_button)
        selected_layout.addLayout(select_row)
        fix_row = QHBoxLayout()
        fixed = QPushButton("固定")
        fixed.clicked.connect(lambda: self.fix_selected(True))
        fix_row.addWidget(fixed)
        free = QPushButton("释放")
        free.clicked.connect(lambda: self.fix_selected(False))
        fix_row.addWidget(free)
        selected_layout.addLayout(fix_row)
        layout.addWidget(selection_group)
        return panel

    @staticmethod
    def _table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setStretchLastSection(True)
        return table

    def _build_queue(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 9, 10, 8)
        row = QHBoxLayout()
        self.queue_label = QLabel("暂无任务")
        self.queue_label.setProperty("role", "muted")
        row.addWidget(self.queue_label, 1)
        refresh = QPushButton("刷新")
        refresh.clicked.connect(self.refresh_runs)
        row.addWidget(refresh)
        self.cancel_button = QPushButton("取消任务")
        self.cancel_button.setProperty("danger", True)
        self.cancel_button.clicked.connect(self.cancel_run)
        row.addWidget(self.cancel_button)
        imported = QPushButton("导入结果…")
        imported.clicked.connect(self.import_result)
        row.addWidget(imported)
        filters = row
        self.run_search = QLineEdit()
        self.run_search.setPlaceholderText("搜索当前项目任务")
        self.run_search.setClearButtonEnabled(True)
        filters.addWidget(self.run_search, 1)
        self.run_filter = QComboBox()
        for label, value in (("全部状态", "all"), ("活动任务", "active"), ("已完成 / 历史", "done"), ("需处理", "attention")):
            self.run_filter.addItem(label, value)
        filters.addWidget(self.run_filter)
        self.run_search.textChanged.connect(self._filter_runs)
        self.run_filter.currentIndexChanged.connect(self._filter_runs)
        # Keep one compact toolbar above the queue so rows remain visible.
        filters.removeWidget(self.queue_label)
        self.queue_label.setToolTip("当前项目的计算任务")
        filters.insertWidget(0, self.queue_label)
        for button in (refresh, self.cancel_button, imported):
            filters.removeWidget(button)
            filters.addWidget(button)
        layout.addLayout(filters)
        self.queue_table = self._table(["任务 / 结构", "引擎", "运行状态", "求解检查", "创建时间"])
        self.queue_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2, 3, 4):
            self.queue_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.queue_table.itemSelectionChanged.connect(self._run_selected)
        self.queue_table.itemDoubleClicked.connect(lambda *_: self.show_bottom("详情与日志"))
        layout.addWidget(self.queue_table, 1)
        notice = QLabel("求解终止检查不代替参数收敛、基态与模型验证。环境未就绪的任务会显示原因。")
        notice.setProperty("role", "muted")
        notice.setWordWrap(True)
        self.queue_table.setToolTip(notice.text())
        notice.hide()
        return panel

    def _build_run_details(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        self.run_summary = QLabel("选择任务后显示事件、环境问题与原始日志。")
        self.run_summary.setWordWrap(True)
        layout.addWidget(self.run_summary)
        tabs = QTabWidget()
        self.log_text = QPlainTextEdit()
        self.log_text.setProperty("code", True)
        self.log_text.setReadOnly(True)
        self.log_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log_text.setPlaceholderText("尚未读取运行日志。也可从“导入结果”查看已有QE或LAMMPS输出。")
        tabs.addTab(self.log_text, "原始日志")
        self.events_table = self._table(["时间", "事件", "说明"])
        self.events_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        tabs.addTab(self.events_table, "事件记录")
        self.run_json = QPlainTextEdit()
        self.run_json.setReadOnly(True)
        self.run_json.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        tabs.addTab(self.run_json, "完整记录")
        layout.addWidget(tabs, 1)
        return panel

    def _build_assistant(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 9, 12, 9)
        mode_row = QHBoxLayout()
        self.ai_mode = QComboBox()
        self.ai_mode.addItem("科研规则（默认）", "rules")
        self.ai_mode.addItem("本机Ollama模型", "ollama")
        self.ai_mode.addItem("已配置的AI连接", "connection")
        self.ai_mode.setCurrentIndex(max(0, self.ai_mode.findData(self.settings.value("ai/mode", "rules"))))
        mode_row.addWidget(self.ai_mode)
        self.ai_connection_status = QLabel()
        self.ai_connection_status.setTextFormat(Qt.TextFormat.PlainText)
        self.ai_connection_status.setProperty("role", "muted")
        self.ai_connection_status.setWordWrap(True)
        mode_row.addWidget(self.ai_connection_status, 1)
        configure = QPushButton("AI与连接…")
        configure.clicked.connect(self.configure_ai)
        mode_row.addWidget(configure)
        layout.addLayout(mode_row)
        self.ai_mode.currentIndexChanged.connect(self._ai_mode_changed)
        self._ai_mode_changed()
        row = QHBoxLayout()
        self.ai_question = QLineEdit()
        self.ai_question.setPlaceholderText("例如：计算Si体相能量，或检查Si(001)表面…")
        self.ai_question.returnPressed.connect(self.plan_calculation)
        row.addWidget(self.ai_question, 1)
        self.ai_plan_button = QPushButton("生成方案")
        self.ai_plan_button.setProperty("primary", True)
        self.ai_plan_button.clicked.connect(self.plan_calculation)
        row.addWidget(self.ai_plan_button)
        self.ai_diagnose_button = QPushButton("诊断当前日志")
        self.ai_diagnose_button.clicked.connect(self.diagnose_log)
        row.addWidget(self.ai_diagnose_button)
        self.ai_cancel_button = QPushButton("取消")
        self.ai_cancel_button.setVisible(False)
        self.ai_cancel_button.clicked.connect(self.cancel_ai_action)
        row.addWidget(self.ai_cancel_button)
        layout.addLayout(row)
        self.ai_output = QTextBrowser()
        research_button = QPushButton("一句话研究 · 自动测试、计算与报告…")
        research_button.clicked.connect(self.open_research)
        layout.addWidget(research_button)
        self.ai_output.setOpenExternalLinks(False)
        self.ai_output.setPlainText("从当前任务开始：一句话研究、搭建结构、调研参数依据、诊断真实日志。\n\n一句话研究可串联有限的数值测试、真实计算与报告，预算和适用范围在研究窗口显示。科研规则可离线使用；大模型连接与发送范围由您控制。")
        layout.addWidget(self.ai_output, 1)
        return panel

    def _build_environment(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        row = QHBoxLayout()
        self.health_label = QLabel("正在检查本机运行条件…")
        self.health_label.setWordWrap(True)
        row.addWidget(self.health_label, 1)
        check = QPushButton("重新检查")
        check.clicked.connect(self.check_environment)
        row.addWidget(check)
        layout.addLayout(row)
        row = QHBoxLayout()
        configure = QPushButton("计算环境设置…")
        configure.clicked.connect(self.open_settings)
        row.addWidget(configure)
        data = QPushButton("打开数据目录")
        data.clicked.connect(self.open_data_directory)
        row.addWidget(data)
        copy = QPushButton("复制诊断信息")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(json.dumps(self._health, ensure_ascii=False, indent=2, default=str)))
        row.addWidget(copy)
        row.addStretch()
        layout.addLayout(row)
        install_row = QHBoxLayout()
        self.install_button = QPushButton("安装 / 修复计算环境")
        self.install_button.setProperty("primary", True)
        self.install_button.setToolTip("下载Ubuntu与计算依赖，需要网络。系统可能要求重启；安装器不会自动重启电脑。")
        self.install_button.clicked.connect(self.start_installation)
        install_row.addWidget(self.install_button)
        self.installation_summary = QLabel("尚未安装时，可从这里开始配置。")
        self.installation_summary.setProperty("role", "muted")
        self.installation_summary.setWordWrap(True)
        install_row.addWidget(self.installation_summary, 1)
        self.install_progress_button = QPushButton("安装日志")
        self.install_progress_button.clicked.connect(self.show_installation_progress)
        install_row.addWidget(self.install_progress_button)
        layout.addLayout(install_row)
        self.health_tree = QTreeWidget()
        self.health_tree.setHeaderLabels(["运行组件", "状态 / 检查结果"])
        self.health_tree.setColumnWidth(0, 250)
        self.health_tree.setAlternatingRowColors(True)
        layout.addWidget(self.health_tree, 1)
        notice = QLabel("安装会下载Ubuntu与计算依赖，需要网络；系统可能要求重启，但不会自动重启。缺少引擎时仍可建模、生成输入和导入结果。")
        notice.setProperty("role", "muted")
        notice.setWordWrap(True)
        layout.addWidget(notice)
        return panel

    def _build_assets(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        row = QHBoxLayout()
        label = QLabel("管理计算所用的赝势、势函数和模型文件")
        label.setProperty("role", "muted")
        row.addWidget(label, 1)
        add = QPushButton("登记本地文件…")
        add.clicked.connect(self.register_asset)
        row.addWidget(add)
        reload_button = QPushButton("刷新")
        builtin = QPushButton("内置资料库…")
        builtin.clicked.connect(lambda: self.open_library())
        row.addWidget(builtin)
        reload_button.clicked.connect(self.refresh_assets)
        row.addWidget(reload_button)
        layout.addLayout(row)
        self.asset_table = self._table(["名称", "类型", "SHA-256", "本地路径"])
        self.asset_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.asset_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.asset_table.itemDoubleClicked.connect(self.use_asset)
        layout.addWidget(self.asset_table, 1)
        note = QLabel("双击赝势或经典势可用于当前计算。登记仅记录文件及校验和，不代表适用范围或许可证已经科研审核。")
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        layout.addWidget(note)
        return panel

    @staticmethod
    def _spin(value, low, high, decimals=None, step=1):
        field = QSpinBox() if decimals is None else QDoubleSpinBox()
        if decimals is not None:
            field.setDecimals(decimals)
        field.setRange(low, high)
        field.setSingleStep(step)
        field.setValue(value)
        field.setKeyboardTracking(False)
        return field

    @staticmethod
    def _scroll(content):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        return scroll

    def _build_parameters(self):
        panel = QWidget()
        panel.setMinimumWidth(305)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 12, 10, 8)
        layout.setSpacing(9)
        helpers = QHBoxLayout()
        research = QPushButton("AI填写参数")
        self.parameter_ai_button = research
        research.setToolTip("基于当前结构生成建议；核对差异与锁定项后回填，不自动提交计算")
        research.clicked.connect(lambda: self._parameter_advice(False, auto_generate=True))
        helpers.addWidget(research)
        helpers.addStretch(1)
        convergence = QToolButton()
        convergence.setText("收敛辅助")
        convergence.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(convergence)
        menu.addAction(self._action("分析SCF日志与数值策略…", self.convergence_advice))
        menu.addAction(self._action("自动参数收敛测试…", self.open_convergence_study))
        convergence.setMenu(menu)
        helpers.addWidget(convergence)
        layout.addLayout(helpers)
        self.parameter_tabs = QTabWidget()
        self.parameter_tabs.addTab(self._build_qe_form(), "DFT / QE")
        self.parameter_tabs.addTab(self._build_md_form(), "MD")
        self.parameter_tabs.addTab(self._build_resource_form(), "算力")
        self.parameter_tabs.currentChanged.connect(self._engine_tab_changed)
        layout.addWidget(self.parameter_tabs, 1)
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("Quantum ESPRESSO · DFT", "qe")
        self.engine_combo.addItem("LAMMPS · 分子动力学", "lammps")
        self.engine_combo.currentIndexChanged.connect(self._engine_selected)
        self.engine_combo.hide()
        self.parameter_tabs.setTabToolTip(0, 'Quantum ESPRESSO · DFT')
        self.parameter_tabs.setTabToolTip(1, 'LAMMPS · 分子动力学')
        self.input_status = QLabel("选择结构后即可生成输入")
        self.input_status.setProperty("role", "muted")
        self.input_status.setWordWrap(True)
        layout.addWidget(self.input_status)
        self.preview_button = QPushButton("预览输入")
        self.preview_button.clicked.connect(self.preview_inputs)
        actions = QHBoxLayout()
        actions.addStretch(1)
        actions.addWidget(self.preview_button)
        self.submit_button = QPushButton("提交计算")
        self.submit_button.setProperty("primary", True)
        self.submit_button.setMinimumHeight(30)
        self.submit_button.clicked.connect(self.submit_calculation)
        actions.addWidget(self.submit_button)
        layout.addLayout(actions)
        return panel

    def _sectioned_form(self, page, sections):
        """Keep existing typed fields while replacing the long form with task tabs."""
        tabs = QTabWidget()
        tabs.setDocumentMode(True)
        groups = {group.title(): group for group in page.findChildren(QGroupBox, options=Qt.FindChildOption.FindDirectChildrenOnly)}
        for title, names in sections:
            section, layout = self._form_page()
            for name in names:
                layout.addWidget(groups[name])
            layout.addStretch()
            tabs.addTab(self._scroll(section), title)
        page.setParent(tabs)
        page.hide()
        return tabs

    def _form_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(9, 6, 9, 12)
        layout.setSpacing(10)
        return page, layout

    @staticmethod
    def _group(title):
        group = QGroupBox(title)
        form = QFormLayout(group)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setSpacing(10)
        return group, form

    def _build_qe_form(self):
        page, layout = self._form_page()
        group, form = self._group("计算任务")
        self.qe_calculation = QComboBox()
        for label, key in (("单点能 / SCF", "scf"), ("原子结构优化", "relax"), ("晶胞与原子优化", "vc-relax")):
            self.qe_calculation.addItem(label, key)
        form.addRow("任务", self.qe_calculation)
        self.qe_functional = QLineEdit("PBE")
        functional_row = QWidget()
        functional_layout = QHBoxLayout(functional_row)
        functional_layout.setContentsMargins(0, 0, 0, 0)
        functional_layout.addWidget(self.qe_functional, 1)
        presets = QToolButton()
        presets.setText("常用泛函")
        presets.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(presets)
        for title, code in (("PBE · GGA", "PBE"), ("PBEsol · GGA", "PBESOL"), ("LDA · Perdew–Wang", "PW")):
            action = menu.addAction(title)
            action.triggered.connect(lambda checked=False, value=code: self.qe_functional.setText(value))
        presets.setMenu(menu)
        presets.setToolTip("这些泛函由QE内置实现；须同时使用匹配的赝势。")
        functional_layout.addWidget(presets)
        form.addRow("交换关联泛函", functional_row)
        self.qe_charge = self._spin(0, -100, 100, 2, 1)
        form.addRow("净电荷（e）", self.qe_charge)
        layout.addWidget(group)
        group, form = self._group("基组与电子收敛")
        self.qe_ecut = self._spin(40, 1, 2000, 1, 5)
        form.addRow("波函数截断（Ry）", self.qe_ecut)
        self.qe_rho = self._spin(320, 1, 20000, 1, 20)
        form.addRow("电荷密度截断（Ry）", self.qe_rho)
        self.qe_conv = QLineEdit("1e-8")
        self.qe_conv.setToolTip("电子自洽阈值conv_thr，单位Ry；支持1e-8形式。")
        form.addRow("SCF阈值（Ry）", self.qe_conv)
        self.qe_mixing = self._spin(0.3, 0.01, 1, 2, .05)
        form.addRow("密度混合系数", self.qe_mixing)
        self.qe_maxstep = self._spin(100, 1, 10000)
        form.addRow("最大SCF步数", self.qe_maxstep)
        self.qe_force = self._spin(.01, .00001, 10, 5, .005)
        self.qe_force.setToolTip("QE要求全部可动受力分量低于此值；结果中的最大力矢量模另行记录，两者不可直接混用。")
        layout.addWidget(group)
        group, form = self._group("结构优化")
        form.addRow("QE力分量阈值（eV/Å）", self.qe_force)
        form.addRow("优化方法", QLabel("BFGS"))
        layout.addWidget(group)
        group, form = self._group("布里渊区采样")
        mesh = QWidget()
        row = QHBoxLayout(mesh)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        self.k_spins = [self._spin(4, 1, 256) for _ in range(3)]
        for field in self.k_spins:
            row.addWidget(field)
        form.addRow("k点网格", mesh)
        self.qe_occupations = QComboBox()
        self.qe_occupations.addItem("固定占据（绝缘体）", "fixed")
        self.qe_occupations.addItem("展宽（需验证）", "smearing")
        form.addRow("占据", self.qe_occupations)
        self.qe_smearing = QComboBox()
        for key in ("mv", "gaussian", "mp", "fd"):
            self.qe_smearing.addItem(key, key)
        form.addRow("展宽方法", self.qe_smearing)
        self.qe_degauss = self._spin(.01, .000001, 1, 6, .005)
        form.addRow("展宽宽度（Ry）", self.qe_degauss)
        layout.addWidget(group)
        group, form = self._group("自旋与原子参考")
        self.qe_spin = QComboBox()
        self.qe_spin.addItem("不启用", False)
        self.qe_spin.addItem("启用自旋极化", True)
        form.addRow("自旋", self.qe_spin)
        self.qe_total_mag = QLineEdit()
        self.qe_total_mag.setPlaceholderText("固定占据自旋计算必填，例如1；其他情况可留空")
        form.addRow("总磁化约束（μB）", self.qe_total_mag)
        self.qe_start_mag = QPlainTextEdit()
        self.qe_start_mag.setPlaceholderText("每行物种=初始磁化，例如 GaA=0.077；其余物种也须明确填写")
        self.qe_start_mag.setMaximumHeight(85)
        form.addRow("初始磁化", self.qe_start_mag)
        layout.addWidget(group)
        group, form = self._group("表面偶极修正")
        self.qe_dipole = QComboBox()
        self.qe_dipole.addItem("关闭", False)
        self.qe_dipole.addItem("中性非对称slab", True)
        form.addRow("偶极修正", self.qe_dipole)
        self.qe_dipole_axis = QComboBox()
        for axis in (1, 2, 3):
            self.qe_dipole_axis.addItem(f"晶胞方向{axis}", axis)
        self.qe_dipole_axis.setCurrentIndex(2)
        form.addRow("真空方向", self.qe_dipole_axis)
        self.qe_dipole_pos = self._spin(.9, .01, .99, 3, .01)
        self.qe_dipole_width = self._spin(.05, .001, .49, 3, .01)
        form.addRow("锯齿恢复区起点（分数）", self.qe_dipole_pos)
        form.addRow("恢复区宽度（分数）", self.qe_dipole_width)
        dipole_tip = QLabel("恢复区须位于真空并远离原子，提交前将核验；表面使用固定晶胞relax。")
        dipole_tip.setWordWrap(True)
        form.addRow(dipole_tip)
        layout.addWidget(group)
        group, form = self._group("赝势与物种映射")
        self.qe_pseudo_dir = QLineEdit("./pseudo")
        browse_row = QWidget()
        browse = QHBoxLayout(browse_row)
        browse.setContentsMargins(0, 0, 0, 0)
        browse.addWidget(self.qe_pseudo_dir, 1)
        button = QToolButton()
        button.setText("…")
        button.clicked.connect(self.choose_pseudo_dir)
        browse.addWidget(button)
        form.addRow("赝势目录", browse_row)
        self.qe_pseudos = QPlainTextEdit()
        self.qe_pseudos.setPlaceholderText("每行：物种=文件名或资产ID\n例如 Si=Si.UPF\n物种标签保存在结构JSON中")
        self.qe_pseudos.setMinimumHeight(88)
        self.qe_pseudos.setMaximumHeight(125)
        form.addRow(self.qe_pseudos)
        add_pseudo = QPushButton("选择UPF并映射元素…")
        add_pseudo.clicked.connect(self.choose_pseudopotential)
        form.addRow(add_pseudo)
        builtin = QPushButton("内置赝势 · 匹配当前结构…")
        builtin.clicked.connect(lambda: self.open_library('qe'))
        form.addRow(builtin)
        layout.addWidget(group)
        tip = QLabel("初始数值仅供编辑。k点、截断能、表面厚度和真空等应按目标性质做收敛验证。")
        tip.setWordWrap(True)
        tip.setProperty("role", "muted")
        layout.addWidget(tip)
        layout.addStretch()
        self.qe_sections = self._sectioned_form(page, (
            ("设置", ("计算任务",)), ("电子", ("基组与电子收敛", "布里渊区采样")),
            ("优化", ("结构优化",)), ("自旋", ("自旋与原子参考",)),
            ("表面", ("表面偶极修正",)), ("赝势", ("赝势与物种映射",))))
        return self.qe_sections

    def _build_md_form(self):
        page, layout = self._form_page()
        group, form = self._group("动力学任务")
        self.md_mode = QComboBox()
        for label, key in (("NVT平衡 → NVE生产", "nvt_nve"), ("能量最小化", "minimize"), ("NVE", "nve"), ("NVT", "nvt"), ("NPT", "npt")):
            self.md_mode.addItem(label, key)
        form.addRow("计算模式", self.md_mode)
        self.md_temperature = self._spin(300, 1, 10000, 1, 10)
        form.addRow("温度（K）", self.md_temperature)
        self.md_timestep = self._spin(1, .001, 10, 3, .1)
        form.addRow("时间步（fs）", self.md_timestep)
        self.md_equil = self._spin(2000, 0, 100000000, step=500)
        form.addRow("平衡步数", self.md_equil)
        self.md_steps = self._spin(2000, 1, 100000000, step=500)
        form.addRow("生产步数", self.md_steps)
        self.md_dump = self._spin(100, 1, 10000000, step=10)
        form.addRow("轨迹输出间隔", self.md_dump)
        self.md_pressure = self._spin(0, -100000, 100000, 2, 100)
        form.addRow("压力（bar）", self.md_pressure)
        self.md_seed = self._spin(4928459, 1, 900000000)
        form.addRow("随机种子", self.md_seed)
        layout.addWidget(group)
        group, form = self._group("Si Stillinger–Weber势")
        self.md_potential = QLineEdit("Si.sw")
        form.addRow("势文件", self.md_potential)
        select = QPushButton("选择势文件…")
        select.clicked.connect(self.choose_potential)
        form.addRow(select)
        builtin = QPushButton("内置Si势函数…")
        builtin.clicked.connect(lambda: self.open_library('lammps'))
        form.addRow(builtin)
        layout.addWidget(group)
        tip = QLabel("当前MD模板面向Si的SW势。包含元素不代表适用于表面、缺陷、反应或沉积；运行前核对势文件与研究目标。")
        tip.setWordWrap(True)
        tip.setProperty("role", "notice")
        layout.addWidget(tip)
        layout.addStretch()
        return self._scroll(page)

    def _build_resource_form(self):
        page, layout = self._form_page()
        group, form = self._group("本机资源与预算")
        self.mpi_ranks = self._spin(4, 1, 12)
        self.omp_threads = self._spin(1, 1, 12)
        self.memory_gb = self._spin(8, .5, 28, 1, 1)
        self.timeout_hours = self._spin(4, .002, 24, 3, .5)
        form.addRow("并行进程", self.mpi_ranks)
        form.addRow("每进程线程", self.omp_threads)
        form.addRow("预计内存（GB）", self.memory_gb)
        form.addRow("最长运行（小时）", self.timeout_hours)
        layout.addWidget(group)
        tip = QLabel("首版本机策略最多12个逻辑处理器、预计内存28GB。这里填写资源预算，后台会检查实际环境和提交条件。")
        tip.setWordWrap(True)
        tip.setProperty("role", "muted")
        layout.addWidget(tip)
        self.resource_estimate = QLabel()
        self.resource_estimate.setWordWrap(True)
        self.resource_estimate.setProperty("role", "notice")
        layout.addWidget(self.resource_estimate)
        layout.addStretch()
        return self._scroll(page)

    def _build_statusbar(self):
        self.statusBar().showMessage("工作区就绪")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(140)
        self.progress.setMaximumHeight(6)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.selection_status = QLabel("未选择结构")
        self.statusBar().addPermanentWidget(self.selection_status)

    def _connect_dirty_inputs(self):
        for field in self._parameter_fields().values():
            if isinstance(field, QLineEdit):
                field.textChanged.connect(self._inputs_changed)
            elif isinstance(field, (QSpinBox, QDoubleSpinBox)):
                field.valueChanged.connect(self._inputs_changed)
            elif isinstance(field, QComboBox):
                field.currentIndexChanged.connect(self._inputs_changed)
            elif isinstance(field, QPlainTextEdit):
                field.textChanged.connect(self._inputs_changed)
        self._inputs_changed()

    def _inputs_changed(self, *_):
        if self._parameters_ready and self.settings.value("general/autosave_parameters", True, type=bool):
            self.parameter_save_timer.start()
        if hasattr(self, "input_status"):
            self.input_status.setText("按当前结构和参数生成输入 · 提交前检查文件与模型")
        if hasattr(self, "resource_estimate"):
            processors = self.mpi_ranks.value() * self.omp_threads.value()
            self.resource_estimate.setText(f"计划使用{processors}个逻辑处理器\n预计内存{self.memory_gb.value():g}GB\n最长运行{self.timeout_hours.value():g}小时" + ("\n并行进程×线程超过上限，请调整。" if processors > 12 else ""))
        if hasattr(self, "qe_occupations"):
            for field in (self.qe_smearing, self.qe_degauss):
                field.setEnabled(self.qe_occupations.currentData() == "smearing")
            self.qe_force.setEnabled(self.qe_calculation.currentData() in ("relax", "vc-relax"))
            for field in (self.qe_total_mag, self.qe_start_mag):
                field.setEnabled(bool(self.qe_spin.currentData()))
            for field in (self.qe_dipole_axis, self.qe_dipole_pos, self.qe_dipole_width):
                field.setEnabled(bool(self.qe_dipole.currentData()))
            self.md_equil.setEnabled(self.md_mode.currentData() == "nvt_nve")
            self.md_pressure.setEnabled(self.md_mode.currentData() == "npt")

    def _parameter_fields(self):
        names = ("qe_calculation", "qe_functional", "qe_charge", "qe_ecut", "qe_rho", "qe_conv", "qe_mixing", "qe_maxstep", "qe_force", "qe_occupations", "qe_smearing", "qe_degauss", "qe_pseudo_dir", "qe_pseudos", "md_mode", "md_potential", "md_temperature", "md_timestep", "md_equil", "md_steps", "md_dump", "md_pressure", "md_seed", "mpi_ranks", "omp_threads", "memory_gb", "timeout_hours", "engine_combo")
        surface_names = ("qe_spin", "qe_total_mag", "qe_start_mag", "qe_dipole", "qe_dipole_axis", "qe_dipole_pos", "qe_dipole_width")
        return {**{name: getattr(self, name) for name in names + surface_names}, **{f"k_{i}": field for i, field in enumerate(self.k_spins)}}

    def _capture_parameters(self):
        values = {}
        for name, field in self._parameter_fields().items():
            if isinstance(field, QComboBox):
                values[name] = field.currentData()
            elif isinstance(field, QPlainTextEdit):
                values[name] = field.toPlainText()
            elif isinstance(field, QLineEdit):
                values[name] = field.text()
            else:
                values[name] = field.value()
        return values

    def _restore_parameters(self, values):
        blockers = [QSignalBlocker(field) for field in self._parameter_fields().values()]
        for name, field in self._parameter_fields().items():
            if name not in values:
                continue
            value = values[name]
            if isinstance(field, QComboBox):
                index = field.findData(value)
                if index >= 0:
                    field.setCurrentIndex(index)
            elif isinstance(field, QPlainTextEdit):
                field.setPlainText(str(value))
            elif isinstance(field, QLineEdit):
                field.setText(str(value))
            elif isinstance(value, (int, float)):
                field.setValue(value)
        blockers.clear()
        self._engine_selected(self.engine_combo.currentIndex())
        self._inputs_changed()

    def _save_project_parameters(self):
        if self._project_id:
            serialized = json.dumps(self._capture_parameters(), ensure_ascii=False)
            self.settings.setValue(f"parameters/{self._project_id}", serialized)
            if self._structure:
                self.settings.setValue(f"structure_parameters/{self._project_id}/{self._structure.id}", serialized)

    def _engine_tab_changed(self, index):
        if index in (0, 1) and hasattr(self, "engine_combo"):
            self.engine_combo.setCurrentIndex(index)

    def _engine_selected(self, index):
        self.parameter_tabs.setCurrentIndex(index)
        self.parameter_ai_button.setEnabled(index == 0)
        self.parameter_ai_button.setToolTip("生成QE参数建议并预览差异" if index == 0 else "当前AI回填支持QE；MD参数请手动设置")

    def _async(self, title, function, callback=None, quiet=False, busy=True):
        if self._closing:
            return
        token = str(uuid4())
        worker = _Worker(token, function)
        self._tasks[token] = (worker, callback, title, quiet, busy)
        worker.signals.completed.connect(self._task_complete)
        worker.signals.failed.connect(self._task_failed)
        if busy:
            self._busy_count += 1
            self.progress.show()
            self.statusBar().showMessage(title + "…")
        self.pool.start(worker)

    def _finish_task(self, token):
        entry = self._tasks.pop(token, None)
        if entry and entry[4]:
            self._busy_count = max(0, self._busy_count - 1)
            if not self._busy_count:
                self.progress.hide()
        return entry

    @Slot(str, object)
    def _task_complete(self, token, value):
        entry = self._finish_task(token)
        if self._closing or not entry:
            return
        try:
            if entry[1]:
                entry[1](value)
            if entry[4]:
                self.statusBar().showMessage(entry[2] + "完成", 5000)
        except Exception as exc:
            self._show_error(entry[2], str(exc), traceback.format_exc())

    @Slot(str, str, str)
    def _task_failed(self, token, message, details):
        entry = self._finish_task(token)
        if self._closing or not entry:
            return
        pending = {"刷新任务": "_poll_pending", "读取任务详情": "_detail_pending"}.get(entry[2])
        if pending:
            setattr(self, pending, False)
        if entry[2] == '检查运行环境':
            self.environment_badge.setText('环境检查失败')
            self.environment_badge.setToolTip(message)
        if entry[2] == "实时监控":
            self._monitor_pending = False
            self.monitor.disconnected(message)
            return
        if hasattr(self, "monitor"):
            self.monitor.add_application_error(entry[2] + "：" + message)
        if entry[2] in {"生成规则方案", "诊断真实日志", "调用本机模型生成方案", "调用本机模型诊断日志"}:
            self._ai_pending = False
            self.ai_mode.setEnabled(True)
            self.ai_plan_button.setEnabled(True)
            self.ai_diagnose_button.setEnabled(True)
            self.ai_output.setPlainText("本次请求未完成，未获得建议；没有自动切换为规则结果。\n\n" + message)
        if entry[2] == "读取环境安装进度":
            self._install_poll_pending = False
            notice = "暂时无法读取安装进度：" + message[:160]
            self.installation_summary.setText(notice)
            if self._install_dialog:
                self.install_status_label.setText(notice)
        elif entry[2] == "启动计算环境安装":
            self._install_start_pending = False
            self.install_button.setEnabled(True)
            self._apply_installation_status({"state": "failed", "message": "安装器未能启动：" + message[:300]})
            self.refresh_installation_status()
        if entry[2] == "提交计算":
            self._submission_pending = False
            message += "\n\n如响应中断，请先刷新任务队列核对。再次提交相同设置会复用本次提交编号，避免重复启动。"
        self._update_enabled()
        self.statusBar().showMessage(entry[2] + "未完成：" + message[:130], 12000)
        if not entry[3]:
            self._show_error(entry[2], message, details)

    def _show_error(self, title, message, details=""):
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(title + "未完成")
        box.setText(readable_error(message))
        if details:
            box.setDetailedText(details)
        box.exec()

    def _require_structure(self):
        if self._structure:
            return True
        QMessageBox.information(self, "先选择结构", "请在项目中导入结构，或从“创建结构”建立Si模板。")
        return False

    def _require_project(self):
        if self._project_id:
            return True
        QMessageBox.information(self, "先创建项目", "请先新建项目，用于保存结构版本、输入文件和计算结果。")
        self.new_project()
        return False

    def refresh_projects(self, select_id=None):
        def done(projects):
            self._projects = list(projects)
            last = self.settings.value("last_project", "") if self.settings.value("general/restore_workspace", True, type=bool) else ""
            desired = select_id or self._project_id or last
            self.project_combo.blockSignals(True)
            self.project_combo.clear()
            for project in self._projects:
                self.project_combo.addItem(project.get("name", "未命名项目"), project["id"])
            if not self._projects:
                self.project_combo.addItem("尚未创建项目", None)
            target = next((i for i in range(self.project_combo.count()) if self.project_combo.itemData(i) == desired), 0)
            self.project_combo.setCurrentIndex(target)
            self.project_combo.blockSignals(False)
            self.sidebar.set_projects(self._projects, self.project_combo.itemData(target))
            self._project_changed(target)
            if not self._projects and not self.settings.value("onboarding_seen", False, type=bool) and os.environ.get("MATWORK_SKIP_ONBOARDING") != "1":
                QTimer.singleShot(300, self.show_onboarding)
        self._async("读取项目", self.service.list_projects, done, busy=False)

    def new_project(self):
        name, accepted = QInputDialog.getText(self, "新建科研项目", "项目名称", text="Si材料研究")
        if accepted and name.strip():
            self._async("创建项目", lambda: self.service.create_project(name.strip()), lambda project: self.refresh_projects(project["id"]))

    def _project_changed(self, index):
        self._pause_workflow_for_context_change()
        self._parameter_structure_id = None
        project_id = self.project_combo.itemData(index)
        name = self.project_combo.itemText(index) if project_id else 'MatWorkbench'
        self.project_title.setText(name)
        self.project_title.setToolTip(name)
        self.sidebar.select_project(project_id)
        if project_id == self._project_id and self._structures:
            return
        if self._project_id:
            self.settings.setValue(f'structure_prompt/{self._project_id}', self.project_start.prompt.text())
        self._save_project_parameters()
        self._save_documents()
        self._project_id = project_id
        self.project_start.prompt.setText(self.settings.value(f'structure_prompt/{project_id}', '') if project_id else '')
        self._restore_parameters(self._parameter_defaults)
        if project_id:
            try:
                self._restore_parameters(json.loads(self.settings.value(f"parameters/{project_id}", "{}")))
            except (ValueError, TypeError):
                self.statusBar().showMessage("项目参数记录无法读取，已恢复初始设置。", 7000)
        self._selected_run = None
        self._runs = []
        self._event_epoch = getattr(self, '_event_epoch', 0) + 1
        self._event_run_id, self._event_cursor, self._event_rows = None, 0, []
        with QSignalBlocker(self.run_selector):
            self.run_selector.clear()
        self._displayed_result_signature = None
        self._structure = None
        self._structures = {}
        self.viewer = self.workspace.clear()
        self.monitor.reset()
        self._sync_inspector_state(None)
        self.structure_heading.setText("从一个结构开始")
        self.structure_meta.setText("")
        self.selection_label.setText("未选择原子")
        self.selection_status.setText("未选择结构")
        self.log_text.clear()
        self.events_table.setRowCount(0)
        self.run_json.clear()
        self.structure_tree.clear()
        self.queue_table.setRowCount(0)
        self.results_plot.set_result({})
        self._update_enabled()
        if project_id:
            self.settings.setValue("last_project", project_id)
            self.refresh_structures()
            self.refresh_runs()
            self.refresh_assets()
        else:
            self.empty_projects.show()

    def refresh_structures(self, select_id=None):
        project_id = self._project_id
        if not project_id:
            return
        def done(structures):
            if project_id != self._project_id:
                return
            self._structures = {s.id: s for s in [v if isinstance(v, Structure) else Structure.model_validate(v) for v in structures]}
            self._populate_tree()
            if not any(viewer.structure for viewer in self.workspace.viewers()):
                try:
                    saved = json.loads(self.settings.value(f"documents/{project_id}", "{}"))
                    for identity in saved.get("ids", [])[:12]:
                        if identity in self._structures:
                            self.workspace.open_structure(self._structures[identity])
                    if saved.get("mode") == "tile":
                        self.workspace.tile()
                except (ValueError, TypeError, AttributeError):
                    pass
            desired = select_id or (self._structure.id if self._structure else None) or self.settings.value(f"structure/{project_id}", "")
            if desired not in self._structures:
                desired = next(reversed(self._structures), None)
            if desired:
                self._set_structure(self._structures[desired])
            self._update_enabled()
            self.refresh_runs()
        self._async("读取结构版本", lambda: self.service.list_structures(project_id), done, busy=False)

    def _populate_tree(self):
        self.structure_tree.clear()
        root = QTreeWidgetItem([f"结构与版本  ·  {len(self._structures)}"])
        self.structure_tree.addTopLevelItem(root)
        items = {}
        for structure in self._structures.values():
            item = QTreeWidgetItem([f"{structure.name}  ·  {len(structure.sites)}原子"])
            item.setData(0, Qt.ItemDataRole.UserRole, ("structure", structure.id))
            item.setToolTip(0, f"{structure.name}\n结构ID：{structure.id}\n父版本：{structure.parent_id or '原始版本'}")
            item.setIcon(0, self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon))
            items[structure.id] = item
        for structure in self._structures.values():
            parent = items.get(structure.parent_id, root)
            parent.addChild(items[structure.id])
        self.structure_tree.expandAll()
        self.empty_projects.setVisible(not bool(self._structures))
        self._filter_structures()

    def _tree_clicked(self, item, column):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data and data[0] == "structure" and data[1] in self._structures:
            self._set_structure(self._structures[data[1]])
            self._apply_work_mode('model')

    def _set_structure(self, structure, reset_camera=True):
        if self._structure and self._structure.id != structure.id:
            self._save_project_parameters()
        self.workspace.open_structure(structure)

    def _activate_document(self, viewer):
        if self._closing:
            return
        # Hiding the MDI workspace for Results deactivates its subwindow, but
        # does not close the scientific document or invalidate its selection.
        if viewer is None and any(view.structure for view in self.workspace.viewers()):
            return
        if viewer is None:
            self._structure = None
            self.structure_meta.setText("")
            self.selection_label.setText("未选择原子")
            self._update_enabled()
            return
        old_id = self._structure.id if self._structure else None
        if self._structure and viewer.structure and old_id != viewer.structure.id:
            self._save_project_parameters()
        if viewer.structure and old_id != viewer.structure.id:
            self._pause_workflow_for_context_change()
        self.viewer = viewer
        structure = viewer.structure
        self._structure = structure
        if structure is None:
            self._update_enabled()
            return
        if self._parameter_structure_id != structure.id:
            try:
                saved = self.settings.value(f"structure_parameters/{self._project_id}/{structure.id}", "")
                if not saved and structure.parent_id:
                    saved = self.settings.value(f"structure_parameters/{self._project_id}/{structure.parent_id}", "")
                if saved:
                    self._restore_parameters(json.loads(saved))
                    self.input_status.setText("参数来源：此结构或父版本的已保存草稿")
                elif self._parameter_structure_id is not None:
                    self._restore_parameters(self._parameter_defaults)
                    self.input_status.setText("参数来源：默认起点；请检查赝势、方法与精度")
            except (ValueError, TypeError):
                self.statusBar().showMessage("此结构的参数草稿无法读取，保留当前设置", 6000)
        self._parameter_structure_id = structure.id
        counts = Counter(site.symbol for site in structure.sites)
        formula = "".join(f"{element}{number if number > 1 else ''}" for element, number in sorted(counts.items()))
        lengths = np.linalg.norm(np.asarray(structure.cell), axis=1)
        self.structure_heading.setText(structure.name)
        self.structure_heading.setToolTip(structure.name)
        self.submit_action.setToolTip(f"检查并提交正在编辑的结构：{structure.name}\n结构ID：{structure.id}")
        self.submit_button.setToolTip(self.submit_action.toolTip())
        periodic = "/".join(axis for axis, flag in zip("XYZ", structure.pbc) if flag) or "非周期"
        self.structure_meta.setText(f"{formula}  ·  {len(structure.sites):,}原子  ·  晶胞 {lengths[0]:.3f} × {lengths[1]:.3f} × {lengths[2]:.3f}Å  ·  周期：{periodic}")
        self.settings.setValue(f"structure/{self._project_id}", structure.id)
        for i in range(self.structure_tree.topLevelItemCount()):
            self._select_tree_item(self.structure_tree.topLevelItem(i), structure.id)
        if structure.metadata.get("kind") == "slab" and all(field.value() == 4 for field in self.k_spins):
            self.input_status.setText("表面结构：请检查真空方向k点，当前草稿未自动修改。")
        self._update_enabled()
        self._selection_changed(list(viewer.selected_ids))

    def _select_tree_item(self, item, structure_id):
        if item.data(0, Qt.ItemDataRole.UserRole) == ("structure", structure_id):
            self.structure_tree.setCurrentItem(item)
        for index in range(item.childCount()):
            self._select_tree_item(item.child(index), structure_id)

    def _save_new_structure(self, structure, parent_id=None):
        project_id = self._project_id
        if not project_id:
            return
        def done(saved):
            if project_id != self._project_id:
                return
            saved = saved if isinstance(saved, Structure) else Structure.model_validate(saved)
            if parent_id:
                self._redo_targets[parent_id] = saved.id
            self._structures[saved.id] = saved
            self._populate_tree()
            self._set_structure(saved)
        self._async("保存结构版本", lambda: self.service.save_structure(project_id, structure), done)

    def _build_and_save(self, title, builder, parent_id=None):
        project_id = self._project_id
        if not project_id:
            return
        def job():
            return self.service.save_structure(project_id, builder())
        def done(saved):
            if project_id != self._project_id:
                return
            saved = saved if isinstance(saved, Structure) else Structure.model_validate(saved)
            if parent_id:
                self._redo_targets[parent_id] = saved.id
            self._structures[saved.id] = saved
            self._populate_tree()
            self._set_structure(saved)
        self._async(title, job, done)

    def import_structure(self, filename=None):
        if not self._require_project():
            return
        if filename is None:
            filename, _ = QFileDialog.getOpenFileName(self, "导入结构", "", "结构文件 (*.cif *.xyz *.extxyz *.json *.vasp *.poscar);;所有文件 (*)")
        if filename:
            from matwork.science.structures import read_structure
            self._build_and_save("导入结构", lambda: read_structure(filename))

    def export_structure(self):
        if not self._require_structure():
            return
        filename, _ = QFileDialog.getSaveFileName(self, "导出结构", self._structure.name + ".json", "结构JSON（保留完整版本信息） (*.json);;扩展XYZ (*.xyz *.extxyz);;晶体CIF (*.cif);;VASP POSCAR (*.vasp)")
        if not filename:
            return
        notice = self.structure_export_notice(filename)
        if notice:
            QMessageBox.information(self, "结构格式与信息保留", notice)
        from matwork.science.structures import write_structure
        structure = self._structure
        self._async("导出结构", lambda: write_structure(structure, filename))

    @staticmethod
    def structure_export_notice(filename):
        suffix = Path(filename).suffix.lower()
        if suffix == ".json":
            return ""
        if suffix in {".xyz", ".extxyz"}:
            return "扩展XYZ保留本软件写出的原子ID与约束数组，但其他软件可能忽略这些扩展字段；它不包含完整项目历史与任务记录。完整保留请使用JSON结构和项目ZIP。"
        return "此通用结构格式主要保存几何和格式支持的约束，不能完整保留MatWorkbench稳定原子ID、版本关系与全部元数据。CIF通常不保留原子约束；POSCAR部分方向约束能否表示还取决于坐标基底，不能保证无损。自定义物种和赝势映射不可仅靠化学元素名称恢复。\n\n建议同时导出JSON结构与项目ZIP；项目ZIP保留已保存的原始结构合同和科研记录。"

    def create_bulk(self):
        if not self._require_project():
            return
        dialog = _FormDialog("Si金刚石体相", self, "创建未优化的初始晶体。后续可调整晶格、建立超胞或进行结构优化。")
        lattice = self._spin(5.43, .5, 20, 4, .01)
        cubic = QCheckBox("常规立方晶胞（8原子）")
        cubic.setChecked(True)
        dialog.form.addRow("晶格常数（Å）", lattice)
        dialog.form.addRow(cubic)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            from matwork.science.structures import build_si_bulk
            a, conventional = lattice.value(), cubic.isChecked()
            self._build_and_save("创建Si体相", lambda: build_si_bulk(a=a, cubic=conventional))

    def create_slab(self):
        if not self._require_project():
            return
        dialog = _FormDialog("Si(001)表面模型", self, "真空为周期镜像间的总间隙。二聚化/屈曲只是搜索种子，需要进一步优化并验证表面重构。")
        layers = self._spin(8, 4, 200, step=2)
        vacuum = self._spin(15, 1, 100, 2, 1)
        nx, ny = self._spin(2, 1, 40), self._spin(1, 1, 40)
        fixed = self._spin(2, 0, 100)
        reconstruction = QComboBox()
        for label, key in (("理想未重构表面", "ideal"), ("二聚化种子", "dimer"), ("屈曲二聚化种子", "buckled")):
            reconstruction.addItem(label, key)
        for label, field in (("实际原子平面数", layers), ("总真空间隙（Å）", vacuum), ("X方向重复", nx), ("Y方向重复", ny), ("中央固定平面数", fixed), ("表面初态", reconstruction)):
            dialog.form.addRow(label, field)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            from matwork.science.structures import build_si_slab
            options = dict(layers=layers.value(), vacuum=vacuum.value(), repeat=(nx.value(), ny.value()), reconstruction=reconstruction.currentData(), central_fixed_layers=fixed.value())
            self._build_and_save("创建Si表面", lambda: build_si_slab(**options))


    def create_supercell(self):
        if not self._require_structure():
            return
        dialog = _FormDialog("建立超胞", self, "原胞中的稳定原子ID将保留；新增复制原子获得独立ID，并保存父结构关系。")
        repeat = [self._spin(2, 1, 100) for _ in range(3)]
        for axis, field in zip("XYZ", repeat):
            dialog.form.addRow(f"{axis}重复次数", field)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            from matwork.science.structures import make_supercell
            structure, repetitions = self._structure, tuple(f.value() for f in repeat)
            self._build_and_save("建立超胞", lambda: make_supercell(structure, repetitions), structure.id)

    def _selected_atoms(self):
        if not self._require_structure():
            return []
        ids = list(self.viewer.selected_ids)
        if not ids:
            QMessageBox.information(self, "先选择原子", "在三维视图单击原子，Ctrl+单击多选；也可以从原子表选择。")
        return ids

    def select_all(self):
        if self._structure:
            self.viewer.select_ids([s.atom_id for s in self._structure.sites])

    def fix_selected(self, fixed):
        ids = self._selected_atoms()
        if ids:
            from matwork.science.structures import fix_sites
            structure = self._structure
            self._build_and_save("更新原子约束", lambda: fix_sites(structure, ids, fixed=fixed), structure.id)

    def translate_selected(self):
        ids = self._selected_atoms()
        if not ids:
            return
        dialog = _FormDialog("移动选中原子", self, f"将移动{len(ids)}个原子，单位Å；操作保存为新结构版本。")
        delta = [self._spin(0, -1000, 1000, 4, .1) for _ in range(3)]
        for axis, field in zip("XYZ", delta):
            dialog.form.addRow(f"Δ{axis}（Å）", field)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            from matwork.science.structures import translate_sites
            structure, values = self._structure, tuple(f.value() for f in delta)
            self._build_and_save("移动原子", lambda: translate_sites(structure, ids, values), structure.id)

    def delete_selected(self):
        ids = self._selected_atoms()
        if ids and QMessageBox.question(self, "删除选中原子", f"从新结构版本中删除{len(ids)}个原子？原版本会保留，可撤销。") == QMessageBox.StandardButton.Yes:
            from matwork.science.structures import delete_sites
            structure = self._structure
            self._build_and_save("删除原子", lambda: delete_sites(structure, ids), structure.id)

    def undo(self):
        if self._structure and self._structure.parent_id in self._structures:
            self._redo_targets[self._structure.parent_id] = self._structure.id
            self._set_structure(self._structures[self._structure.parent_id], reset_camera=False)

    def redo(self):
        if self._structure:
            target = self._redo_targets.get(self._structure.id)
            if target in self._structures:
                self._set_structure(self._structures[target], reset_camera=False)

    def _selection_changed(self, ids):
        if not self._structure:
            return
        selected = [s for s in self._structure.sites if s.atom_id in ids]
        self.selection_status.setText(f"{len(self._structure.sites):,}原子 · 已选{len(selected)}个")
        if len(selected) == 1:
            site = selected[0]
            mask = "/".join(axis for axis, fixed in zip("XYZ", site.fixed) if fixed) or "自由"
            short_id = site.atom_id if len(site.atom_id) <= 22 else site.atom_id[:8] + "…" + site.atom_id[-8:]
            species = f"  ·  物种：{site.species_label}" if site.species_label and site.species_label != site.symbol else ""
            self.selection_label.setText(f"{site.symbol}{species}  ·  约束：{mask}\nX {site.position[0]:.5f}Å\nY {site.position[1]:.5f}Å\nZ {site.position[2]:.5f}Å\nID：{short_id}")
            self.selection_label.setToolTip("完整稳定原子ID：\n" + site.atom_id)
        elif selected:
            self.selection_label.setText(f"已选择{len(selected)}个原子\n其中{sum(any(s.fixed) for s in selected)}个具有约束\n可固定、释放或移动选中原子。")
        else:
            self.selection_label.setText("未选择原子")
            self.selection_label.setToolTip("单击选择，Ctrl+单击多选")

    def show_atom_table(self):
        if not self._require_structure():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("原子表 · 稳定ID与约束")
        dialog.resize(1040, 650)
        layout = QVBoxLayout(dialog)
        note = QLabel("按住Ctrl或Shift选择多行，点击“应用选择”同步到三维视图。")
        layout.addWidget(note)
        table = self._table(["序号", "元素 / 物种", "X / Å", "Y / Å", "Z / Å", "约束", "稳定atom_id"])
        table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        table.setRowCount(len(self._structure.sites))
        for row, site in enumerate(self._structure.sites):
            species = site.symbol if not site.species_label or site.species_label == site.symbol else f"{site.symbol} / {site.species_label}"
            values = [str(row + 1), species, *(f"{x:.6f}" for x in site.position), "/".join(a for a, f in zip("XYZ", site.fixed) if f) or "自由", site.atom_id]
            for col, value in enumerate(values):
                table.setItem(row, col, QTableWidgetItem(value))
            if site.atom_id in self.viewer.selected_ids:
                table.selectRow(row)
        table.resizeColumnsToContents()
        layout.addWidget(table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("应用选择")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        ids = [s.atom_id for s in self._structure.sites]
        if dialog.exec() == QDialog.DialogCode.Accepted:
            rows = sorted({index.row() for index in table.selectionModel().selectedRows()})
            self.viewer.select_ids([ids[row] for row in rows])

    def check_structure(self):
        if not self._require_structure():
            return
        from matwork.science.structures import validate_structure
        structure = self._structure
        def done(report):
            messages = "\n\n".join(f"{'错误' if c.level == 'error' else '注意' if c.level == 'warning' else '检查'}：{c.message}" for c in report.checks)
            QMessageBox.information(self, "结构检查" if report.valid else "结构存在问题", messages)
        self._async("检查结构", lambda: validate_structure(structure), done)

    def _request(self):
        if not self._structure or not self._project_id:
            raise ValueError("请先选择项目和结构。")
        if self.engine_combo.currentData() == 'lammps':
            # Inactive DFT drafts must not prevent running a valid MD task.
            md = MDSettings(mode=self.md_mode.currentData(), potential_file=self.md_potential.text().strip(),
                            temperature_k=self.md_temperature.value(), timestep_fs=self.md_timestep.value(),
                            equilibration_steps=self.md_equil.value(), production_steps=self.md_steps.value(),
                            seed=self.md_seed.value(), dump_every=self.md_dump.value(), pressure_bar=self.md_pressure.value())
            resources = Resources(mpi_ranks=self.mpi_ranks.value(), omp_threads=self.omp_threads.value(),
                                  estimated_memory_gb=self.memory_gb.value(),
                                  max_attempt_seconds=max(5, int(self.timeout_hours.value() * 3600)))
            return WorkflowRequest(project_id=self._project_id, structure_id=self._structure.id,
                                   engine='lammps', md=md, resources=resources)
        mappings = {}
        for line in self.qe_pseudos.toPlainText().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ValueError("赝势映射应为“元素=文件名”，每行一项。")
            element, filename = line.split("=", 1)
            if not element.strip() or not filename.strip():
                raise ValueError("赝势元素和文件名不能为空。")
            mappings[element.strip()] = filename.strip()
        starting_magnetization = {}
        if self.qe_spin.currentData():
            for line in self.qe_start_mag.toPlainText().splitlines():
                if not line.strip():
                    continue
                label, separator, value = line.partition("=")
                if not separator or not label.strip() or label.strip() in starting_magnetization:
                    raise ValueError("初始磁化须逐行填写不重复的“物种=数值”")
                starting_magnetization[label.strip()] = float(value.strip())
        qe = QESettings(calculation=self.qe_calculation.currentData(), ecutwfc_ry=self.qe_ecut.value(), ecutrho_ry=self.qe_rho.value(),
                        kpoints=tuple(f.value() for f in self.k_spins), conv_thr_ry=float(self.qe_conv.text().strip()),
                        mixing_beta=self.qe_mixing.value(), electron_maxstep=self.qe_maxstep.value(), pseudopotentials=mappings,
                        pseudo_dir=self.qe_pseudo_dir.text().strip() or "./pseudo", occupations=self.qe_occupations.currentData(),
                        smearing=self.qe_smearing.currentData(), degauss_ry=self.qe_degauss.value(), total_charge=self.qe_charge.value(),
                        functional=self.qe_functional.text().strip(), force_threshold_ev_a=self.qe_force.value(),
                        spin_polarized=bool(self.qe_spin.currentData()), starting_magnetization=starting_magnetization,
                        total_magnetization=float(self.qe_total_mag.text()) if self.qe_spin.currentData() and self.qe_total_mag.text().strip() else None,
                        dipole_correction=bool(self.qe_dipole.currentData()), dipole_axis=self.qe_dipole_axis.currentData(),
                        dipole_position=self.qe_dipole_pos.value(), dipole_width=self.qe_dipole_width.value())
        md = MDSettings(mode=self.md_mode.currentData(), potential_file=self.md_potential.text().strip(), temperature_k=self.md_temperature.value(),
                        timestep_fs=self.md_timestep.value(), equilibration_steps=self.md_equil.value(), production_steps=self.md_steps.value(),
                        seed=self.md_seed.value(), dump_every=self.md_dump.value(), pressure_bar=self.md_pressure.value())
        resources = Resources(mpi_ranks=self.mpi_ranks.value(), omp_threads=self.omp_threads.value(), estimated_memory_gb=self.memory_gb.value(),
                              max_attempt_seconds=max(5, int(self.timeout_hours.value() * 3600)))
        return WorkflowRequest(project_id=self._project_id, structure_id=self._structure.id, engine=self.engine_combo.currentData(), qe=qe, md=md, resources=resources)

    def preview_inputs(self):
        if not self._require_structure():
            return
        try:
            request = self._request()
        except Exception as exc:
            self._show_error("输入设置", str(exc))
            return
        def done(bundle):
            bundle = bundle if isinstance(bundle, InputBundle) else InputBundle.model_validate(bundle)
            self.input_status.setText(f"已生成{len(bundle.files)}个文件 · {sum(c.level == 'error' for c in bundle.checks)}项错误 / {sum(c.level == 'warning' for c in bundle.checks)}项提示")
            InputPreviewDialog(bundle, self, export_callback=lambda directory, dialog: self._export_input_bundle(request, directory, dialog)).exec()
        self._async("生成并校验输入", lambda: self.service.preview(request), done)

    def _export_input_bundle(self, request, directory, dialog):
        self._async("导出完整计算输入包", lambda: self.service.export_inputs(request, str(directory)),
                    lambda _: QMessageBox.information(dialog, "输入包已导出", f"输入文本、所需资产及校验清单已保存到：\n{directory}\n\n此操作没有提交计算。"))

    def submit_calculation(self):
        if self._submission_pending:
            return
        if not self._require_structure():
            return
        try:
            request = self._request()
        except Exception as exc:
            self._show_error("输入设置", str(exc))
            return
        fingerprint = json.dumps(request.model_dump(exclude={"submission_id"}), sort_keys=True, ensure_ascii=False)
        request.submission_id = self._submission_references.setdefault(fingerprint, request.submission_id)
        self.settings.setValue("pending_submissions", json.dumps(self._submission_references, ensure_ascii=False))
        self.settings.sync()
        self._submission_pending = True
        self.submit_button.setEnabled(False)
        self.submit_action.setEnabled(False)
        def done(run):
            self._submission_pending = False
            if str(run.get("state", "UNKNOWN")).upper() != "UNKNOWN":
                self._submission_references.pop(fingerprint, None)
                self.settings.setValue("pending_submissions", json.dumps(self._submission_references, ensure_ascii=False))
            if request.project_id != self._project_id:
                self._update_enabled()
                self.statusBar().showMessage('提交已返回原项目；切回该项目查看任务', 8000)
                return
            self._selected_run = run.get("id")
            self._apply_work_mode('monitor')
            self.refresh_runs()
            self._update_enabled()
            self.show_bottom("任务队列")
            if str(run.get("state", "")).upper() == "BLOCKED":
                reason = run.get("message") or run.get("block_reason") or run.get("reason") or "当前计算环境未就绪。请查看任务详情与环境管理；该任务没有产生模拟结果。"
                QMessageBox.information(self, "计算尚未启动", str(reason))
            else:
                self.statusBar().showMessage("计算已提交。可在任务队列中跟踪状态。", 8000)
            self._load_run()
        self._async("提交计算", lambda: self.service.submit(request), done)

    def refresh_runs(self):
        if not self._project_id or self._poll_pending or self._closing:
            return
        self._poll_pending = True
        project_id = self._project_id
        def done(runs):
            self._poll_pending = False
            if project_id != self._project_id:
                QTimer.singleShot(0, self.refresh_runs)
                return
            self._runs = list(runs)
            selected = self._selected_run
            if selected is None and self._runs:
                preferred = next((run for run in self._runs if run.get('state') in ACTIVE_STATES), self._runs[0])
                selected = self._selected_run = preferred['id']
            scroll = self.queue_table.verticalScrollBar().value()
            self.queue_table.blockSignals(True)
            self.queue_table.setRowCount(len(self._runs))
            for row, run in enumerate(self._runs):
                state = str(run.get("state", "UNKNOWN")).upper()
                result = run.get("result") or run.get("parsed_result") or {}
                if isinstance(result, str):
                    try:
                        result = json.loads(result)
                    except ValueError:
                        result = {}
                structure = self._structures.get(run.get("structure_id"))
                name = run.get("name") or run.get("structure_name") or (structure.name if structure else run.get("workflow", "计算任务"))
                restored = bool((run.get("extra") or {}).get("restored_history"))
                state_label = "恢复历史 · 只读" if restored else STATES.get(state, state)
                values = [str(name), str(run.get("engine", "—")).upper(), state_label, SCIENTIFIC.get(result.get("scientific_status", run.get("scientific_status", "not_checked")), "待核查"), self._format_time(run.get("created_at", ""))]
                for col, value in enumerate(values):
                    item = self.queue_table.item(row, col)
                    if item is None:
                        item = QTableWidgetItem(value)
                        self.queue_table.setItem(row, col, item)
                    elif item.text() != value:
                        item.setText(value)
                    item.setData(Qt.ItemDataRole.UserRole, run.get("id"))
                    item.setToolTip(str(run.get("message") or run.get("reason") or run.get("id", "")))
                    if col == 2:
                        item.setForeground(QColor("#ad7940" if state == "BLOCKED" else "#b14750" if state == "FAILED" else "#087f8c" if state in ACTIVE_STATES else "#62748b"))
                if run.get("id") == selected:
                    self.queue_table.selectRow(row)
            self.queue_table.blockSignals(False)
            options = [(self.queue_table.item(row, 0).text(), run['id']) for row, run in enumerate(self._runs)]
            previous_options = [(self.run_selector.itemText(i), self.run_selector.itemData(i))
                                for i in range(self.run_selector.count())]
            with QSignalBlocker(self.run_selector):
                if options != previous_options:
                    self.run_selector.clear()
                    for name, identity in options:
                        self.run_selector.addItem(name, identity)
                self.run_selector.setCurrentIndex(self.run_selector.findData(selected))
            self.queue_table.verticalScrollBar().setValue(scroll)
            self._filter_runs()
            active = sum(str(r.get("state", "")).upper() in ACTIVE_STATES for r in self._runs)
            self.queue_label.setText(f"{len(self._runs)}个任务 · {active}个活动任务" if self._runs else "暂无任务")
            self._update_enabled()
            if selected:
                self._load_run()
        self._async("刷新任务", lambda: self.service.list_runs(project_id), done, quiet=True, busy=False)

    @staticmethod
    def _format_time(value):
        text = str(value or "")
        try:
            from datetime import datetime
            return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone().strftime("%m-%d %H:%M:%S")
        except ValueError:
            return text[:19].replace("T", " ")

    def _select_monitored_run(self):
        identity = self.run_selector.currentData()
        if identity:
            for row in range(self.queue_table.rowCount()):
                if self.queue_table.item(row, 0).data(Qt.ItemDataRole.UserRole) == identity:
                    self.queue_table.selectRow(row)
                    break

    def _run_selected(self):
        rows = self.queue_table.selectionModel().selectedRows()
        if rows:
            self._selected_run = self.queue_table.item(rows[0].row(), 0).data(Qt.ItemDataRole.UserRole)
            with QSignalBlocker(self.run_selector):
                self.run_selector.setCurrentIndex(self.run_selector.findData(self._selected_run))
            selected = next((r for r in self._runs if r.get("id") == self._selected_run), None)
            if selected:
                self.monitor.bind(selected, self._structures.get(selected.get("structure_id")))
                self._sync_inspector_state(selected)
            self._load_run()
            self._refresh_monitor()
        self._update_enabled()

    def _load_run(self):
        run_id = self._selected_run
        if not run_id or self._detail_pending:
            return
        self._detail_pending = True
        cursor = getattr(self, '_event_cursor', 0) if getattr(self, '_event_run_id', None) == run_id else 0
        event_epoch = getattr(self, '_event_epoch', 0)
        def read():
            run = self.service.get_run(run_id)
            events = self.service.events(run_id, after=cursor)
            return run, events
        def done(value):
            self._detail_pending = False
            if run_id != self._selected_run or event_epoch != getattr(self, '_event_epoch', 0):
                QTimer.singleShot(0, self._load_run)
                return
            run, events = value
            self.monitor.bind(run, self._structures.get(run.get("structure_id")))
            self._sync_inspector_state(run)
            state = str(run.get("state", "UNKNOWN")).upper()
            reason = run.get("message") or run.get("block_reason") or run.get("reason") or ""
            restored = bool((run.get("extra") or {}).get("restored_history"))
            self.run_summary.setText(f"{str(run.get('engine', '')).upper()} · {'恢复历史 · 只读' if restored else STATES.get(state, state)}  |  {reason}" + ("\n此记录来自项目备份，不会自动续算。需要计算时请核对结构与参数后新建提交。" if restored else ""))
            self.run_summary.setToolTip(f"任务ID：{run_id}\n工作流：{run.get('workflow_uuid') or '未分配'}")
            log = run.get("log") or run.get("stdout_tail") or run.get("stdout") or ""
            if self.monitor.latest.get("run_id") == run_id and self.monitor.latest.get("log"):
                log = self.monitor.latest["log"]
            if isinstance(log, (list, tuple)):
                log = "\n".join(str(x) for x in log)
            if not log and state == "BLOCKED":
                log = "计算未启动。\n\n" + str(reason)
            from matwork.ui.monitor import replace_text
            replace_text(self.log_text, str(log))
            replace_text(self.run_json, json.dumps(run, ensure_ascii=False, indent=2, default=str))
            events = events.get("events", []) if isinstance(events, dict) else events
            incoming = list(events or [])
            if getattr(self, '_event_run_id', None) != run_id:
                self._event_run_id, self._event_cursor, self._event_rows = run_id, 0, []
            if incoming and all(isinstance(e.get('id'), int) and e['id'] > 0 for e in incoming):
                known = {row['id'] for row in self._event_rows if isinstance(row.get('id'), int)}
                self._event_rows.extend(event for event in incoming if event['id'] not in known)
                self._event_cursor = max(self._event_cursor, *(event['id'] for event in incoming))
                self._event_rows = self._event_rows[-5000:]
            elif incoming:
                # Compatibility with imported event records that have no cursor IDs.
                self._event_cursor, self._event_rows = 0, incoming[-5000:]
            events = self._event_rows
            event_scroll = self.events_table.verticalScrollBar().value()
            self.events_table.setToolTip('最近5000条任务事件；完整原始输出可在文件与日志中查看。')
            self.events_table.setRowCount(len(events or []))
            for row, event in enumerate(events or []):
                values = [self._format_time(event.get("created_at") or event.get("time") or event.get("timestamp")), str(event.get("type") or event.get("state") or event.get("kind") or "事件"), str(event.get("message") or event.get("details") or event.get("data") or "")]
                for col, text in enumerate(values):
                    item = self.events_table.item(row, col)
                    if item is None:
                        self.events_table.setItem(row, col, QTableWidgetItem(text))
                    elif item.text() != text:
                        item.setText(text)
            self.events_table.verticalScrollBar().setValue(event_scroll)
            result = run.get("result") or run.get("parsed_result")
            if isinstance(result, str):
                try:
                    result = json.loads(result)
                except ValueError:
                    result = None
            context = {
                "run_id": run_id, "project_id": run.get("project_id") or self._project_id,
                "structure_id": run.get("structure_id"),
            }
            signature = json.dumps([result, context], sort_keys=True, default=str)
            if signature != getattr(self, '_displayed_result_signature', None):
                self.results_plot.set_result(result or {}, context=context)
                self._displayed_result_signature = signature
        self._async("读取任务详情", read, done, quiet=True, busy=False)

    def _refresh_monitor(self):
        if self._closing or not self._selected_run or self._monitor_pending:
            return
        if not hasattr(self.service, "monitor"):
            self.monitor.disconnected("后台版本尚未支持实时监控")
            return
        run_id = self._selected_run
        self._monitor_pending = True
        def read():
            try:
                return self.service.monitor(run_id), None
            except Exception as error:
                return None, str(error)
        def done(value):
            self._monitor_pending = False
            if run_id != self._selected_run:
                self._refresh_monitor()
                return
            snapshot, error = value
            if error:
                self.monitor.disconnected(error)
                return
            self.monitor.update_snapshot(snapshot)
            if snapshot.get("log"):
                from matwork.ui.monitor import replace_text
                replace_text(self.log_text, snapshot["log"])
        self._async("实时监控", read, done, quiet=True, busy=False)

    def cancel_run(self):
        if not self._selected_run:
            QMessageBox.information(self, "选择任务", "请先在任务队列中选择需要取消的任务。")
            return
        run_id = self._selected_run
        self._async("取消计算", lambda: self.service.cancel(run_id), lambda _: (self.refresh_runs(), self._load_run()))

    def import_result(self):
        if not self._require_structure():
            return
        filename, _ = QFileDialog.getOpenFileName(self, "导入真实计算输出", "", "计算输出 (*.out *.log *.txt);;所有文件 (*)")
        if not filename:
            return
        engine, accepted = QInputDialog.getItem(self, "选择输出引擎", "文件来源", ["Quantum ESPRESSO", "LAMMPS"], self.engine_combo.currentIndex(), False)
        if not accepted:
            return
        project_id, structure_id = self._project_id, self._structure.id
        code = "qe" if engine.startswith("Quantum") else "lammps"
        def done(result):
            if project_id != self._project_id:
                self.statusBar().showMessage("结果已导入原项目，可返回该项目查看。", 7000)
                return
            self._selected_run = result.get("id")
            self.results_plot.set_result(result, context={
                "run_id": result.get("id"), "project_id": project_id,
                "structure_id": structure_id, "source_id": Path(filename).name,
            })
            self.refresh_runs()
            self.show_bottom("结果分析")
            if self._selected_run:
                self._load_run()
        self._async("解析已有计算输出", lambda: self.service.import_result(project_id, structure_id, code, filename), done)

    def open_scientific_plot(self):
        self.show_bottom("结果分析")
        self.results_plot.open_publication_plot()

    def check_environment(self):
        self.environment_badge.setText("检查环境…")
        self._async("检查运行环境", self.service.health, self._show_health, quiet=True, busy=False)

    def _show_health(self, report):
        self._health = as_dict(report)
        self.health_tree.clear()
        labels = {"platform": "操作系统", "wsl": "Linux计算环境", "wsl2": "WSL2", "available": "可用", "ready": "就绪", "qe": "Quantum ESPRESSO", "lammps": "LAMMPS", "engines": "计算引擎", "data_dir": "用户数据目录", "root": "数据目录", "memory": "内存", "version": "版本", "error": "问题", "message": "说明", "path": "路径", "python": "Python运行环境", "configuration": "运行配置", "config": "运行配置"}
        def add(parent, key, value):
            if isinstance(value, dict):
                summary = "可用" if value.get("available") is True or value.get("ready") is True else "未就绪" if value.get("available") is False or value.get("ready") is False else ""
                item = QTreeWidgetItem([labels.get(key, str(key)), summary])
                parent.addChild(item) if isinstance(parent, QTreeWidgetItem) else parent.addTopLevelItem(item)
                for child_key, child_value in value.items():
                    add(item, child_key, child_value)
            else:
                text = "是" if value is True else "否" if value is False else json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple)) else str(value if value is not None else "—")
                item = QTreeWidgetItem([labels.get(key, str(key)), text])
                item.setToolTip(1, text)
                parent.addChild(item) if isinstance(parent, QTreeWidgetItem) else parent.addTopLevelItem(item)
        for key, value in self._health.items():
            add(self.health_tree, key, value)
        self.health_tree.expandToDepth(1)
        engines = self._health.get("engines", {})
        available = [name for name, value in engines.items() if isinstance(value, dict) and (value.get("available") or value.get("ready"))] if isinstance(engines, dict) else []
        ready = bool(self._health.get("ready") or available)
        self.environment_badge.setText("运行环境可用" if ready else "查看运行环境")
        self.health_label.setText("环境检查已完成。展开组件查看检查结果。" if ready else "环境检查已完成；运行前请确认引擎与资产可用。建模和结果导入可继续使用。")

    def start_installation(self):
        method = getattr(self.service, "install_runtime", None)
        if not callable(method) or self._install_start_pending or self._installation.get("state") == "running":
            self.show_installation_progress()
            return
        self.show_installation_progress()
        self._install_generation += 1
        self._install_start_pending = True
        self.install_button.setEnabled(False)
        self.installation_summary.setText("正在启动环境安装器…")
        def started(value):
            self._install_start_pending = False
            self._installation.update(as_dict(value))
            self._apply_installation_status({"state": "running", "message": "安装器已启动，正在准备组件；请查看实时日志。"})
            self.refresh_installation_status()
        self._async("启动计算环境安装", method, started)

    def refresh_installation_status(self):
        method = getattr(self.service, "installation_status", None)
        if not callable(method):
            self.install_button.setEnabled(False)
            return
        if self._install_poll_pending or self._closing:
            return
        self._install_poll_pending = True
        generation = self._install_generation
        def done(value):
            self._install_poll_pending = False
            if generation == self._install_generation:
                self._apply_installation_status(value)
        self._async("读取环境安装进度", method, done, quiet=True, busy=False)

    def _apply_installation_status(self, value):
        value = as_dict(value)
        previous_state = self._installation.get("state")
        self._installation.update(value)
        state = self._installation.get("state", "idle")
        labels = {"idle": "尚未开始安装", "running": "环境安装进行中", "succeeded": "环境安装已结束", "reboot_required": "需要重启电脑后继续", "failed": "环境安装未完成"}
        summary = labels.get(state, str(state)) + (" · " + str(value["message"]) if value.get("message") else "")
        self.installation_summary.setText(summary)
        self.install_button.setEnabled(state != "running" and not self._install_start_pending)
        if state == "running":
            self.install_timer.start()
        else:
            self.install_timer.stop()
        if self._install_dialog:
            self.install_status_label.setText(summary)
            self.install_progress.setVisible(state == "running")
            text = str(self._installation.get("log_tail") or "安装日志将在安装器写入后显示。")
            if self.install_log.toPlainText() != text:
                self.install_log.setPlainText(text)
                self.install_log.verticalScrollBar().setValue(self.install_log.verticalScrollBar().maximum())
        if state == "succeeded" and previous_state != state:
            self.check_environment()

    def show_installation_progress(self):
        if self._install_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("计算环境安装与修复")
            dialog.resize(980, 650)
            dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
            layout = QVBoxLayout(dialog)
            heading = QLabel("计算环境安装")
            heading.setProperty("role", "heading")
            layout.addWidget(heading)
            description = QLabel("点击“安装 / 修复计算环境”将下载Ubuntu与计算依赖，需要网络连接。系统可能要求管理员操作或重启；安装器不会自动重启电脑。关闭这个日志窗口不会停止安装。")
            description.setWordWrap(True)
            description.setProperty("role", "muted")
            layout.addWidget(description)
            self.install_status_label = QLabel(self.installation_summary.text())
            self.install_status_label.setWordWrap(True)
            layout.addWidget(self.install_status_label)
            self.install_progress = QProgressBar()
            self.install_progress.setRange(0, 0)
            self.install_progress.setVisible(self._installation.get("state") == "running")
            layout.addWidget(self.install_progress)
            self.install_log = QPlainTextEdit()
            self.install_log.setReadOnly(True)
            self.install_log.setProperty("code", True)
            self.install_log.setPlainText(str(self._installation.get("log_tail") or "安装日志将在安装器写入后显示。"))
            self.install_log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            layout.addWidget(self.install_log, 1)
            controls = QHBoxLayout()
            open_log = QPushButton("打开完整日志")
            open_log.clicked.connect(self.open_installation_log)
            controls.addWidget(open_log)
            refresh = QPushButton("刷新进度")
            refresh.clicked.connect(self.refresh_installation_status)
            controls.addWidget(refresh)
            controls.addStretch()
            close = QPushButton("关闭窗口")
            close.clicked.connect(dialog.hide)
            controls.addWidget(close)
            layout.addLayout(controls)
            self._install_dialog = dialog
        self._install_dialog.show()
        self._install_dialog.raise_()
        self.refresh_installation_status()

    def open_installation_log(self):
        path = self._installation.get("log_path")
        if path and Path(path).is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))
        else:
            QMessageBox.information(self, "安装日志", "完整日志将在安装器启动并写入后建立。")

    def choose_pseudo_dir(self):
        directory = QFileDialog.getExistingDirectory(self, "选择赝势目录", self.qe_pseudo_dir.text())
        if directory:
            self.qe_pseudo_dir.setText(directory)

    def open_library(self, mode=None):
        from matwork.ui.library import AssetLibraryDialog
        mode = mode or self.engine_combo.currentData()
        dialog = AssetLibraryDialog(self.service, self._structure, self.qe_functional.text(), self, mode=mode)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if mode == 'lammps':
                self.md_potential.setText(dialog.applied_mapping['potential'])
            else:
                mappings = {}
                for line in self.qe_pseudos.toPlainText().splitlines():
                    if '=' in line:
                        label, reference = line.split('=', 1)
                        mappings[label.strip()] = reference.strip()
                mappings.update(dialog.applied_mapping)
                self.qe_pseudos.setPlainText('\n'.join(f'{label}={reference}' for label, reference in mappings.items()))
                self.qe_functional.setText(dialog.applied_functional)
            self._autosave_parameters()
        self.refresh_assets()

    def choose_pseudopotential(self):
        filename, _ = QFileDialog.getOpenFileName(self, "选择实际UPF赝势", "", "UPF赝势 (*.UPF *.upf);;所有文件 (*)")
        if filename:
            self._map_pseudo(filename)

    def _map_pseudo(self, filename):
        symbols = sorted({site.symbol for site in self._structure.sites}) if self._structure else ["Si"]
        element, accepted = QInputDialog.getItem(self, "赝势元素映射", "为哪个元素使用此文件？", symbols, 0, True)
        if not accepted or not element.strip():
            return
        path = Path(filename)
        current_dir = self.qe_pseudo_dir.text().strip()
        current = self.qe_pseudos.toPlainText().strip()
        # Full paths allow multiple user-selected files to live in different folders.
        mapped = str(path.resolve())
        lines = [line for line in current.splitlines() if line.split("=", 1)[0].strip() != element.strip()]
        lines.append(f"{element.strip()}={mapped}")
        self.qe_pseudos.setPlainText("\n".join(lines))
        if not current or current_dir == "./pseudo":
            self.qe_pseudo_dir.setText(str(path.parent.resolve()))

    def choose_potential(self):
        filename, _ = QFileDialog.getOpenFileName(self, "选择Si SW势文件", "", "SW势 (*.sw);;所有文件 (*)")
        if filename:
            self.md_potential.setText(filename)

    def refresh_assets(self):
        self._async("读取资产", self.service.list_assets, self._show_assets, quiet=True, busy=False)

    def _show_assets(self, records):
        self._asset_records = list(records)
        self.asset_table.setRowCount(len(self._asset_records))
        labels = {"pseudopotential": "赝势", "potential": "经典势", "model": "模型权重"}
        for row, record in enumerate(self._asset_records):
            path = record.get("path") or record.get("source_path") or ""
            values = [record.get("name") or Path(path).name, labels.get(record.get("kind"), record.get("kind", "文件")), str(record.get("sha256", ""))[:16] + "…", str(path)]
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(record.get("sha256")) if col == 2 else str(value))
                self.asset_table.setItem(row, col, item)

    def register_asset(self):
        filename, _ = QFileDialog.getOpenFileName(self, "登记本地计算资产", "", "计算资产 (*.UPF *.upf *.sw *.pt *.model *.pth *.txt);;所有文件 (*)")
        if not filename:
            return
        dialog = _FormDialog("登记计算资产", self, "登记文件副本、完整SHA-256与来源许可，便于计算重现。适用范围仍需按科研目标核查。")
        kind_field = QComboBox()
        for label, kind in (("赝势", "pseudopotential"), ("经典势", "potential"), ("模型权重", "model")):
            kind_field.addItem(label, kind)
        kind_field.setCurrentIndex(0 if Path(filename).suffix.lower() == ".upf" else 1)
        name = QLineEdit(Path(filename).name)
        license_text = QPlainTextEdit()
        license_text.setPlaceholderText("填写许可证名称、来源URL或许可说明；未确认时请明确标记待核实。")
        license_text.setMaximumHeight(100)
        dialog.form.addRow("文件", QLabel(Path(filename).name))
        dialog.form.addRow("类型", kind_field)
        dialog.form.addRow("显示名称", name)
        dialog.form.addRow("来源与许可", license_text)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        kind, asset_name, license_note = kind_field.currentData(), name.text().strip(), license_text.toPlainText().strip()
        self._async("登记并校验文件", lambda: self.service.register_asset(filename, kind=kind, name=asset_name, license_text=license_note), lambda _: self.refresh_assets())

    def use_asset(self, item, column):
        row = item.row()
        if row >= len(self._asset_records):
            return
        record = self._asset_records[row]
        path = record.get("path") or record.get("source_path")
        if not path:
            return
        if record.get("kind") == "pseudopotential":
            self._map_pseudo(path)
            self.parameter_tabs.setCurrentIndex(0)
        elif record.get("kind") == "potential":
            self.md_potential.setText(str(path))
            self.parameter_tabs.setCurrentIndex(1)
        else:
            QMessageBox.information(self, "模型资产", "此文件已登记。当前首版尚未开放机器学习势计算，不能将未验收模型用于当前计算。")

    def plan_calculation(self):
        if self._ai_pending:
            return
        if not self._require_structure():
            return
        question = self.ai_question.text().strip()
        if not question:
            self.ai_question.setFocus()
            return
        structure = self._structure
        if self.ai_mode.currentData() == "connection":
            from matwork.ui.workflows import active_client
            try:
                client = active_client(self)
            except Exception as exc:
                self.ai_output.setPlainText(str(exc))
                return
            self._run_ai_action("调用已配置模型生成方案", lambda event: client.plan(question, structure, cancel_event=event))
        elif self.ai_mode.currentData() == "ollama":
            from matwork.ai.provider import plan_with_model
            settings = self._validated_ai_settings()
            if settings is None:
                return
            self._run_ai_action("调用本机模型生成方案", lambda event: plan_with_model(question, structure, settings))
        else:
            from matwork.ai.planner import plan
            self._run_ai_action("生成规则方案", lambda event: plan(question, structure))

    def diagnose_log(self):
        if self._ai_pending:
            return
        text = self.log_text.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "先选择日志", "请先选择一个计算任务，或导入真实的QE/LAMMPS输出。")
            return
        engine = self.engine_combo.currentData()
        selected = next((r for r in self._runs if r.get("id") == self._selected_run), None)
        if selected:
            engine = selected.get("engine", engine)
        if self.ai_mode.currentData() == "connection":
            from matwork.ui.workflows import active_client
            try:
                client = active_client(self)
            except Exception as exc:
                self.ai_output.setPlainText(str(exc))
                return
            self._run_ai_action("调用已配置模型诊断日志", lambda event: client.diagnose(engine, text, cancel_event=event))
        elif self.ai_mode.currentData() == "ollama":
            from matwork.ai.provider import diagnose_with_model
            settings = self._validated_ai_settings()
            if settings is None:
                return
            self._run_ai_action("调用本机模型诊断日志", lambda event: diagnose_with_model(engine, text, settings))
        else:
            from matwork.ai.planner import diagnose
            self._run_ai_action("诊断真实日志", lambda event: diagnose(engine, text))

    def _ai_mode_changed(self, *_):
        # Cached workflows hold immutable provider permissions. A connection
        # change must not reuse that old client; scoped text drafts stay saved.
        self._ai_connection_revision = getattr(self, '_ai_connection_revision', 0) + 1
        host = getattr(self, 'assistant_host', None)
        if host and getattr(host.current_workflow, '_uses_ai_connection', False):
            host.close_current()
        self._refresh_ai_status()

    def _refresh_ai_status(self):
        mode = self.ai_mode.currentData()
        self.settings.setValue("ai/mode", mode)
        if mode == "connection":
            from matwork.ai.connections import ProfileStore
            try:
                document = ProfileStore(self._data_directory() / "ai-connections.json").load()
                profile = next((p for p in document.profiles if p.id == document.active_profile_id), None)
                text = (f"{profile.name} · {profile.model or '待选择模型'} · " +
                        ("外部联网已允许" if profile.external_network_enabled else "外部联网关闭") if profile else "尚未配置连接")
            except Exception as exc:
                text = str(exc)
            self.ai_connection_status.setText(text)
        else:
            self.ai_connection_status.setText("科研规则 · 未调用大语言模型" if mode == "rules" else "待调用 · " + (self._ai_config.get("model") or "请配置并探测已安装模型"))

    def _validated_ai_settings(self):
        from matwork.ai.provider import AISettings
        try:
            settings = AISettings.model_validate(self._ai_config)
            if not settings.model:
                raise ValueError("尚未选择模型，请打开“本地AI设置”，连接探测后选择已安装模型。")
            return settings
        except ValueError as exc:
            self.ai_output.setPlainText(str(exc))
            self.show_bottom("科研助手")
            return None

    def _run_ai_action(self, title, function):
        import threading
        self._ai_generation += 1
        generation = self._ai_generation
        self._ai_cancel_event = threading.Event()
        cancel_event = self._ai_cancel_event
        self._ai_pending = True
        self._ai_previous_output = self.ai_output.toPlainText()
        self.ai_mode.setEnabled(False)
        self.ai_plan_button.setEnabled(False)
        self.ai_diagnose_button.setEnabled(False)
        self.ai_cancel_button.show()
        self.ai_connection_status.setText(title + "…")
        self.show_bottom("科研助手")
        def done(value):
            if generation != self._ai_generation:
                return
            self._ai_pending = False
            self.ai_mode.setEnabled(True)
            self.ai_plan_button.setEnabled(True)
            self.ai_diagnose_button.setEnabled(True)
            self.ai_cancel_button.hide()
            if value.get("_error"):
                self._refresh_ai_status()
                self.ai_output.setPlainText("本次请求未完成，没有自动切换为规则结果。输入与上次结果已保留。\n" + value["_error"] + "\n\n" + self._ai_previous_output)
                self._show_error(title, value["_error"])
                self.statusBar().showMessage(title + "未完成；输入和已有结果已保留。", 8000)
                return
            result = value["result"]
            self.ai_output.setPlainText(self._render_assistant_result(result))
            self._refresh_ai_status()
            if result.get("model"):
                self.ai_connection_status.setText("已实际调用 · " + str(result["model"]))
            self.statusBar().showMessage("建议已生成，等待审阅。", 6000)
        def work():
            try:
                if cancel_event.is_set():
                    return {"_error": "请求已取消"}
                return {"result": function(cancel_event)}
            except Exception as error:
                return {"_error": str(error)}
        self._async(title, work, done, busy=False)

    def cancel_ai_action(self):
        if self._ai_cancel_event is not None:
            self._ai_cancel_event.set()
        self._ai_generation += 1
        self._ai_pending = False
        self.ai_mode.setEnabled(True)
        self.ai_plan_button.setEnabled(True)
        self.ai_diagnose_button.setEnabled(True)
        self.ai_cancel_button.hide()
        self._refresh_ai_status()

    @staticmethod
    def _render_assistant_result(value):
        if value.get("mode") != "ollama" or "suggestions" not in value:
            return MainWindow._humanize(value)
        lines = ["本机模型待审阅诊断 · " + str(value.get("model", "")), str(value.get("summary", ""))]
        excerpt = value.get("log_excerpt", {})
        included = excerpt.get("included_line_numbers", [])
        lines.append(f"日志范围：原文共{excerpt.get('total_lines', 0)}行；本次包含{len(included)}行，省略{excerpt.get('omitted_lines', 0)}行。" + (f"原文行号{included[0]}—{included[-1]}。" if included else ""))
        for index, suggestion in enumerate(value.get("suggestions", []), 1):
            lines.append(f"\n{index}. {suggestion.get('message', '')}\n原文证据：")
            for number, text in zip(suggestion.get("evidence_line_numbers", []), suggestion.get("evidence", [])):
                lines.append(f"[原文第{number}行] {text}")
        lines.extend(["\n注意事项：", *[str(item) for item in value.get("cautions", [])], "\n" + str(value.get("disclaimer", ""))])
        return "\n".join(lines)

    def configure_ai(self):
        from matwork.ui.ai_settings import AIConnectionsDialog
        try:
            dialog = AIConnectionsDialog(self._data_directory(), self)
            def saved():
                self.ai_mode.setCurrentIndex(self.ai_mode.findData("connection"))
                self._ai_mode_changed()
            dialog.settingsSaved.connect(saved)
            dialog.exec()
        except Exception as error:
            self._show_error("AI与连接", str(error))




    def measure_atoms(self):
        if not self._require_structure():
            return
        from matwork.science.modeling import measure_selection
        indices = [i for i, site in enumerate(self._structure.sites) if site.atom_id in self.viewer.selected_ids]
        try:
            result = measure_selection(self._structure, indices)
            names = {"distance": "距离", "angle": "夹角", "dihedral": "二面角"}
            value = f"{names[result['quantity']]} {result['value']:.5f}{result['unit']}"
            self.selection_label.setText(value + "\n原子序号：" + " → ".join(str(i + 1) for i in indices))
            self.selection_label.setToolTip("按原子序号升序测量，周期方向采用最小镜像")
            self.statusBar().showMessage(value, 10000)
        except ValueError as error:
            self.statusBar().showMessage(str(error), 8000)

    def research_parameters(self):
        self._parameter_advice(False)

    def convergence_advice(self):
        self._parameter_advice(True)


    def _apply_qe_settings(self, settings):
        self.qe_ecut.setValue(settings.ecutwfc_ry)
        self.qe_rho.setValue(settings.ecutrho_ry)
        self.qe_mixing.setValue(settings.mixing_beta)
        self.qe_maxstep.setValue(settings.electron_maxstep)
        for field, value in zip(self.k_spins, settings.kpoints):
            field.setValue(value)
        self._autosave_parameters()
        self.statusBar().showMessage("已应用选中的参数建议。请预览输入后提交实际计算。", 8000)


    def _autosave_parameters(self):
        self._save_project_parameters()
        self.settings.sync()

    def _filter_structures(self):
        query = self.structure_search.text().strip().casefold()
        matches = 0
        def visit(item):
            nonlocal matches
            child_visible = False
            for index in range(item.childCount()):
                child_visible = visit(item.child(index)) or child_visible
            data = item.data(0, Qt.ItemDataRole.UserRole)
            structure = self._structures.get(data[1]) if data else None
            direct = bool(structure and (not query or query in structure.name.casefold() or
                          query in " ".join(sorted({s.symbol for s in structure.sites})).casefold()))
            matches += int(direct)
            visible = direct or child_visible
            item.setHidden(not visible)
            return visible
        for index in range(self.structure_tree.topLevelItemCount()):
            visit(self.structure_tree.topLevelItem(index))
        self.project_caption.setText(f"当前项目：找到{matches}/{len(self._structures)}个结构" if query else "修改自动保存 · 保留结构版本")
        self.empty_projects.setText("没有匹配结构\n请更换关键词或清除搜索。" if query else "还没有结构\n导入结构或一句话搭建。")
        self.empty_projects.setVisible(matches == 0)

    def _filter_runs(self, *_):
        if not hasattr(self, "queue_table"):
            return
        query = self.run_search.text().strip().casefold()
        category = self.run_filter.currentData()
        for row, run in enumerate(self._runs):
            if row >= self.queue_table.rowCount():
                break
            state = run.get("state", "UNKNOWN")
            category_match = (category == "all" or category == "active" and state in ACTIVE_STATES or
                              category == "done" and state in {"SUCCEEDED", "IMPORTED", "FINISHED"} or
                              category == "attention" and state in {"FAILED", "BLOCKED", "UNKNOWN", "CANCELLED"})
            text = " ".join(self.queue_table.item(row, c).text() for c in range(self.queue_table.columnCount()) if self.queue_table.item(row, c))
            self.queue_table.setRowHidden(row, not category_match or query not in text.casefold())

    def apply_appearance(self, appearance, *, persist=False):
        from matwork.ui.appearance import AppearanceSettings, save_appearance
        from matwork.ui.style import apply_theme
        preferences = AppearanceSettings.model_validate(appearance)
        if persist:
            save_appearance(self._data_directory(), preferences)
        self.appearance = preferences
        tokens = apply_theme(QApplication.instance(), preferences)
        self.workspace.set_appearance(preferences.viewer)
        self.monitor.viewer.set_appearance(preferences.viewer)
        self.monitor.tokens = tokens
        self.monitor.draw()
        self.results_plot.set_theme(tokens)

    def _viewer_appearance_changed(self, values):
        try:
            from matwork.ui.appearance import save_appearance
            self.appearance = self.appearance.updated(viewer=values)
            self.workspace.appearance = self.appearance.viewer
            save_appearance(self._data_directory(), self.appearance)
        except Exception as error:
            self.statusBar().showMessage("显示设置未能保存：" + str(error), 10000)

    def _recover_window_bounds(self):
        screens = QApplication.screens()
        if not any(screen.availableGeometry().intersects(self.frameGeometry()) for screen in screens):
            screen = QApplication.primaryScreen()
            if screen:
                self.move(screen.availableGeometry().topLeft())

    def open_settings(self):
        from matwork.ui.settings import SettingsDialog
        SettingsDialog(self).exec()

    def configure_legacy_ai(self):
        from matwork.ai.provider import AISettings, list_models
        dialog = _FormDialog("本地AI设置", self, "使用您已安装的Ollama服务和模型；本软件不下载权重。请设置OLLAMA_NO_CLOUD=1并重启Ollama。客户端只允许回环地址并拒绝已标记远程模型，服务端其他转发行为仍取决于其配置。")
        address = QLineEdit(self._ai_config.get("base_url", "http://127.0.0.1:11434"))
        models = QComboBox()
        models.setEditable(True)
        if self._ai_config.get("model"):
            models.addItem(self._ai_config["model"])
        models.setMinimumContentsLength(16)
        timeout = self._spin(int(self._ai_config.get("timeout_seconds", 90)), 1, 120)
        dialog.form.addRow("服务地址", address)
        dialog.form.addRow("模型", models)
        dialog.form.addRow("超时（秒）", timeout)
        probe = QPushButton("连接与模型探测")
        status = QLabel("配置尚未探测；未安装模型时不会产生AI回复。")
        status.setWordWrap(True)
        status.setProperty("role", "muted")
        dialog.form.addRow(probe)
        dialog.form.addRow(status)
        def explore():
            try:
                settings = AISettings(base_url=address.text().strip(), timeout_seconds=min(10, timeout.value()))
            except ValueError as exc:
                status.setText(str(exc))
                return
            probe.setEnabled(False)
            status.setText("正在连接回环服务并读取实际模型目录…")
            def loaded(records):
                old = models.currentText()
                models.clear()
                for record in records:
                    name = str(record.get("name") or record.get("model") or "")
                    if name:
                        models.addItem(name)
                        models.setItemData(models.count() - 1, json.dumps(record, ensure_ascii=False, indent=2), Qt.ItemDataRole.ToolTipRole)
                if old and models.findText(old) >= 0:
                    models.setCurrentText(old)
                probe.setEnabled(True)
                status.setText(f"已连接，读取到{models.count()}个模型目录条目。调用前还会核查本地模型信息。" if models.count() else "已连接，但没有可用的本地模型目录条目；请自行安装模型后重新探测。")
            def lookup():
                try:
                    return {"records": list_models(settings), "error": ""}
                except Exception as exc:
                    return {"records": [], "error": str(exc)}
            def completed(value):
                if value["error"]:
                    probe.setEnabled(True)
                    status.setText("连接或模型探测失败：" + value["error"])
                else:
                    loaded(value["records"])
            self._async("探测本机模型目录", lookup, completed, quiet=True)
        probe.clicked.connect(explore)
        while dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                settings = AISettings(base_url=address.text().strip(), model=models.currentText().strip(), timeout_seconds=timeout.value())
            except ValueError as exc:
                QMessageBox.information(self, "AI设置无效", str(exc))
                continue
            self._ai_config = settings.model_dump()
            self.settings.setValue("ai/config", json.dumps(self._ai_config, ensure_ascii=False))
            self.settings.sync()
            self._ai_mode_changed()
            break

    @staticmethod
    def _humanize(value, depth=0):
        labels = {"summary": "方案摘要", "steps": "计算步骤", "warnings": "注意事项", "checks": "校验清单", "recommendations": "建议", "reason": "依据", "engine": "计算引擎", "title": "标题", "diagnosis": "诊断", "actions": "处理建议", "missing": "待补充条件", "limitations": "适用边界", "mode": "模式", "message": "说明", "evidence": "原文日志证据", "evidence_line_numbers": "原文行号", "requires_review": "需要审阅", "suggestions": "待审阅建议", "cautions": "注意事项", "log_excerpt": "日志选取与省略范围", "disclaimer": "调用范围与限制", "model": "实际模型", "requested_model": "请求模型", "automatic_execution": "自动执行", "protected_fields": "受保护物理与精度字段", "patch": "参数改写", "requires_confirmation": "需要检查"}
        if isinstance(value, dict):
            lines = []
            for key, child in value.items():
                if isinstance(child, (dict, list)):
                    lines.extend([labels.get(key, key) + "：", MainWindow._humanize(child, depth + 1)])
                else:
                    lines.append(f"{labels.get(key, key)}：{child}")
            return "\n\n".join(lines)
        if isinstance(value, list):
            return "\n".join(f"{i + 1}. {MainWindow._humanize(item, depth + 1)}" for i, item in enumerate(value))
        return str(value)

    def _data_directory(self):
        for key in ("data_dir", "data_root", "root"):
            value = self._health.get(key)
            if isinstance(value, str) and value:
                return Path(value)
        value = getattr(self.service, "data_dir", None)
        if isinstance(value, (str, Path)):
            return Path(value)
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "MatWorkbench"

    def open_runtime_settings(self):
        """Only public API settings are edited; runtime changes are explicit."""
        def loaded(current):
            current = as_dict(current)
            runtime = current.get("runtime", current)
            dialog = _FormDialog("应用与计算环境设置", self, "Windows桌面通过WSL2中的AiiDA运行实际计算。安装向导配置完成后，可在此调整组件位置；修改不会改变已提交任务的输入。")
            distribution = QLineEdit(str(runtime.get("distribution", "Ubuntu-24.04")))
            linux_user = QLineEdit(str(runtime.get("linux_user", "matwork")))
            linux_python = QLineEdit(str(runtime.get("linux_python", "/opt/matwork/venv/bin/python")))
            profile = QLineEdit(str(runtime.get("profile", "matwork")))
            directory = QLabel(str(self._data_directory()))
            directory.setWordWrap(True)
            directory.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            dialog.form.addRow("WSL发行版", distribution)
            dialog.form.addRow("Linux执行用户", linux_user)
            dialog.form.addRow("计算Python路径", linux_python)
            dialog.form.addRow("AiiDA配置名称", profile)
            dialog.form.addRow("用户数据目录", directory)
            notice = QLabel("数据目录由启动配置决定。卸载程序时应保留科研数据；修改数据位置前先导出项目并停止活动计算。")
            notice.setProperty("role", "muted")
            notice.setWordWrap(True)
            dialog.layout.insertWidget(dialog.layout.count() - 1, notice)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                settings = {"distribution": distribution.text().strip(), "linux_user": linux_user.text().strip(), "linux_python": linux_python.text().strip(), "profile": profile.text().strip()}
                if not all(settings.values()):
                    QMessageBox.information(self, "设置不完整", "发行版、执行用户、Python路径和配置名称均不能为空。")
                    return
                self._async("保存计算设置", lambda: self.service.set_settings(settings), lambda _: self.check_environment())
        self._async("读取应用设置", self.service.get_settings, loaded)

    def open_data_directory(self):
        path = self._data_directory()
        if path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))
        else:
            QMessageBox.information(self, "用户数据目录", f"数据目录将在服务创建项目后建立：\n{path}")

    def save_workspace(self):
        if self._project_id:
            self.settings.setValue(f'structure_prompt/{self._project_id}', self.project_start.prompt.text())
        self._save_project_parameters()
        self._save_documents()
        self.settings.setValue("window_geometry", self.saveGeometry())
        self._save_workbench_layout()
        self.settings.setValue("last_project", self._project_id or "")
        self.settings.sync()
        self.statusBar().showMessage("工作区已保存。项目与结构修改已自动持久化。", 6000)

    def _save_documents(self):
        if self._project_id:
            from PySide6.QtWidgets import QMdiArea
            self.settings.setValue(f"documents/{self._project_id}", json.dumps({
                "ids": [viewer.structure.id for viewer in self.workspace.viewers() if viewer.structure],
                "mode": "tile" if self.workspace.area.viewMode() == QMdiArea.ViewMode.SubWindowView else "tabs"}))

    def export_project(self):
        if not self._require_project():
            return
        name = self.project_combo.currentText()
        filename, _ = QFileDialog.getSaveFileName(self, "导出可追溯项目包", f"{name}.zip", "项目压缩包 (*.zip)")
        if filename:
            project_id = self._project_id
            self._async("导出项目包", lambda: self.service.export_project(project_id, filename), lambda _: QMessageBox.information(self, "项目已导出", f"项目包保存到：\n{filename}"))

    def restore_project(self, filename=None):
        if filename is None:
            filename, _ = QFileDialog.getOpenFileName(self, "从备份恢复为新项目", "", "MatWorkbench项目备份 (*.zip)")
        if not filename:
            return
        def restored(record):
            record = as_dict(record)
            project_id = record.get("project_id") or record.get("id")
            if not project_id:
                raise ValueError("恢复接口没有返回新项目编号，请检查恢复日志。")
            self.refresh_projects(project_id)
            counts = f"已恢复{record.get('structures', 0)}个结构版本、{record.get('historical_runs', 0)}条历史任务和{record.get('assets', 0)}项资产。"
            warnings = "\n".join(str(value) for value in record.get("warnings", []))
            message = (f"已恢复为新项目：{record.get('name') or project_id}\n{counts}\n\n"
                       "原项目保持独立。历史记录为只读，不会自动提交、续算或控制原任务。\n"
                       "项目ZIP不恢复Linux环境中的完整AiiDA仓库。若需要重算，请重新核对结构、参数、资产和运行环境后提交。")
            if warnings:
                message += "\n\n恢复提示：\n" + warnings
            QMessageBox.information(self, "项目恢复完成", message)
        self._async("核验并恢复项目备份", lambda: self.service.restore_project(str(filename)), restored)

    def export_view(self):
        if self._require_structure():
            filename, _ = QFileDialog.getSaveFileName(self, "保存三维结构截图", self._structure.name + ".png", "PNG图片 (*.png)")
            if filename:
                try:
                    self.viewer.save_image(filename)
                    self.statusBar().showMessage("三维截图已导出。", 5000)
                except Exception as exc:
                    self._show_error("截图导出", str(exc))

    def capture_screenshot(self, path):
        """Capture Qt widgets plus the actual native OpenGL child render.

        QWidget.grab() omits native VTK child windows on Windows. Compositing its
        own render avoids a black rectangle and excludes unrelated desktop apps.
        """
        snapshot = self.grab()
        area = self.workspace.area
        if area.viewMode() == area.ViewMode.TabbedView:
            documents = [self.workspace.current_view()]
        else:
            documents = [child.widget() for child in area.subWindowList(area.WindowOrder.StackingOrder)]
        for viewer in [*documents, self.monitor.viewer]:
            if (viewer is None or not viewer._initialized or viewer.structure is None
                    or not viewer.vtk.isVisible() or viewer.window() is not self):
                continue
            # Native OpenGL children can report visible behind another MDI tab.
            # Capture only the active document and respect Qt's clipping region.
            visible = viewer.vtk.visibleRegion()
            if visible.isEmpty():
                continue
            with tempfile.TemporaryDirectory(prefix="matwork-capture-") as directory:
                rendered = Path(directory) / "native-view.png"
                viewer.save_image(rendered)
                native = QImage(str(rendered))
                painter = QPainter(snapshot)
                try:
                    position = viewer.vtk.mapTo(self, viewer.vtk.rect().topLeft())
                    painter.setClipRegion(visible.translated(position))
                    painter.drawImage(position, native.scaled(viewer.vtk.size(), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation))
                finally:
                    painter.end()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.save(str(destination), "PNG"):
            raise OSError("无法保存工作区截图，请确认目录可写且文件未被占用。")
        return destination

    def export_workspace_view(self):
        filename, _ = QFileDialog.getSaveFileName(self, "保存工作区截图", "MatWorkbench-workspace.png", "PNG图片 (*.png)")
        if filename:
            try:
                self.capture_screenshot(filename)
                self.statusBar().showMessage("工作区截图已导出。", 5000)
            except Exception as exc:
                self._show_error("工作区截图导出", str(exc))

    def show_bottom(self, title):
        if title == '结果分析':
            self._apply_work_mode('results')
            return
        for index in range(self.bottom_tabs.count()):
            if self.bottom_tabs.tabText(index) == title:
                self.bottom_tabs.setTabVisible(index, True)
                self._show_dock("output")
                self.bottom_tabs.setCurrentIndex(index)
                return

    def _bottom_page_changed(self, index):
        for i in range(self.bottom_tabs.count()):
            if self.bottom_tabs.tabText(i) in {"环境管理", "资产管理", "科研助手"} and i != index:
                self.bottom_tabs.setTabVisible(i, False)

    def _update_enabled(self):
        has_structure = bool(self._structure)
        if (hasattr(self, 'content_stack') and self.work_mode.currentData() == 'model'
                and self.content_stack.currentWidget() not in (self.docks['projects'], self.assistant_page)):
            self.content_stack.setCurrentWidget(self.workspace if has_structure else self.project_start)
        for name in ("export_structure_action", "supercell_action", "preview_action", "submit_action"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(has_structure and not (name == "submit_action" and self._submission_pending))
        if hasattr(self, "preview_button"):
            self.preview_button.setEnabled(has_structure)
            self.submit_button.setEnabled(has_structure and not self._submission_pending)
        if hasattr(self, "undo_action"):
            self.undo_action.setEnabled(bool(self._structure and self._structure.parent_id in self._structures))
            self.redo_action.setEnabled(bool(self._structure and self._redo_targets.get(self._structure.id) in self._structures))
        if hasattr(self, "cancel_button"):
            run = next((r for r in self._runs if r.get("id") == self._selected_run), None)
            self.cancel_button.setEnabled(bool(run and str(run.get("state", "")).upper() in ACTIVE_STATES))

    def show_onboarding(self):
        dialog = _FormDialog("开始使用MatWorkbench", self, "01 创建项目  →  02 添加结构  →  03 检查环境\n所有数值结果来自真实计算或导入文件。科研规则可离线使用；大模型请在“AI与连接”中选择厂商或本机服务，并配置模型与发送范围。")
        name = QLineEdit("我的Si材料项目")
        template = QComboBox()
        template.addItem("Si金刚石体相 · 8原子", "bulk")
        template.addItem("Si(001)理想表面", "slab")
        template.addItem("导入我已有的结构文件", "import")
        template.addItem("创建空项目，稍后添加结构", "empty")
        dialog.form.addRow("项目名称", name)
        dialog.form.addRow("开始方式", template)
        dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("创建并开始")
        dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("稍后开始")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            self.settings.setValue("onboarding_seen", True)
            return
        project_name, choice = name.text().strip(), template.currentData()
        if not project_name:
            QMessageBox.information(self, "项目名称不能为空", "请重新打开“帮助→开始使用”，输入项目名称。")
            return
        source = None
        if choice == "import":
            source, _ = QFileDialog.getOpenFileName(self, "导入结构", "", "结构文件 (*.cif *.xyz *.extxyz *.json);;所有文件 (*)")
            if not source:
                return
        def create():
            from matwork.science.structures import build_si_bulk, build_si_slab, read_structure
            project = self.service.create_project(project_name)
            structure = build_si_bulk() if choice == "bulk" else build_si_slab() if choice == "slab" else read_structure(source) if source else None
            if structure:
                self.service.save_structure(project["id"], structure)
            return project
        def done(project):
            self.settings.setValue("onboarding_seen", True)
            self.refresh_projects(project["id"])
            self.check_environment()
        self._async("建立起始项目", create, done)

    def show_help(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("MatWorkbench 使用说明")
        dialog.resize(820, 650)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        browser.setHtml("""<h2>从结构到可追溯计算</h2>
        <p><b>1. 项目与建模</b>　创建项目，导入CIF、XYZ或JSON，也可建立Si体相、Si(001)表面和超胞。每次结构编辑保存为新版本，使用撤销/重做浏览版本。</p>
        <p><b>2. 三维操作</b>　左键拖动旋转，滚轮缩放，Ctrl+单击多选。显示菜单可切换球棍、空间填充、棒状、线框和背景颜色。橙色表示约束，蓝色表示选择；原子表显示完整稳定ID。</p>
        <p><b>3. 计算设置</b>　在计算设置页选择QE或MD，指定真实赝势或势文件。数值默认值只是起点，必须按目标性质验证收敛。</p>
        <p><b>4. 输入与运行</b>　“生成/预览输入”可以检查并导出全部文件。“提交计算”调用真实服务；缺少环境时显示未就绪及原因，不生成虚构结果。</p>
        <p><b>5. AI与诊断</b>　“AI与连接”提供厂商API与本机模型预设。一句话建模先预览结构；调研参数显示实际来源与可选择的修改。SCF辅助分析真实日志，保护物理条件与目标精度。失败保留输入，不以规则回复冒充模型成功。</p>
        <p><b>6. 自动收敛测试</b>　指定3—8个递增截断能或k网格，核对计算预算后开始。后台逐项计算，连续两次每原子能量差满足阈值才提前停止。关闭窗口后仍继续；停止实验须使用实验窗口内的停止操作。该判据不代替其他物性验证。</p>
        <p><b>7. 管理与备份</b>　设置提供主题、字号、密度和AI配置。环境管理显示组件状态；资产管理登记计算文件及哈希。项目包保存科研记录，恢复时建立独立项目；任务与实验仅恢复为只读历史。ZIP不包含Linux完整AiiDA仓库或AI密钥。用户数据与程序分目录保存。</p>
        <h3>当前范围</h3><p>首版重点为Si体相、Si(001)建模及QE/LAMMPS基本任务。运行状态与求解终止检查分别记录；参数收敛、基态与模型适用性需要独立验证。更多元素、力场、方法与自动化能力需要逐项验证。</p>""")
        layout.addWidget(browser)
        close = QPushButton("开始使用")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def show_about(self):
        from matwork import __version__
        QMessageBox.about(self, "关于MatWorkbench", f"<h2>MatWorkbench</h2><p>材料计算工作台 · {__version__}</p><p>原生Windows建模、真实计算与可追溯分析。</p><p>ASE / VTK / Quantum ESPRESSO / LAMMPS等组件遵循各自许可证。资产、赝势和模型权重许可分别登记。</p><p>支持多厂商API、本机模型、结构配方预览、参数调研和真实收敛测试。密钥使用Windows当前用户加密保存；外部网络由连接设置控制。</p><p>本版本没有训练参数预测器，也未证明AI带来计算加速。模型建议经用户审阅后应用；计算结果来自实际引擎。</p>")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls():
            filename = url.toLocalFile()
            if Path(filename).suffix.lower() in {".cif", ".xyz", ".extxyz", ".json", ".vasp"}:
                self.import_structure(filename)
                break
        event.acceptProposedAction()

    def closeEvent(self, event):
        self.cancel_ai_action()
        self.parameter_save_timer.stop()
        self.save_workspace()
        self._closing = True
        self.poll_timer.stop()
        self.monitor_timer.stop()
        self.monitor.age_timer.stop()
        self.install_timer.stop()
        if self._install_dialog:
            self._install_dialog.close()
        self.assistant_host.close_current()
        for dialog in self._workflow_cache.values():
            dialog.close()
            if hasattr(dialog, "viewer"):
                dialog.viewer.close()
        for panel in self.docks.values():
            panel.setFloating(False)
        self.workspace.close()
        self.monitor.viewer.close()
        event.accept()
