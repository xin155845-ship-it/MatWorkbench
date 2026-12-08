"""Resizable native workspace and reversible floating panels.

This module composes existing science widgets. It never submits work, reads a
provider credential or changes the structure/parameter ownership contract.
"""
from __future__ import annotations

import json

from PySide6.QtCore import QByteArray, QEvent, QObject, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from matwork.ui.chrome import line_icon
from matwork.ui.design_tokens import SIDEBAR_RAIL_WIDTH, SIDEBAR_WIDTH


class _CanvasResizeHandle(QSplitterHandle):
    """Resize the canvas without squeezing the assistant or changing the camera."""

    def __init__(self, parent):
        super().__init__(Qt.Orientation.Vertical, parent)
        self.setObjectName('canvasResizeHandle')
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName('结构画布高度')
        self.setToolTip('拖动调整画布高度；方向键微调，Home恢复紧凑高度')
        self._drag_start = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = (event.globalPosition().y(), self.splitter().canvas_height)
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_start is not None:
            start_y, start_height = self._drag_start
            self.splitter().setCanvasHeight(start_height + event.globalPosition().y() - start_y)
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_start = None
        event.accept()

    def keyPressEvent(self, event):
        change = {Qt.Key.Key_Up: -24, Qt.Key.Key_Down: 24}.get(event.key())
        if change is not None:
            self.splitter().setCanvasHeight(self.splitter().canvas_height + change)
            event.accept()
        elif event.key() == Qt.Key.Key_Home:
            self.splitter().setCanvasHeight(360)
            event.accept()
        else:
            super().keyPressEvent(event)


class _CanvasSplitter(QSplitter):
    """A content-sized canvas/assistant flow inside the central scroll area."""

    def __init__(self):
        super().__init__(Qt.Orientation.Vertical)
        self.canvas_height = 360
        self._updating_extent = False
        self.setChildrenCollapsible(False)
        self.setHandleWidth(8)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def createHandle(self):
        return _CanvasResizeHandle(self)

    def setCanvasHeight(self, height):
        self.canvas_height = max(240, min(1200, round(height)))
        self._update_extent()

    def _update_extent(self):
        if self.count() < 2 or self._updating_extent:
            return
        self._updating_extent = True
        try:
            composer = self.widget(1)
            composer_height = 0 if composer.isHidden() else max(180, composer.minimumSizeHint().height())
            handle = self.handleWidth() if composer_height else 0
            self.setFixedHeight(self.canvas_height + composer_height + handle)
            self.setSizes([self.canvas_height, composer_height])
        finally:
            self._updating_extent = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_extent()


class _PanelDialog(QDialog):
    def __init__(self, panel):
        super().__init__(panel.window())
        self.panel = panel
        self.setWindowTitle(panel.windowTitle())
        self.setModal(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        row = QHBoxLayout()
        row.addStretch()
        restore = QPushButton('返回工作区')
        restore.setAccessibleName('将' + panel.windowTitle() + '返回工作区')
        restore.clicked.connect(lambda: panel.setFloating(False))
        row.addWidget(restore)
        layout.addLayout(row)
        self.content_layout = layout
        self.resize(640, 480)

    def closeEvent(self, event):
        self.panel.setFloating(False)
        event.accept()


class FloatingPanel(QWidget):
    """A panel with a stable home and explicitly reversible floating content.

    The wrapper stays in its splitter/layout; only the scientific widget moves
    into a modeless dialog. Closing the dialog restores it to the same home.
    The small dock-like API keeps existing view-menu actions compatible.
    """

    expandedChanged = Signal(bool)
    floatingChanged = Signal(bool)
    visibilityChanged = Signal(bool)

    def __init__(self, title, widget, parent=None, *, controls=True, collapsible=True):
        super().__init__(parent)
        self.setWindowTitle(title)
        self._widget = widget
        self._expanded = True
        self._floating = False
        self._dialog = None
        self._requested_visible = True
        self._collapsible = collapsible
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = QWidget()
        self.header.setObjectName('dockTitle')
        row = QHBoxLayout(self.header)
        row.setContentsMargins(12, 4, 4, 4)
        row.setSpacing(2)
        self.expand_button = QToolButton()
        self.expand_button.setText(title)
        self.expand_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        if collapsible:
            self.expand_button.setArrowType(Qt.ArrowType.DownArrow)
        self.expand_button.setStyleSheet('text-align: left; font-weight: 600;')
        self.expand_button.setAccessibleName('展开或收起' + title)
        self.expand_button.setToolTip('展开或收起' + title)
        self.expand_button.clicked.connect(lambda: self.setExpanded(not self._expanded))
        if not collapsible:
            self.expand_button.setAccessibleName(title)
            self.expand_button.setToolTip(title)
        row.addWidget(self.expand_button)
        row.addStretch(1)
        self.more_button = QToolButton()
        self.more_button.setText('⋯')
        self.more_button.setAccessibleName(title + '面板选项')
        self.more_button.setToolTip(title + '面板选项')
        self.more_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.more_button)
        self.float_action = menu.addAction('浮动面板')
        self.float_action.triggered.connect(lambda: self.setFloating(not self._floating))
        self.hide_action = menu.addAction('隐藏面板')
        self.hide_action.triggered.connect(self.hide)
        self.more_button.setMenu(menu)
        self.more_button.setFixedSize(30, 30)
        row.addWidget(self.more_button)
        self.header.setVisible(controls)
        self._controls = controls
        layout.addWidget(self.header)
        self.body_layout = QVBoxLayout()
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.addWidget(widget)
        layout.addLayout(self.body_layout, 1)
        self._view_action = QAction(title, self)
        self._view_action.setCheckable(True)
        self._view_action.setChecked(True)
        self._view_action.toggled.connect(self.setVisible)

    def widget(self):
        return self._widget

    def titleBarWidget(self):
        return self.header

    def toggleViewAction(self):
        return self._view_action

    def isFloating(self):
        return self._floating

    def isExpanded(self):
        return self._expanded

    def setExpanded(self, expanded):
        expanded = bool(expanded)
        if not self._collapsible:
            expanded = True
        self._expanded = expanded
        if not self._floating:
            self._widget.setVisible(expanded)
        self.expand_button.setToolTip(('收起' if expanded else '展开') + self.windowTitle())
        if self._collapsible:
            self.expand_button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.setMaximumHeight(16777215 if expanded and not self._floating else self.header.sizeHint().height())
        self.updateGeometry()
        self.expandedChanged.emit(expanded)

    def setFloating(self, floating):
        floating = bool(floating)
        if floating == self._floating:
            return
        self._floating = floating
        if floating:
            if self._dialog is None:
                self._dialog = _PanelDialog(self)
            self.body_layout.removeWidget(self._widget)
            self._dialog.content_layout.addWidget(self._widget, 1)
            self._widget.show()
            self._dialog.setVisible(self._requested_visible)
            if self._requested_visible:
                self._dialog.raise_()
            self.setMaximumHeight(self.header.sizeHint().height())
            self.float_action.setText('返回工作区')
        else:
            self._dialog.content_layout.removeWidget(self._widget)
            self.body_layout.addWidget(self._widget)
            self._dialog.hide()
            self._widget.setVisible(self._expanded)
            self.setMaximumHeight(16777215 if self._expanded else self.header.sizeHint().height())
            self.float_action.setText('浮动面板')
        self.updateGeometry()
        self.floatingChanged.emit(floating)

    def setVisible(self, visible):
        self._requested_visible = bool(visible)
        super().setVisible(visible)
        if hasattr(self, '_view_action'):
            with QSignalBlocker(self._view_action):
                self._view_action.setChecked(bool(visible))
        if self._floating and self._dialog is not None:
            self._dialog.setVisible(visible)
        self.visibilityChanged.emit(bool(visible))

    def show(self):
        self.setVisible(True)

    def hide(self):
        self.setVisible(False)

    def raise_(self):
        if self._floating and self._dialog is not None:
            self._dialog.raise_()
            self._dialog.activateWindow()
        else:
            super().raise_()


class _WorkbenchEvents(QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        owner.installEventFilter(self)

    def eventFilter(self, watched, event):
        owner = self.owner
        if event.type() == QEvent.Type.Resize and hasattr(owner, 'inspector_button'):
            if owner.width() < 1180 and not getattr(owner, '_inspector_manual', False):
                if not owner.docks['process'].isHidden():
                    owner._inspector_auto_hidden = True
                    owner.docks['process'].hide()
            elif owner.width() >= 1180 and getattr(owner, '_inspector_auto_hidden', False):
                owner._inspector_auto_hidden = False
                owner.docks['process'].show()
        if event.type() == QEvent.Type.Close:
            for panel in owner.docks.values():
                if panel.isFloating():
                    # Preserve floating identity until the owner's closeEvent
                    # saves layout, while keeping owned windows out of sight.
                    panel._dialog.hide()
        return False


class WorkbenchMixin:
    """Layout methods for MainWindow; existing scientific helpers are reused."""

    def _build_layout(self):
        from matwork.ui.assistant import AssistantHost
        from matwork.ui.monitor import RunMonitor
        from matwork.ui.navigation import ProjectSidebar, ProjectStart
        from matwork.ui.plots import ResultsPlot
        from matwork.ui.workspace import StructureWorkspace

        self.docks = {}
        self.process_keys = ('monitor', 'live_chart', 'live_files', 'output', 'live_structure')
        self._inspector_manual = False
        self._inspector_auto_hidden = False
        self._inspector_panel_overrides = {}
        self._syncing_inspector = True
        self._inspector_run = None
        self.sidebar = ProjectSidebar()
        self.sidebar.newProject.connect(self.new_project)
        self.sidebar.projectSelected.connect(self._navigate_project)
        self.sidebar.modeSelected.connect(self._apply_work_mode)
        self.sidebar.collapseRequested.connect(self._toggle_sidebar)
        navigation = self._workbench_panel('navigation', '导航', self.sidebar, controls=False)
        navigation.setMinimumWidth(SIDEBAR_WIDTH)
        navigation.setMaximumWidth(480)
        self.sidebar_scroll = self.sidebar.body_scroll
        self._build_sidebar_actions()
        self._action('收起或展开侧栏', lambda: self._toggle_sidebar(), 'Ctrl+\\')

        self.workbench_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.workbench_splitter.setObjectName('workbenchColumns')
        self.workbench_splitter.setChildrenCollapsible(False)
        self.workbench_splitter.addWidget(navigation)
        center = QWidget()
        center.setObjectName('projectContent')
        center.setMinimumWidth(360)
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        center_layout.addWidget(self.primary_toolbar)
        self.inspector_button = QToolButton()
        self.inspector_button.setText('任务检查器')
        self.inspector_button.setIcon(line_icon('sliders'))
        self.inspector_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.inspector_button.setAccessibleName('显示或隐藏任务检查器')
        self.inspector_button.setToolTip('显示或隐藏任务检查器')
        self.inspector_button.clicked.connect(self._toggle_inspector)
        self.primary_toolbar.row.addWidget(self.inspector_button)
        self.content_stack = QStackedWidget()
        self.content_stack.setObjectName('workbenchPages')
        self.content_stack.setMinimumSize(0, 0)
        center_layout.addWidget(self.content_stack, 1)
        self.workbench_splitter.addWidget(center)

        self._workbench_panel('projects', '结构与原子', self._build_project_panel())
        self.content_stack.addWidget(self.docks['projects'])
        self.structure_heading = QLabel('结构')
        self.structure_heading.setTextFormat(Qt.TextFormat.PlainText)
        self.structure_heading.hide()
        self.structure_meta = QLabel('')
        self.structure_meta.setProperty('role', 'auxiliary')
        self.structure_meta.setWordWrap(True)
        self.structure_meta.setContentsMargins(12, 4, 12, 4)
        self.structure_meta.setMinimumWidth(0)
        self.structure_meta.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.workspace = StructureWorkspace(self.appearance.viewer)
        self.viewer = self.workspace.placeholder
        self.workspace.activated.connect(self._activate_document)
        self.workspace.selectionChanged.connect(self._selection_changed)
        self.project_start = ProjectStart()
        self.project_start.buildRequested.connect(self.open_modeling_tools)
        self.project_start.importRequested.connect(self.import_structure)
        self.project_start.aiRequested.connect(self.build_with_ai)
        self.content_stack.addWidget(self.workspace)
        self.content_stack.addWidget(self.project_start)
        self.center_scroll = QScrollArea()
        self.center_scroll.setObjectName('modelContentScroll')
        self.center_scroll.setWidgetResizable(True)
        self.center_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.center_scroll.setMinimumSize(0, 0)
        self.model_content = QWidget()
        self.model_content.setObjectName('modelContent')
        model_layout = QVBoxLayout(self.model_content)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.setSpacing(0)
        self.model_splitter = _CanvasSplitter()
        self.model_splitter.setObjectName('modelAndComposer')
        self.workspace.layout().removeWidget(self.workspace.area)
        self.workspace.area.setMinimumHeight(240)
        self.workspace.area.setMaximumHeight(1200)
        self.model_splitter.addWidget(self.workspace.area)
        composer = self._build_structure_tools()
        composer.layout().insertWidget(0, self.structure_meta)
        self.model_splitter.addWidget(composer)
        model_layout.addWidget(self.model_splitter)
        model_layout.addStretch(1)
        self.center_scroll.setWidget(self.model_content)
        self.workspace.layout().addWidget(self.center_scroll, 1)
        self._set_structure_height(360)
        structures = QToolButton()
        structures.setText('结构列表')
        structures.setAccessibleName('打开当前项目结构列表')
        structures.clicked.connect(lambda: self._show_dock('projects'))
        self.workspace.tools_layout.insertWidget(0, structures)
        focus = QToolButton()
        focus.setText('专注结构')
        focus.setAccessibleName('专注结构或显示助手输入')
        focus.clicked.connect(lambda: self._set_structure_height(.95 if not self.model_splitter.widget(1).isHidden() else .65))
        self.workspace.tools_layout.insertWidget(1, focus)
        self.work_mode = QComboBox()
        self.work_mode.setAccessibleName('工作视图')
        for text, value in [('结构', 'model'), ('计算设置', 'parameters'), ('任务', 'monitor'), ('结果', 'results')]:
            self.work_mode.addItem(text, value)
        self.work_mode.currentIndexChanged.connect(lambda _: self._apply_work_mode(self.work_mode.currentData()))
        self.work_mode.hide()
        self._workbench_panel('parameters', '计算设置', self._build_parameters())
        self.content_stack.addWidget(self.docks['parameters'])
        self.tasks_page = QWidget()
        tasks = QVBoxLayout(self.tasks_page)
        tasks.setContentsMargins(12, 12, 12, 12)
        task_actions = QHBoxLayout()
        task_title = QLabel('项目任务')
        task_title.setProperty('role', 'heading')
        task_actions.addWidget(task_title, 1)
        for title, callback in [('一句话研究', self.open_research), ('收敛研究', self.open_convergence_study)]:
            button = QPushButton(title)
            button.clicked.connect(callback)
            task_actions.addWidget(button)
        tasks.addLayout(task_actions)
        self.queue_page = self._build_queue()
        tasks.addWidget(self.queue_page, 1)
        self.content_stack.addWidget(self.tasks_page)
        self.results_plot = ResultsPlot()
        self.results_page = self.results_plot
        self.content_stack.addWidget(self.results_page)
        self.assistant_page = QWidget()
        assistant_layout = QVBoxLayout(self.assistant_page)
        assistant_layout.setContentsMargins(12, 12, 12, 12)
        back = QPushButton('返回结构')
        back.setProperty('quiet', True)
        back.clicked.connect(lambda: self._apply_work_mode('model'))
        assistant_layout.addWidget(back, 0, Qt.AlignmentFlag.AlignLeft)
        self.assistant_host = AssistantHost()
        assistant_layout.addWidget(self.assistant_host, 1)
        self.content_stack.addWidget(self.assistant_page)

        self.process_host = QWidget()
        self.process_host.setObjectName('processWorkspace')
        self.process_host.setBackgroundRole(QPalette.ColorRole.Base)
        self.process_host.setAutoFillBackground(True)
        process_layout = QVBoxLayout(self.process_host)
        process_layout.setContentsMargins(0, 0, 0, 0)
        process_layout.setSpacing(0)
        self.process_scroll = QScrollArea()
        self.process_scroll.setWidgetResizable(True)
        self.process_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.process_scroll.setWidget(self.process_host)
        self.process_scroll.setMinimumWidth(0)
        process = self._workbench_panel('process', '任务检查器', self.process_scroll, collapsible=False)
        process.setMinimumWidth(300)
        process.setMaximumWidth(540)
        self.workbench_splitter.addWidget(process)
        self.monitor = RunMonitor()
        self.monitor.viewer.set_appearance(self.appearance.viewer)
        self.run_selector = QComboBox()
        self.run_selector.setAccessibleName('当前监控任务')
        self.run_selector.setPlaceholderText('暂无计算任务')
        self.run_selector.setMinimumContentsLength(10)
        self.run_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.run_selector.currentIndexChanged.connect(self._select_monitored_run)
        self.monitor.layout().insertWidget(0, self.run_selector)
        self.monitor.progress.setFixedHeight(6)
        self.monitor.files.setCornerWidget(None, Qt.Corner.TopRightCorner)
        self.monitor.files.tabBar().setUsesScrollButtons(True)
        self.monitor.files.tabBar().setElideMode(Qt.TextElideMode.ElideRight)
        file_panel = QWidget()
        file_layout = QVBoxLayout(file_panel)
        file_layout.setContentsMargins(4, 4, 4, 4)
        file_layout.setSpacing(4)
        file_layout.addWidget(self.monitor.files, 1)
        file_actions = QHBoxLayout()
        file_actions.addStretch()
        file_actions.addWidget(self.monitor.follow_output)
        file_layout.addLayout(file_actions)
        for key, title, content in [('monitor', '任务状态', self.monitor),
                                    ('live_chart', '实际能量', self.monitor.chart_panel),
                                    ('live_files', '输入与数据', file_panel),
                                    ('live_structure', '实时结构', self.monitor.frame_panel)]:
            panel = self._workbench_panel(key, title, content)
            panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
            process_layout.addWidget(panel)
        process_layout.addStretch(1)
        self.docks['live_structure'].setExpanded(False)

        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.setDocumentMode(True)
        self.bottom_tabs.tabBar().setUsesScrollButtons(True)
        task_link = QWidget()
        task_link_layout = QVBoxLayout(task_link)
        task_link_layout.addStretch()
        open_tasks = QPushButton('打开项目任务')
        open_tasks.clicked.connect(lambda: self._apply_work_mode('monitor'))
        task_link_layout.addWidget(open_tasks)
        task_link_layout.addStretch()
        self.bottom_tabs.addTab(task_link, '任务队列')
        self.bottom_tabs.addTab(self._build_run_details(), '详情与日志')
        self.bottom_tabs.addTab(self.monitor.errors, '错误')
        self.bottom_tabs.addTab(self._build_assistant(), '科研助手')
        self.bottom_tabs.addTab(self._scroll(self._build_environment()), '环境管理')
        self.bottom_tabs.addTab(self._scroll(self._build_assets()), '资产管理')
        self.bottom_tabs.currentChanged.connect(self._bottom_page_changed)
        self.bottom_tabs.setCurrentIndex(1)
        for index in range(self.bottom_tabs.count()):
            if self.bottom_tabs.tabText(index) in {'科研助手', '环境管理', '资产管理', '任务队列'}:
                self.bottom_tabs.setTabVisible(index, False)
        output = self._workbench_panel('output', '问题与日志', self.bottom_tabs)
        output.expandedChanged.connect(self._console_expanded)
        self.console_splitter = QSplitter(Qt.Orientation.Vertical)
        self.console_splitter.setObjectName('workspaceAndConsole')
        self.console_splitter.setChildrenCollapsible(False)
        self.console_splitter.addWidget(self.workbench_splitter)
        self.console_splitter.addWidget(output)
        self.console_splitter.setStretchFactor(0, 1)
        self.console_splitter.setStretchFactor(1, 0)
        self.setCentralWidget(self.console_splitter)
        self.workbench_splitter.setStretchFactor(0, 0)
        self.workbench_splitter.setStretchFactor(1, 1)
        self.workbench_splitter.setStretchFactor(2, 0)
        self.view_menu.addSeparator()
        for key in ('process', 'monitor', 'live_chart', 'live_files', 'live_structure', 'output'):
            self.view_menu.addAction(self.docks[key].toggleViewAction())
        self.view_menu.addAction(self._action('恢复默认布局', self._reset_layout))
        self.view_menu.addAction(self._action('平铺结构窗口', self.workspace.tile))
        self.view_menu.addAction(self._action('标签结构窗口', self.workspace.tabs))
        self._workbench_events = _WorkbenchEvents(self)
        self._reset_layout(initial=True)
        self._syncing_inspector = False
        self._update_enabled()

    def _workbench_panel(self, key, title, widget, **options):
        panel = FloatingPanel(title, widget, self, **options)
        panel.setObjectName('workbench_' + key)
        self.docks[key] = panel
        if key in {'monitor', 'live_chart', 'live_files', 'live_structure'}:
            panel.expandedChanged.connect(lambda value, name=key: self._remember_panel_choice(name, 'expanded', value))
            panel.visibilityChanged.connect(lambda value, name=key: self._remember_panel_choice(name, 'visible', value))
            panel.floatingChanged.connect(lambda value, name=key: self._remember_panel_choice(name, 'floating', value))
        return panel

    def _remember_panel_choice(self, key, field, value):
        if self._syncing_inspector:
            return
        choices = self._inspector_panel_overrides.setdefault(key, {})
        choices[field] = bool(value)
        if field == 'floating' and value:
            choices['visible'] = True

    def _sync_inspector_state(self, run):
        """Apply task defaults only to choices the user has not overridden."""
        if not hasattr(self, 'monitor'):
            return
        self._inspector_run = run
        has_run = run is not None
        previous = self._syncing_inspector
        self._syncing_inspector = True
        try:
            for key in ('monitor', 'live_chart', 'live_files', 'live_structure'):
                panel = self.docks[key]
                choices = self._inspector_panel_overrides.get(key, {})
                visible = choices.get('visible', panel.isFloating() or key == 'monitor' or has_run)
                # A user's floating panel remains available across project/run changes.
                panel.setVisible(visible)
                panel.setExpanded(choices.get('expanded', key != 'live_structure'))
            self.run_selector.setVisible(has_run)
            self.monitor.progress.setVisible(has_run)
            self.docks['monitor'].header.setVisible(has_run or not self.docks['monitor'].isExpanded())
            if not has_run:
                self.monitor.state.setText('暂无计算任务')
                self.monitor.detail.setText('提交计算后，在此查看进度与输出。')
        finally:
            self._syncing_inspector = previous

    def _toggle_inspector(self):
        self._inspector_manual = True
        self._inspector_auto_hidden = False
        panel = self.docks['process']
        panel.setVisible(panel.isHidden())

    def _console_expanded(self, expanded):
        if not hasattr(self, 'console_splitter'):
            return
        total = max(400, self.console_splitter.height())
        height = min(260, total // 3) if expanded else self.docks['output'].header.sizeHint().height()
        self.console_splitter.setSizes([total - height, height])

    def _set_structure_height(self, height):
        """Legacy ratios remain accepted; new values are logical canvas pixels."""
        value = float(height)
        focused = .9 <= value <= 1
        composer = self.model_splitter.widget(1)
        if focused and not composer.isHidden():
            self._unfocused_canvas_height = self.model_splitter.canvas_height
        composer.setVisible(not focused)
        pixels = (max(360, self.center_scroll.viewport().height()) if focused else
                  value if value > 1 else getattr(self, '_unfocused_canvas_height', 360))
        self.model_splitter.setCanvasHeight(pixels)

    def _build_structure_tools(self):
        panel = QWidget()
        panel.setObjectName('structureAssistant')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)
        row = QHBoxLayout()
        title = QLabel('AI助手')
        title.setProperty('role', 'section')
        row.addWidget(title)
        self.assistant_mode = QComboBox()
        for title, mode in [('建模', 'model'), ('参数', 'parameters'), ('调研', 'research')]:
            self.assistant_mode.addItem(title, mode)
        self.assistant_mode.setAccessibleName('助手任务类型')
        row.addWidget(self.assistant_mode)
        self.assistant_target = QComboBox()
        self.assistant_target.setAccessibleName('AI建模操作对象')
        self.assistant_target.addItem('新建结构', 'new')
        self.assistant_target.addItem('当前结构', 'current')
        row.addWidget(self.assistant_target)
        row.addStretch()
        more = QToolButton()
        more.setText('更多')
        more.setAccessibleName('其他结构与科研操作')
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(more)
        self.structure_tool_buttons = {}
        for title, callback in [('手动建模', self.open_modeling_tools), ('参数建议', self.research_parameters),
                                ('收敛分析', self.convergence_advice), ('一句话研究', self.open_research),
                                ('科研绘图', self.open_scientific_plot)]:
            action = menu.addAction(title)
            action.triggered.connect(lambda _checked=False, call=callback: call())
            self.structure_tool_buttons[title] = action
        more.setMenu(menu)
        row.addWidget(more)
        layout.addLayout(row)
        self.structure_ai_prompt = QPlainTextEdit()
        self.structure_ai_prompt.setAccessibleName('结构搭建指令草稿')
        self.structure_ai_prompt.setPlaceholderText('描述材料、表面或下一步需求…')
        self.structure_ai_prompt.setMinimumHeight(64)
        self.structure_ai_prompt.setMaximumHeight(84)
        self.structure_ai_prompt.textChanged.connect(
            lambda: self.project_start.prompt.setText(self.structure_ai_prompt.toPlainText()))
        self.project_start.prompt.textChanged.connect(self._sync_structure_prompt)
        layout.addWidget(self.structure_ai_prompt)
        actions = QHBoxLayout()
        manual = QPushButton('手动建模')
        manual.setProperty('quiet', True)
        manual.clicked.connect(lambda: self.open_modeling_tools())
        actions.addWidget(manual)
        actions.addStretch()
        generate = QPushButton('生成预览')
        generate.setProperty('primary', True)
        generate.clicked.connect(self._launch_structure_assistant)
        actions.addWidget(generate)
        layout.addLayout(actions)
        panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        return panel

    def _launch_structure_assistant(self):
        mode = self.assistant_mode.currentData()
        if mode == 'parameters':
            self.research_parameters()
        elif mode == 'research':
            self.open_research()
        else:
            self.build_with_ai(self.structure_ai_prompt.toPlainText())

    def _sync_structure_prompt(self, text):
        if self.structure_ai_prompt.toPlainText() != text:
            with QSignalBlocker(self.structure_ai_prompt):
                self.structure_ai_prompt.setPlainText(text)

    def _show_dock(self, key):
        if key == 'parameters':
            self._apply_work_mode('parameters')
        elif key == 'projects':
            self.content_stack.setCurrentWidget(self.docks[key])
        elif key == 'output':
            self.docks[key].show()
            self.docks[key].setExpanded(True)
        elif key == 'navigation':
            self.docks[key].show()
            self._toggle_sidebar(False)
        else:
            if key == 'process' or key in self.process_keys:
                self._inspector_manual = True
                self._inspector_auto_hidden = False
                self.docks['process'].show()
            self.docks[key].show()
            self.docks[key].setExpanded(True)
            if key != 'process' and key in self.process_keys:
                QTimer.singleShot(0, lambda: self.process_scroll.ensureWidgetVisible(self.docks[key]))
        self.docks[key].raise_()

    def _apply_work_mode(self, mode):
        if mode not in {'model', 'parameters', 'monitor', 'results'}:
            return
        if hasattr(self, 'context'):
            self.context.page = mode
        with QSignalBlocker(self.work_mode):
            self.work_mode.setCurrentIndex(self.work_mode.findData(mode))
        self.settings.setValue('workflow_layout/mode', mode)
        self.sidebar.set_mode(mode)
        self.page_label.setText({'model': '结构', 'parameters': '计算设置', 'monitor': '任务', 'results': '结果'}[mode])
        page = {'parameters': self.docks['parameters'], 'monitor': self.tasks_page,
                'results': self.results_page}.get(mode)
        self.content_stack.setCurrentWidget(page if page is not None else
                                           self.workspace if self._structure else self.project_start)
        if mode in {'monitor', 'results'} and hasattr(self, 'poll_timer'):
            self.refresh_runs()

    def _toggle_sidebar(self, collapsed=None, remember=True):
        collapsed = not self.sidebar.collapsed if collapsed is None else bool(collapsed)
        panel = self.docks['navigation']
        if collapsed and not self.sidebar.collapsed and remember:
            self._navigation_width = panel.width()
        self.sidebar.set_collapsed(collapsed)
        if hasattr(self, 'sidebar_footer_row'):
            self.sidebar_footer_row.setDirection(self.sidebar_footer_row.Direction.TopToBottom if collapsed
                                                else self.sidebar_footer_row.Direction.LeftToRight)
        self.environment_badge.setVisible(not collapsed)
        width = SIDEBAR_RAIL_WIDTH if collapsed else max(SIDEBAR_WIDTH, min(480, getattr(self, '_navigation_width', SIDEBAR_WIDTH)))
        panel.setMinimumWidth(SIDEBAR_RAIL_WIDTH if collapsed else SIDEBAR_WIDTH)
        panel.setMaximumWidth(SIDEBAR_RAIL_WIDTH if collapsed else 480)
        sizes = self.workbench_splitter.sizes()
        if len(sizes) == 3:
            sizes[1] = max(360, sizes[1] + sizes[0] - width)
            sizes[0] = width
            self.workbench_splitter.setSizes(sizes)
        self.settings.setValue('workspace_v6/sidebar_collapsed', collapsed)

    def _reset_layout(self, initial=False):
        syncing = self._syncing_inspector
        self._syncing_inspector = True
        self._inspector_panel_overrides.clear()
        for key, panel in self.docks.items():
            panel.setFloating(False)
            if key not in {'parameters', 'projects'}:
                panel.show()
        for key in ('monitor', 'live_chart', 'live_files'):
            self.docks[key].setExpanded(True)
        self.docks['live_structure'].setExpanded(False)
        self._navigation_width = SIDEBAR_WIDTH
        self._toggle_sidebar(False, remember=False)
        width = max(1000, self.width())
        self.workbench_splitter.setSizes([SIDEBAR_WIDTH, max(360, width - SIDEBAR_WIDTH - 330), 330])
        self.docks['output'].setExpanded(False)
        self._set_structure_height(360)
        self._inspector_manual = False
        if self.width() < 1180:
            self.docks['process'].hide()
            self._inspector_auto_hidden = True
        self._apply_work_mode('model')
        self._sync_inspector_state(self._inspector_run)
        self._syncing_inspector = syncing

    def _recover_dock_bounds(self):
        for panel in self.docks.values():
            if panel.isFloating() and not any(screen.availableGeometry().intersects(panel._dialog.frameGeometry())
                                              for screen in QApplication.screens()):
                panel.setFloating(False)

    def _restore_workbench_layout(self):
        if not self.settings.value('general/restore_workspace', True, type=bool):
            self._reset_layout()
            return
        self._syncing_inspector = True
        try:
            saved = json.loads(self.settings.value('workspace_v6/layout', '{}'))
            if not isinstance(saved, dict):
                return
            self._inspector_manual = bool(saved.get('inspector_manual', False))
            if self._inspector_manual:
                self._inspector_auto_hidden = False
            canvas_height = saved.get('canvas_height', 360)
            if isinstance(canvas_height, (int, float)) and 0 < canvas_height <= 20000:
                self._set_structure_height(canvas_height)
            if saved.get('model_focused', False):
                self._set_structure_height(.95)
                previous_height = saved.get('unfocused_canvas_height', canvas_height)
                if isinstance(previous_height, (int, float)) and 240 <= previous_height <= 1200:
                    self._unfocused_canvas_height = previous_height
            for name, splitter in [('columns', self.workbench_splitter), ('console', self.console_splitter)]:
                sizes = saved.get(name)
                if (isinstance(sizes, list) and len(sizes) == splitter.count()
                        and all(isinstance(size, int) and 0 <= size <= 20000 for size in sizes) and sum(sizes)):
                    splitter.setSizes(sizes)
            self._navigation_width = int(saved.get('navigation_width', SIDEBAR_WIDTH))
            self._toggle_sidebar(bool(saved.get('sidebar_collapsed', False)), remember=False)
            for key, state in saved.get('panels', {}).items():
                if key not in self.docks or not isinstance(state, dict):
                    continue
                panel = self.docks[key]
                with QSignalBlocker(panel):
                    panel.setExpanded(bool(state.get('expanded', True)))
                if key not in {'navigation', 'parameters', 'projects'}:
                    panel.setVisible(bool(state.get('visible', True)))
                if state.get('floating') and key not in {'navigation', 'process'}:
                    panel.setFloating(True)
                    geometry = state.get('geometry')
                    if isinstance(geometry, str):
                        panel._dialog.restoreGeometry(QByteArray.fromHex(geometry.encode('ascii')))
            overrides = saved.get('inspector_overrides', {})
            if isinstance(overrides, dict):
                self._inspector_panel_overrides = {
                    key: {field: value for field, value in state.items()
                          if field in {'visible', 'expanded', 'floating'} and isinstance(value, bool)}
                    for key, state in overrides.items()
                    if key in {'monitor', 'live_chart', 'live_files', 'live_structure'} and isinstance(state, dict)
                }
            self._apply_work_mode(saved.get('mode', 'model'))
            self._recover_dock_bounds()
        except (ValueError, TypeError, UnicodeError):
            self._reset_layout()
        finally:
            self._syncing_inspector = False
            self._sync_inspector_state(self._inspector_run)

    def _save_workbench_layout(self):
        panels = {}
        for key, panel in self.docks.items():
            state = {'expanded': panel.isExpanded(), 'visible': panel._requested_visible,
                     'floating': panel.isFloating()}
            if panel._dialog is not None:
                state['geometry'] = bytes(panel._dialog.saveGeometry().toHex()).decode('ascii')
            panels[key] = state
        if not self.sidebar.collapsed:
            self._navigation_width = self.docks['navigation'].width()
        value = {'columns': self.workbench_splitter.sizes(), 'console': self.console_splitter.sizes(),
                 'model': self.model_splitter.sizes(), 'navigation_width': self._navigation_width,
                 'canvas_height': self.model_splitter.canvas_height,
                 'unfocused_canvas_height': getattr(self, '_unfocused_canvas_height', self.model_splitter.canvas_height),
                 'inspector_overrides': self._inspector_panel_overrides,
                 'inspector_manual': self._inspector_manual,
                 'model_focused': self.model_splitter.widget(1).isHidden(),
                 'sidebar_collapsed': self.sidebar.collapsed, 'panels': panels,
                 'mode': self.work_mode.currentData()}
        self.settings.setValue('workspace_v6/layout', json.dumps(value, ensure_ascii=False))
