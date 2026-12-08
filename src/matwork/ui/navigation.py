"""Project-first navigation shared by all scientific work views."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from matwork.ui.chrome import line_icon
from matwork.ui.design_tokens import SIDEBAR_RAIL_WIDTH, SIDEBAR_WIDTH


class ProjectHeader(QWidget):
    """Responsive title/action row; primary actions never move into overflow."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('projectHeader')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(16, 8, 16, 8)
        self.row.setSpacing(8)
        self.title = QLabel('MatWorkbench')
        self.title.setObjectName('projectTitle')
        self.title.setMinimumWidth(0)
        self.title.setSizePolicy(self.title.sizePolicy().Policy.Ignored, self.title.sizePolicy().Policy.Preferred)
        self.row.addWidget(self.title, 1)
        self.actions_by_id = {}

    def add_action(self, action):
        button = QToolButton()
        button.setDefaultAction(action)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.row.addWidget(button)
        self.actions_by_id[action] = button
        return button

    def widgetForAction(self, action):
        return self.actions_by_id.get(action)


class ProjectSidebar(QWidget):
    projectSelected = Signal(str)
    modeSelected = Signal(str)
    newProject = Signal()
    collapseRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('projectSidebar')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(SIDEBAR_WIDTH)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 12)
        layout.setSpacing(8)
        self.collapsed = False
        self._metrics_pending = False
        brand = QLabel('MatWorkbench')
        self.brand = brand
        brand.setObjectName('sidebarBrand')
        brand.setMinimumWidth(0)
        brand.setSizePolicy(brand.sizePolicy().Policy.Ignored, brand.sizePolicy().Policy.Preferred)
        brand_row = QHBoxLayout()
        brand_row.addWidget(brand, 1)
        self.collapse_button = QToolButton()
        self.collapse_button.setObjectName('sidebarToggle')
        self.collapse_button.setFixedSize(32, 32)
        self.collapse_button.setIcon(line_icon('sidebar-collapse'))
        self.collapse_button.setIconSize(QSize(20, 20))
        self.collapse_button.setAccessibleName('收起侧栏')
        self.collapse_button.setToolTip('收起侧栏 · Ctrl+\\')
        self.collapse_button.clicked.connect(self.collapseRequested)
        brand_row.addWidget(self.collapse_button)
        layout.addLayout(brand_row)
        self.body_scroll = QScrollArea()
        self.body_scroll.setObjectName('sidebarBodyScroll')
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.body_scroll.setMinimumWidth(0)
        self.body_scroll.setSizePolicy(self.body_scroll.sizePolicy().Policy.Ignored,
                                       self.body_scroll.sizePolicy().Policy.Expanding)
        body = QWidget()
        body.setObjectName('sidebarBody')
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(4)
        self.body_scroll.setWidget(body)
        layout.addWidget(self.body_scroll, 1)
        new = self.button('新建项目', 'folder')
        self.new_button = new
        new.clicked.connect(self.newProject)
        body_layout.addWidget(new)
        context = QLabel('工作区')
        self.context_label = context
        context.setProperty('role', 'eyebrow')
        context.setContentsMargins(8, 12, 0, 4)
        body_layout.addWidget(context)
        self.modes = {}
        for text, mode, icon in [('结构', 'model', 'cube'), ('计算设置', 'parameters', 'sliders'),
                                 ('任务', 'monitor', 'play'), ('结果', 'results', 'grid')]:
            button = self.button(text, icon)
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, value=mode: self.modeSelected.emit(value))
            self.modes[mode] = button
            body_layout.addWidget(button)
        self.actions_layout = QVBoxLayout()
        self.actions_layout.setSpacing(4)
        body_layout.addLayout(self.actions_layout)
        label = QLabel('项目')
        self.project_label = label
        label.setProperty('role', 'eyebrow')
        label.setContentsMargins(8, 16, 0, 4)
        body_layout.addWidget(label)
        self.search = QLineEdit()
        self.search.setObjectName('projectSearch')
        self.search.setPlaceholderText('搜索项目')
        self.search.setAccessibleName('搜索项目')
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        body_layout.addWidget(self.search)
        self.projects = QListWidget()
        self.projects.setObjectName('projectRows')
        self.projects.setAccessibleName('项目列表')
        self.projects.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.projects.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.projects.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.projects.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.projects.setIconSize(QSize(16, 16))
        self.projects.setUniformItemSizes(True)
        self.projects.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.projects.setMinimumWidth(0)
        self.projects.setSizePolicy(self.projects.sizePolicy().Policy.Ignored,
                                    self.projects.sizePolicy().Policy.Fixed)
        self.projects.currentItemChanged.connect(self._selected)
        body_layout.addWidget(self.projects)
        self.empty = QLabel('新建一个项目，开始研究')
        self.empty.setProperty('role', 'auxiliary')
        self.empty.setWordWrap(True)
        self.empty.setContentsMargins(8, 4, 8, 4)
        body_layout.addWidget(self.empty)
        body_layout.addStretch(1)
        self.footer = QVBoxLayout()
        self.footer.setSpacing(4)
        layout.addLayout(self.footer)
        self._sync_metrics()

    def set_collapsed(self, collapsed):
        self.collapsed = bool(collapsed)
        self.setMinimumWidth(SIDEBAR_RAIL_WIDTH if collapsed else SIDEBAR_WIDTH)
        self.setMaximumWidth(SIDEBAR_RAIL_WIDTH if collapsed else 16777215)
        self.layout().setContentsMargins(8 if collapsed else 12, 16, 8 if collapsed else 12, 12)
        for widget in (self.brand, self.search, self.project_label, self.projects, self.empty, self.context_label):
            widget.setVisible(not collapsed)
        for button in self.findChildren(QToolButton, 'sidebarAction'):
            button.setToolTip(button.text())
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if collapsed
                                      else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setProperty('iconOnlyNavigation', self.collapsed)
            button.style().unpolish(button)
            button.style().polish(button)
            button.updateGeometry()
        self.collapse_button.setIcon(line_icon('sidebar-expand' if collapsed else 'sidebar-collapse'))
        label = '展开侧栏' if collapsed else '收起侧栏'
        self.collapse_button.setAccessibleName(label)
        self.collapse_button.setToolTip(label + ' · Ctrl+\\')
        self.setProperty('collapsed', self.collapsed)
        if collapsed:
            self.body_scroll.verticalScrollBar().setValue(0)
        if not collapsed:
            self._filter(self.search.text())
        # Apply hidden-label and icon-only size hints before the owning splitter
        # requests the 60px rail; otherwise its first resize uses the old width.
        self.body_scroll.widget().layout().activate()
        self.layout().activate()
        self.updateGeometry()

    @staticmethod
    def button(text, icon):
        button = QToolButton()
        button.setObjectName('sidebarAction')
        button.setText(text)
        button.setToolTip(text)
        button.setAccessibleName(text)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setIcon(line_icon(icon))
        button.setIconSize(QSize(20, 20))
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setMinimumHeight(36)
        button.setSizePolicy(button.sizePolicy().Policy.Expanding, button.sizePolicy().Policy.Fixed)
        return button

    def set_projects(self, projects, current_id):
        """Refresh keyed rows without clearing selection, search focus or scroll."""
        scroll = self.body_scroll.verticalScrollBar().value()
        existing = {self.projects.item(i).data(Qt.ItemDataRole.UserRole): self.projects.item(i)
                    for i in range(self.projects.count())}
        selected = None
        with QSignalBlocker(self.projects):
            for position, project in enumerate(projects):
                identity = project['id']
                item = existing.pop(identity, None)
                if item is None:
                    item = QListWidgetItem(line_icon('folder'), '')
                    item.setData(Qt.ItemDataRole.UserRole, identity)
                    self.projects.insertItem(position, item)
                elif self.projects.row(item) != position:
                    self.projects.takeItem(self.projects.row(item))
                    self.projects.insertItem(position, item)
                name = project.get('name') or '未命名项目'
                if item.text() != name:
                    item.setText(name)
                    item.setToolTip(name)
                if identity == current_id:
                    selected = item
            for item in existing.values():
                self.projects.takeItem(self.projects.row(item))
            self.projects.setCurrentItem(selected)
            self._filter(self.search.text())
        self.body_scroll.verticalScrollBar().setValue(scroll)

    def select_project(self, identity):
        self.projects.blockSignals(True)
        for index in range(self.projects.count()):
            item = self.projects.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == identity:
                self.projects.setCurrentItem(item)
                break
        self.projects.blockSignals(False)

    def set_mode(self, mode):
        for name, button in self.modes.items():
            button.setChecked(name == mode)

    def _selected(self, current, _previous):
        if current:
            # QListWidget itself has no scroll region. Keyboard navigation must
            # reveal the selected row through the containing sidebar column.
            rect = self.projects.visualItemRect(current)
            center = self.projects.viewport().mapTo(self.body_scroll.widget(), rect.center())
            self.body_scroll.ensureVisible(center.x(), center.y(), 0, rect.height())
            self.projectSelected.emit(current.data(Qt.ItemDataRole.UserRole))

    def _filter(self, query):
        count = 0
        for index in range(self.projects.count()):
            item = self.projects.item(index)
            shown = query.casefold().strip() in item.text().casefold()
            item.setHidden(not shown)
            count += int(shown)
        self.empty.setVisible(count == 0 and not self.collapsed)
        self.empty.setText('没有匹配项目 · 清除搜索后重试' if query.strip() else '新建一个项目，开始研究')
        self._sync_metrics()

    def _sync_metrics(self):
        """Rows fit actual polished fonts and consume only visible content."""
        self._metrics_pending = False
        if not hasattr(self, 'projects'):
            return
        compact = self.property('density') == 'compact'
        # Application properties also cover a sidebar that has not been shown.
        from PySide6.QtWidgets import QApplication
        application = QApplication.instance()
        if application is not None:
            compact = application.property('matworkDensity') == 'compact'
        row_height = max(32 if compact else 36, self.projects.fontMetrics().height() + 12)
        count = 0
        for index in range(self.projects.count()):
            item = self.projects.item(index)
            item.setSizeHint(QSize(0, row_height))
            count += not item.isHidden()
        self.projects.setFixedHeight(count * row_height + (4 if count else 0))
        self.projects.setVisible(bool(count) and not self.collapsed)
        for button in self.findChildren(QToolButton, 'sidebarAction'):
            button.setMinimumHeight(max(32 if compact else 36, button.fontMetrics().height() + 12))

    def event(self, event):
        result = super().event(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.ApplicationFontChange,
                            QEvent.Type.StyleChange, QEvent.Type.PolishRequest):
            if hasattr(self, '_metrics_pending') and not self._metrics_pending:
                self._metrics_pending = True
                QTimer.singleShot(0, self._sync_metrics)
        return result


class ProjectStart(QWidget):
    buildRequested = Signal()
    importRequested = Signal()
    aiRequested = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName('projectStart')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(32, 24, 32, 24)
        layout.addStretch()
        title = QLabel('从一个结构开始')
        title.setObjectName('projectStartTitle')
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        layout.addSpacing(18)
        prompt_row = QHBoxLayout()
        prompt_row.addStretch()
        self.prompt = QLineEdit()
        self.prompt.setPlaceholderText('描述材料、表面或你想建立的结构…')
        self.prompt.setAccessibleName('描述待搭建结构')
        self.prompt.setMinimumWidth(220)
        self.prompt.setMaximumWidth(540)
        self.prompt.setMinimumHeight(44)
        prompt_row.addWidget(self.prompt, 1)
        generate = QPushButton('AI搭建')
        generate.setProperty('primary', True)
        generate.setMinimumHeight(44)
        generate.clicked.connect(lambda: self.aiRequested.emit(self.prompt.text()))
        self.prompt.returnPressed.connect(generate.click)
        prompt_row.addWidget(generate)
        prompt_row.addStretch()
        layout.addLayout(prompt_row)
        layout.addSpacing(12)
        actions = QHBoxLayout()
        actions.addStretch()
        for text, signal in [('手动建模', self.buildRequested), ('导入结构', self.importRequested)]:
            button = QPushButton(text)
            button.setProperty('quiet', True)
            button.clicked.connect(signal)
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)
        layout.addStretch(2)
