"""Purpose-based desktop preferences with reversible appearance preview."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from matwork import __version__
from matwork.ui.appearance import DENSITIES, THEMES, AppearanceSettings


class SettingsDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.original = window.appearance.model_copy(deep=True)
        self.preferences = self.original.model_copy(deep=True)
        self.setWindowTitle("设置 · MatWorkbench")
        self.resize(850, 630)
        self.setMinimumSize(680, 520)
        outer = QVBoxLayout(self)
        split = QHBoxLayout()
        self.navigation = QListWidget()
        self.navigation.setMaximumWidth(170)
        self.pages = QStackedWidget()
        split.addWidget(self.navigation)
        split.addWidget(self.pages, 1)
        outer.addLayout(split, 1)
        self._general()
        self._appearance()
        self._connections()
        self._data()
        self._about()
        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.setCurrentRow(1)
        self.status = QLabel("外观修改即时预览；点击保存后持久保留。")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "muted")
        outer.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存设置")
        buttons.button(QDialogButtonBox.StandardButton.Save).setProperty("primary", True)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def page(self, title, description):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 6, 10, 8)
        label = QLabel(title)
        label.setProperty("role", "heading")
        layout.addWidget(label)
        note = QLabel(description)
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        layout.addWidget(note)
        form = QFormLayout()
        form.setSpacing(13)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addLayout(form)
        layout.addStretch()
        self.navigation.addItem(title)
        self.pages.addWidget(page)
        return form

    def _general(self):
        form = self.page("常规与计算", "关闭窗口会保存工作区；已提交计算继续由本地后台管理。")
        self.restore_workspace = QCheckBox("启动时恢复最近项目与窗口布局")
        self.restore_workspace.setChecked(self.window.settings.value("general/restore_workspace", True, type=bool))
        form.addRow(self.restore_workspace)
        self.autosave = QCheckBox("编辑参数后自动保存草稿")
        self.autosave.setChecked(self.window.settings.value("general/autosave_parameters", True, type=bool))
        form.addRow(self.autosave)
        form.addRow("界面语言", QLabel("简体中文"))
        form.addRow("快捷键", QLabel("Ctrl+O 导入结构\nCtrl+S 保存工作区\nCtrl+Enter 预览输入\nCtrl+Shift+Enter 提交计算\nCtrl+, 设置\nF 适应三维视图"))
        runtime = QPushButton("计算环境与路径…")
        runtime.clicked.connect(self.window.open_runtime_settings)
        form.addRow(runtime)
        reset = QPushButton("恢复本页默认值")
        reset.clicked.connect(lambda: (self.restore_workspace.setChecked(True), self.autosave.setChecked(True)))
        form.addRow(reset)

    def _appearance(self):
        form = self.page("外观与结构显示", "主题覆盖窗口、控件和图表。结构显示选项也可在三维视图内修改。")
        self.theme = QComboBox()
        for key, text in THEMES.items():
            self.theme.addItem(text, key)
        self.theme.setCurrentIndex(self.theme.findData(self.preferences.theme))
        form.addRow("界面主题", self.theme)
        self.density = QComboBox()
        for key, text in DENSITIES.items():
            self.density.addItem(text, key)
        self.density.setCurrentIndex(self.density.findData(self.preferences.density))
        form.addRow("界面密度", self.density)
        self.font_size = QSpinBox()
        self.font_size.setRange(9, 15)
        self.font_size.setValue(self.preferences.font_size)
        self.font_size.setSuffix("pt")
        form.addRow("界面字号", self.font_size)
        self.motion = QCheckBox("减少动效")
        self.motion.setChecked(self.preferences.reduced_motion)
        form.addRow(self.motion)
        self.background = QComboBox()
        self.background.addItem("渐变背景", "gradient")
        self.background.addItem("纯色背景", "solid")
        self.background.setCurrentIndex(self.background.findData(self.preferences.viewer.background_mode))
        form.addRow("三维背景", self.background)
        self.color_buttons = {}
        for field, title in (("background_color", "背景颜色"), ("background_color2", "渐变第二色")):
            button = QPushButton(getattr(self.preferences.viewer, field))
            button.clicked.connect(lambda checked=False, name=field: self.choose_color(name))
            self.color_buttons[field] = button
            form.addRow(title, button)
        reset = QPushButton("恢复外观默认值")
        reset.clicked.connect(self.reset_appearance)
        form.addRow(reset)
        self.theme.currentIndexChanged.connect(self.preview)
        self.density.currentIndexChanged.connect(self.preview)
        self.background.currentIndexChanged.connect(self.preview)
        self.font_size.valueChanged.connect(self.preview)
        self.motion.toggled.connect(self.preview)

    def choose_color(self, field):
        color = QColorDialog.getColor(QColor(getattr(self.preferences.viewer, field)), self, "选择三维背景颜色")
        if color.isValid():
            self.preferences.viewer = self.preferences.viewer.updated(**{field: color.name()})
            self.color_buttons[field].setText(color.name())
            self.preview()

    def preview(self, *_):
        self.preferences = self.preferences.updated(
            theme=self.theme.currentData(), density=self.density.currentData(), font_size=self.font_size.value(),
            reduced_motion=self.motion.isChecked(),
            viewer=self.preferences.viewer.updated(background_mode=self.background.currentData()))
        self.window.apply_appearance(self.preferences, persist=False)

    def reset_appearance(self):
        defaults = AppearanceSettings()
        for field in (self.theme, self.density, self.font_size, self.motion, self.background):
            field.blockSignals(True)
        self.preferences = defaults
        self.theme.setCurrentIndex(self.theme.findData(defaults.theme))
        self.density.setCurrentIndex(self.density.findData(defaults.density))
        self.font_size.setValue(defaults.font_size)
        self.motion.setChecked(defaults.reduced_motion)
        self.background.setCurrentIndex(self.background.findData(defaults.viewer.background_mode))
        for name, button in self.color_buttons.items():
            button.setText(getattr(defaults.viewer, name))
        for field in (self.theme, self.density, self.font_size, self.motion, self.background):
            field.blockSignals(False)
        self.preview()

    def _connections(self):
        form = self.page("AI与连接", "支持厂商预设、自定义接口与本机模型。API密钥由Windows当前用户加密保存。")
        text = QLabel("选择厂商、填写模型与API密钥，并通过连接测试和生成测试。\n\n外部连接与可发送的数据范围分别授权；调研联网开关独立保存。")
        text.setWordWrap(True)
        form.addRow(text)
        button = QPushButton("管理模型与API连接…")
        button.setProperty("primary", True)
        button.clicked.connect(self.window.configure_ai)
        form.addRow(button)
        legacy = QPushButton("旧版本机Ollama配置…")
        legacy.clicked.connect(self.window.configure_legacy_ai)
        form.addRow(legacy)

    def _data(self):
        form = self.page("数据与隐私", "科研项目和计算记录保存在用户数据目录，更新程序不会清空该目录。")
        path = QLabel(str(self.window._data_directory()))
        path.setWordWrap(True)
        path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("当前数据目录", path)
        for title, action in (("打开数据目录", self.window.open_data_directory),
                              ("备份当前项目…", self.window.export_project),
                              ("从项目备份恢复…", self.window.restore_project)):
            button = QPushButton(title)
            button.clicked.connect(action)
            form.addRow(button)
        text = QLabel("项目ZIP包含结构、任务历史和已登记资产。AI密钥不进入项目包。\n\n恢复会建立独立项目；历史计算只读，不会自动重新提交。密钥绑定当前Windows用户，换机后重新填写。")
        text.setWordWrap(True)
        form.addRow(text)

    def _about(self):
        form = self.page("关于与版本", "面向半导体晶体与表面的建模、计算和可追溯科研工作台。")
        form.addRow("当前版本", QLabel(__version__))
        form.addRow("计算引擎", QLabel("Quantum ESPRESSO · LAMMPS\n通过WSL2 / AiiDA执行"))
        note = QLabel("当前为研究预览版。新安装包可覆盖更新程序；计算环境更新通过“环境管理”执行。\n\n本版本没有后台静默下载更新。")
        note.setWordWrap(True)
        form.addRow(note)
        button = QPushButton("版本与开源许可说明")
        button.clicked.connect(self.window.show_about)
        form.addRow(button)

    def save(self):
        try:
            self.window.apply_appearance(self.preferences, persist=True)
            self.window.settings.setValue("general/restore_workspace", self.restore_workspace.isChecked())
            self.window.settings.setValue("general/autosave_parameters", self.autosave.isChecked())
            self.window.settings.sync()
        except Exception as error:
            self.status.setText("设置未能保存：" + str(error))
            return
        self.original = self.preferences.model_copy(deep=True)
        self.accept()

    def reject(self):
        self.window.apply_appearance(self.original, persist=False)
        super().reject()
