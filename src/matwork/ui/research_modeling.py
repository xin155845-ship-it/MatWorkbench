"""A compact, source-aware review of a purpose-driven structure candidate."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

PARAMETER_LABELS = {
    "material": "材料", "crystal": "晶型", "a_angstrom": "晶格常数a",
    "c_angstrom": "晶格常数c", "miller": "表面晶面", "layers": "等效晶面层数",
    "repeat": "面内重复", "vacuum_gap_angstrom": "总真空间隙",
    "fixed_bottom_layers": "固定底部原子层", "fix_bottom_layers": "固定底部原子层",
}
BASIS_LABELS = {"user": "用户指定", "source": "来源支持", "assumption": "建模初值"}
EVIDENCE_LABELS = {
    "metadata": "题录", "abstract": "摘要", "official_manual": "官方资料", "full_text": "已获取正文",
}


class ResearchModelingPanel(QWidget):
    changed = Signal()
    continue_requested = Signal()

    def __init__(self, dossier, parent=None):
        super().__init__(parent)
        self.dossier = dossier
        self.answers = {}
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(self.heading("推荐初始结构" if dossier.status == "candidate" else "需要确定的关键条件"))
        layout.addWidget(self.label(dossier.professional_goal))
        self.scope = self.label("当前输出范围：" + dossier.model_scope)
        layout.addWidget(self.scope)
        self.geometry = self.label("")
        self.geometry.hide()
        layout.addWidget(self.geometry)
        mode = {"retrieved_evidence_local_design": "实际检索 · 本地规则选型",
                "retrieved_evidence_ai_design": "实际检索 · AI建模建议"}.get(dossier.mode, dossier.mode)
        layout.addWidget(self.label(
            f"{mode} · {dossier.model or '本地建模规则'} · "
            "结构为未优化候选；调研与几何生成不代表已完成科学验证。", muted=True))

        self.summary = self.label(dossier.summary)
        self.summary.hide()
        self.summary_toggle = QPushButton("查看基底选型说明 ▾")
        self.summary_toggle.setCheckable(True)
        self.summary_toggle.toggled.connect(self.summary.setVisible)
        self.summary_toggle.toggled.connect(lambda expanded: self.summary_toggle.setText(
            "收起基底选型说明 ▴" if expanded else "查看基底选型说明 ▾"))
        layout.addWidget(self.summary_toggle)
        layout.addWidget(self.summary)

        if dossier.recommendations:
            layout.addWidget(self.heading("基底方案参数与依据"))
            for recommendation in dossier.recommendations:
                value = recommendation.value
                rendered = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
                if isinstance(value, list) and recommendation.parameter == "repeat":
                    rendered = "×".join(map(str, value))
                elif isinstance(value, list) and recommendation.parameter == "miller":
                    rendered = "(" + " ".join(map(str, value)) + ")"
                unit = recommendation.unit or ""
                sources = " · " + ", ".join(recommendation.source_ids) if recommendation.source_ids else ""
                text = (f"{PARAMETER_LABELS.get(recommendation.parameter, recommendation.parameter)}："
                        f"{rendered}{unit} · {BASIS_LABELS.get(recommendation.basis, recommendation.basis)}{sources}"
                        f"\n{recommendation.reason}")
                if recommendation.quote:
                    text += "\n依据摘录：" + recommendation.quote
                layout.addWidget(self.label(text))

        if getattr(dossier, "findings", []):
            layout.addWidget(self.heading("调研结论与建模判断"))
            for finding in dossier.findings:
                kind = "来源概述" if finding.interpretation == "source_summary" else "基于来源的判断"
                layout.addWidget(self.label(f"{finding.text}\n{kind} · [{finding.source_id}]\n依据摘录：{finding.quote}"))

        if dossier.unresolved_choices:
            layout.addWidget(self.heading("影响研究结论的选择"))
            form = QFormLayout()
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            for choice in dossier.unresolved_choices:
                combo = QComboBox()
                combo.setEditable(True)
                combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
                combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                combo.setMinimumContentsLength(12)
                combo.lineEdit().setMaxLength(300)
                combo.lineEdit().setPlaceholderText("请选择或填写" if choice.blocking else "可保留当前候选，或补充要求")
                combo.addItem("")
                combo.addItems(choice.options)
                combo.setAccessibleName(choice.question)
                combo.currentTextChanged.connect(self.changed)
                self.answers[choice.id] = combo
                form.addRow(self.label(choice.question + ("（需确定后才能搭建）" if choice.blocking else "")), combo)
            layout.addLayout(form)
            self.continue_button = QPushButton("按所选条件重新调研并搭建")
            self.continue_button.setProperty("primary", True)
            self.continue_button.clicked.connect(self.continue_requested)
            layout.addWidget(self.continue_button)
        else:
            self.continue_button = None

        if dossier.limitations:
            layout.addWidget(self.heading("适用范围与尚未解决的问题"))
            layout.addWidget(self.label("\n\n".join(dossier.limitations)))
        if dossier.next_steps:
            layout.addWidget(self.heading("下一步验证"))
            layout.addWidget(self.label("\n".join(f"{i}. {step}" for i, step in enumerate(dossier.next_steps, 1))))

        layout.addWidget(self.heading("调研来源"))
        bundle = dossier.research_bundle
        self.source_buttons = []
        if bundle.evidence:
            for source in bundle.evidence:
                label = self.label(f"[{source.source_id}] {source.title}\n"
                                   f"{EVIDENCE_LABELS.get(source.kind, source.kind)} · {source.retrieved_at}")
                layout.addWidget(label)
                button = QPushButton("查看来源 ↗")
                button.setAccessibleName("查看来源：" + source.title)
                button.setToolTip(source.provenance)
                url = QUrl(source.url)
                button.setEnabled(url.scheme() == "https" and bool(url.host()))
                button.clicked.connect(lambda checked=False, target=QUrl(url): QDesktopServices.openUrl(target))
                self.source_buttons.append(button)
                layout.addWidget(button)
        else:
            layout.addWidget(self.label("本次没有取得在线来源。候选参数按标注的建模初值处理。", muted=True))
        if bundle.warnings:
            layout.addWidget(self.label("\n".join(bundle.warnings), muted=True))
        self.feedback = self.label(
            "候选结构已在右侧预览；可加入项目继续检查或导出。" if dossier.status == "candidate"
            else "请补充上方必要条件；当前没有可确认的新结构。", muted=True)
        layout.addWidget(self.feedback)
        self.export_directory = ""
        self.open_export_button = QPushButton("打开输出目录")
        self.open_export_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.export_directory)))
        self.open_export_button.hide()
        layout.addWidget(self.open_export_button)
        layout.addStretch()

    def show_export(self, directory):
        self.export_directory = directory
        self.feedback.setText("已导出结构、调研记录和依据：\n" + directory)
        self.open_export_button.show()

    @staticmethod
    def label(text, *, muted=False):
        label = QLabel(str(text))
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if muted:
            label.setProperty("role", "muted")
        return label

    @classmethod
    def heading(cls, text):
        label = cls.label(text)
        label.setProperty("role", "heading")
        return label

    def selected_answers(self, *, require_blocking=True):
        answers = {name: field.currentText().strip() for name, field in self.answers.items()
                   if field.currentText().strip()}
        if require_blocking:
            missing = [choice.question for choice in self.dossier.unresolved_choices
                       if choice.blocking and choice.id not in answers]
            if missing:
                raise ValueError("请先确定：" + "；".join(missing))
        return answers

    def signature(self):
        return json.dumps(self.selected_answers(require_blocking=False), ensure_ascii=False, sort_keys=True)
