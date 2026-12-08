"""Editable interpretation of everyday requests before scientific operations."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class IntentReviewPanel(QWidget):
    changed = Signal()
    confirmed = Signal()
    retry_requested = Signal()

    def __init__(self, interpretation, parent=None):
        super().__init__(parent)
        self.interpretation = interpretation
        self.answers = {}
        layout = QVBoxLayout(self)
        title = QLabel("先核对专业理解")
        title.setProperty("role", "heading")
        layout.addWidget(title)
        mode = "本地术语规则 · 未调用大模型" if interpretation.model is None else (
            f"{interpretation.mode} · {interpretation.model}")
        self.origin = self._label(mode, muted=True)
        layout.addWidget(self.origin)
        layout.addWidget(self._label(interpretation.summary))
        layout.addWidget(self._label("原话保留在上方；以下表述可编辑，确认后才用于后续操作。", muted=True))
        layout.addWidget(QLabel("专业表述"))
        self.professional = QPlainTextEdit(interpretation.professional_question)
        self.professional.setAccessibleName("可编辑的专业理解")
        self.professional.setMinimumHeight(100)
        self.professional.setMaximumHeight(160)
        self.professional.textChanged.connect(self.changed)
        layout.addWidget(self.professional)
        self.terms = None
        if interpretation.purpose == "research":
            layout.addWidget(QLabel("将发送的检索词（可编辑）"))
            self.terms = QPlainTextEdit("\n".join(interpretation.research_terms))
            self.terms.setAccessibleName("确认后发送的检索词")
            self.terms.setPlaceholderText("填写材料、计算方法与需要调研的参数")
            self.terms.setMinimumHeight(70)
            self.terms.setMaximumHeight(110)
            self.terms.textChanged.connect(self.changed)
            layout.addWidget(self.terms)
        mappings = []
        for mapping in interpretation.term_mappings:
            mappings.append(f"{mapping.original} → {mapping.professional}\n{mapping.explanation}")
        if mappings:
            layout.addWidget(self._label("术语对应"))
            layout.addWidget(self._label("\n\n".join(mappings)))
        if interpretation.clarification_questions:
            layout.addWidget(self._label("还需确认的选项"))
            form = QFormLayout()
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            for question in interpretation.clarification_questions:
                combo = QComboBox()
                combo.setEditable(True)
                combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
                combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                combo.setMinimumContentsLength(12)
                combo.lineEdit().setMaxLength(600)
                combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                combo.addItem("", "")
                combo.lineEdit().setPlaceholderText("请选择或填写" if question.required else "可跳过，或选择／填写")
                for option in question.options:
                    combo.addItem(option, option)
                combo.setAccessibleName(question.question)
                combo.currentTextChanged.connect(self.changed)
                self.answers[question.id] = combo
                label = self._label(question.question + ("（必填）" if question.required else "（可选）"))
                form.addRow(label, combo)
            layout.addLayout(form)
        details = []
        if interpretation.assumptions:
            details.append("待核对的理解：\n" + "\n".join(interpretation.assumptions))
        if interpretation.unresolved:
            details.append("仍待确定：\n" + "\n".join(interpretation.unresolved))
        if interpretation.warnings:
            details.append("\n".join(interpretation.warnings))
        if details:
            layout.addWidget(self._label("\n\n".join(details), muted=True))
        self.feedback = self._label("专业表述与选项尚未确认。", muted=True)
        layout.addWidget(self.feedback)
        actions = QHBoxLayout()
        self.retry_button = QPushButton("重新整理")
        self.retry_button.clicked.connect(self.retry_requested)
        actions.addWidget(self.retry_button)
        self.confirm_button = QPushButton("确认理解并调研" if interpretation.purpose == "research" else "确认理解并继续")
        self.confirm_button.setProperty("primary", True)
        self.confirm_button.clicked.connect(self.confirmed)
        actions.addWidget(self.confirm_button)
        layout.addLayout(actions)
        layout.addStretch()

    @staticmethod
    def _label(text, *, muted=False):
        label = QLabel(text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if muted:
            label.setProperty("role", "muted")
        return label

    def selected_answers(self):
        return {name: field.currentText().strip() for name, field in self.answers.items()
                if field.currentText().strip()}

    def signature(self):
        return json.dumps({"professional": self.professional.toPlainText(),
                           "terms": self.terms.toPlainText() if self.terms is not None else None,
                           "answers": self.selected_answers()}, sort_keys=True, ensure_ascii=False)

    def resolve(self):
        from matwork.ai.intent import resolve_intent
        question = resolve_intent(self.interpretation,
                                  professional_question=self.professional.toPlainText().strip(),
                                  answers=self.selected_answers())
        query = None
        if self.terms is not None:
            terms = " ".join(self.terms.toPlainText().split())
            if not terms:
                raise ValueError("请填写要检索的专业关键词；确认前不会发送检索请求。")
            query = resolve_intent(self.interpretation, professional_question=terms,
                                   answers=self.selected_answers())
            if len(query) > 500:
                raise ValueError("检索词与已选补充合计最多500字符，请精简后再确认。")
        return {"original_question": self.interpretation.original_question,
                "professional_question": question, "research_query": query,
                "answers": self.selected_answers(),
                "interpretation": self.interpretation.model_dump(mode="json"),
                "user_edited": self.professional.toPlainText().strip() != self.interpretation.professional_question
                    or (self.terms is not None and " ".join(self.terms.toPlainText().split()) !=
                        " ".join(" ".join(self.interpretation.research_terms).split())),
                "confirmed_by_user": True}
