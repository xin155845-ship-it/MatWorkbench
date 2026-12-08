"""Native Qt parameter research; synthetic sources and no engine/provider calls."""
import os
import threading

import pytest
from test_product_ui import wait_for

pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt desktop")


@pytest.fixture
def dialog(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QPlainTextEdit, QWidget

    from matwork.models import WorkflowRequest
    from matwork.science.structures import build_si_bulk
    from matwork.ui.workflows import ParameterAdviceDialog
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    window.settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    window._structure = build_si_bulk()
    window._request = lambda: WorkflowRequest(project_id="synthetic-project", structure_id=window._structure.id)
    window._data_directory = lambda: tmp_path / "data"
    window.log_text = QPlainTextEdit(window)
    window._asset_records, window._runs, window._selected_run = [], [], None
    result = ParameterAdviceDialog(window)
    result.network.setChecked(True)
    result.show()
    app.processEvents()
    yield app, window, result
    result.reject()
    wait_for(app, lambda: not result._jobs)
    window.close()


def sources(query="Si Quantum ESPRESSO cutoff convergence"):
    from matwork.ai.research import ResearchBundle, ResearchEvidence
    return ResearchBundle(query=query, evidence=[ResearchEvidence(source_id="synthetic_paper", title="Synthetic paper, not a real research result",
        url="https://doi.org/10.1234/synthetic", doi="10.1234/synthetic", authors=["Fixture Author"], year=2020,
        kind="abstract", retrieved_at="fixture", excerpt="Synthetic abstract about convergence.", provenance="HTTP protocol fixture")],
        warnings=[], sent_to=[], retrieved_at="fixture")


def advice(window):
    from matwork.ai.operations import ParameterAdvice, ParameterSuggestion, settings_fingerprint
    return ParameterAdvice(summary="Synthetic numeric trial; not validated", mode="fixture", structure_id=window._structure.id,
        settings_fingerprint=settings_fingerprint(window._request().qe), suggestions=[ParameterSuggestion(field="ecutwfc_ry",
        before=40.0, after=50.0, original_after=50.0, reason="Synthetic advice", source_ids=["synthetic_paper"],
        evidence_quotes=["Synthetic abstract about convergence."], origin="llm")])


def lookup(monkeypatch):
    from matwork.ai import parameter_research
    calls = []
    def retrieve(query, client, **kwargs):
        calls.append(query)
        return sources(query)
    monkeypatch.setattr(parameter_research, "retrieve_parameter_sources", retrieve)
    return calls


def test_primary_retrieves_without_llm_normalization_and_opens_copies_links(dialog, monkeypatch):
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QApplication, QPushButton

    from matwork.ai import intent, operations
    app, window, ui = dialog
    calls = lookup(monkeypatch)
    monkeypatch.setattr(intent, "interpret_intent", lambda *a, **k: pytest.fail("Literature must not depend on an AI preflight"))
    monkeypatch.setattr(operations, "suggest_qe_parameters", lambda *a, **k: advice(window))
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    ui.propose()
    wait_for(app, lambda: not ui._pending and ui.advice is not None)
    assert len(calls) == 1 and ui._intent_panel is None and ui.table.rowCount() == 1
    buttons = ui.sources.cellWidget(0, 3).findChildren(QPushButton)
    assert [button.text() for button in buttons] == ["打开链接", "复制链接", "复制引用"]
    buttons[0].click()
    buttons[1].click()
    assert opened == ["https://doi.org/10.1234/synthetic"]
    assert QApplication.clipboard().text() == opened[0]
    buttons[2].click()
    assert "Fixture Author" in QApplication.clipboard().text()
    ui.table.cellWidget(0, 4).click()
    assert ui.tabs.currentWidget() == ui.sources and ui.export_research.isEnabled()


def test_links_publish_before_ai_reply_and_survive_truncation_then_retry_uses_cache(dialog, monkeypatch):
    from matwork.ai import operations
    from matwork.ai.provider import AIProviderError
    app, window, ui = dialog
    calls = lookup(monkeypatch)
    gate, entered = threading.Event(), threading.Event()
    def fail(*args, **kwargs):
        entered.set()
        gate.wait(5)
        raise AIProviderError("AI响应达到输出上限（4096 tokens）而被截断")
    monkeypatch.setattr(operations, "suggest_qe_parameters", fail)
    ui.propose()
    wait_for(app, lambda: entered.is_set() and ui.sources.rowCount() == 1)
    assert ui._pending and ui.tabs.currentWidget() == ui.sources
    gate.set()
    wait_for(app, lambda: not ui._pending)
    assert ui.bundle and ui.export_research.isEnabled() and not ui.apply_button.isEnabled()
    assert "AI回答长度" in ui.error_details.toPlainText()
    monkeypatch.setattr(operations, "suggest_qe_parameters", lambda *a, **k: advice(window))
    ui.propose()
    wait_for(app, lambda: not ui._pending and ui.advice is not None)
    assert len(calls) == 1


def test_literature_only_needs_no_ai_permission_and_changed_query_does_not_reuse_sources(dialog, monkeypatch):
    from matwork.ai import operations
    app, _, ui = dialog
    calls = lookup(monkeypatch)
    monkeypatch.setattr(operations, "suggest_qe_parameters", lambda *a, **k: pytest.fail("Literature-only must not call AI"))
    ui.propose(literature_only=True)
    wait_for(app, lambda: not ui._pending and ui.bundle is not None)
    ui.query.setText("Si different cutoff convergence")
    ui.propose(literature_only=True)
    wait_for(app, lambda: not ui._pending and len(calls) == 2)
    assert ui._bundle_question == "Si different cutoff convergence" and not ui.apply_button.isEnabled()


def test_deepseek_budget_is_visible_and_session_scope_does_not_change_profile(dialog, monkeypatch):
    from matwork.ai import operations
    from matwork.ai.connections import AIClient, profile_from_preset
    from matwork.ui.workflows import ParameterAdviceDialog
    app, window, first = dialog
    first.reject()
    client = AIClient(profile_from_preset("deepseek", model="deepseek-v4-pro", external_network_enabled=True))
    before = client.profile.model_dump()
    ui = ParameterAdviceDialog(window, client=client)
    ui.network.setChecked(True)
    lookup(monkeypatch)
    used = []
    def generate(*args, **kwargs):
        used.append(kwargs["client"].profile)
        return advice(window)
    monkeypatch.setattr(operations, "suggest_qe_parameters", generate)
    ui.show()
    try:
        assert ui.response_budget.currentData() == "extended" and "16384" in ui.response_budget.currentText()
        ui.propose()
        wait_for(app, lambda: not ui._pending)
        assert not used and ui.sources.rowCount() == 1 and "勾选" in ui.error_details.toPlainText()
        ui.parameter_ai_scope.setChecked(True)
        ui.propose()
        wait_for(app, lambda: not ui._pending and ui.advice is not None)
        assert used[0].max_output_tokens == 16384 and used[0].timeout_seconds == 240
        assert client.profile.model_dump() == before
    finally:
        ui.reject()
        wait_for(app, lambda: not ui._jobs)


def test_cancelled_late_sources_cannot_replace_new_query_or_enable_apply(dialog, monkeypatch):
    from matwork.ai import parameter_research
    app, _, ui = dialog
    gate, entered = threading.Event(), threading.Event()
    def slow(query, *a, **k):
        entered.set()
        gate.wait(5)
        return sources(query)
    monkeypatch.setattr(parameter_research, "retrieve_parameter_sources", slow)
    ui.propose(literature_only=True)
    wait_for(app, entered.is_set)
    ui.query.setText("A new research goal")
    gate.set()
    wait_for(app, lambda: not ui._jobs)
    assert ui.bundle is None and ui.sources.rowCount() == 0 and not ui.apply_button.isEnabled()


def test_failed_retry_keeps_old_numeric_view_readonly_and_exports_current_sources(dialog, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog

    from matwork.ai import operations
    from matwork.ai.provider import AIProviderError
    app, window, ui = dialog
    lookup(monkeypatch)
    monkeypatch.setattr(operations, "suggest_qe_parameters", lambda *a, **k: advice(window))
    ui.propose()
    wait_for(app, lambda: not ui._pending and ui.advice is not None)
    def fail(*a, **k):
        raise AIProviderError("Synthetic failure")
    monkeypatch.setattr(operations, "suggest_qe_parameters", fail)
    ui.propose()
    wait_for(app, lambda: not ui._pending)
    assert ui.advice is None and ui.table.rowCount() == 1 and not ui.apply_button.isEnabled()
    path = tmp_path / "record.md"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), "Markdown"))
    ui.export_record()
    wait_for(app, lambda: not ui._pending and path.exists())
    assert "](https://doi.org/10.1234/synthetic)" in path.read_text(encoding="utf-8")
    assert "Synthetic failure" in path.read_text(encoding="utf-8")


def test_empty_ai_numeric_advice_shows_labeled_engineering_trials_and_sources(dialog, monkeypatch):
    from matwork.ai import operations
    app, window, ui = dialog
    lookup(monkeypatch)
    monkeypatch.setattr(operations, "suggest_qe_parameters", lambda *a, **k: advice(window).model_copy(update={"suggestions": []}))
    ui.propose()
    wait_for(app, lambda: not ui._pending and ui.advice is not None)
    assert ui.trial_table.rowCount() == 7 and ui.tabs.currentWidget() == ui.trial_panel
    assert "本地规则" in ui.trial_notice.text() and "未确认" in ui.status.text()
    assert ui.sources.rowCount() == 1 and not ui.apply_button.isEnabled()


def test_explicit_literature_search_refreshes_cached_results(dialog, monkeypatch):
    app, _, ui = dialog
    calls = lookup(monkeypatch)
    ui.propose(literature_only=True)
    wait_for(app, lambda: not ui._pending and ui.bundle is not None)
    ui.propose(literature_only=True)
    wait_for(app, lambda: not ui._pending and len(calls) == 2)


def test_existing_sources_can_be_used_without_new_literature_network_access(dialog, monkeypatch):
    from matwork.ai import operations
    app, window, ui = dialog
    calls = lookup(monkeypatch)
    monkeypatch.setattr(operations, "suggest_qe_parameters", lambda *a, **k: advice(window))
    ui.propose()
    wait_for(app, lambda: not ui._pending and ui.advice is not None)
    ui.network.setChecked(False)
    ui.propose()
    wait_for(app, lambda: not ui._pending and ui.advice is not None)
    assert len(calls) == 1 and ui.apply_button.isEnabled()
