"""Embedded workflow regressions, isolated data and no scientific engine calls."""
from __future__ import annotations

import os
import threading

import pytest
from test_product_ui import NoEngineRuntime, wait_for

pytestmark = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt")


@pytest.fixture
def assistant_owner(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QWidget

    from matwork.backend.service import Service
    from matwork.models import WorkflowRequest
    from matwork.science.structures import build_si_bulk

    app = QApplication.instance() or QApplication([])
    service = Service(tmp_path / "data", runtime=NoEngineRuntime())
    owner = QWidget()
    owner.settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    owner.service = service
    owner._project_id = service.create_project("First project")["id"]
    owner._structure = service.save_structure(owner._project_id, build_si_bulk())
    owner._data_directory = lambda: service.data_dir
    owner._request = lambda: WorkflowRequest(project_id=owner._project_id, structure_id=owner._structure.id)
    owner.show()
    yield app, owner, service
    from PySide6.QtCore import QThreadPool
    QThreadPool.globalInstance().waitForDone(10000)
    app.processEvents()
    owner.close()


def test_project_and_structure_drafts_do_not_inherit_global_input(assistant_owner):
    from matwork.ui.research import ResearchDialog
    app, owner, service = assistant_owner
    owner.settings.setValue("draft/research_question", "private legacy input")
    first = ResearchDialog(owner)
    first.timer.stop()
    assert first.question.text() != "private legacy input"
    first.question.setText("project one unsent draft")
    first.reject()
    first_project, first_structure = owner._project_id, owner._structure
    owner._project_id = service.create_project("Second project")["id"]
    from matwork.science.structures import build_si_bulk
    owner._structure = service.save_structure(owner._project_id, build_si_bulk())
    second = ResearchDialog(owner)
    second.timer.stop()
    assert second.question.text() not in {"private legacy input", "project one unsent draft"}
    second.reject()
    owner._project_id, owner._structure = first_project, first_structure
    restored = ResearchDialog(owner)
    restored.timer.stop()
    assert restored.question.text() == "project one unsent draft"
    assert owner.settings.value("draft/research_question") == "private legacy input"
    restored.reject()


def test_legacy_input_requires_explicit_restore(assistant_owner):
    from matwork.ui.research import ResearchDialog
    _, owner, _ = assistant_owner
    owner.settings.setValue("draft/research_question", "legacy requirement")
    dialog = ResearchDialog(owner)
    dialog.timer.stop()
    assert dialog.question.text() != "legacy requirement"
    dialog.restore_legacy_draft.click()
    assert dialog.question.text() == "legacy requirement"
    dialog.reject()


def test_embedded_close_retains_input_and_owner_and_reopens_once(assistant_owner):
    from PySide6.QtWidgets import QDialog

    from matwork.ui.assistant import AssistantHost
    from matwork.ui.research import ResearchDialog
    app, owner, _ = assistant_owner
    host = AssistantHost(owner)
    host.show()
    dialog = ResearchDialog(owner)
    closed = []
    host.workflow_closed.connect(lambda workflow, result: closed.append((workflow, result)))
    assert host.open_workflow(dialog, "Research")
    dialog.question.setText("unfinished embedded input")
    assert not dialog.isWindow() and dialog.owner_window is owner
    assert host.close_current()
    assert closed == [(dialog, QDialog.DialogCode.Rejected)]
    assert host.current_workflow is None
    assert host.open_workflow(dialog, "Research again")
    assert dialog.question.text() == "unfinished embedded input"
    dialog.reject()
    app.processEvents()
    assert len(closed) == 2 and host.current_workflow is None
    host.close()


def test_research_creation_wait_cancel_keeps_record_trackable(assistant_owner, monkeypatch):
    from test_research_ui import add_asset
    from test_research_workflow import ResearchRuntime

    from matwork.ui.research import ResearchDialog
    app, owner, service = assistant_owner
    service.runtime = ResearchRuntime()
    add_asset(service, service.data_dir)
    dialog = ResearchDialog(owner)
    dialog.timer.stop()
    wait_for(app, lambda: not dialog._pending)
    entered, release = threading.Event(), threading.Event()
    plan = service.preview_research(dialog._request())
    identity = plan["id"]
    create = service.create_research

    def creating(plan):
        entered.set()
        release.wait(5)
        return create(plan)

    monkeypatch.setattr(service, "create_research", creating)
    dialog._submit(plan)
    wait_for(app, entered.is_set)
    try:
        dialog.cancel_pending()
        assert "已取消" not in dialog.status.text()
        assert "后台" in dialog.status.text()
        assert identity in dialog.status.text()
    finally:
        release.set()
    wait_for(app, lambda: not dialog._jobs)
    assert dialog.record["id"] == identity
    assert service.get_research(identity)["state"] == "RUNNING"
    assert identity in str(owner.settings.value(dialog.draft_key("research", "submission")))
    service.cancel_research(identity)
    dialog.reject()


def test_research_request_inherits_structure_and_reviewed_resources(assistant_owner):
    from matwork.models import MDSettings, QESettings, Resources
    from matwork.ui.research import ResearchDialog
    _, owner, _ = assistant_owner
    dialog = ResearchDialog(owner, qe=QESettings(ecutwfc_ry=65), md=MDSettings(temperature_k=450),
                            resources=Resources(mpi_ranks=3, max_attempt_seconds=720))
    dialog.timer.stop()
    request = dialog._request()
    assert request.structure_id == owner._structure.id
    assert request.qe.ecutwfc_ry == 65
    assert request.md is None
    assert request.resources.mpi_ranks == 3 and request.resources.max_attempt_seconds == 720
    dialog.kind.setCurrentIndex(dialog.kind.findData("md_check"))
    md_request = dialog._request()
    assert md_request.qe is None and md_request.md.temperature_k == 450
    dialog.reject()


def test_research_explicit_settings_do_not_require_a_valid_unrelated_form(assistant_owner):
    from matwork.models import MDSettings, QESettings, Resources
    from matwork.ui.research import ResearchDialog
    _, owner, _ = assistant_owner

    def invalid_form():
        raise ValueError("未完成的手工参数草稿")

    owner._request = invalid_form
    dialog = ResearchDialog(owner, qe=QESettings(ecutwfc_ry=75), md=MDSettings(), resources=Resources())
    dialog.timer.stop()
    assert dialog._request().qe.ecutwfc_ry == 75
    dialog.reject()


def test_research_reopen_keeps_submission_identity_and_explicit_settings(assistant_owner):
    import json

    from matwork.ui.research import ResearchDialog
    _, owner, _ = assistant_owner
    dialog = ResearchDialog(owner)
    dialog.timer.stop()
    dialog.question.setText("my retained research input")
    dialog.minutes.setValue(17)
    dialog.kind.setCurrentIndex(dialog.kind.findData("qe_convergence"))
    dialog.use_current.setChecked(False)
    dialog.md_check.setChecked(False)
    dialog.save_draft("research", "submission", json.dumps({"id": "saved-submission-123"}))
    dialog.reject()
    again = ResearchDialog(owner)
    again.timer.stop()
    assert again.minutes.value() == 17 and not again.use_current.isChecked()
    assert again.kind.currentData() == "qe_convergence" and not again.md_check.isChecked()
    assert again.submitting_research_id == "saved-submission-123"
    again.reject()


def test_builder_context_default_and_explicit_new_are_distinct(assistant_owner):
    from matwork.ui.workflows import StructureBuilderDialog
    _, owner, _ = assistant_owner
    contextual = StructureBuilderDialog(owner, use_current_structure=True)
    assert contextual.source_mode.currentData() == "current"
    contextual.reject()
    new = StructureBuilderDialog(owner)
    assert new.source_mode.currentData() == "recipe"
    new.reject()


def test_embedded_builder_reopens_live_preview_and_retained_plan(assistant_owner):
    from matwork.ui.assistant import AssistantHost
    from matwork.ui.workflows import StructureBuilderDialog
    app, owner, _ = assistant_owner
    host = AssistantHost(owner)
    host.show()
    dialog = StructureBuilderDialog(owner, use_current_structure=False)
    host.open_workflow(dialog)
    dialog.query.setText("Si金刚石体相，晶格常数5.43Å")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    structure_id = dialog.structure.id
    assert dialog.viewer.isVisible()
    host.close_current()
    host.open_workflow(dialog)
    assert dialog.viewer.isVisible()
    assert dialog.structure.id == structure_id and dialog.accept_structure.isEnabled()
    host.close_current()
    host.close()


def test_builder_generated_plan_and_result_have_readonly_restart_recovery(assistant_owner):
    from matwork.ui.workflows import StructureBuilderDialog
    app, owner, _ = assistant_owner
    dialog = StructureBuilderDialog(owner)
    dialog.query.setText("Si金刚石体相，晶格常数5.43Å")
    dialog.propose()
    wait_for(app, lambda: not dialog._pending and dialog.structure is not None)
    identity = dialog.structure.id
    dialog.reject()
    again = StructureBuilderDialog(owner)
    assert again.recovered_review.isReadOnly()
    assert identity in again.recovered_review.toPlainText()
    assert "Si金刚石体相" in again.recovered_review.toPlainText()
    assert again.structure is None and not again.accept_structure.isEnabled()
    again.reject()


def test_parameter_review_restart_retains_evidence_without_applying_stale_advice(assistant_owner):
    from PySide6.QtWidgets import QPlainTextEdit
    from test_product_ui import advice_for

    from matwork.ui.workflows import ParameterAdviceDialog
    _, owner, _ = assistant_owner
    owner.log_text = QPlainTextEdit()
    owner._asset_records = []
    owner._runs = []
    owner._selected_run = None
    dialog = ParameterAdviceDialog(owner)
    dialog.show_advice((None, advice_for(owner)))
    dialog.reject()
    again = ParameterAdviceDialog(owner)
    assert "UI protocol fixture" in again.recovered_review.toPlainText()
    assert "ecutwfc_ry" in again.recovered_review.toPlainText()
    assert again.advice is None and not again.apply_button.isEnabled()
    again.reject()


def test_early_literature_is_durable_before_ai_response_finishes(assistant_owner):
    from PySide6.QtWidgets import QPlainTextEdit
    from test_parameter_research_ui import sources

    from matwork.ui.workflows import ParameterAdviceDialog
    app, owner, _ = assistant_owner
    owner.log_text = QPlainTextEdit()
    owner._asset_records, owner._runs, owner._selected_run = [], [], None
    dialog = ParameterAdviceDialog(owner)
    release = threading.Event()
    dialog.start_job(lambda event: release.wait(5), lambda value: None)
    try:
        dialog.sources_received.emit(dialog._generation, (sources(), ("local",), "retained search"))
        again = ParameterAdviceDialog(owner)
        assert "Synthetic paper" in again.recovered_review.toPlainText()
        assert again.advice is None and not again.apply_button.isEnabled()
        again.reject()
    finally:
        release.set()
        wait_for(app, lambda: not dialog._jobs)
        dialog.reject()


def test_study_draft_reopens_same_candidates_in_its_structure(assistant_owner):
    from matwork.ui.study import ConvergenceStudyDialog
    app, owner, _ = assistant_owner
    dialog = ConvergenceStudyDialog(owner)
    dialog.timer.stop()
    dialog.variable.setCurrentIndex(dialog.variable.findData("ecutrho_ry"))
    dialog.values.setText("400, 520, 640")
    dialog.tolerance.setValue(.002)
    dialog.reject()
    again = ConvergenceStudyDialog(owner)
    again.timer.stop()
    assert again.variable.currentData() == "ecutrho_ry"
    assert again.parsed_values() == [400, 520, 640] and again.tolerance.value() == .002
    again.reject()


def test_study_candidates_stay_bound_to_captured_structure_after_project_change(assistant_owner):
    from matwork.ui.study import ConvergenceStudyDialog
    _, owner, _ = assistant_owner
    dialog = ConvergenceStudyDialog(owner)
    dialog.timer.stop()
    owner._structure = None
    dialog.variable.setCurrentIndex(dialog.variable.findData("kpoints"))
    assert dialog.parsed_values() == [[4, 4, 4], [6, 6, 6], [8, 8, 8], [10, 10, 10]]
    dialog.reject()


@pytest.mark.parametrize("workflow", ["research", "study"])
def test_malformed_form_draft_is_recoverable_without_constructor_crash(assistant_owner, workflow):
    from matwork.ui.research import ResearchDialog
    from matwork.ui.study import ConvergenceStudyDialog
    _, owner, _ = assistant_owner
    kind = ResearchDialog if workflow == "research" else ConvergenceStudyDialog
    original = kind(owner)
    original.timer.stop()
    key = original.draft_key(workflow, "form")
    original.reject()
    owner.settings.setValue(key, "[1]")
    again = kind(owner)
    again.timer.stop()
    assert owner.settings.value(key) == "[1]"
    assert "草稿" in again.status.text()
    again.reject()
