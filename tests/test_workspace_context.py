"""Scoped UI drafts use isolated settings files; no scientific state migration."""
import json

import pytest
from PySide6.QtCore import QSettings


def test_workspace_context_snapshot_and_explicit_structure_matching():
    from matwork.ui.context import WorkspaceContext
    context = WorkspaceContext(project_id="project-1", editing_structure_id="structure-1", viewed_run_id="run-1")
    assert context.page == "model"
    captured = context.snapshot()
    assert captured == ("project-1", "structure-1", "run-1", "model")
    assert context.matches("project-1")
    assert context.matches("project-1", "structure-1")
    assert not context.matches("project-2")
    assert not context.matches("project-1", None)
    context.editing_structure_id = "structure-2"
    assert context.snapshot() != captured
    assert captured[1] == "structure-1"
    context.editing_structure_id = None
    assert context.matches("project-1", None)
    assert WorkspaceContext().snapshot() == (None, None, None, "model")


@pytest.fixture
def drafts(tmp_path):
    from matwork.ui.context import DraftStore
    settings = QSettings(str(tmp_path / "isolated-drafts.ini"), QSettings.Format.IniFormat)
    settings.setValue("structure_parameters/structure-1", "original parameters")
    settings.setValue("research/requirements", "original global draft")
    return settings, DraftStore(settings)


def test_drafts_are_scoped_by_ids_and_never_write_legacy_parameters(drafts):
    settings, store = drafts
    store.save("research", {"requirements": "first"}, project_id="project-1", structure_id="structure-1")
    store.save("research", {"requirements": "second"}, project_id="project-2", structure_id="structure-1")
    store.save("model", "third", project_id="project-1", structure_id="structure-1")
    assert store.load("research", project_id="project-1", structure_id="structure-1") == {"requirements": "first"}
    assert store.load("research", project_id="project-2", structure_id="structure-1") == {"requirements": "second"}
    assert store.load("model", project_id="project-1", structure_id="structure-1") == "third"
    assert store.load("research", project_id="project-3", default="empty") == "empty"
    assert settings.value("structure_parameters/structure-1") == "original parameters"
    assert settings.value("research/requirements") == "original global draft"
    settings.sync()
    reopened = type(store)(QSettings(settings.fileName(), QSettings.Format.IniFormat))
    assert reopened.load("research", project_id="project-2", structure_id="structure-1") == {"requirements": "second"}


def test_draft_keys_escape_delimiters_and_distinguish_missing_ids(drafts):
    _, store = drafts
    keys = [store.key("scope/x", project_id="a/b", structure_id=None),
            store.key("scope", project_id="x/a/b", structure_id=None),
            store.key("scope/x", project_id="a/b", structure_id="_"),
            store.key("scope/x", project_id="a%2Fb", structure_id=None)]
    assert len(set(keys)) == len(keys)
    assert all(key.startswith("drafts/v1/") for key in keys)
    assert store.key("model") != store.key("model", project_id="_")


def test_invalid_draft_data_is_preserved_and_default_is_independent(drafts):
    settings, store = drafts
    key = store.key("model", project_id="project-1")
    for raw in ("broken", json.dumps({"schema_version": 99, "value": "future"})):
        settings.setValue(key, raw)
        value = store.load("model", project_id="project-1", default={"items": []})
        assert value == {"items": []}
        value["items"].append("local")
        assert store.load("model", project_id="project-1", default={"items": []}) == {"items": []}
        assert settings.value(key) == raw
    store.save("model", "accepted", project_id="project-1")
    with pytest.raises((ValueError, TypeError)):
        store.save("model", {"invalid": float("nan")}, project_id="project-1")
    assert store.load("model", project_id="project-1") == "accepted"
    store.remove("model", project_id="project-1")
    assert store.load("model", project_id="project-1") is None
    assert settings.value("structure_parameters/structure-1") == "original parameters"
