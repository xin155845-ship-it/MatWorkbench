"""Native multi-document and telemetry interactions, using labelled synthetic fixtures."""
import json
import os

import pytest
import test_product_ui
from test_product_ui import project_with_structure, wait_for

product = test_product_ui.product

pytestmark = pytest.mark.skipif(os.environ.get('MATWORK_GUI_TESTS') != '1', reason='Requires actual Qt desktop')


def test_documents_parameters_selection_close_and_reopen(product):
    from matwork.science.structures import build_si_bulk
    app, window, service = product
    project, first = project_with_structure(product)
    window.qe_ecut.setValue(55)
    second = service.save_structure(project['id'], build_si_bulk())
    window._structures[second.id] = second
    window._set_structure(second)
    window.qe_ecut.setValue(75)
    window._set_structure(first)
    assert window.qe_ecut.value() == 55
    window.viewer.select_ids([first.sites[0].atom_id])
    window.workspace.tile()
    window._set_structure(second)
    assert window.qe_ecut.value() == 75
    assert not window.viewer.selected_ids
    window._set_structure(first)
    assert window.viewer.selected_ids == {first.sites[0].atom_id}
    window.save_workspace()
    saved = json.loads(window.settings.value(f"documents/{project['id']}"))
    assert set(saved['ids']) == {first.id, second.id}
    assert saved['mode'] == 'tile'
    window.workspace.close_current()
    wait_for(app, lambda: len(window.workspace.viewers()) == 1)
    window._set_structure(first)
    assert len(window.workspace.viewers()) == 2
    assert window.qe_sections.count() == 6
    from PySide6.QtWidgets import QTabBar
    window.workspace.tabs()
    tab_bar = window.workspace.area.findChild(QTabBar)
    close_button = tab_bar.tabButton(tab_bar.currentIndex(), QTabBar.ButtonPosition.RightSide)
    if close_button is None:
        close_button = tab_bar.tabButton(tab_bar.currentIndex(), QTabBar.ButtonPosition.LeftSide)
    assert close_button is not None
    close_button.click()
    wait_for(app, lambda: len(window.workspace.viewers()) == 1)
    window._show_dock('parameters')
    assert not window.docks['parameters'].isFloating()


def test_monitor_ignores_old_run_and_keeps_actual_energy_text(product):
    from matwork.science.telemetry import snapshot
    app, window, service = product
    _, structure = project_with_structure(product)
    run = {'id': 'synthetic-current', 'state': 'RUNNING', 'engine': 'qe', 'request': {}}
    window.monitor.bind(run, structure)
    value = snapshot({'available': True, 'files': {'engine.stdout': {'text': 'iteration # 1\n total energy = -10 Ry\n'}}}, run, structure)
    window.monitor.update_snapshot(value)
    assert 'energy_ry' in window.monitor.energy_text.toPlainText()
    assert '-10 Ry' in window.monitor.raw_output.toPlainText()
    text = window.monitor.energy_text.toPlainText()
    window.monitor.update_snapshot({**value, 'run_id': 'old-run', 'energy_rows': []})
    assert window.monitor.energy_text.toPlainText() == text
    window.monitor.disconnected('synthetic disconnect')
    assert window.monitor.energy_text.toPlainText() == text


def test_builtin_library_import_and_mapping_in_actual_dialog(product):
    from matwork.ui.library import AssetLibraryDialog
    app, window, service = product
    _, structure = project_with_structure(product)
    dialog = AssetLibraryDialog(service, structure, 'PBE', window)
    dialog.show()
    wait_for(app, lambda: bool(dialog.items) and not dialog._pending)
    dialog.match_structure()
    assert 'nc-sr-05_pbe_standard-Si' in dialog.selected_ids
    dialog.import_selected(True)
    wait_for(app, lambda: not dialog._pending and bool(dialog.applied_mapping))
    asset = service.list_assets()[0]
    assert dialog.applied_mapping == {'Si': asset['id']}
    assert dialog.applied_functional == 'PBE'
    assert dialog.result() == dialog.DialogCode.Accepted


def test_parameter_advice_understands_passivation_species_label(product, tmp_path):
    import threading

    from matwork.ai.research import ResearchBundle
    from matwork.ui.workflows import ParameterAdviceDialog
    app, window, service = product
    _, structure = project_with_structure(product)
    structure.sites[0].symbol = 'H'
    structure.sites[0].species_label = 'H1'
    window._structure = structure
    source = tmp_path / 'synthetic-format-only-H1.UPF'
    source.write_text('<UPF><PP_HEADER element="H" pseudo_type="NC" functional="PBE" z_valence="0.75" '
                      'wfc_cutoff="80" rho_cutoff="320"/><PP_MESH/><PP_LOCAL/><PP_RHOATOM/></UPF>')
    window.qe_pseudos.setPlainText(f'H1={source}')
    window.qe_ecut.setValue(30)
    window.qe_rho.setValue(120)
    dialog = ParameterAdviceDialog(window)
    bundle = ResearchBundle(query='synthetic parameter metadata fixture', evidence=[], sent_to=[], retrieved_at='2026-01-01T00:00:00Z')
    advice, trials = dialog._generate_parameter_advice(bundle, None, '推荐截断能', set(), threading.Event())
    assert any(item.field == 'ecutwfc_ry' and item.after == 80 for item in advice.suggestions)
    assert trials
    dialog.reject()


def test_refined_dock_controls_preserve_native_behavior(product):
    app, window, service = product
    project_with_structure(product)
    window._apply_work_mode('monitor')
    dock = window.docks['live_chart']
    window._show_dock('live_chart')
    assert dock.more_button.menu() is not None
    dock.float_action.trigger()
    wait_for(app, dock.isFloating)
    assert dock.isVisible()
    dock.float_action.trigger()
    wait_for(app, lambda: not dock.isFloating())
    dock.hide_action.trigger()
    assert not dock.isVisible()
    window._show_dock('live_chart')
    assert dock.isVisible()
    assert not service.list_runs()


def test_workspace_capture_omits_occluded_native_document(product, tmp_path, monkeypatch):
    from matwork.science.structures import build_si_bulk
    app, window, service = product
    project, first = project_with_structure(product)
    second = service.save_structure(project['id'], build_si_bulk())
    window._structures[second.id] = second
    window._set_structure(second)
    window.workspace.tile()
    wait_for(app, lambda: all(view._initialized for view in window.workspace.viewers()))
    inactive = window.workspace.current_view()
    window._set_structure(first)
    window.workspace.tabs()
    app.processEvents()
    # Windows native child visibility can remain true while its MDI tab is covered.
    monkeypatch.setattr(inactive.vtk, 'isVisible', lambda: True)
    def must_not_capture(_path):
        raise AssertionError('An inactive document must not overwrite the active tab in an export')
    monkeypatch.setattr(inactive, 'save_image', must_not_capture)
    output = window.capture_screenshot(tmp_path / 'active-document.png')
    assert output.is_file()
