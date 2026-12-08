"""Native render-quality controls must not change scientific geometry or view state."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest
from pydantic import ValidationError

from matwork.ui.appearance import ViewerAppearance, load_appearance_with_status, save_appearance


def test_old_appearance_keeps_custom_values_and_defaults_new_quality(tmp_path):
    (tmp_path / "appearance.json").write_text(json.dumps({
        "schema_version": 1, "theme": "dark", "viewer": {
            "background_color": "#203040", "representation": "sticks", "atom_scale": 1.3,
        },
    }), encoding="utf-8")
    settings, warning = load_appearance_with_status(tmp_path)
    assert warning is None
    assert settings.viewer.quality_preset == "scientific"
    assert settings.viewer.show_periodic_bonds is True
    assert settings.viewer.background_color == "#203040"
    assert settings.viewer.representation == "sticks"
    assert settings.viewer.atom_scale == 1.3
    save_appearance(tmp_path, settings.updated(viewer=settings.viewer.updated(quality_preset="presentation")))
    loaded, warning = load_appearance_with_status(tmp_path)
    assert warning is None
    assert loaded.viewer.quality_preset == "presentation"
    assert loaded.viewer.background_color == "#203040"


def test_unknown_quality_is_rejected_without_losing_saved_preferences():
    preferences = ViewerAppearance()
    with pytest.raises(ValidationError):
        preferences.updated(quality_preset="unbounded")
    assert preferences.quality_preset == "scientific"


gui_only = pytest.mark.skipif(os.environ.get("MATWORK_GUI_TESTS") != "1", reason="Requires native Qt/VTK")


@pytest.fixture
def viewer():
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from matwork.ui.viewer import StructureViewer

    app = QApplication.instance() or QApplication([])
    widget = StructureViewer()
    widget.resize(850, 580)
    widget.show()
    app.processEvents()
    QTest.qWait(60)
    yield app, widget
    widget.close()
    app.processEvents()


@gui_only
def test_quality_actions_preserve_model_selection_camera_and_custom_style(viewer):
    from matwork.science.structures import build_si_bulk, fix_sites

    app, widget = viewer
    structure = build_si_bulk()
    structure = fix_sites(structure, [structure.sites[0].atom_id], fixed=True)
    original = structure.model_dump(mode="json")
    widget.set_appearance(widget.appearance.updated(background_color="#ddeeff", color_scheme="element"))
    widget.set_structure(structure)
    app.processEvents()
    widget.select_ids([structure.sites[0].atom_id])
    camera = widget.renderer.GetActiveCamera()
    camera.Azimuth(17)
    state = (camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp(), camera.GetParallelScale())
    radii = widget._radii.copy()
    colors = widget._atom_actor.GetMapper().GetInput().GetPointData().GetScalars()
    from vtkmodules.util.numpy_support import vtk_to_numpy
    expected_colors = vtk_to_numpy(colors).copy()
    accepted = []
    widget.appearanceChanged.connect(accepted.append)
    polygon_counts = {}
    for preset in ("presentation", "performance", "scientific"):
        widget._quality_actions[preset].trigger()
        app.processEvents()
        assert widget.appearance.quality_preset == preset
        assert widget.selected_ids == {structure.sites[0].atom_id}
        assert widget._selection_actor is not None and widget._constraint_actor is not None
        assert widget.appearance.background_color == "#ddeeff"
        assert widget.appearance.color_scheme == "element"
        assert (camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp(), camera.GetParallelScale()) == state
        assert structure.model_dump(mode="json") == original
        np.testing.assert_array_equal(widget._radii, radii)
        np.testing.assert_array_equal(vtk_to_numpy(widget._atom_actor.GetMapper().GetInput().GetPointData().GetScalars()), expected_colors)
        source = widget._atom_actor.GetMapper().GetSource(0)
        polygon_counts[preset] = source.GetNumberOfPolys()
        assert bool(widget.renderer.GetUseSSAO()) == (preset == "presentation")
    assert polygon_counts["presentation"] > polygon_counts["scientific"] > polygon_counts["performance"]
    assert len(accepted) == 3


@gui_only
def test_periodic_connection_scope_is_explicit_and_reversible(viewer):
    from matwork.models import Site, Structure

    app, widget = viewer
    # Two Si atoms only connect through the x boundary: 1.5Å there, 3.5Å inside.
    structure = Structure(cell=((5, 0, 0), (0, 8, 0), (0, 0, 8)), pbc=(True, False, False),
                          sites=[Site(symbol="Si", position=(0.75, 4, 4)), Site(symbol="Si", position=(4.25, 4, 4))])
    original = structure.model_dump(mode="json")
    widget.set_structure(structure)
    app.processEvents()
    geometry, _ = widget._neighbour_geometry()
    periodic_endpoints = geometry[0].copy()
    assert len(periodic_endpoints) == 4
    widget._periodic_actions[False].trigger()
    app.processEvents()
    geometry, _ = widget._neighbour_geometry()
    assert len(geometry[0]) == 0
    assert "仅当前晶胞" in widget.info_button.toolTip()
    widget._periodic_actions[True].trigger()
    app.processEvents()
    geometry, _ = widget._neighbour_geometry()
    np.testing.assert_array_equal(geometry[0], periodic_endpoints)
    assert structure.model_dump(mode="json") == original


@gui_only
def test_large_scene_caps_detail_but_keeps_user_preset_and_ids(viewer):
    from matwork.science.structures import build_si_bulk, make_supercell

    app, widget = viewer
    widget.set_appearance(widget.appearance.updated(quality_preset="presentation"))
    widget.set_structure(build_si_bulk())
    app.processEvents()
    small_polys = widget._atom_actor.GetMapper().GetSource(0).GetNumberOfPolys()
    structure = make_supercell(build_si_bulk(), (11, 11, 11))
    widget.set_structure(structure)
    app.processEvents()
    assert len(structure.sites) > 10000
    assert widget.appearance.quality_preset == "presentation"
    assert widget._atom_actor.GetMapper().GetSource(0).GetNumberOfPolys() < small_polys / 3
    assert not widget.renderer.GetUseSSAO()
    assert widget._atom_actor.GetMapper().GetInput().GetNumberOfPoints() == len(structure.sites)
    assert len(widget._actors) <= 3
    assert "自动降低细节" in widget.info_button.toolTip()


@gui_only
def test_fit_cell_includes_vacuum_but_fit_atoms_does_not(viewer):
    from matwork.models import Site, Structure

    app, widget = viewer
    widget.set_structure(Structure(cell=((6, 0, 0), (0, 6, 0), (0, 0, 80)), pbc=(True, True, False),
                                   sites=[Site(symbol="Ga", position=(2, 2, 38)), Site(symbol="As", position=(3, 3, 40))]))
    app.processEvents()
    camera = widget.renderer.GetActiveCamera()
    widget.reset_camera()
    atoms_scale = camera.GetParallelScale()
    widget.fit_cell()
    cell_scale = camera.GetParallelScale()
    assert cell_scale > atoms_scale * 4
    bounds = widget._fit_bounds("cell")
    assert bounds[4] <= 0 and bounds[5] >= 80
    widget.reset_camera()
    assert camera.GetParallelScale() == pytest.approx(atoms_scale)


@gui_only
def test_quality_dialog_preview_cancel_retains_previous_settings(viewer):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from matwork.science.structures import build_si_bulk
    from matwork.ui.viewer import DisplaySettingsDialog

    app, widget = viewer
    widget.set_appearance(widget.appearance.updated(background_color="#112233"))
    widget.set_structure(build_si_bulk())
    app.processEvents()
    before = widget.display_settings()
    committed = []
    widget.appearanceChanged.connect(committed.append)
    observed = []

    def cancel_preview():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, DisplaySettingsDialog):
            dialog.quality.setCurrentIndex(dialog.quality.findData("presentation"))
            dialog.periodic.setCurrentIndex(dialog.periodic.findData(False))
            observed.append(widget.display_settings())
            dialog.reject()

    QTimer.singleShot(100, cancel_preview)
    widget.show_display_settings()
    assert observed[0]["quality_preset"] == "presentation"
    assert observed[0]["show_periodic_bonds"] is False
    assert widget.display_settings() == before
    assert not committed


@gui_only
def test_fine_wireframe_keeps_lines_free_of_surface_occlusion(viewer):
    from matwork.science.structures import build_si_bulk

    app, widget = viewer
    widget.set_appearance(widget.appearance.updated(quality_preset="presentation", representation="wireframe"))
    widget.set_structure(build_si_bulk())
    app.processEvents()
    assert not widget.renderer.GetUseSSAO()
    widget.representation_combo.setCurrentIndex(widget.representation_combo.findData("ball_and_stick"))
    app.processEvents()
    assert widget.renderer.GetUseSSAO()
