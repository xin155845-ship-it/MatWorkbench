"""Numerical contracts for the actual ASE-backed editing pipeline."""
import numpy as np
import pytest
from pydantic import ValidationError

from matwork.science.modeling import (
    Selector,
    StructurePlan,
    describe_plan,
    execute_plan,
    resolve_selection,
)
from matwork.science.recipes import StructureRecipe, build_recipe
from matwork.science.structures import build_si_bulk, build_si_slab, from_ase, to_ase


def plan(*operations, recipe=None):
    return StructurePlan.model_validate({"source": "recipe" if recipe else "current",
        "recipe": recipe, "operations": list(operations)})


def si_recipe(**changes):
    return {"kind": "bulk", "material": "Si", "crystal": "diamond", "a_angstrom": 5.43, **changes}


def edit(structure, *operations):
    return execute_plan(plan(*operations), structure)


def test_si111_cut_has_analytic_cell_area_layer_spacing_total_gap_and_lineage():
    original = build_recipe(StructureRecipe.model_validate(si_recipe()))
    original.sites[0].fixed = (True, True, True)
    snapshot = original.model_dump_json()
    result = edit(original, {"op": "cleave", "miller": [1, 1, 1],
        "layers": 6, "vacuum_gap_angstrom": 18.0})
    positions = np.array([site.position for site in result.sites])
    cell = np.array(result.cell)
    spacing = 5.43 / np.sqrt(3)
    assert len(result.sites) == 48 and result.pbc == (True, True, False)
    assert np.linalg.norm(np.cross(cell[0], cell[1])) == pytest.approx(5.43 ** 2 * np.sqrt(3))
    assert np.ptp(positions[:, 2]) == pytest.approx((6 - .25) * spacing)
    assert positions[:, 2].min() == pytest.approx(9)
    assert cell[2, 2] - positions[:, 2].max() == pytest.approx(9)
    heights = np.unique(np.round(positions[:, 2], 8))
    assert len(heights) == 12
    assert np.allclose(np.diff(heights)[::2], .75 * spacing)
    assert np.allclose(np.diff(heights)[1::2], .25 * spacing)
    assert result.metadata["atomic_planes"] == 12
    assert result.metadata["equivalent_layers"] == 6
    assert sum(all(site.fixed) for site in result.sites) == 6
    assert len({site.atom_id for site in result.sites}) == 48
    assert {site.atom_id for site in original.sites} <= {site.atom_id for site in result.sites}
    assert len(result.metadata["atom_parent_ids"]) == 48
    assert result.parent_id == original.id
    assert original.model_dump_json() == snapshot
    assert "极性" in result.metadata["notice"]


@pytest.mark.parametrize("miller", [[0, 0, 1], [1, 1, 0], [-1, 1, 1], [3, 2, 1]])
def test_cleave_other_valid_miller_planes_preserves_density_and_requested_gap(miller):
    result = execute_plan(plan({"op": "cleave", "miller": miller, "layers": 3,
                               "vacuum_gap_angstrom": 15.0}, recipe=si_recipe()))
    assert len(result.sites) == 24
    assert result.metadata["vacuum_gap_angstrom"] == pytest.approx(15)
    assert result.parent_id is None
    assert result.metadata["geometry_checks"]
    assert not any(check["level"] == "error" for check in result.metadata["geometry_checks"])


def test_conventional_cell_and_partial_constraints_required_for_cut():
    primitive = build_recipe(StructureRecipe.model_validate(si_recipe(cubic=False)))
    operation = {"op": "cleave", "miller": [1, 1, 1], "layers": 2, "vacuum_gap_angstrom": 15.0}
    with pytest.raises(ValueError, match="常规晶胞"):
        edit(primitive, operation)
    with pytest.raises(ValueError, match="常规晶胞"):
        edit(build_si_bulk(cubic=False), operation)
    legacy = build_si_bulk(cubic=False)
    legacy.metadata = {"kind": "bulk", "builder": "ase.bulk", "a_angstrom": 5.43}
    with pytest.raises(ValueError, match="常规晶胞"):
        edit(legacy, operation)
    # The provenance warning must survive a prior edit in the same plan.
    with pytest.raises(ValueError, match="常规晶胞"):
        edit(primitive, {"op": "strain", "percent": [1.0, 0.0, 0.0]}, operation)
    bulk = build_si_bulk()
    bulk.sites[0].fixed = (True, False, False)
    with pytest.raises(ValueError, match="部分方向固定"):
        edit(bulk, operation)
    with pytest.raises(ValueError, match="三维周期"):
        edit(build_si_slab(), operation)


def test_multistep_keeps_original_parent_ids_and_constraint_mask_with_unique_duplicates():
    original = build_si_bulk()
    original.sites[1].fixed = (True, False, True)
    snapshot = original.model_dump_json()
    result = edit(original,
        {"op": "supercell", "repeat": [2, 1, 1]},
        {"op": "substitute", "selection": {"mode": "indices", "indices": [2]}, "element": "P"},
        {"op": "delete", "selection": {"mode": "indices", "indices": [3]}},
        {"op": "translate", "selection": {"mode": "all"}, "delta_angstrom": [0.1, 0.0, 0.0]})
    assert len(result.sites) == 15 and result.parent_id == original.id
    assert result.sites[1].atom_id == original.sites[1].atom_id
    assert result.sites[1].symbol == "P" and result.sites[1].fixed == (True, False, True)
    assert result.sites[8].fixed == (True, False, True)  # copy of original site 2
    assert len({site.atom_id for site in result.sites}) == 15
    assert original.sites[2].atom_id not in result.metadata["atom_parent_ids"]
    assert [step["affected_atoms"] for step in result.metadata["modeling_steps"]] == [8, 1, 1, 15]
    assert original.model_dump_json() == snapshot


def test_strain_scales_lattice_vectors_and_keeps_fractional_coordinates_and_fixed_masks():
    original = build_si_bulk(cubic=False)
    original.metadata["a_angstrom"] = 5.43
    original.metadata["minimum_neighbor_distance_angstrom"] = -1
    original.sites[0].fixed = (False, True, False)
    before_cell = np.array(original.cell)
    before_positions = np.array([site.position for site in original.sites])
    result = edit(original, {"op": "strain", "percent": [2.0, -3.0, 4.0]})
    after_cell = np.array(result.cell)
    after_positions = np.array([site.position for site in result.sites])
    assert np.allclose(after_cell, before_cell * np.array([1.02, .97, 1.04])[:, None])
    assert np.allclose(before_positions @ np.linalg.inv(before_cell),
                       after_positions @ np.linalg.inv(after_cell))
    assert np.linalg.det(after_cell) / np.linalg.det(before_cell) == pytest.approx(1.02 * .97 * 1.04)
    assert result.sites[0].fixed == (False, True, False)
    assert "a_angstrom" not in result.metadata and "minimum_neighbor_distance_angstrom" not in result.metadata
    assert result.metadata["modeling_source_geometry"]["a_angstrom"] == 5.43


def test_vacuum_is_normal_gap_for_rotated_skew_slab_and_preserves_internal_geometry():
    atoms = to_ase(build_si_slab())
    atoms.set_constraint()
    angle = .41
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                         [-np.sin(angle), 0, np.cos(angle)]])
    atoms.positions[:] = atoms.positions @ rotation
    cell = atoms.cell.array @ rotation
    cell[2] += .3 * cell[0]
    atoms.set_cell(cell)
    original = from_ase(atoms, "rotated slab")
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    result = edit(original, {"op": "vacuum", "gap_angstrom": 23.0})
    new_cell = np.array(result.cell)
    new_positions = np.array([site.position for site in result.sites])
    heights = new_positions @ normal
    assert new_cell[2] @ normal - np.ptp(heights) == pytest.approx(23)
    assert min(heights) == pytest.approx(11.5)
    assert np.allclose(new_positions - new_positions[0], atoms.positions - atoms.positions[0])
    assert np.allclose(new_cell[2] - (new_cell[2] @ normal) * normal,
                       cell[2] - (cell[2] @ normal) * normal)
    assert result.metadata["vacuum_gap_angstrom"] == pytest.approx(23)
    assert result.metadata["surface_area_angstrom2"] == pytest.approx(np.linalg.norm(np.cross(cell[0], cell[1])))
    assert [site.fixed for site in result.sites] == [site.fixed for site in original.sites]


def test_surface_layer_selection_is_geometric_and_recomputed_after_deletion():
    original = build_si_slab(layers=8, repeat=(2, 1), central_fixed_layers=0)
    result = edit(original,
        {"op": "delete", "selection": {"mode": "top", "layers": 1}},
        {"op": "fix", "selection": {"mode": "bottom", "layers": 2}, "fixed": True})
    assert len(result.sites) == 14 and result.metadata["atomic_planes"] == 7
    assert sum(all(site.fixed) for site in result.sites) == 4
    heights = np.array([site.position[2] for site in result.sites])
    fixed_heights = [site.position[2] for site in result.sites if all(site.fixed)]
    assert max(fixed_heights) == pytest.approx(sorted(set(heights))[1])
    assert "plane_indices" not in result.metadata
    assert "central_fixed_planes" not in result.metadata
    with pytest.raises(ValueError, match="7个原子平面"):
        resolve_selection(result, {"mode": "bottom", "layers": 8})


def test_wrapping_only_changes_periodic_directions_without_moving_fixed_atoms_back():
    original = build_si_slab(central_fixed_layers=0)
    original.sites[0].fixed = (True, True, True)
    result = edit(original,
        {"op": "translate", "selection": {"mode": "all"}, "delta_angstrom": [20.0, -20.0, 30.0]},
        {"op": "wrap"})
    coordinates = np.array([site.position for site in result.sites])
    original_positions = np.array([site.position for site in original.sites])
    assert np.allclose(coordinates[:, 2], original_positions[:, 2] + 30)
    assert coordinates[:, 0].min() >= -1e-6 and coordinates[:, 0].max() < result.cell[0][0]
    assert coordinates[:, 1].min() >= -1e-6 and coordinates[:, 1].max() < result.cell[1][1]
    assert result.sites[0].fixed == (True, True, True)
    assert result.metadata["vacuum_gap_angstrom"] == pytest.approx(15)


def test_substitution_selects_element_preserves_sites_and_reports_real_change_count():
    original = build_recipe(StructureRecipe.model_validate({"kind": "bulk", "material": "GaAs",
        "crystal": "zincblende", "a_angstrom": 5.65}))
    result = edit(original, {"op": "substitute", "selection": {"mode": "element", "element": "Ga"},
                             "element": "Al"})
    assert {site.symbol for site in result.sites} == {"Al", "As"}
    assert [site.atom_id for site in result.sites] == [site.atom_id for site in original.sites]
    assert [site.position for site in result.sites] == [site.position for site in original.sites]
    assert result.metadata["modeling_steps"][0]["affected_atoms"] == 4
    assert result.metadata["modeling_source_geometry"]["recipe"]["material"] == "GaAs"
    no_change = edit(result, {"op": "substitute", "selection": {"mode": "element", "element": "Al"}, "element": "Al"})
    assert no_change.metadata["modeling_steps"][0]["affected_atoms"] == 0


def test_oversize_is_rejected_before_ase_allocation(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("allocation happened before count check")
    original = build_si_bulk()
    monkeypatch.setattr("matwork.science.modeling.make_supercell", unexpected)
    with pytest.raises(ValueError, match="5000"):
        edit(original, {"op": "supercell", "repeat": [40, 40, 40]})
    # 216 atoms in a valid starting bulk -> 8640 in the cut, before ASE surface.
    original = build_recipe(StructureRecipe.model_validate(si_recipe(repeat=[3, 3, 3])))
    monkeypatch.setattr("matwork.science.modeling.surface", unexpected)
    with pytest.raises(ValueError, match="5000"):
        edit(original, {"op": "cleave", "miller": [1, 1, 1], "layers": 40, "vacuum_gap_angstrom": 15.0})


def test_invalid_geometry_rolls_back_input_and_rejects_whole_plan():
    original = build_si_bulk()
    snapshot = original.model_dump_json()
    delta = list(np.array(original.sites[1].position) - np.array(original.sites[0].position))
    with pytest.raises(ValueError, match="第2步.*几何校验"):
        edit(original, {"op": "fix", "selection": {"mode": "indices", "indices": [2]}, "fixed": True},
             {"op": "translate", "selection": {"mode": "indices", "indices": [1]}, "delta_angstrom": delta})
    assert original.model_dump_json() == snapshot


@pytest.mark.parametrize("operation", [
    {"op": "delete", "selection": {"mode": "all"}},
    {"op": "delete", "selection": {"mode": "indices", "indices": [9]}},
    {"op": "substitute", "selection": {"mode": "element", "element": "O"}, "element": "N"},
    {"op": "vacuum", "gap_angstrom": 20.0},
    {"op": "fix", "selection": {"mode": "bottom", "layers": 1}, "fixed": True},
])
def test_semantically_invalid_operations_fail_without_mutation(operation):
    original = build_si_bulk()
    snapshot = original.model_dump_json()
    with pytest.raises(ValueError):
        edit(original, operation)
    assert original.model_dump_json() == snapshot


def test_nonperiodic_slab_repetition_along_vacuum_is_rejected():
    with pytest.raises(ValueError, match="沿真空方向"):
        edit(build_si_slab(), {"op": "supercell", "repeat": [1, 1, 2]})


def test_slab_edit_cannot_hide_nonpositive_gap_behind_nonperiodic_boundary_condition():
    original = build_si_slab()
    with pytest.raises(ValueError, match="总真空间隙必须为正"):
        edit(original, {"op": "translate", "selection": {"mode": "top", "layers": 1},
                        "delta_angstrom": [0.0, 0.0, 30.0]})


@pytest.mark.parametrize("selection", [
    {"mode": "all", "layers": 1}, {"mode": "indices", "indices": [1, 1]},
    {"mode": "indices", "indices": [0]}, {"mode": "indices", "indices": [True]},
    {"mode": "indices", "indices": []}, {"mode": "indices", "indices": [1], "element": "Si"},
    {"mode": "top"}, {"mode": "bottom", "layers": 101},
    {"mode": "element", "element": "X"}, {"mode": "element", "element": "silicon"},
])
def test_selector_contract_rejects_ambiguous_or_invalid_input(selection):
    with pytest.raises(ValidationError):
        Selector.model_validate(selection)


@pytest.mark.parametrize("operation", [
    {"op": "supercell", "repeat": [True, 2, 1]},
    {"op": "cleave", "miller": [0, 0, 0], "layers": 3, "vacuum_gap_angstrom": 15.0},
    {"op": "cleave", "miller": [2, 2, 2], "layers": 3, "vacuum_gap_angstrom": 15.0},
    {"op": "cleave", "miller": [4, 1, 0], "layers": 3, "vacuum_gap_angstrom": 15.0},
    {"op": "strain", "percent": [21.0, 0.0, 0.0]},
    {"op": "strain", "percent": [float("nan"), 0.0, 0.0]},
    {"op": "translate", "selection": {"mode": "all"}, "delta_angstrom": [float("inf"), 0.0, 0.0]},
    {"op": "vacuum", "gap_angstrom": 1.0}, {"op": "wrap", "code": "exec()"},
    {"op": "python", "code": "print(1)"},
])
def test_plan_schema_blocks_unsafe_or_invalid_operations(operation):
    with pytest.raises(ValidationError):
        plan(operation)


def test_source_contract_step_limit_and_current_snapshot_required():
    with pytest.raises(ValidationError):
        StructurePlan.model_validate({"source": "recipe"})
    with pytest.raises(ValidationError):
        StructurePlan.model_validate({"source": "current", "recipe": si_recipe()})
    with pytest.raises(ValidationError, match="至少需要一个"):
        StructurePlan.model_validate({"source": "current"})
    with pytest.raises(ValidationError):
        plan(*[{"op": "wrap"}] * 13)
    with pytest.raises(ValueError, match="需要当前结构"):
        execute_plan(plan({"op": "wrap"}))


def test_execution_revalidates_unsafe_model_copies_and_mutable_nested_lists():
    valid = plan({"op": "supercell", "repeat": [2, 1, 1]})
    bad_operation = valid.operations[0].model_copy(update={"repeat": [0, 1, 1]})
    poisoned = valid.model_copy(update={"operations": [bad_operation]})
    with pytest.raises(ValidationError):
        execute_plan(poisoned, build_si_bulk())
    valid.operations[0].repeat[0] = True
    with pytest.raises(ValidationError):
        execute_plan(valid, build_si_bulk())


def test_edit_metadata_explains_plan_as_unrelaxed_geometry_and_static_summary_is_reviewable():
    proposal = plan({"op": "cleave", "miller": [1, 1, 1], "layers": 3, "vacuum_gap_angstrom": 15.0},
        {"op": "fix", "selection": {"mode": "bottom", "layers": 2}, "fixed": True}, recipe=si_recipe())
    texts = describe_plan(proposal)
    assert "等价层" in texts[1] and "总真空间隙15" in texts[1]
    result = execute_plan(proposal)
    assert result.metadata["modeling_plan"] == proposal.model_dump()
    assert result.metadata["optimized"] is False
    assert result.metadata["scientific_validation"] == "geometry_sanity_only_not_energy_or_stability"
    assert result.metadata["modeling_steps"][1]["affected_atoms"] == 8
    assert result.metadata["modeling_summary"] == texts


def test_external_untyped_metadata_is_not_trusted_as_builder_state():
    original = build_si_bulk()
    original.metadata.update({"recipe": "foreign payload", "modeling_source_geometry": "foreign payload",
                              "atom_parent_ids": "foreign payload"})
    result = edit(original, {"op": "cleave", "miller": [1, 1, 0], "layers": 2, "vacuum_gap_angstrom": 15.0})
    assert len(result.sites) == 16
    assert isinstance(result.metadata["modeling_source_geometry"], dict)

