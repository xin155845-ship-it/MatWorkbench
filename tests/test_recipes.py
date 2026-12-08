"""Geometry and scope tests use actual ASE builders, never invented coordinates."""
import numpy as np
import pytest
from pydantic import ValidationError

from matwork.science.recipes import StructureRecipe, build_recipe
from matwork.science.structures import to_ase


def recipe(**changes):
    return StructureRecipe.model_validate({"kind": "bulk", "material": "Si", "crystal": "diamond",
        "a_angstrom": 5.43, **changes})


def test_si_conventional_and_primitive_supercells_and_real_bonds():
    result = build_recipe(recipe(repeat=[2, 1, 1]))
    assert len(result.sites) == 16 and result.pbc == (True, True, True)
    assert np.allclose(np.linalg.norm(result.cell, axis=1), [10.86, 5.43, 5.43])
    assert result.metadata["minimum_neighbor_distance_angstrom"] == pytest.approx(5.43 * np.sqrt(3) / 4)
    assert result.metadata["optimized"] is False
    assert len(build_recipe(recipe(cubic=False)).sites) == 2


def test_si001_layer_vacuum_convention_and_fixed_planes():
    result = build_recipe(recipe(kind="si001_slab", cubic=False, repeat=[2, 2, 1],
        atomic_planes=8, vacuum_gap_angstrom=16.0, central_fixed_planes=2))
    atoms = to_ase(result)
    assert len(atoms) == 32 and result.pbc == (True, True, False)
    assert len(np.unique(np.round(atoms.positions[:, 2], 8))) == 8
    assert atoms.cell[2, 2] - np.ptp(atoms.positions[:, 2]) == pytest.approx(16)
    assert sum(all(s.fixed) for s in result.sites) == 8
    assert result.metadata["reconstruction_seed"] == "ideal"


def test_compound_crystals_require_explicit_physical_parameters():
    gaas = build_recipe(recipe(material="GaAs", crystal="zincblende", a_angstrom=5.65))
    assert len(gaas.sites) == 8 and {s.symbol for s in gaas.sites} == {"Ga", "As"}
    gan = build_recipe(recipe(material="GaN", crystal="wurtzite", a_angstrom=3.19,
        c_angstrom=5.19, u=0.377, cubic=False))
    assert len(gan.sites) == 4 and {s.symbol for s in gan.sites} == {"Ga", "N"}
    for change in ({"material": "GaN", "crystal": "wurtzite"}, {"material": "Si", "crystal": "wurtzite"}):
        with pytest.raises(ValidationError):
            recipe(**change)


@pytest.mark.parametrize("change", [{"repeat": [True, 1, 1]}, {"repeat": [1, 2]},
    {"repeat": [40, 40, 40]}, {"a_angstrom": float("nan")}, {"code": "exec()"},
    {"atomic_planes": 8}, {"vacuum_gap_angstrom": 15.0}])
def test_invalid_oversized_or_unrecognised_recipe_rejected(change):
    with pytest.raises(ValidationError):
        recipe(**change)


def test_unsafe_model_copy_still_revalidated_at_execution():
    poisoned = recipe().model_copy(update={"repeat": [1000, 1000, 1000]})
    with pytest.raises(ValidationError):
        build_recipe(poisoned)


@pytest.mark.parametrize("material,crystal,a", [("Ge", "diamond", 5.66), ("C", "diamond", 3.57),
    ("SiC", "zincblende", 4.36), ("AlAs", "zincblende", 5.66), ("InP", "zincblende", 5.87)])
def test_extended_cubic_materials_use_explicit_parameters_and_analytic_nearest_distance(material, crystal, a):
    result = build_recipe(recipe(material=material, crystal=crystal, a_angstrom=a))
    atoms = to_ase(result)
    assert len(atoms) == 8 and atoms.cell.volume == pytest.approx(a ** 3)
    assert result.metadata["minimum_neighbor_distance_angstrom"] == pytest.approx(a * np.sqrt(3) / 4)
    assert result.metadata["recipe"]["material"] == material


def test_aln_wurtzite_keeps_supplied_internal_coordinate_and_requires_c_and_u():
    result = build_recipe(recipe(material="AlN", crystal="wurtzite", a_angstrom=3.11,
        c_angstrom=4.98, u=.382, cubic=False))
    atoms = to_ase(result)
    assert len(atoms) == 4 and set(atoms.get_chemical_symbols()) == {"Al", "N"}
    assert atoms.cell.volume == pytest.approx(np.sqrt(3) / 2 * 3.11 ** 2 * 4.98)
    assert np.allclose(sorted(atoms.get_scaled_positions()[:, 2]), [0, .118, .5, .618])
    for change in ({"c_angstrom": None}, {"u": None}, {"cubic": True}):
        with pytest.raises(ValidationError):
            recipe(material="AlN", crystal="wurtzite", a_angstrom=3.11,
                   **({"c_angstrom": 4.98, "u": .382, "cubic": False} | change))
