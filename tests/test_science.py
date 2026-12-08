"""Geometry regression tests use real ASE transformations, not engine mocks."""
import numpy as np
import pytest
from ase import Atoms

from matwork.science.structures import (
    build_si_bulk,
    build_si_slab,
    delete_sites,
    fix_sites,
    from_ase,
    make_supercell,
    read_structure,
    to_ase,
    translate_sites,
    validate_structure,
    write_structure,
)


def test_bulk_geometry_and_identity_roundtrip():
    struct = build_si_bulk()
    assert len(struct.sites) == 8
    assert np.allclose(np.diag(struct.cell), 5.43)
    struct.sites[0].fixed = (True, False, True)
    result = from_ase(to_ase(struct), "roundtrip", parent_id=struct.id)
    assert [s.atom_id for s in result.sites] == [s.atom_id for s in struct.sites]
    assert result.sites[0].fixed == (True, False, True)
    assert result.parent_id == struct.id


@pytest.mark.parametrize("seed", ["ideal", "dimer", "buckled"])
def test_actual_slab_planes_vacuum_constraints(seed):
    struct = build_si_slab(layers=8, vacuum=15, reconstruction=seed)
    z = np.asarray([s.position[2] for s in struct.sites])
    assert len(struct.sites) == 16
    assert np.isclose(struct.cell[2][2] - np.ptp(z), 15)
    assert np.isclose(z.min(), 7.5)
    # Buckling splits the top/bottom reference atomic planes: retain parent plane labels.
    assert set(struct.metadata["plane_indices"]) == set(range(8))
    assert sum(all(s.fixed) for s in struct.sites) == 4
    if seed == "ideal":
        assert len(np.unique(np.round(z, 8))) == 8
    assert struct.metadata["optimized"] is False
    assert validate_structure(struct).valid


def test_dimer_seed_shortens_surface_pair():
    seed = build_si_slab(reconstruction="dimer")
    p = np.asarray([s.position for s in seed.sites])
    assert np.isclose(np.linalg.norm(p[0] - p[1]), 2.4)
    with pytest.raises(ValueError):
        build_si_slab(layers=7, reconstruction="dimer")
    with pytest.raises(ValueError):
        build_si_slab(repeat=(1, 1), reconstruction="buckled")


def test_revisions_preserve_ids_and_do_not_mutate_original():
    source = build_si_bulk()
    atom_id = source.sites[0].atom_id
    fixed = fix_sites(source, [atom_id])
    moved = translate_sites(fixed, [atom_id], (0.02, 0, 0))
    assert fixed.id != source.id and fixed.parent_id == source.id
    assert moved.sites[0].atom_id == atom_id
    assert source.sites[0].fixed == (False, False, False)
    assert np.isclose(moved.sites[0].position[0] - source.sites[0].position[0], .02)
    deleted = delete_sites(moved, [atom_id])
    assert atom_id not in [s.atom_id for s in deleted.sites]
    with pytest.raises(ValueError):
        delete_sites(source, [s.atom_id for s in source.sites])
    with pytest.raises(ValueError):
        translate_sites(source, ["unknown"], (0, 0, 0))


def test_supercell_has_unique_ids_constraint_mapping():
    source = build_si_bulk()
    source.sites[0].fixed = (True, False, True)
    result = make_supercell(source, (2, 1, 1))
    assert len(result.sites) == 16
    assert len({s.atom_id for s in result.sites}) == 16
    assert result.sites[0].atom_id == source.sites[0].atom_id
    assert result.sites[8].fixed == (True, False, True)
    assert result.metadata["atom_parent_ids"][result.sites[8].atom_id] == source.sites[0].atom_id
    assert np.allclose(result.cell[0], np.asarray(source.cell[0]) * 2)


def test_json_and_extxyz_roundtrip(tmp_path):
    source = fix_sites(build_si_bulk(), [])
    source.sites[0].fixed = (True, False, True)
    for ext in ["json", "extxyz"]:
        path = tmp_path / f"structure.{ext}"
        write_structure(source, path)
        imported = read_structure(path)
        assert np.allclose(imported.cell, source.cell)
        assert np.allclose([s.position for s in imported.sites], [s.position for s in source.sites])
        assert [s.atom_id for s in imported.sites] == [s.atom_id for s in source.sites]
        assert imported.sites[0].fixed == source.sites[0].fixed


def test_nonorthogonal_geometry_and_overlap_validation():
    source = build_si_bulk(cubic=False)
    assert len(source.sites) == 2
    assert validate_structure(source).valid
    source.sites[1].position = source.sites[0].position
    report = validate_structure(source)
    assert not report.valid
    assert any(c.code == "ATOM_OVERLAP" for c in report.checks)
    # A molecule with no cell is preserved without inventing periodic boundaries.
    molecule = from_ase(Atoms("H2", positions=[[0, 0, 0], [.74, 0, 0]]), "H2")
    assert molecule.pbc == (False, False, False)
    assert validate_structure(molecule).valid


def test_slab_coordination_matches_diamond_cut_not_stacked_sheets():
    from ase.neighborlist import neighbor_list
    struct = build_si_slab(layers=8, repeat=(4, 3), central_fixed_layers=0)
    atoms = to_ase(struct)
    i, distances = neighbor_list("id", atoms, cutoff=2.5)
    counts = np.bincount(i, minlength=len(atoms))
    plane = np.asarray(struct.metadata["plane_indices"])
    assert np.all(counts[(plane > 0) & (plane < 7)] == 4)
    assert np.all(counts[(plane == 0) | (plane == 7)] == 2)
    assert np.allclose(distances, 5.43 * np.sqrt(3) / 4)


def test_triclinic_pbc_detects_cross_boundary_overlap_without_wrapping_source():
    atoms = Atoms("Si2", scaled_positions=[[0, 0, 0], [.9999, 0, 0]],
                  cell=[[4, 0, 0], [1.5, 4, 0], [.7, .8, 4]], pbc=True)
    struct = from_ase(atoms, "triclinic boundary overlap")
    original = [site.position for site in struct.sites]
    report = validate_structure(struct)
    assert any(check.code == "ATOM_OVERLAP" for check in report.checks)
    assert [site.position for site in struct.sites] == original
    struct.pbc = (False, False, False)
    assert validate_structure(struct).valid


def test_identity_and_partial_constraints_survive_extxyz_supercell(tmp_path):
    source = build_si_bulk(cubic=False)
    source.sites[0].fixed = (True, False, True)
    source.sites[1].fixed = (False, True, False)
    expanded = make_supercell(source, (2, 2, 1))
    path = tmp_path / "mapped.extxyz"
    write_structure(expanded, path)
    restored = read_structure(path)
    assert [site.atom_id for site in restored.sites] == [site.atom_id for site in expanded.sites]
    assert [site.fixed for site in restored.sites] == [site.fixed for site in expanded.sites]
    assert np.allclose(to_ase(restored).get_all_distances(mic=True), to_ase(expanded).get_all_distances(mic=True))
    assert len(set(site.atom_id for site in restored.sites)) == len(restored.sites)


def test_unsupported_constraint_cannot_silently_be_lost():
    from ase.constraints import FixBondLength
    atoms = Atoms("H2", positions=[[0, 0, 0], [.74, 0, 0]])
    atoms.set_constraint(FixBondLength(0, 1))
    with pytest.raises(ValueError, match="FixBondLengths"):
        from_ase(atoms, "constrained molecule")
