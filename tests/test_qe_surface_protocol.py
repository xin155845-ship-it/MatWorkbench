"""Surface protocols must preserve physical species and place corrections in vacuum."""

import numpy as np
import pytest
from pydantic import ValidationError

from matwork.models import QESettings, Site, Structure
from matwork.science.engines import generate_qe
from matwork.science.parsers import parse_qe
from matwork.science.structures import make_supercell


def slab():
    return Structure(
        cell=((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 25.0)),
        pbc=(True, True, False),
        sites=[
            Site(symbol="H", position=(1.0, 1.0, 8.0), species_label="H1", fixed=(True, True, True)),
            Site(symbol="H", position=(1.0, 1.0, 10.0)),
            Site(symbol="Ga", position=(1.0, 1.0, 12.0), species_label="GaA"),
        ],
    )


def settings(**changes):
    return QESettings(
        pseudopotentials={"H1": "pass.UPF", "H": "real.UPF", "GaA": "ga.UPF"}, kpoints=(2, 2, 1), **changes
    )


def test_pseudo_hydrogen_is_not_silently_merged_with_surface_hydrogen():
    struct = slab()
    bundle = generate_qe(struct, settings(dipole_correction=True))
    assert not [x for x in bundle.checks if x.level == "error"]
    text = bundle.files["qe.in"]
    assert "ntyp = 3," in text and "H1 1.008 pass.UPF" in text and "H 1.008 real.UPF" in text
    assert "H1 1 1 8 0 0 0" in text and "GaA 1 1 12 1 1 1" in text
    assert "tefield = .true." in text and "dipfield = .true." in text and "eamp = 0.0" in text
    assert bundle.metadata["species_elements"] == {"H1": "H", "H": "H", "GaA": "Ga"}
    duplicated = make_supercell(struct, (2, 1, 1))
    assert [s.species_label for s in duplicated.sites] == ["H1", "H", "GaA"] * 2


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"dipole_position": 0.35}, "QE_DIPOLE_ATOMS"),
        ({"dipole_position": 0.98}, "QE_DIPOLE_GEOMETRY"),
        ({"total_charge": 1}, "QE_DIPOLE_CHARGE"),
        ({"dipole_axis": 1}, "QE_DIPOLE_BOUNDARY"),
    ],
)
def test_invalid_dipole_configurations_block_inputs(changes, code):
    bundle = generate_qe(slab(), settings(dipole_correction=True, **changes))
    assert not bundle.files and code in [x.code for x in bundle.checks]


def test_old_structures_remain_valid_and_labels_cannot_inject_input():
    assert Site(symbol="H", position=(0, 0, 0)).species_label is None
    for label in ["H\n", "H_bad", "Ga1"]:
        with pytest.raises(ValidationError):
            Site(symbol="H", species_label=label, position=(0, 0, 0))


def test_qe_last_geometry_preserves_labels_and_actual_elements():
    text = """number of atoms/cell = 2
CELL_PARAMETERS angstrom
5 0 0
0 5 0
0 0 25
ATOMIC_POSITIONS angstrom
H1 1 1 8
GaA 1 1 10
"""
    geometry = parse_qe(text).metadata["last_structure"]
    assert geometry["symbols"] == ["H", "Ga"] and geometry["species_labels"] == ["H1", "GaA"]
    assert np.allclose(geometry["cell_angstrom"], np.diag([5, 5, 25]))


def test_fixed_spin_requires_total_magnetization_before_launch():
    struct = slab()
    opts = settings(spin_polarized=True, starting_magnetization={"H1": 0, "H": 0, "GaA": 1 / 13})
    blocked = generate_qe(struct, opts)
    assert not blocked.files and "QE_FIXED_SPIN_TOTAL" in [c.code for c in blocked.checks]
    opts.total_magnetization = 1
    valid = generate_qe(struct, opts)
    assert "tot_magnetization = 1," in valid.files["qe.in"]


def test_gamma_specialization_preserves_sampling_and_shifted_mesh():
    opts = settings()
    opts.kpoints = (1, 1, 1)
    assert "K_POINTS gamma" in generate_qe(slab(), opts).files["qe.in"]
    opts.koffset = (1, 0, 0)
    text = generate_qe(slab(), opts).files["qe.in"]
    assert "K_POINTS automatic" in text and "1 1 1 1 0 0" in text
