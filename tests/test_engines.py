"""Input/parse contracts; synthetic log fragments are only parser fixtures."""
import numpy as np
import pytest
from ase.units import Bohr, Rydberg

from matwork.models import MDSettings, QESettings
from matwork.science.engines import generate_lammps, generate_qe
from matwork.science.parsers import parse_lammps, parse_qe
from matwork.science.structures import build_si_bulk, build_si_slab, fix_sites


def test_qe_inputs_units_fixed_sites_and_metadata():
    struct = build_si_bulk(cubic=False)
    struct = fix_sites(struct, [struct.sites[0].atom_id])
    settings = QESettings(calculation="relax", pseudopotentials={"Si": "Si.UPF"})
    bundle = generate_qe(struct, settings)
    assert not any(c.level == "error" for c in bundle.checks)
    text = bundle.files["qe.in"]
    assert "ATOMIC_POSITIONS angstrom" in text and "CELL_PARAMETERS angstrom" in text
    assert "Si 0 0 0 0 0 0" in text
    assert f"forc_conv_thr = {settings.force_threshold_ev_a / (Rydberg / Bohr):.12g}" in text
    assert bundle.metadata["atom_id_map"]["1"] == struct.sites[0].atom_id


def test_qe_missing_assets_spin_and_dependency_are_blocked():
    struct = build_si_bulk()
    assert not generate_qe(struct, QESettings()).files
    settings = QESettings(pseudopotentials={"Si": "Si.UPF"}, spin_polarized=True)
    assert not generate_qe(struct, settings).files
    settings.starting_magnetization = {"Si": .2}
    settings.total_magnetization = 2
    assert "starting_magnetization(1) = 0.2" in generate_qe(struct, settings).files["qe.in"]
    settings.calculation = "bands"
    assert not generate_qe(struct, settings).files
    settings.calculation = "vc-relax"
    settings.kpoints = (4, 4, 1)
    assert not generate_qe(build_si_slab(), settings).files


def test_lammps_nvt_nve_no_duplicate_integrator_and_time_units():
    struct = build_si_bulk()
    bundle = generate_lammps(struct, MDSettings(timestep_fs=.5, equilibration_steps=25, production_steps=50))
    text = bundle.files["in.lammps"]
    assert "timestep 0.0005" in text
    assert text.index("run 25") < text.index("unfix integrator") < text.index("fix integrator mobile nve") < text.index("run 50")
    assert "units metal" in text and "Masses" in bundle.files["structure.data"]
    assert bundle.metadata["atom_id_map"]["8"] == struct.sites[7].atom_id
    constrained = fix_sites(struct, [struct.sites[0].atom_id])
    assert "group fixed id 1" in generate_lammps(constrained, MDSettings()).files["in.lammps"]
    assert not generate_lammps(constrained, MDSettings(mode="npt")).files
    assert not generate_lammps(build_si_slab(), MDSettings()).files


@pytest.mark.parametrize("mode", ["minimize", "nvt", "nve", "nvt_nve", "npt"])
def test_lammps_dump_never_straddles_timestep_reset(mode):
    text = generate_lammps(build_si_bulk(), MDSettings(mode=mode)).files["in.lammps"]
    # LAMMPS2024 rejects reset_timestep while any dump remains active.
    dump_active = False
    for command in text.splitlines():
        if command.startswith("dump "):
            dump_active = True
        elif command.startswith("undump "):
            dump_active = False
        elif command.startswith("reset_timestep "):
            assert not dump_active
    if mode == "minimize":
        assert "reset_timestep" not in text
        assert text.index("dump traj") < text.index("minimize ")
    else:
        assert text.index("minimize ") < text.index("reset_timestep 0") < text.index("dump traj")


def _qe_log(ending="JOB DONE."):
    return f"""Program PWSCF v.7.5
 number of atoms/cell = 2
 estimated scf accuracy < 1.0D-9 Ry
 convergence has been achieved in 5 iterations
 ! total energy = -10.000000 Ry
 Forces acting on atoms (cartesian axes, Ry/au):
 atom 1 type 1 force = 0.01 0.00 0.00
 atom 2 type 1 force = -0.01 0.00 0.00
 {ending}
"""


def test_qe_parser_conversion_and_independent_solver_status():
    result = parse_qe(_qe_log())
    assert result.execution_complete and result.scf_converged
    assert result.energy_ev == pytest.approx(-10 * Rydberg)
    assert result.max_force_ev_a == pytest.approx(.01 * Rydberg / Bohr)
    assert result.ionic_converged is None
    assert result.metadata["parameter_convergence_checked"] is False
    assert not parse_qe(_qe_log(ending="")).execution_complete
    assert parse_qe(_qe_log(ending="convergence NOT achieved after 100 iterations\nJOB DONE.")).scientific_status == "failed"
    assert parse_qe(_qe_log(ending="Non-self-consistent Calculation\nJOB DONE.")).scientific_status != "passed"
    assert parse_qe(_qe_log(ending="End of BFGS Geometry Optimization\nJOB DONE.")).ionic_converged is False


def test_qe_incomplete_force_missing_energy_and_appended_run():
    text = _qe_log().replace(" atom 2 type 1 force = -0.01 0.00 0.00", "")
    assert parse_qe(text).max_force_ev_a is None
    assert parse_qe("JOB DONE.").energy_ev is None
    appended = _qe_log() + "Program PWSCF v.7.5\nError in routine init\n"
    result = parse_qe(appended)
    assert not result.execution_complete and result.scientific_status == "failed"


def test_lammps_parser_phases_and_statistics_not_passed():
    log = """LAMMPS (22 Jul 2025)
MATWORK_UNITS metal
MATWORK_PHASE minimize
Step Temp PotEng KinEng TotEng Press Volume
0 0 -10 0 -10 0 100
1 0 -11 0 -11 0 100
Loop time of 0.1 on 1 procs
Stopping criterion = force tolerance
MATWORK_PHASE nvt
Step Temp PotEng KinEng TotEng Press Volume
0 300 -10 1 -9 0 100
10 301 -9.9 1 -8.9 0 100
Loop time of 0.2 on 1 procs
MATWORK_EXECUTION_COMPLETE
"""
    result = parse_lammps(log)
    assert result.execution_complete and result.ionic_converged
    assert result.energy_ev == pytest.approx(-9.9)
    assert result.scientific_status == "warning"
    assert result.series["phase_index"] == [0, 0, 1, 1]
    assert result.series["temperature_k"][-1] == 301
    assert result.max_force_ev_a is None
    assert parse_lammps(log + "ERROR: Lost atoms").scientific_status == "failed"


def test_lammps_does_not_trust_echoed_completion_or_unknown_units():
    assert not parse_lammps('print "MATWORK_EXECUTION_COMPLETE"').execution_complete
    log = "Step Temp PotEng\n0 300 -10\nMATWORK_EXECUTION_COMPLETE\n"
    result = parse_lammps(log)
    assert result.energy_ev is None and "potential_energy_ev" not in result.series
    assert result.scientific_status != "passed"


def test_qe_input_is_readable_by_ase_with_real_cell_positions_and_masks():
    from io import StringIO

    from ase.io import read
    struct = build_si_bulk(cubic=False)
    struct.sites[0].fixed = (True, False, True)
    text = generate_qe(struct, QESettings(pseudopotentials={"Si": "Si.UPF"})).files["qe.in"]
    atoms = read(StringIO(text), format="espresso-in")
    assert np.allclose(atoms.cell, struct.cell)
    assert np.allclose(atoms.positions, [site.position for site in struct.sites])
    assert len(atoms.constraints) == 1
    assert atoms.constraints[0].mask.tolist() == [True, False, True]


def test_qe_vacuum_shift_and_unstaged_asset_paths_are_blocked():
    struct = build_si_slab()
    settings = QESettings(pseudopotentials={"Si": "Si.UPF"}, kpoints=(4, 4, 1), koffset=(0, 0, 1))
    assert any(check.code == "QE_VACUUM_KPOINT" for check in generate_qe(struct, settings).checks)
    for filename in ("../Si.UPF", "/usr/share/Si.UPF", "C:/Si.UPF", "Si\\bad.UPF"):
        settings = QESettings(pseudopotentials={"Si": filename})
        assert not generate_qe(build_si_bulk(), settings).files
    bundle = generate_qe(build_si_bulk(), QESettings(pseudopotentials={"Si": "Si.UPF"}))
    assert bundle.metadata["required_assets"] == ["pseudo/Si.UPF"]


def test_lammps_data_preserves_triclinic_geometry_and_id_order():
    from io import StringIO

    from ase.io import read

    from matwork.science.structures import to_ase
    struct = build_si_bulk(cubic=False)
    bundle = generate_lammps(struct, MDSettings(mode="minimize"))
    atoms = read(StringIO(bundle.files["structure.data"]), format="lammps-data", atom_style="atomic", units="metal")
    assert np.isclose(atoms.get_volume(), to_ase(struct).get_volume())
    # A rigid prism rotation may alter Cartesian coordinates but cannot change
    # the pair geometry or the engine-id / stable-atom-id correspondence.
    assert np.allclose(atoms.get_all_distances(mic=True), to_ase(struct).get_all_distances(mic=True))
    assert bundle.metadata["atom_id_map"]["2"] == struct.sites[1].atom_id
    assert "c_max_force" in bundle.files["in.lammps"]
    rotation = np.asarray(bundle.metadata["coordinate_transform"]["ase_to_lammps_rotation"])
    assert np.allclose(atoms.positions @ rotation.T, to_ase(struct).positions)
    assert np.allclose(rotation.T @ rotation, np.eye(3))


def test_md_preconditions_prevent_zero_temperature_dof_and_unvalidated_slab_npt():
    from matwork.science.structures import delete_sites
    single = build_si_bulk(cubic=False)
    single = delete_sites(single, [single.sites[0].atom_id])
    assert not generate_lammps(single, MDSettings()).files
    assert generate_lammps(single, MDSettings(mode="minimize")).files
    assert not generate_lammps(build_si_bulk(), MDSettings(equilibration_steps=0)).files
    for mode in ("nve", "nvt", "nvt_nve", "npt"):
        assert not generate_lammps(build_si_slab(), MDSettings(mode=mode)).files
    struct = build_si_bulk()
    struct.sites[0].fixed = (True, False, False)
    assert not generate_lammps(struct, MDSettings()).files


def test_qe_final_ionic_step_and_input_context_override_old_scf_success():
    interrupted = _qe_log(ending="Self-consistent Calculation\niteration # 1")
    result = parse_qe(interrupted, calculation="relax")
    assert not result.execution_complete and result.scf_converged is None
    assert result.ionic_converged is None and result.scientific_status == "not_checked"
    early_exit = parse_qe(_qe_log(), calculation="relax")
    assert early_exit.scientific_status == "failed" and early_exit.ionic_converged is False
    recovered = parse_qe(_qe_log(ending="history already reset\nbfgs converged in 6 scf cycles\nJOB DONE."), calculation="relax")
    assert recovered.ionic_converged is True and recovered.scientific_status == "passed"


def test_qe_force_rows_are_sorted_and_unknown_units_never_assumed():
    log = _qe_log().replace(" atom 1 type 1 force = 0.01 0.00 0.00\n atom 2 type 1 force = -0.01 0.00 0.00",
                            " atom 2 type 1 force = -0.02 0 0\n atom 1 type 1 force = 0.01 0 0")
    result = parse_qe(log)
    assert result.metadata["forces_ev_a"][0][0] == pytest.approx(.01 * Rydberg / Bohr)
    assert result.max_force_ev_a == pytest.approx(.02 * Rydberg / Bohr)
    assert parse_qe(log.replace("Ry/au", "unknown")).max_force_ev_a is None
    assert parse_qe(_qe_log().replace("-10.000000", "1.0D309")).energy_ev is None


def test_lammps_nonfinite_thermo_and_force_norm_are_conservative():
    log = "MATWORK_UNITS metal\nMATWORK_PHASE minimize\nStep PotEng Fmax c_max_force\n0 -10 3 5\nStopping criterion = force tolerance\nMATWORK_EXECUTION_COMPLETE\n"
    result = parse_lammps(log)
    assert result.max_force_ev_a == 5
    assert result.series["max_force_component_ev_a"] == [3]
    assert parse_lammps(log.replace("0 -10 3 5", "0 -10 nan 5")).scientific_status == "failed"
    unknown = parse_lammps(log.replace("MATWORK_UNITS metal", "MATWORK_UNITS real"))
    assert unknown.energy_ev is None and unknown.max_force_ev_a is None
    assert "raw_max_force" in unknown.series
    assert not any("_ev" in key for key in unknown.series)


@pytest.mark.parametrize("unit,scale", [("angstrom", 1), ("bohr", Bohr), ("alat", 10 * Bohr)])
def test_qe_explicit_relaxed_structure_units(unit, scale):
    geometry = f"""lattice parameter (alat) = 10.0 a.u.
CELL_PARAMETERS (angstrom)
5 0 0
1 5 0
0 0 5
ATOMIC_POSITIONS ({unit})
Si 0 0 0 0 0 0
Si .25 .25 .25 1 1 1
bfgs converged in 5 scf cycles
JOB DONE.
"""
    result = parse_qe(_qe_log(ending=geometry), calculation="relax")
    structure = result.metadata["last_structure"]
    assert np.allclose(structure["positions_angstrom"][1], [.25 * scale] * 3)
    assert np.allclose(structure["cell_angstrom"], [[5, 0, 0], [1, 5, 0], [0, 0, 5]])
    assert structure["ionic_solver_converged"] is True
    assert structure["geometry_validated"] is False


def test_qe_fractional_last_coordinates_and_truncated_latest_card():
    geometry = """CELL_PARAMETERS (angstrom)
4 0 0
1 5 0
.5 .5 6
ATOMIC_POSITIONS (crystal)
Si 0 0 0
Si .25 .5 .75
bfgs converged in 5 scf cycles
JOB DONE.
"""
    result = parse_qe(_qe_log(ending=geometry), calculation="relax")
    assert np.allclose(result.metadata["last_structure"]["positions_angstrom"][1], [1.875, 2.875, 4.5])
    incomplete = parse_qe(_qe_log(ending=geometry + "ATOMIC_POSITIONS (angstrom)\nSi 0 0 0\n"), calculation="relax")
    assert "last_structure" not in incomplete.metadata
    unknown = parse_qe(_qe_log(ending=geometry.replace("(crystal)", "(unknown)")), calculation="relax")
    assert "last_structure" not in unknown.metadata
