"""Deterministic engine inputs, with explicit capability and validity checks."""
from __future__ import annotations

from io import StringIO
from pathlib import PurePath, PurePosixPath

import numpy as np
from ase.calculators.lammps import Prism
from ase.data import atomic_masses, atomic_numbers
from ase.io import write
from ase.units import Bohr, Rydberg

from matwork.models import Check, InputBundle, MDSettings, QESettings, Structure
from matwork.science.structures import to_ase, validate_structure


def _error(code: str, message: str) -> Check:
    return Check(code=code, level="error", message=message)


def _safe(value: str, *, token: bool = False) -> bool:
    return bool(value) and not any(c in value for c in "\n\r\0'\"") and (not token or not any(c.isspace() for c in value))


def _asset_name(value: str) -> bool:
    # Assets are staged under immutable relative names. Engine inputs cannot
    # bypass that ledger via absolute paths, parent traversal or Windows paths.
    path = PurePosixPath(value)
    return _safe(value, token=True) and not path.is_absolute() and ".." not in path.parts and "\\" not in value and ":" not in value


def _mapping(struct: Structure) -> dict[str, str]:
    return {str(i + 1): site.atom_id for i, site in enumerate(struct.sites)}


def generate_qe(struct: Structure, settings: QESettings) -> InputBundle:
    checks = list(validate_structure(struct).checks)
    species = list(dict.fromkeys(site.species_label or site.symbol for site in struct.sites))
    elements = {site.species_label or site.symbol: site.symbol for site in struct.sites}
    if abs(np.linalg.det(np.asarray(struct.cell))) < 1e-8:
        checks.append(_error("QE_CELL", "QE需要包含真空的非退化三维晶胞"))
    if settings.ecutrho_ry < settings.ecutwfc_ry:
        checks.append(_error("QE_CUTOFF", "电荷密度截断能不能低于波函数截断能；具体比例须验证"))
    if not _asset_name(settings.pseudo_dir) or not _safe(settings.functional, token=True):
        checks.append(_error("QE_UNSAFE_TEXT", "赝势目录或泛函包含无法安全写入输入的字符"))
    missing = [symbol for symbol in species if symbol not in settings.pseudopotentials]
    invalid = [symbol for symbol in species if symbol in settings.pseudopotentials and not _asset_name(settings.pseudopotentials[symbol])]
    if missing or invalid:
        checks.append(_error("QE_PSEUDO", f"未设置或文件名无效的赝势物种：{', '.join(missing + invalid)}"))
    if not all(struct.pbc):
        checks.append(Check(code="QE_PERIODIC_IMAGES", level="warning",
                            message="QE仍按含真空的三维周期模型计算；非周期轴的镜像相互作用必须验证"))
        if any(not periodic and (settings.kpoints[i] != 1 or settings.koffset[i] != 0) for i, periodic in enumerate(struct.pbc)):
            checks.append(_error("QE_VACUUM_KPOINT", "声明非周期的真空方向须采用1个无偏移Gamma点"))
    if settings.total_charge != 0:
        checks.append(Check(code="QE_CHARGED_CELL", level="warning",
                            message="净电荷采用周期模型背景处理；静电有限尺寸效应与带电表面修正尚未验证"))
    if settings.dipole_correction:
        axis = settings.dipole_axis - 1
        cell = np.asarray(struct.cell)
        length = np.linalg.norm(cell[axis])
        other = [i for i in range(3) if i != axis]
        end = settings.dipole_position + settings.dipole_width
        if struct.pbc[axis] or not all(struct.pbc[i] for i in other) or settings.calculation == "vc-relax":
            checks.append(_error("QE_DIPOLE_BOUNDARY", "偶极修正须沿slab唯一非周期的真空方向，且固定晶胞"))
        if abs(settings.total_charge) > 1e-12:
            checks.append(_error("QE_DIPOLE_CHARGE", "当前偶极修正只验收中性slab，带电表面需独立方法"))
        if end >= 1 or length < 1e-8 or any(abs(np.dot(cell[axis], cell[i])) > 1e-7 for i in other):
            checks.append(_error("QE_DIPOLE_GEOMETRY", "锯齿恢复区须位于单一真空区且不跨晶胞边界；真空轴须垂直面内晶格"))
        elif abs(np.linalg.det(cell)) > 1e-8:
            fractional = to_ase(struct).get_scaled_positions(wrap=False)[:, axis] % 1
            clearance = 0.5 / length
            if any(settings.dipole_position - clearance <= x <= end + clearance for x in fractional):
                checks.append(_error("QE_DIPOLE_ATOMS", "偶极锯齿恢复区距原子不足0.5Å，请调整到真空区"))
    magnetization = getattr(settings, "starting_magnetization", {})
    if settings.spin_polarized:
        if set(magnetization) != set(species) or not any(abs(v) > 0 for v in magnetization.values()):
            checks.append(_error("QE_SPIN_INITIAL_STATE", "自旋极化计算须为全部物种明确初始磁化，且至少一个非零"))
        if settings.occupations == "fixed" and settings.total_magnetization is None:
            checks.append(_error("QE_FIXED_SPIN_TOTAL", "QE固定占据自旋计算须显式设置总磁化；初始磁化不能替代总磁化约束"))
    elif magnetization:
        checks.append(_error("QE_SPIN_DISABLED", "已提供初始磁矩但未启用自旋极化"))
    if not settings.spin_polarized and settings.total_magnetization is not None:
        checks.append(_error("QE_TOTAL_SPIN_DISABLED", "总磁化约束需要启用自旋极化"))
    if settings.calculation in {"relax", "vc-relax"} and all(all(site.fixed) for site in struct.sites):
        checks.append(_error("QE_NO_MOBILE", "结构没有可动原子，不能弛豫"))
    if settings.calculation == "vc-relax" and (not all(struct.pbc) or struct.metadata.get("kind") == "slab"):
        checks.append(_error("QE_SLAB_CELL_RELAX", "首版禁止含真空slab直接vc-relax；请固定晶胞relax"))
    if settings.calculation in {"bands", "nscf"}:
        checks.append(_error("QE_DEPENDENCY_REQUIRED", "bands/nscf必须由已收敛SCF依赖流程提供密度及专用路径/积分设置；首版独立输入不支持"))
    metadata = {"structure_id": struct.id, "calculation": settings.calculation,
                "atom_id_map": _mapping(struct), "species": species,
                "fixed_components": [list(site.fixed) for site in struct.sites],
                "input_units": {"length": "angstrom", "energy": "Ry", "force": "Ry/bohr"},
                "settings": settings.model_dump(), "species_elements": elements, "scientific_convergence_validated": False,
                "required_assets": [str(PurePosixPath(settings.pseudo_dir) / settings.pseudopotentials[symbol]) for symbol in species if symbol in settings.pseudopotentials]}
    if any(check.level == "error" for check in checks):
        return InputBundle(engine="qe", files={}, checks=checks, metadata=metadata)
    lines = ["&CONTROL", f" calculation = '{settings.calculation}',", " prefix = 'matwork',",
             " outdir = './scratch',", f" pseudo_dir = '{settings.pseudo_dir}',",
             " tprnfor = .true.,", " tstress = .true.,"]
    if settings.dipole_correction:
        lines += [" tefield = .true.,", " dipfield = .true.,"]
    if settings.calculation in {"relax", "vc-relax"}:
        lines.append(f" forc_conv_thr = {settings.force_threshold_ev_a / (Rydberg / Bohr):.12g},")
    lines += ["/", "&SYSTEM", " ibrav = 0,", f" nat = {len(struct.sites)},", f" ntyp = {len(species)},",
              f" ecutwfc = {settings.ecutwfc_ry:.12g},", f" ecutrho = {settings.ecutrho_ry:.12g},",
              f" occupations = '{settings.occupations}',", f" input_dft = '{settings.functional}',",
              f" tot_charge = {settings.total_charge:.12g},"]
    if settings.dipole_correction:
        lines += [f" edir = {settings.dipole_axis},", " eamp = 0.0,",
                  f" emaxpos = {settings.dipole_position:.12g},", f" eopreg = {settings.dipole_width:.12g},"]
    if settings.occupations == "smearing":
        lines += [f" smearing = '{settings.smearing}',", f" degauss = {settings.degauss_ry:.12g},"]
    if settings.spin_polarized:
        lines.append(" nspin = 2,")
        if settings.total_magnetization is not None:
            lines.append(f" tot_magnetization = {settings.total_magnetization:.12g},")
        lines.extend(f" starting_magnetization({i + 1}) = {magnetization[symbol]:.12g}," for i, symbol in enumerate(species))
    lines += ["/", "&ELECTRONS", f" conv_thr = {settings.conv_thr_ry:.12g},",
              f" mixing_beta = {settings.mixing_beta:.12g},", f" electron_maxstep = {settings.electron_maxstep},",
              " scf_must_converge = .true.,", "/"]
    if settings.calculation in {"relax", "vc-relax"}:
        lines += ["&IONS", " ion_dynamics = 'bfgs',", "/"]
    if settings.calculation == "vc-relax":
        lines += ["&CELL", " cell_dynamics = 'bfgs',", "/"]
    lines.append("ATOMIC_SPECIES")
    lines.extend(f"{symbol} {atomic_masses[atomic_numbers[elements[symbol]]]:.10g} {settings.pseudopotentials[symbol]}" for symbol in species)
    lines.append("ATOMIC_POSITIONS angstrom")
    for site in struct.sites:
        coords = " ".join(f"{x:.14g}" for x in site.position)
        flags = " ".join("0" if fixed else "1" for fixed in site.fixed)
        lines.append(f"{site.species_label or site.symbol} {coords} {flags}")
    lines.append("CELL_PARAMETERS angstrom")
    lines.extend(" ".join(f"{x:.14g}" for x in vector) for vector in struct.cell)
    if settings.kpoints == (1, 1, 1) and settings.koffset == (0, 0, 0):
        lines += ["K_POINTS gamma", ""]
        metadata["kpoint_representation"] = "gamma_real_wavefunctions"
    else:
        lines += ["K_POINTS automatic", " ".join(map(str, settings.kpoints + settings.koffset)), ""]
    return InputBundle(engine="qe", files={"qe.in": "\n".join(lines)}, checks=checks, metadata=metadata)


def generate_lammps(struct: Structure, settings: MDSettings) -> InputBundle:
    checks = list(validate_structure(struct).checks)
    if set(site.symbol for site in struct.sites) != {"Si"} or PurePath(settings.potential_file).suffix.lower() != ".sw":
        checks.append(_error("LAMMPS_CAPABILITY", "首版仅支持纯Si、atomic/metal单位制和经登记的SW势；不自动推测其他势类型"))
    if not _asset_name(settings.potential_file) or any(c in settings.potential_file for c in "$#;"):
        checks.append(_error("LAMMPS_POTENTIAL_PATH", "势文件路径包含不支持的脚本字符"))
    if not all(struct.pbc):
        checks.append(_error("LAMMPS_PBC", "首版Si经典MD协议仅验收三向周期体相，表面MD另需协议"))
    if any(any(site.fixed) and not all(site.fixed) for site in struct.sites):
        checks.append(_error("LAMMPS_PARTIAL_CONSTRAINT", "首版MD仅支持整原子固定；部分方向约束需专门温度自由度协议"))
    mobile = [i + 1 for i, site in enumerate(struct.sites) if not all(site.fixed)]
    frozen = [i + 1 for i, site in enumerate(struct.sites) if all(site.fixed)]
    if not mobile:
        checks.append(_error("LAMMPS_NO_MOBILE", "没有可动原子"))
    if settings.mode != "minimize" and len(mobile) < 2:
        checks.append(_error("LAMMPS_TEMPERATURE_DOF", "移除质心平动后的温度自由度不足，MD至少需要2个可动原子"))
    if settings.mode == "nvt_nve" and settings.equilibration_steps < 1:
        checks.append(_error("LAMMPS_EQUILIBRATION", "NVT→NVE协议至少需要1步NVT；采样是否足够仍须独立检验"))
    if settings.mode == "npt" and frozen:
        checks.append(_error("LAMMPS_NPT_FIXED", "固定原子与体相NPT组合未验收，不能默认缩放约束原子"))
    metadata = {"structure_id": struct.id, "atom_id_map": _mapping(struct),
                "settings": settings.model_dump(), "units": "metal", "potential_style": "sw",
                "potential_file": settings.potential_file, "required_assets": [settings.potential_file], "timestep_ps": settings.timestep_fs / 1000,
                "scientific_convergence_validated": False,
                "coordinate_notice": "ASE将一般晶胞转换为LAMMPS受限三斜形式；原子id顺序保留，读回坐标须参考晶胞旋转"}
    if any(check.level == "error" for check in checks):
        return InputBundle(engine="lammps", files={}, checks=checks, metadata=metadata)
    buffer = StringIO()
    atoms = to_ase(struct)
    atoms.set_constraint()
    prism = Prism(atoms.cell.array, pbc=atoms.pbc)
    write(buffer, atoms, format="lammps-data", atom_style="atomic", units="metal", specorder=["Si"], masses=True,
          prismobj=prism, write_image_flags=True)
    metadata["coordinate_transform"] = {
        "ase_to_lammps_rotation": prism.rot_mat.tolist(),
        "original_cell_angstrom": atoms.cell.array.tolist(),
        "restricted_cell_angstrom": prism.lammps_tilt.tolist(),
        "convention": "row_vector_lammps = row_vector_ase @ rotation; inverse = rotation.T",
        "image_flags_written": True,
    }
    lines = ["# MatWorkbench: CPU reference, Si SW, metal units", "units metal", 'print "MATWORK_UNITS metal"', "atom_style atomic",
             "boundary p p p", "read_data structure.data", "pair_style sw",
             f'pair_coeff * * "{settings.potential_file}" Si', "neighbor 2.0 bin", "neigh_modify delay 0 every 1 check yes",
             f"timestep {settings.timestep_fs / 1000:.12g}"]
    if frozen:
        lines += ["group fixed id " + " ".join(map(str, frozen)), "group mobile subtract all fixed",
                  "velocity fixed set 0 0 0", "fix hold fixed setforce 0 0 0"]
    else:
        lines += ["group mobile union all"]
    lines += ["compute mobile_temp mobile temp", "variable fmag atom sqrt(fx*fx+fy*fy+fz*fz)",
              "compute max_force mobile reduce max v_fmag", "thermo 100",
              "thermo_style custom step temp pe ke etotal press vol c_max_force", "thermo_modify temp mobile_temp flush yes"]
    trajectory = [f"dump traj all custom {settings.dump_every} trajectory.lammpstrj id type x y z ix iy iz",
                  "dump_modify traj sort id"]
    if settings.mode == "minimize":
        lines += trajectory
    # FIRE handles an already stationary crystal without the degenerate CG
    # quadratic line search that can stop with an ambiguous criterion.
    lines += ["min_style fire", 'print "MATWORK_PHASE minimize"', "minimize 1.0e-10 1.0e-6 1000 10000"]
    metadata.update({"minimizer": "fire", "minimizer_force_tolerance_ev_a": 1e-6,
                     "trajectory_scope": "minimization" if settings.mode == "minimize" else "dynamics_after_timestep_reset"})
    if settings.mode != "minimize":
        dt = settings.timestep_fs / 1000
        damping = max(.1, 100 * dt)
        # LAMMPS2024 forbids resetting time while a dump is active. Dynamics
        # trajectories start only after the minimization clock is reset.
        lines += ["reset_timestep 0", *trajectory,
                  f"velocity mobile create {settings.temperature_k:.12g} {settings.seed} mom yes rot no dist gaussian"]
        if settings.mode in {"nvt", "nvt_nve"}:
            lines += ['print "MATWORK_PHASE nvt"', f"fix integrator mobile nvt temp {settings.temperature_k:.12g} {settings.temperature_k:.12g} {damping:.12g}",
                      "fix_modify integrator temp mobile_temp"]
            run_steps = settings.equilibration_steps if settings.mode == "nvt_nve" else settings.production_steps
            lines.append(f"run {run_steps}")
            if settings.mode == "nvt_nve":
                lines += ["unfix integrator", 'print "MATWORK_PHASE nve"', "fix integrator mobile nve", f"run {settings.production_steps}"]
        elif settings.mode == "nve":
            lines += ['print "MATWORK_PHASE nve"', "fix integrator mobile nve", f"run {settings.production_steps}"]
        else:
            lines += ['print "MATWORK_PHASE npt"',
                      f"fix integrator mobile npt temp {settings.temperature_k:.12g} {settings.temperature_k:.12g} {damping:.12g} iso {settings.pressure_bar:.12g} {settings.pressure_bar:.12g} {10 * damping:.12g}",
                      "fix_modify integrator temp mobile_temp", f"run {settings.production_steps}"]
    lines += ["write_restart final.restart", 'print "MATWORK_EXECUTION_COMPLETE"', ""]
    checks.append(Check(code="SW_MODEL_SCOPE", level="info", message="生成输入不代表SW势的材料精度、时间步和采样长度已验证"))
    return InputBundle(engine="lammps", files={"in.lammps": "\n".join(lines), "structure.data": buffer.getvalue()},
                       checks=checks, metadata=metadata)
