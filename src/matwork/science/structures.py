"""Real ASE structure operations. Coordinates and lengths are in angstrom."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Iterable

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms, FixCartesian
from ase.data import covalent_radii
from ase.io import read, write
from ase.neighborlist import neighbor_list

from matwork.models import Check, Site, Structure, ValidationReport, new_id, utc_now


def to_ase(struct: Structure) -> Atoms:
    atoms = Atoms([s.symbol for s in struct.sites], positions=[s.position for s in struct.sites],
                  cell=struct.cell, pbc=struct.pbc)
    atoms.set_array("matwork_atom_id", np.asarray([s.atom_id for s in struct.sites], dtype=str))
    atoms.set_array("matwork_fixed", np.asarray([s.fixed for s in struct.sites], dtype=int))
    if any(s.species_label is not None for s in struct.sites):
        atoms.set_array("matwork_species", np.asarray([s.species_label or s.symbol for s in struct.sites], dtype=str))
    atoms.info["matwork_metadata"] = deepcopy(struct.metadata)
    constraints = []
    fully_fixed = [i for i, site in enumerate(struct.sites) if all(site.fixed)]
    if fully_fixed:
        constraints.append(FixAtoms(indices=fully_fixed))
    for i, site in enumerate(struct.sites):
        if any(site.fixed) and not all(site.fixed):
            constraints.append(FixCartesian(i, mask=site.fixed))
    atoms.set_constraint(constraints)
    return atoms


def from_ase(atoms: Atoms, name: str, parent_id: str | None = None,
             atom_ids: Iterable[str] | None = None) -> Structure:
    if not len(atoms):
        raise ValueError("结构至少需要一个原子")
    if atom_ids is None:
        atom_ids = atoms.arrays.get("matwork_atom_id", [new_id() for _ in atoms])
    ids = [str(value) for value in atom_ids]
    if len(ids) != len(atoms):
        raise ValueError("atom_id数量与原子数不符")
    masks = np.zeros((len(atoms), 3), dtype=bool)
    # ASE constraints are authoritative when present; the array preserves extxyz exports.
    if not atoms.constraints and "matwork_fixed" in atoms.arrays:
        masks = np.asarray(atoms.arrays["matwork_fixed"], dtype=bool)
        if masks.shape != (len(atoms), 3):
            raise ValueError("导入的固定原子数组形状错误")
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            masks[constraint.get_indices()] = True
        elif isinstance(constraint, FixCartesian):
            masks[constraint.get_indices()] |= np.asarray(constraint.mask, dtype=bool)
        else:
            raise ValueError(f"当前结构合同无法无损表示约束：{type(constraint).__name__}")
    metadata = deepcopy(atoms.info.get("matwork_metadata", {}))
    labels = atoms.arrays.get("matwork_species", [None] * len(atoms))
    return Structure(name=name, parent_id=parent_id, cell=tuple(map(tuple, atoms.cell.array.tolist())),
                     pbc=tuple(bool(x) for x in atoms.pbc), metadata=metadata,
                     sites=[Site(atom_id=ids[i], symbol=atom.symbol, species_label=str(labels[i]) if labels[i] is not None else None,
                                 position=tuple(float(x) for x in atom.position),
                                 fixed=tuple(bool(x) for x in masks[i])) for i, atom in enumerate(atoms)])


def build_si_bulk(a: float = 5.43, cubic: bool = True) -> Structure:
    if not np.isfinite(a) or a <= 0:
        raise ValueError("晶格常数必须为有限正数")
    result = from_ase(bulk("Si", "diamond", a=a, cubic=cubic), "Si金刚石体相")
    result.metadata = {"kind": "bulk", "builder": "ase.bulk", "a_angstrom": a,
                       "crystal": "diamond", "cubic": bool(cubic),
                       "optimized": False, "initial_guess": True}
    return result


def _positive_repeat(values: Iterable[int], length: int) -> tuple[int, ...]:
    values = tuple(values)
    if len(values) != length or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in values):
        raise ValueError(f"重复次数必须为{length}个正整数")
    return tuple(int(v) for v in values)


def build_si_slab(layers: int = 8, vacuum: float = 15, repeat: tuple[int, int] = (2, 1),
                  reconstruction: str = "ideal", central_fixed_layers: int = 2) -> Structure:
    """Build (001) atomic planes, with TOTAL periodic mirror gap ``vacuum``.

    The x/y axes are [1,-1,0]/[1,1,0]. Dimer/buckled displacements are
    unrelaxed search seeds, never claimed to be optimized reconstructions.
    """
    nx, ny = _positive_repeat(repeat, 2)
    if isinstance(layers, bool) or not isinstance(layers, int) or layers < 4:
        raise ValueError("slab至少需要4个实际原子平面")
    if not np.isfinite(vacuum) or vacuum <= 0:
        raise ValueError("总真空间隙必须为有限正数")
    if isinstance(central_fixed_layers, bool) or not isinstance(central_fixed_layers, int) or not 0 <= central_fixed_layers < layers:
        raise ValueError("中央固定平面数必须非负并小于总平面数")
    if reconstruction not in {"ideal", "dimer", "buckled"}:
        raise ValueError("未知表面种子类型")
    if layers * nx * ny > 100000:
        raise ValueError("slab超过首版10万原子上限")
    if reconstruction != "ideal" and (layers % 2 or nx % 2):
        raise ValueError("双面x方向二聚种子要求偶数原子平面和偶数x重复次数")
    a = 5.43
    side = a / np.sqrt(2)
    pattern = ((0, 0), (0, .5), (.5, .5), (.5, 0))
    positions, plane_indices = [], []
    for layer in range(layers):
        u, v = pattern[layer % 4]
        for i in range(nx):
            for j in range(ny):
                x, y, z = (i + u) * side, (j + v) * side, layer * a / 4
                if reconstruction != "ideal" and layer in (0, layers - 1):
                    x += (1 if i % 2 == 0 else -1) * (side - 2.4) / 2
                    if reconstruction == "buckled":
                        z += (1 if layer == layers - 1 else -1) * (1 if i % 2 == 0 else -1) * .1
                positions.append((x, y, z))
                plane_indices.append(layer)
    # Center the *outermost atoms*, including the seed buckling, so the requested
    # vacuum remains the gap between periodic images rather than vacuum per side.
    positions = np.asarray(positions)
    thickness = float(np.ptp(positions[:, 2]))
    positions[:, 2] -= positions[:, 2].min()
    positions[:, 2] += vacuum / 2
    atoms = Atoms("Si" * len(positions), positions=positions,
                  cell=(nx * side, ny * side, thickness + vacuum), pbc=(True, True, False))
    first_fixed = (layers - central_fixed_layers) // 2
    fixed_planes = set(range(first_fixed, first_fixed + central_fixed_layers))
    atoms.set_constraint(FixAtoms(indices=[i for i, k in enumerate(plane_indices) if k in fixed_planes]))
    result = from_ase(atoms, f"Si(001) {reconstruction}种子")
    result.metadata = {"kind": "slab", "miller": [0, 0, 1], "a_angstrom": a,
                       "atomic_planes": layers, "plane_indices": plane_indices,
                       "in_plane_directions": [[1, -1, 0], [1, 1, 0]],
                       "vacuum_definition": "total_cell_z_minus_outermost_atomic_extent",
                       "vacuum_gap_angstrom": float(vacuum), "slab_thickness_angstrom": thickness,
                       "surface_area_angstrom2": nx * ny * side * side,
                       "reconstruction_seed": reconstruction, "optimized": False,
                       "central_fixed_planes": sorted(fixed_planes),
                       "notice": "二聚化/屈曲为未优化搜索种子；两面等价性及最低能重构须另行验证"}
    return result


def _selected_indices(struct: Structure, atom_ids: Iterable[str]) -> list[int]:
    selected = set(atom_ids)
    lookup = {site.atom_id: i for i, site in enumerate(struct.sites)}
    unknown = selected.difference(lookup)
    if unknown:
        raise ValueError(f"未知atom_id：{', '.join(sorted(unknown))}")
    return [i for i, site in enumerate(struct.sites) if site.atom_id in selected]


def _revision(struct: Structure, operation: str) -> Structure:
    result = struct.model_copy(deep=True)
    result.id, result.parent_id = new_id(), struct.id
    result.created_at = utc_now()
    result.metadata["optimized"] = False
    result.metadata.setdefault("operations", []).append({"operation": operation, "parent_id": struct.id})
    return result


def fix_sites(struct: Structure, atom_ids: Iterable[str], fixed: bool = True) -> Structure:
    indices = _selected_indices(struct, atom_ids)
    result = _revision(struct, "fix_sites" if fixed else "unfix_sites")
    for i in indices:
        result.sites[i].fixed = (bool(fixed),) * 3
    return result


def translate_sites(struct: Structure, atom_ids: Iterable[str], delta: Iterable[float]) -> Structure:
    delta = np.asarray(tuple(delta), dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("位移必须为3个有限数，单位Å")
    indices = _selected_indices(struct, atom_ids)
    result = _revision(struct, "translate_sites")
    for i in indices:
        result.sites[i].position = tuple(np.asarray(result.sites[i].position) + delta)
    return result


def delete_sites(struct: Structure, atom_ids: Iterable[str]) -> Structure:
    indices = set(_selected_indices(struct, atom_ids))
    if len(indices) == len(struct.sites):
        raise ValueError("不能删除全部原子")
    result = _revision(struct, "delete_sites")
    result.sites = [site for i, site in enumerate(result.sites) if i not in indices]
    result.metadata.pop("plane_indices", None)
    return result


def make_supercell(struct: Structure, repeat_tuple: tuple[int, int, int]) -> Structure:
    repeats = _positive_repeat(repeat_tuple, 3)
    if len(struct.sites) * int(np.prod(repeats)) > 100000:
        raise ValueError("超胞超过首版10万原子上限")
    atoms = to_ase(struct)
    # Fixed masks travel as per-atom arrays; ASE FixCartesian need not implement repeat.
    atoms.set_constraint()
    atoms = atoms.repeat(repeats)
    old_ids = list(atoms.arrays["matwork_atom_id"])
    ids = [str(v) if i < len(struct.sites) else new_id() for i, v in enumerate(old_ids)]
    result = from_ase(atoms, f"{struct.name} {repeats[0]}×{repeats[1]}×{repeats[2]}", struct.id, ids)
    result.metadata["optimized"] = False
    result.metadata["supercell_repeat"] = list(repeats)
    result.metadata["atom_parent_ids"] = {new: str(old) for new, old in zip(ids, old_ids)}
    result.metadata.pop("plane_indices", None)
    return result


def read_structure(path: str | Path) -> Structure:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return Structure.model_validate_json(path.read_text(encoding="utf-8"))
    atoms = read(str(path), index=0)
    result = from_ase(atoms, path.stem)
    result.metadata["import_path"] = str(path)
    result.metadata["import_notice"] = "外部格式未提供的atom_id、约束、晶胞或PBC不会被猜测为已知信息"
    return result


def write_structure(struct: Structure, path: str | Path) -> None:
    path = Path(path)
    if path.suffix.lower() == ".json":
        path.write_text(struct.model_dump_json(indent=2), encoding="utf-8")
    else:
        atoms = to_ase(struct)
        if path.suffix.lower() in {".xyz", ".extxyz"}:
            write(str(path), atoms, format="extxyz")
        else:
            write(str(path), atoms)


def validate_structure(struct: Structure) -> ValidationReport:
    checks: list[Check] = []
    atoms = to_ase(struct)
    periodic_vectors = atoms.cell.array[np.asarray(struct.pbc)]
    if len(periodic_vectors) and np.linalg.matrix_rank(periodic_vectors) < len(periodic_vectors):
        checks.append(Check(code="DEPENDENT_PBC", level="error", message="周期晶格矢量线性相关"))
        return ValidationReport(checks=checks)
    if any(np.linalg.norm(v) < .2 for v in periodic_vectors):
        checks.append(Check(code="TINY_PBC", level="error", message="周期晶胞长度过小，先检查长度单位"))
        return ValidationReport(checks=checks)
    radii = covalent_radii[atoms.numbers]
    i, j, distances = neighbor_list("ijd", atoms, cutoff=radii * .75, self_interaction=False)
    if len(distances):
        sums = radii[i] + radii[j]
        severe = distances < .45 * sums
        checks.append(Check(code="ATOM_OVERLAP" if severe.any() else "CLOSE_ATOMS",
                            level="error" if severe.any() else "warning",
                            message="发现异常接近的原子或周期镜像，请检查结构与单位",
                            details={"minimum_distance_angstrom": float(distances.min()),
                                     "close_neighbor_entries": len(distances)}))
    if all(all(site.fixed) for site in struct.sites):
        checks.append(Check(code="ALL_FIXED", level="warning", message="所有原子均固定，不能进行有效结构弛豫或MD"))
    if struct.metadata.get("reconstruction_seed"):
        checks.append(Check(code="UNRELAXED_SURFACE_SEED", level="info",
                            message="表面为构建种子；未验证重构稳定性与两面等价性"))
    if not checks:
        checks.append(Check(code="STRUCTURE_SANITY", level="info", message="基本几何检查通过；不代表物理模型已验证"))
    return ValidationReport(checks=checks)
