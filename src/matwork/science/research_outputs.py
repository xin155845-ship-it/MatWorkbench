"""Geometry-only adsorption references and transactional research exports.

These structures are deterministic, unrelaxed starting points. They do not
represent reconstructed surfaces, stable adsorption sites, or nucleation rates.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from ase.neighborlist import neighbor_list

from matwork.ai.connections import _check_cancel
from matwork.models import Site, Structure, new_id, utc_now
from matwork.science.modeling import _planes, _slab_normal
from matwork.science.structures import to_ase, validate_structure, write_structure

@dataclass(frozen=True)
class ResearchStructureVariant:
    key: str
    title: str
    structure: Structure
    assumptions: tuple[str, ...]


def _geometry(structure: Structure) -> dict:
    cell = np.asarray(structure.cell)
    result = {"atom_count": len(structure.sites), "cell_lengths_angstrom": np.linalg.norm(cell, axis=1).tolist(),
              "pbc": list(structure.pbc), "optimized": False}
    if structure.pbc == (True, True, False):
        normal = _slab_normal(structure)
        heights = np.asarray([site.position for site in structure.sites]) @ normal
        result.update(atomic_planes=len(_planes(structure)),
                      atomic_extent_angstrom=float(np.ptp(heights)),
                      vacuum_gap_angstrom=float(cell[2] @ normal - np.ptp(heights)),
                      vacuum_definition="cell_normal_height_minus_outermost_atomic_extent")
    return result




def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _same_geometry(first: Structure, second: Structure) -> bool:
    return (first.pbc == second.pbc and len(first.sites) == len(second.sites)
            and [s.symbol for s in first.sites] == [s.symbol for s in second.sites]
            and [s.fixed for s in first.sites] == [s.fixed for s in second.sites]
            and np.allclose(first.cell, second.cell, rtol=0, atol=1e-9)
            and np.allclose([s.position for s in first.sites], [s.position for s in second.sites], rtol=0, atol=1e-9))


def _write_poscar(structure: Structure, target: Path) -> None:
    # VASP derives atomic species from contiguous groups and POTCAR order.
    # Stable grouping avoids hundreds of alternating Ga/As species groups;
    # the separate map preserves the relation to the full JSON and atom IDs.
    order = sorted(range(len(structure.sites)), key=lambda i: structure.sites[i].symbol)
    ordered = structure.model_copy(deep=True)
    ordered.sites = [ordered.sites[i] for i in order]
    write_structure(ordered, target / "POSCAR.vasp")
    species = sorted({site.symbol for site in structure.sites})
    _json(target / "POSCAR.atom-map.json", {
        "schema_version": "1.0", "index_base": 1, "structure_id": structure.id,
        "ordering": "stable_alphabetical_element_groups", "species_order": species,
        "notice": "POSCAR按元素稳定归组；structure.json及CIF保持原顺序。POTCAR元素顺序须匹配species_order；本包不含POTCAR。",
        "atoms": [{"poscar_index": j + 1, "original_index": i + 1, "atom_id": structure.sites[i].atom_id,
                   "symbol": structure.sites[i].symbol} for j, i in enumerate(order)],
    })


def _report(dossier, entries: list[dict]) -> str:
    lines = ["# 调研与结构输出", "", "原始目标：" + dossier.original_goal, "",
             "专业表达：" + dossier.professional_goal, "", dossier.summary, "", "## 适用范围", "",
             dossier.model_scope, "", "此包包含未优化结构和调研记录，不包含DFT、MD或成核验证结果。", "",
             "## 参数与依据", ""]
    labels = {"user": "用户明确指定", "source": "实际取得的来源", "assumption": "工程初始假设"}
    for item in dossier.recommendations:
        lines.extend([f"- {item.parameter}：{item.value} {item.unit}（{labels[item.basis]}）", "  " + item.reason])
        if item.source_ids:
            lines.extend(["  来源：" + ", ".join(item.source_ids), "  原文片段：" + item.quote])
    lines.extend(["", "## 输出结构与实际几何", ""])
    for entry in entries:
        geom = entry["geometry"]
        lengths = " / ".join(f"{number:.6f}" for number in geom["cell_lengths_angstrom"])
        lines.extend([f"- {entry['title']}：{geom['atom_count']}原子；a/b/c长度（Å）：{lengths}。"])
        if "vacuum_gap_angstrom" in geom:
            lines.append(f"  实测总真空间隙：{geom['vacuum_gap_angstrom']:.6f}Å；全部原子平面：{geom['atomic_planes']}。")
        lines.extend("  " + assumption for assumption in entry["assumptions"])
    lines.extend(["", "## 研究依据", ""])
    for finding in dossier.findings:
        lines.extend([f"- [{finding.source_id}] {finding.text}", "  原文：" + finding.quote,
                      "  类型：" + ("来源概述" if finding.interpretation == "source_summary" else "建模推断")])
    for source in dossier.research_bundle.evidence:
        lines.extend(["", f"### {source.source_id} · {source.title}", "", source.url,
                      "", f"取得范围：{source.kind}；读取时间：{source.retrieved_at}", "", source.excerpt,
                      "", "获取记录：" + source.provenance])
    lines.extend(["", "## 尚待验证与下一步", ""])
    lines.extend("- " + value for value in dossier.limitations + dossier.next_steps + dossier.research_bundle.warnings)
    lines.extend(["", "## 文件使用", "",
                  "各结构目录中的structure.json保留原子ID、约束、PBC和完整来源。structure.cif与POSCAR.vasp用于其他软件导入。",
                  "CIF不完整保存约束和本平台元数据；POSCAR不保存来源和PBC标记，VASP本身使用三维周期边界。",
                  "POSCAR按元素稳定归组；POSCAR.atom-map.json提供POSCAR序号、原始序号与atom_id对照，均从1开始。JSON与CIF保留原顺序。",
                  "若外部使用VASP，POTCAR须按归组后的元素顺序准备；本包不含POTCAR，MatWorkbench没有VASP计算引擎。",
                  "请以JSON及报告核对表面法向真空、固定原子和模型条件。sources.json与research.json保存调研记录；manifest.json记录文件SHA256。",
                  ""])
    return "\n".join(lines)


def export_research_bundle(dossier, structure: Structure, output_directory: str | Path, *,
                           comparisons: list[ResearchStructureVariant] | None = None, cancel_event=None) -> dict:
    """Write a new bundle atomically; never overwrite an existing user's folder."""
    from matwork.ai.research_modeling import ResearchModelingDossier

    checked = ResearchModelingDossier.model_validate(dossier.model_dump())
    structure = Structure.model_validate(structure.model_dump())
    if checked.status != "candidate":
        raise ValueError("尚无完整结构方案，不能导出结构包")
    expected = checked.model_dump(mode="json")
    if structure.metadata.get("research_modeling_provenance") != expected:
        raise ValueError("结构与调研记录不匹配，请重新生成后导出")
    if not _same_geometry(structure, checked.build(cancel_event=cancel_event)):
        raise ValueError("结构几何已改变，与调研方案不匹配；请重新生成后导出")
    if comparisons:
        raise ValueError("当前导出仅支持已确认的主结构")
    _check_cancel(cancel_event)
    parent = Path(output_directory).resolve(strict=True)
    if not parent.is_dir():
        raise ValueError("输出位置必须是已存在的文件夹")
    suffix = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    final = parent / ("MatWorkbench-research-" + suffix)
    stage = parent / (".matwork-research-" + uuid4().hex)
    stage.mkdir()
    try:
        variants = [ResearchStructureVariant("primary", "调研建议基底", structure, ())]
        if len(variants) > 5 or len({v.key for v in variants}) != len(variants):
            raise ValueError("结构组数量或标识无效")
        entries = []
        for variant in variants:
            _check_cancel(cancel_event)
            current = Structure.model_validate(variant.structure.model_dump())
            if current.metadata.get("research_modeling_provenance") != expected:
                raise ValueError("对照结构与调研记录不匹配")
            target = stage / variant.key
            target.mkdir()
            for filename in ("structure.json", "structure.cif"):
                _check_cancel(cancel_event)
                write_structure(current, target / filename)
            _check_cancel(cancel_event)
            _write_poscar(current, target)
            entries.append({"key": variant.key, "title": variant.title, "structure_id": current.id,
                            "geometry": _geometry(current), "assumptions": list(variant.assumptions)})
        _json(stage / "research.json", expected)
        _json(stage / "sources.json", checked.research_bundle.model_dump(mode="json"))
        (stage / "调研与结构说明.md").write_text(_report(checked, entries), encoding="utf-8")
        _check_cancel(cancel_event)
        files = sorted(path for path in stage.rglob("*") if path.is_file())
        hashes = {path.relative_to(stage).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
        _json(stage / "manifest.json", {"schema_version": "1.0", "created_at": utc_now(), "structures": entries,
                                        "sha256": hashes, "simulations_executed": False})
        _check_cancel(cancel_event)
        stage.rename(final)
        return {"directory": str(final), "files": sorted([*hashes, "manifest.json"]),
                "structures": entries, "sha256": hashes}
    except BaseException:
        # Only our freshly created directory can be cleaned up, never the parent
        # or an existing user directory (the destination is never reused).
        if stage.is_dir() and stage.parent == parent and stage.name.startswith(".matwork-research-"):
            shutil.rmtree(stage)
        raise
