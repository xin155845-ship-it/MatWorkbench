"""Evidence-bound research reports and plots from actual solver/study records."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from matwork.models import Structure, new_id, utc_now
from matwork.science.plotting import _RENDER_LOCK, PlotSettings, available_plots, export_plot
from matwork.science.structures import validate_structure, write_structure


def analyze_md_run(run: dict) -> dict:
    """Observed NVE drift and temperature statistics, not an equilibration test."""
    import numpy as np
    result = run.get("result") or {}
    metadata = result.get("metadata") or {}
    series = result.get("series") or {}
    phases = metadata.get("phases", [])
    if metadata.get("unit_style") != "metal":
        return {"available": False, "reason": "缺少metal单位证据"}
    names = ("step", "total_energy_ev", "temperature_k", "phase_index")
    if any(name not in series for name in names) or len({len(series[name]) for name in names}) != 1:
        return {"available": False, "reason": "NVE分析序列缺失或长度不同"}
    rows = np.asarray([series[name] for name in names], dtype=float).T
    if not np.isfinite(rows).all():
        return {"available": False, "reason": "序列包含非有限值"}
    indexes = [index for index, name in enumerate(phases) if name == "nve"]
    if len(indexes) != 1:
        return {"available": False, "reason": "需要唯一NVE段，不能混合不同积分阶段"}
    selected = rows[rows[:, 3] == indexes[0]]
    if len(selected) < 3 or not np.all(np.diff(selected[:, 0]) > 0):
        return {"available": False, "reason": "NVE需要至少3个严格递增的采样步"}
    request = run["request"]
    timestep = request["md"]["timestep_fs"]
    atoms = (run.get("extra", {}).get("atom_count") or run.get("bundle", {}).get("metadata", {}).get("atom_count"))
    if not atoms:
        # The caller supplies the immutable structure count when available.
        atoms = run.get("research_atom_count")
    if not atoms or atoms < 1:
        return {"available": False, "reason": "缺少可核对的结构原子数"}
    time_ps = (selected[:, 0] - selected[0, 0]) * timestep / 1000
    slope = float(np.polyfit(time_ps, selected[:, 1] / atoms, 1)[0])
    return {"available": True, "phase": "nve", "samples": len(selected), "duration_ps": float(time_ps[-1]),
            "timestep_fs": timestep, "seed": request["md"].get("seed"), "thermostat_damping_ps": max(.1, .1 * timestep),
            "energy_slope_ev_atom_ps": slope, "energy_range_ev_atom": float(np.ptp(selected[:, 1]) / atoms),
            "temperature_mean_k": float(np.mean(selected[:, 2])), "temperature_std_k": float(np.std(selected[:, 2], ddof=1)),
            "equilibration_verified": False, "sampling_convergence_verified": False,
            "scope": "已采样短轨迹的描述统计与线性漂移；未给出独立样本数、误差条或自动通过结论"}


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _publish_directory(source: Path, destination: Path) -> None:
    """Allow brief Windows file-indexer locks, without replacing an old report.

    Persistent permissions errors remain errors. The total backoff is bounded
    at 1.55s and no solver is rerun when report publication fails.
    """
    if destination.exists():
        raise FileExistsError("报告目标已存在，未覆盖：" + str(destination))
    for attempt in range(6):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == 5 or destination.exists():
                raise
            time.sleep(.05 * 2 ** attempt)


def publish_research_report(data_root: Path, evidence: dict) -> Path:
    # Share the same reentrant rendering lock as interactive publication plots.
    with _RENDER_LOCK:
        return _publish_research_report(data_root, evidence)


def _publish_research_report(data_root: Path, evidence: dict) -> Path:
    record = evidence["research"]
    identity = record["id"]
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,80}", identity):
        raise ValueError("研究编号无效")
    parent = data_root.resolve() / "research_outputs"
    parent.mkdir(exist_ok=True)
    destination = parent / identity
    fingerprint = record["plan"]["plan_hash"]
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("plan_hash") != fingerprint or manifest.get("research_state") != record["state"]:
            raise ValueError("已存在的报告与研究计划或状态不同，未覆盖")
        for name, digest in manifest["sha256"].items():
            target = (destination / name).resolve(strict=True)
            if not target.is_relative_to(destination.resolve()) or _digest(target) != digest:
                raise ValueError("已存在报告不完整或哈希不匹配，未覆盖")
        return destination
    with tempfile.TemporaryDirectory(prefix=".research-", dir=parent) as temporary:
        root = Path(temporary).resolve()
        assert root.is_relative_to(parent.resolve())
        (root / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        plan = record["plan"]
        lines = ["# 研究流程报告", "", plan["request"]["question"], "", f"执行状态：{record['state']}。{record['message']}", "",
                 "本报告由实际任务与数值记录生成。流程完成不等于原始科学问题已得到完整解决。", "", "## 模型与方法", "",
                 f"结构：{plan['structure']['name']}；{len(plan['structure']['sites'])}原子。",
                 f"计划最多{plan['max_calculations']}次计算，总时间预算{plan['request']['max_total_seconds']}秒。",
                 "", "默认选择与假设：", "", *["- " + x for x in plan["assumptions"]], "", "## 实际证据", ""]
        if plan["request"].get("original_question"):
            lines[2:2] = ["原始需求：" + plan["request"]["original_question"], "", "采用的专业表述："]
        initial = Structure.model_validate(plan["structure"])
        write_structure(initial, root / "initial-structure.json")
        write_structure(initial, root / "initial-structure.cif")
        if plan["kind"] == "qe_convergence":
            qe = record["workflow"]["qe"]
            methods = [f"交换关联泛函：{qe['functional']}；占据：{qe['occupations']}；自旋极化：{qe['spin_polarized']}。",
                f"末阶段参数：波函数截断{qe['ecutwfc_ry']}Ry，电荷密度截断{qe['ecutrho_ry']}Ry，k网格{'×'.join(map(str, qe['kpoints']))}。",
                f"SCF阈值：{qe['conv_thr_ry']}Ry；密度混合：{qe['mixing_beta']}；最大电子步数：{qe['electron_maxstep']}。"]
        else:
            md = plan["md"]
            methods = [f"SW势；metal单位；积分流程{md['mode']}；目标温度{md['temperature_k']}K。",
                f"时间步{md['timestep_fs']}fs；平衡段{md['equilibration_steps']}步；生产段{md['production_steps']}步；采样间隔{md['dump_every']}步。",
                f"随机种子：{md['seed']}；压力设置：{md['pressure_bar']}bar（仅适用于含压力控制的流程）。"]
        methods.extend(["资产内容SHA256：" + digest for digest in plan["asset_sha256"].values()])
        at = lines.index("## 实际证据")
        lines[at:at] = [*methods, "", "[初始结构JSON](initial-structure.json) · [初始结构CIF](initial-structure.cif)", ""]
        plot_warnings = []
        analyses = []
        for study in evidence["studies"]:
            variable = study["request"]["variable"]
            points = [p for p in study["points"] if p.get("convergence_point")]
            lines.extend([f"### {variable}：{study['state']}", "", study["message"], "",
                "| 参数值 | 总能量（eV） | 实际任务编号 |", "| --- | ---: | --- |"])
            with (root / f"{variable}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["parameter", "energy_ev", "run_id"])
                for point in points:
                    label = "×".join(map(str, point["value"])) if isinstance(point["value"], list) else str(point["value"])
                    writer.writerow([label, point["energy_ev"], point["run_id"]])
                    lines.append(f"| {label} | {point['energy_ev']:.10f} | {point['run_id']} |")
            lines.append("")
            if study.get("assessment"):
                assessment = study["assessment"]
                lines.extend([f"连续相邻能量差（eV/atom）：{assessment['deltas_ev_atom']}。",
                              f"本阶段阈值：{study['request']['energy_tolerance_ev_atom']}eV/atom；条件满足：{assessment['converged']}。", ""])
            if points:
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure
                figure = Figure(figsize=(3.35, 2.55), layout="constrained")
                FigureCanvasAgg(figure)
                axes = figure.subplots()
                labels = ["×".join(map(str, p["value"])) if isinstance(p["value"], list) else str(p["value"]) for p in points]
                energies = [p["energy_ev"] for p in points]
                axes.plot(range(len(points)), energies, "o-", color="#0072B2", markersize=4)
                axes.set_xticks(range(len(points)), labels, rotation=20)
                axes.set_xlabel("k-point mesh" if variable == "kpoints" else "Wavefunction cutoff (Ry)")
                axes.set_ylabel("Total energy (eV)")
                axes.ticklabel_format(axis="y", style="plain", useOffset=False)
                figure.savefig(root / f"{variable}.pdf")
                figure.savefig(root / f"{variable}.png", dpi=300)
                figure.clear()
                lines.append(f"![{variable}实际能量扫描]({variable}.png)")
        for run in evidence["runs"]:
            result = run.get("result") or {}
            lines.extend([f"### 任务{run['id']}", "", f"引擎：{run['request']['engine']}；状态：{run['state']}。",
                f"执行完整证据：{result.get('execution_complete')}；求解核验：{result.get('scientific_status')}。",
                f"AiiDA工作流：{run.get('workflow_uuid') or '未取得'}。", ""])
            if run["request"]["engine"] == "lammps":
                analysis = analyze_md_run({**run, "research_atom_count": len(plan["structure"]["sites"])})
                analyses.append({"run_id": run["id"], **analysis})
                if analysis["available"]:
                    lines.extend([f"实际时间步：{analysis['timestep_fs']}fs；随机种子：{analysis['seed']}。",
                        f"NVE采样：{analysis['samples']}点；已采样时长{analysis['duration_ps']:.6g}ps。",
                        f"拟合能量漂移：{analysis['energy_slope_ev_atom_ps']:.6g}eV/atom/ps；能量范围{analysis['energy_range_ev_atom']:.6g}eV/atom。",
                        f"NVE温度均值：{analysis['temperature_mean_k']:.6g}K；样本标准差{analysis['temperature_std_k']:.6g}K。",
                        "以上仅是已采样轨迹的描述统计，没有据此判定达到热平衡或采样收敛。", ""])
                else:
                    lines.extend(["未给出NVE数值判断：" + analysis["reason"], ""])
            final_geometry = result.get("metadata", {}).get("last_structure")
            if (run["request"]["engine"] == "qe" and run["request"]["qe"]["calculation"] == "relax"
                    and result.get("ionic_converged") is True and final_geometry and final_geometry.get("ionic_solver_converged") is True):
                if final_geometry["symbols"] != [site.symbol for site in initial.sites]:
                    raise ValueError("弛豫输出与输入原子顺序不一致，未导出结果结构")
                relaxed = initial.model_copy(deep=True)
                relaxed.id, relaxed.parent_id, relaxed.created_at = new_id(), initial.id, utc_now()
                relaxed.name += " · 实际固定晶胞弛豫结果"
                relaxed.cell = final_geometry.get("cell_angstrom") or initial.cell
                for site, position in zip(relaxed.sites, final_geometry["positions_angstrom"], strict=True):
                    site.position = tuple(position)
                relaxed.metadata["research_relaxation"] = {"run_id": run["id"], "ionic_converged": True,
                    "source": final_geometry["source"], "fixed_cell_from_input_if_unprinted": final_geometry.get("cell_angstrom") is None}
                if not validate_structure(relaxed).valid:
                    raise ValueError("弛豫输出未通过结构几何检查，未生成结果结构")
                write_structure(relaxed, root / "relaxed-structure.json")
                write_structure(relaxed, root / "relaxed-structure.cif")
                lines.append("[实际弛豫结构JSON](relaxed-structure.json) · [实际弛豫结构CIF](relaxed-structure.cif)；求解终止通过，不代表基态或尺寸收敛已验证。")
            for descriptor in available_plots(result)[:4]:
                try:
                    output = export_plot(result, PlotSettings(plot_key=descriptor.key), root / f"{run['id']}-{descriptor.key}.pdf",
                        context={"research_id": identity, "run_id": run["id"], "workflow_uuid": run.get("workflow_uuid")})
                    lines.append(f"- 科研绘图：[{descriptor.label}]({output.image.name})；配套CSV与来源JSON。")
                except ValueError as exc:
                    plot_warnings.append(f"{run['id']}/{descriptor.key}: {exc}")
            for warning in result.get("warnings", []):
                lines.append("- 求解提示：" + warning)
            lines.append("")
        lines.extend(["## 结论与后续验证", "",
            "- 只有收敛扫描通过预设的连续两次相邻每原子能量差阈值，才将所选参数用于下一阶段；未达到条件时停止，不放宽精度。",
            "- 固定初始几何的能量测试不证明其他物性或弛豫后模型已经收敛；还需独立验证更密采样、尺寸、真空、泛函与模型适用性。",
            "- MD任务结束不代表达到热平衡或具有足够独立样本；短轨迹仅用于流程与数值检查，不能据此宣称生长、成核速率或稳定相。",
            "- 尚未开展跨随机种子、重复样本、不确定度评估及目标物性独立确认。", "",
            "## 参考依据", "", *[f"- [{s.get('title', '内置参考')}]({s['url']})：{s.get('scope', '')}" for s in plan["sources"]],
            "- [Quantum ESPRESSO参数手册](https://www.quantum-espresso.org/Doc/INPUT_PW.html)",
            "- [LAMMPS NVE积分说明](https://docs.lammps.org/fix_nve.html)", "",
            "以上内置方法来源不表示本次执行了在线文献检索。", ""])
        if plot_warnings:
            lines.extend(["## 未生成的绘图", "", *["- " + text for text in plot_warnings]])
        available_md = [x for x in analyses if x.get("available")]
        comparison = None
        if len(available_md) == 2:
            coarse, fine = available_md
            same_protocol = (coarse["duration_ps"] == fine["duration_ps"] and coarse["seed"] is not None and coarse["seed"] == fine["seed"]
                             and coarse["timestep_fs"] == 2 * fine["timestep_fs"])
            ratio = fine["energy_range_ev_atom"] / coarse["energy_range_ev_atom"] if coarse["energy_range_ev_atom"] > 0 else None
            comparison = {"same_duration_and_seed": same_protocol, "energy_range_ratio_half_to_full": ratio,
                          "same_thermostat_damping": coarse["thermostat_damping_ps"] == fine["thermostat_damping_ps"],
                          "sampling_convergence_verified": False, "scope": "同一模型、同一初始种子和物理时长的时间步对照；混沌轨迹不能逐点相减，未据此证明采样或材料精度"}
            lines.extend(["", "## 时间步对照", "", f"同一物理时长与种子：{same_protocol}。",
                f"半时间步／原时间步的已采样NVE能量范围比：{ratio}。",
                "此对照只描述数值积分的敏感性；轨迹会分岔，不能逐点相减或据两条短轨迹证明统计收敛。", ""])
            if not comparison["same_thermostat_damping"]:
                lines.append("本次NVT阻尼时长也随生成器规则改变；不能将轨迹差异只归因于积分时间步，需要另行控制阻尼对照。")
        (root / "报告.md").write_text("\n".join(lines), encoding="utf-8")
        (root / "analysis.json").write_text(json.dumps({"md": analyses, "md_timestep_comparison": comparison}, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        manifest = {"format": "matwork-research-report", "schema_version": "1.0", "research_id": identity,
            "plan_hash": fingerprint, "research_state": record["state"], "actual_run_ids": [r["id"] for r in evidence["runs"]],
            "plot_warnings": plot_warnings, "scientific_claim_scope": "bounded_workflow_and_recorded_solver_evidence",
            "sha256": {p.name: _digest(p) for p in sorted(root.iterdir()) if p.is_file()}}
        (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        # Move files out of the TemporaryDirectory before it performs cleanup.
        _publish_directory(root, destination)
    return destination
