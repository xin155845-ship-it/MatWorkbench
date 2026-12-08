"""Bounded, persistent research plans composed from existing AiiDA workflows.

The text is data. No generated command or code is evaluated. Parameter scans
must pass their actual energy criteria before the next stage is admitted.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from matwork.ai.build_assistant import auto_build, theoretical_parameters
from matwork.ai.intent import IntentInterpretation, _check_equivalence
from matwork.ai.provider import AIProviderError
from matwork.backend.runtime import content_hash
from matwork.backend.studies import StudyRequest
from matwork.models import MDSettings, QESettings, Resources, Structure, WorkflowRequest, new_id, utc_now
from matwork.science.assets import inspect_model_asset
from matwork.science.convergence import settings_for_point, validate_values
from matwork.science.modeling import StructurePlan, execute_plan

ACTIVE_RESEARCH = {"RUNNING"}


class ResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    question: str = Field(min_length=1, max_length=2000)
    original_question: str | None = Field(default=None, max_length=2000)
    interpretation: IntentInterpretation | None = None
    project_id: str
    structure_id: str | None = None
    kind: Literal["auto", "qe_convergence", "md_check"] = "auto"
    qe: QESettings | None = None
    md: MDSettings | None = None
    md_timestep_check: bool = True
    asset_choices: dict[str, str] = Field(default_factory=dict)
    resources: Resources = Field(default_factory=lambda: Resources(mpi_ranks=2, max_attempt_seconds=300))
    cutoff_values: list[float] | None = Field(default=None, min_length=3, max_length=8)
    kpoint_values: list[list[int]] | None = Field(default=None, min_length=3, max_length=8)
    energy_tolerance_ev_atom: float = Field(default=.001, gt=0, le=1)
    max_total_seconds: int = Field(default=1800, ge=30, le=86400)

    @model_validator(mode="after")
    def preserve_intent(self):
        if self.interpretation is not None:
            if (self.original_question != self.interpretation.original_question
                    or self.question != self.interpretation.professional_question):
                raise ValueError("专业表述必须与已采用的需求理解一致")
            try:
                _check_equivalence(self.original_question, self.question, purpose="research")
            except AIProviderError as exc:
                raise ValueError("专业表述改变了原始研究约束，请重新整理") from exc
        return self


class ResearchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(default_factory=new_id, pattern=r"^[A-Za-z0-9_-]{8,80}$")
    request: ResearchRequest
    structure: Structure
    kind: Literal["qe_convergence", "md_check"]
    qe: QESettings
    md: MDSettings
    cutoff_values: list[float] = Field(min_length=3, max_length=8)
    kpoint_values: list[list[int]] = Field(min_length=3, max_length=8)
    final_calculation: Literal["scf", "relax"] = "scf"
    assumptions: list[str] = Field(default_factory=list)
    unmet_requirements: list[str] = Field(default_factory=list)
    sources: list[dict] = Field(default_factory=list)
    recommendations: list[dict] = Field(default_factory=list)
    asset_sha256: dict[str, str] = Field(default_factory=dict)
    checks: list[dict] = Field(default_factory=list)
    asset_candidates: list[dict] = Field(default_factory=list)
    stages: list[str]
    max_calculations: int
    plan_hash: str = ""

    def digest(self):
        return content_hash(self.model_dump(mode="json", exclude={"plan_hash"}))

    @model_validator(mode="after")
    def validate_stages(self):
        expected = ["cutoff", "kpoints", "calculation"] if self.kind == "qe_convergence" else (["calculation", "md_halfstep"] if self.request.md_timestep_check else ["calculation"])
        if self.stages != expected:
            raise ValueError("研究阶段必须与已支持的流程一致")
        expected_count = len(self.cutoff_values) + len(self.kpoint_values) + 1 if self.kind == "qe_convergence" else len(expected)
        if self.max_calculations != expected_count:
            raise ValueError("研究计算数量与计划不一致")
        validate_values(self.cutoff_values, "ecutwfc_ry")
        validate_values(self.kpoint_values, "kpoints")
        return self


_TEMPERATURE = r"(?<![\d.A-Za-z])([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:K|开尔文)(?![a-z])"


def _temperature(question):
    values = re.findall(_TEMPERATURE, question, re.I)
    if len(set(values)) > 1:
        raise ValueError("当前自动MD只支持一个目标温度；温度扫描需要独立研究计划")
    return float(values[0]) if values else None


def halfstep_settings(settings: MDSettings) -> MDSettings:
    value = settings.model_copy(deep=True)
    value.timestep_fs /= 2
    value.equilibration_steps *= 2
    value.production_steps *= 2
    value.dump_every *= 2
    return MDSettings.model_validate(value.model_dump())


def _research_text_checks(request: ResearchRequest, kind: str):
    text = request.question + " " + (request.original_question or "")
    if kind == "md_check" and request.qe is not None or kind == "qe_convergence" and request.md is not None:
        raise ValueError("计算设置与所选研究类型不符；当前不支持QE与经典MD混合研究")
    if request.qe is not None and request.qe.calculation not in {"scf", "relax"}:
        raise ValueError("自动QE研究仅支持SCF或固定晶胞relax，不会覆盖vc-relax、bands或nscf请求")
    if re.search(r"晶胞弛豫|晶格弛豫|优化晶胞|晶胞优化|晶格优化|vc[-_]?relax", text, re.I):
        raise ValueError("当前自动研究只接入固定晶胞弛豫，不能代替晶胞优化")
    if re.search(r"蒙特卡洛|Monte\s*Carlo|(?<![A-Za-z])(?:MC|AIMD)(?![A-Za-z])|(?:第一性原理|从头算)(?:的)?分子动力学", text, re.I):
        raise ValueError("当前自动研究尚未接入蒙特卡洛或第一性原理分子动力学，不会替换为经典MD或SCF")
    if kind == "md_check" and re.search(r"(?<![A-Za-z])(?:DFT|QE)(?![A-Za-z])|Quantum\s*ESPRESSO|电子结构", text, re.I):
        raise ValueError("当前自动MD使用经典Si SW势，不能完成DFT与MD混合研究需求")
    if kind == "qe_convergence" and re.search(
        r"(?:不要|不做|不进行|禁止|无需|不需要|不用|不必|别)\s*(?:再)?(?:扫描|测试|改变|收敛)?\s*(?:k点|k网格|截断|收敛扫描)|"
        r"\b(?:no|without|do not|don't)\s+(?:(?:scan|vary|change)\s+)?(?:k.?points?|cutoffs?|convergence)\b", text, re.I):
        raise ValueError("自动QE流程包含截断和k点测试，与明确禁止条件冲突；请使用单次计算或独立收敛测试入口")
    if request.md_timestep_check and kind == "md_check" and re.search(r"(?:不要|不做|禁止|无需|不需要)\s*(?:半时间步|时间步对照|步长对照)", text):
        raise ValueError("原需求禁止时间步对照，请取消勾选MD半时间步对照后重新预览")
    if re.search(r"(?:kpoints|k点(?:网格)?|k网格)\s*[=:：为是]?\s*\d+\s*[x×*,，]", text, re.I):
        raise ValueError("文字中给定了具体k网格，不会将它误作超胞；请使用独立收敛入口或API的kpoint_values明确扫描列表")
    if re.search(r"(?:ecutwfc|ecutrho|conv_thr)(?:_ry)?\s*[=:：]\s*[0-9.eE+-]+\s*(?:eV|Ha|Hartree)(?![A-Za-z])", text, re.I):
        raise ValueError("文字中的QE能量参数仅接受Ry；请先换算eV或Hartree，不能静默当作Ry")
    if re.search(r"(?<![A-Za-z0-9_])(?:functional|input_dft|occupations|nspin|tot_charge|timestep_fs|production_steps|equilibration_steps|seed)\s*[=:：]", text, re.I):
        raise ValueError("这些计算参数请通过对应设置或本机API明确提供；不会忽略文字赋值并采用默认参数")
    if kind == "qe_convergence" and _temperature(text) is not None:
        raise ValueError("当前QE数值验证未接入指定温度的物性方法；不会忽略温度条件并将零温SCF当作研究结果")


def _md_text_parameters(question, md, explicit):
    patterns = {
        "timestep_fs": r"(?:时间步(?:长)?|timestep|(?<![A-Za-z])dt)\s*[=:：为是]?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(fs|ps)(?![A-Za-z])",
        "equilibration_steps": r"平衡(?:段|步数)?\s*[=:：为是]?\s*([+-]?\d+)\s*步",
        "production_steps": r"生产(?:段|步数)?\s*[=:：为是]?\s*([+-]?\d+)\s*步",
    }
    for field, pattern in patterns.items():
        matches = list(re.finditer(pattern, question, re.I))
        values = [float(m[1]) * (1000 if field == "timestep_fs" and m[2].lower() == "ps" else 1) for m in matches]
        if len(set(values)) > 1:
            raise ValueError("研究参数重复或冲突：" + field)
        if values:
            if explicit is not None and getattr(explicit, field) != values[0]:
                raise ValueError("文字与已填写计算参数冲突：" + field)
            setattr(md, field, values[0] if field == "timestep_fs" else int(values[0]))
            question = re.sub(pattern, "", question, flags=re.I)
    if re.search(r"(?:时间步(?:长)?|timestep|(?<![A-Za-z])dt)\s*[=:：为是]?\s*[+-]?[\d.]|\d+\s*步", question, re.I):
        raise ValueError("请用fs或ps给出时间步，并分别给出“平衡10000步、生产10000步”；不会忽略未明确的MD时长")
    return question, MDSettings.model_validate(md.model_dump())


def _final_calculation(question):
    operation = r"弛豫|优化结构|结构优化|(?<![A-Za-z])relax(?![A-Za-z])"
    negated = r"(?:不要|不做|不进行|禁止|无需|不需要|不用|不必|不|do not|don't)\s*(?:做|进行)?\s*(?:" + operation + ")"
    stripped = re.sub(negated, "", question, flags=re.I)
    if stripped != question and re.search(operation, stripped, re.I):
        raise ValueError("研究需求同时要求和禁止结构弛豫，请先消除冲突")
    return "relax" if re.search(operation, stripped, re.I) else "scf"


class ResearchManager:
    def __init__(self, service):
        self.service = service

    def _save(self, record):
        record["updated_at"] = utc_now()
        self.service.store.execute(
            "INSERT INTO service_control(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            ("research:" + record["id"], json.dumps(record, ensure_ascii=False, allow_nan=False)))

    def get(self, identity):
        row = self.service.store.one("SELECT value FROM service_control WHERE key=?", ("research:" + identity,))
        if not row:
            raise KeyError("研究流程不存在")
        return json.loads(row["value"])

    def list(self, project_id=None):
        records = [json.loads(row["value"]) for row in self.service.store.rows(
            "SELECT value FROM service_control WHERE key LIKE 'research:%'")]
        return sorted((r for r in records if project_id is None or r["project_id"] == project_id),
                      key=lambda r: (r["created_at"], r["id"]), reverse=True)

    def active_ids(self):
        return [r["id"] for r in self.list() if r["state"] in ACTIVE_RESEARCH]

    def _choose_assets(self, structure, qe, md, kind, *, apply_recommendations=True, overrides=None):
        checks, chosen, fingerprints, choices = [], {}, {}, []
        symbols = {site.symbol for site in structure.sites}
        asset_kind = "pseudopotential" if kind == "qe_convergence" else "potential"
        available = self.service.list_assets(asset_kind)
        targets = sorted(symbols) if kind == "qe_convergence" else ["Si"]
        for symbol in targets:
            reference = qe.pseudopotentials.get(symbol) if kind == "qe_convergence" else None
            if kind == "md_check" and md.potential_file != "Si.sw":
                reference = md.potential_file
            reference = (overrides or {}).get(f"{asset_kind}:{symbol}", reference)
            candidates = []
            for asset in available:
                try:
                    self.service._verify_asset(asset)
                    inspection = inspect_model_asset(asset["path"], asset_kind, expected_element=symbol)
                    if inspection.get("format") != ("upf" if kind == "qe_convergence" else "sw"):
                        continue
                    choices.append({"id": asset["id"], "element": symbol, "kind": asset_kind,
                                    "name": asset["name"], "filename": asset["filename"], "sha256": asset["sha256"]})
                    if not reference or reference in {asset["id"], asset["path"], asset["filename"]}:
                        candidates.append((asset, inspection))
                except ValueError:
                    continue
            if len(candidates) != 1:
                checks.append({"level": "error", "code": "RESEARCH_ASSET_SELECTION",
                    "message": f"{symbol}需要唯一且已核对的已登记{asset_kind}，当前匹配{len(candidates)}项；请在资产管理登记或显式选择"})
                continue
            asset, inspection = candidates[0]
            chosen[symbol] = asset["id"]
            fingerprints[asset["id"]] = asset["sha256"]
            if kind == "qe_convergence" and apply_recommendations:
                recommended_wfc = inspection.get("wfc_cutoff_ry", 0)
                recommended_rho = inspection.get("rho_cutoff_ry", 0)
                qe.ecutwfc_ry = max(qe.ecutwfc_ry, recommended_wfc)
                qe.ecutrho_ry = max(qe.ecutrho_ry, recommended_rho, qe.ecutwfc_ry)
        if kind == "qe_convergence":
            qe.pseudopotentials = chosen
            qe.pseudo_dir = "./pseudo"
        elif chosen:
            md.potential_file = chosen["Si"]
        return checks, fingerprints, choices

    def preview(self, request):
        request = ResearchRequest.model_validate(request)
        self.service._project(request.project_id)
        if not request.question.strip() or any(ord(c) < 32 and c not in "\n\t" for c in request.question):
            raise ValueError("研究需求不能为空或包含控制字符")
        kind = request.kind
        if kind == "auto":
            kind = "md_check" if re.search(r"分子动力学|(?<![A-Za-z])MD(?![A-Za-z])|LAMMPS|NVT|NVE", request.question, re.I) else "qe_convergence"
        _research_text_checks(request, kind)
        question = request.question
        temperature = _temperature(question)
        final = _final_calculation(request.question)
        if kind == "qe_convergence" and request.qe is not None and request.qe.calculation == "relax":
            if final == "scf" and re.search(r"弛豫|优化结构|结构优化|relax", request.question, re.I):
                raise ValueError("文字禁止弛豫，但填写的计算设置要求relax；请先消除冲突")
            final = "relax"
        md = (request.md or MDSettings(equilibration_steps=10000, production_steps=10000)).model_copy(deep=True)
        if kind == "md_check":
            question = re.sub(r"(?:温度(?:为|是|[=:：])?\s*)?" + _TEMPERATURE, "", question, flags=re.I)
            question, md = _md_text_parameters(question, md, request.md)
        assumptions, unmet, sources = [], [], []
        if request.structure_id:
            structure = self.service._structure_for(request.project_id, request.structure_id).model_copy(deep=True)
            assumptions.append("使用已选结构的原始坐标、晶胞及约束，不按研究文字另建或缩小模型。")
        else:
            built = auto_build(question)
            structure = built.structure
            assumptions, unmet, sources = built.assumptions[:], built.unmet_requirements[:], built.sources[:]
            if kind == "qe_convergence" and final == "relax":
                unmet = [value for value in unmet if value != "能量弛豫尚未在此初始几何中实现，需进一步建模/计算。"]
                assumptions.append("初始几何尚未弛豫；固定晶胞弛豫安排在数值收敛测试之后，以真实离子终止证据核验。")
            # Budget-conscious defaults only when no dimensions/cell choice were
            # specified; the original candidate and all deviations are recorded.
            explicit_size = re.search(r"\d\s*[×x*乘]|超胞|原胞|常规胞|cubic|primitive|层|真空|vacuum", question, re.I)
            if not explicit_size and built.proposal and all(structure.pbc):
                recipe = built.proposal.plan.recipe
                if recipe:
                    value = recipe.model_dump()
                    value.update(repeat=[1, 1, 1], cubic=False)
                    if kind == "md_check":
                        value.update(repeat=[2, 2, 2], cubic=True)
                    structure = execute_plan(StructurePlan.model_validate({"source": "recipe", "recipe": value, "operations": []}))
                    assumptions.append("未指定尺寸：QE从最小原胞开始验证数值参数；Si MD采用2×2×2常规胞。尺寸效应仍需单独测试。")
        if re.search(r"带隙|能带|态密度|热导|迁移率|扩散系数|形成能|吸附能|成核速率|band\s*gap|(?<![A-Za-z])(?:DOS|NEB)(?![A-Za-z])", request.question + " " + (request.original_question or ""), re.I):
            unmet.append("当前研究编排仅覆盖固定结构SCF数值收敛及Si MD检查；所述目标物性需要尚未接入的专门工作流。")
        qe = (request.qe or QESettings()).model_copy(deep=True)
        if kind == "qe_convergence" and request.qe is not None and any(not periodic and n != 1 for n, periodic in zip(qe.kpoints, structure.pbc)):
            raise ValueError("已填写k网格与非周期方向冲突；非周期方向请明确设置为1，不会静默修改")
        for field in ("ecutwfc_ry", "ecutrho_ry", "conv_thr_ry", "mixing_beta"):
            aliases = {"ecutwfc_ry": "ecutwfc", "ecutrho_ry": "ecutrho", "conv_thr_ry": "conv_thr", "mixing_beta": "mixing_beta"}
            tokens = re.findall(rf"(?<![A-Za-z0-9_]){aliases[field]}(?:_ry)?\s*[=:：]\s*([0-9.eE+-]+)", request.question, re.I)
            if len(set(tokens)) > 1:
                raise ValueError("研究参数重复或冲突：" + aliases[field])
            if tokens:
                if request.qe is not None and getattr(request.qe, field) != float(tokens[0]):
                    raise ValueError("文字与已填写计算参数冲突：" + aliases[field])
                setattr(qe, field, float(tokens[0]))
        qe = QESettings.model_validate(qe.model_dump())
        if temperature is not None and kind == "md_check":
            if request.md is not None and request.md.temperature_k != temperature:
                raise ValueError("文字与已填写计算参数冲突：temperature_k")
            md.temperature_k = temperature
            md = MDSettings.model_validate(md.model_dump())
        checks, fingerprints, asset_candidates = self._choose_assets(structure, qe, md, kind,
            apply_recommendations=request.qe is None and not re.search(r"ecutwfc|ecutrho", request.question, re.I), overrides=request.asset_choices)
        cutoff = request.cutoff_values or [float(qe.ecutwfc_ry * factor) for factor in (1, 1.5, 2)]
        mesh = list(qe.kpoints) if request.qe is not None else theoretical_parameters(structure)[0]["value"]
        if not any(structure.pbc):
            raise ValueError("自动研究需要至少一个周期方向；无周期分子需要专门方法，不会自动改变周期边界")
        scales = (1., 1.25, 1.5, 1.75, 2.) if request.qe is not None else (.5, .75, 1., 1.25, 1.5)
        proposed_grids = [[max(1, math.ceil(n * scale)) if periodic else 1
                           for n, periodic in zip(mesh, structure.pbc)] for scale in scales]
        grids = request.kpoint_values or list(dict.fromkeys(tuple(v) for v in proposed_grids))
        grids = [list(value) for value in grids]
        while request.kpoint_values is None and len(grids) < 3:
            grids.append([n + 1 if periodic else 1 for n, periodic in zip(grids[-1], structure.pbc)])
        if request.kpoint_values is None:
            assumptions.append("k点以已填写网格为起点，仅向更密网格测试；扫描项会改变，精度仍以真实能量差判断。" if request.qe is not None else
                "k点候选按当前晶胞倒格矢估算的0.20Å⁻¹参考间距，试选0.5、0.75、1、1.25、1.5倍网格；这是有限实验设计，精度仍以真实能量差判断。")
        validate_values(cutoff, "ecutwfc_ry")
        validate_values(grids, "kpoints")
        for point in cutoff:
            settings_for_point(qe, "ecutwfc_ry", point)
        qe.kpoints = tuple(grids[0])
        qe.calculation = "scf"
        stages = ["cutoff", "kpoints", "calculation"] if kind == "qe_convergence" else (["calculation", "md_halfstep"] if request.md_timestep_check else ["calculation"])
        if unmet:
            checks.append({"level": "error", "code": "RESEARCH_MODEL_INCOMPLETE",
                           "message": "尚未实现原始模型要求，未自动启动计算：" + "；".join(unmet)})
        if kind == "md_check" and ({site.symbol for site in structure.sites} != {"Si"} or not all(structure.pbc)):
            checks.append({"level": "error", "code": "RESEARCH_MD_SCOPE", "message": "自动MD当前仅支持三维周期纯Si及已登记SW势"})
        if len(structure.sites) > (128 if kind == "qe_convergence" else 512):
            checks.append({"level": "error", "code": "RESEARCH_SIZE", "message": "自动研究预览上限为QE128原子、MD512原子；显式尺寸未被缩小"})
        probe = WorkflowRequest(project_id=request.project_id, structure_id=structure.id, engine="qe" if kind == "qe_convergence" else "lammps",
                                qe=qe, md=md, resources=request.resources)
        if not checks:
            checks.extend(self._validate_inputs(probe, structure))
            if kind == "md_check" and request.md_timestep_check:
                candidate = probe.model_copy(deep=True)
                candidate.md = halfstep_settings(md)
                checks.extend(self._validate_inputs(candidate, structure))
            if kind == "qe_convergence":
                for variable, values in (("ecutwfc_ry", cutoff), ("kpoints", grids)):
                    for value in values:
                        candidate = probe.model_copy(deep=True)
                        candidate.qe = settings_for_point(qe, variable, value)
                        checks.extend(self._validate_inputs(candidate, structure))
                candidate = probe.model_copy(deep=True)
                candidate.qe.calculation = final
                checks.extend(self._validate_inputs(candidate, structure))
            checks = list({(c["code"], c["message"]): c for c in checks}.values())
        plan = ResearchPlan(request=request, structure=structure, kind=kind, qe=qe, md=md, cutoff_values=cutoff,
            kpoint_values=grids, final_calculation=final, assumptions=assumptions, unmet_requirements=unmet,
            sources=sources, recommendations=theoretical_parameters(structure), asset_sha256=fingerprints, checks=checks,
            asset_candidates=asset_candidates,
            stages=stages, max_calculations=len(cutoff) + len(grids) + 1 if kind == "qe_convergence" else len(stages))
        plan.plan_hash = plan.digest()
        return plan.model_dump(mode="json")

    def _validate_inputs(self, workflow, structure):
        from matwork.science.engines import generate_lammps, generate_qe
        settings = (workflow.qe if workflow.engine == "qe" else workflow.md).model_copy(deep=True)
        symbols = {site.symbol for site in structure.sites}
        if workflow.engine == "qe":
            references = [(s, settings.pseudopotentials.get(s, ""), "pseudopotential") for s in symbols]
        else:
            references = [("Si", settings.potential_file, "potential")]
        for symbol, reference, kind in references:
            row = self.service.store.one("SELECT * FROM assets WHERE id=? AND kind=?", (reference, kind))
            if not row:
                return [{"level": "error", "code": "RESEARCH_ASSET_MISSING", "message": "所选资产不再可用"}]
            self.service._verify_asset(row)
            inspect_model_asset(row["path"], kind, expected_element=symbol)
            if workflow.engine == "qe":
                settings.pseudopotentials[symbol] = row["sha256"][:16] + ".UPF"
            else:
                settings.potential_file = row["sha256"][:16] + ".sw"
        bundle = generate_qe(structure, settings) if workflow.engine == "qe" else generate_lammps(structure, settings)
        # _prepare additionally validates source paths and exact UPF/model bytes
        # after the structure has been saved. The preview never writes records.
        return [c.model_dump(mode="json") for c in bundle.checks if c.code not in {"ASSET_UNCHECKED", "PSEUDO_UNCHECKED"}]

    def create(self, plan):
        plan = ResearchPlan.model_validate(plan)
        if plan.plan_hash != plan.digest():
            raise ValueError("研究计划已改变；请重新预览，不采用过期计划")
        with self.service._lock:
            old = self.service.store.one("SELECT value FROM service_control WHERE key=?", ("research:" + plan.id,))
            if old:
                value = json.loads(old["value"])
                if value["plan"]["plan_hash"] != plan.plan_hash:
                    raise ValueError("同一研究ID不能用于不同计划")
                return value
            if self.service._is_closing():
                raise ValueError("后台服务正在停止，未启动研究")
            if self.service.installation_status().get("state") == "running":
                raise ValueError("计算环境安装期间不能启动研究")
            if any(c["level"] == "error" for c in plan.checks) or plan.unmet_requirements:
                raise ValueError("研究计划存在未解决问题；请先核对预览")
            for identity, digest in plan.asset_sha256.items():
                row = self.service.store.one("SELECT * FROM assets WHERE id=?", (identity,))
                if not row or row["sha256"] != digest:
                    raise ValueError("研究资产已改变；请重新预览")
                self.service._verify_asset(row)
            structure = self.service.save_structure(plan.request.project_id, plan.structure)
            workflow = WorkflowRequest(project_id=plan.request.project_id, structure_id=structure.id,
                engine="qe" if plan.kind == "qe_convergence" else "lammps", qe=plan.qe, md=plan.md, resources=plan.request.resources)
            bundle = self.service.preview(workflow)
            errors = [c.message for c in bundle.checks if c.level == "error"]
            if errors:
                raise ValueError("实际输入未通过检查：" + "；".join(errors))
            record = {"id": plan.id, "project_id": plan.request.project_id, "state": "RUNNING", "stage_index": 0,
                "plan": plan.model_dump(mode="json"), "workflow": workflow.model_dump(mode="json"),
                "runtime_settings": self.service.get_settings(), "children": [], "message": "研究计划已保存，等待顺序执行",
                "created_at": utc_now(), "updated_at": utc_now(), "output_directory": None, "report_error": None}
            self._save(record)
            self._advance(record)
            return self.get(plan.id)

    def _advance(self, record):
        if record["state"] != "RUNNING":
            return
        plan = ResearchPlan.model_validate(record["plan"])
        if record["runtime_settings"] != self.service.get_settings():
            record.update(state="NEEDS_ATTENTION", message="运行环境改变，停止扩展研究；保留已有任务待核对")
            self._save(record)
            return
        elapsed = (datetime.fromisoformat(utc_now()) - datetime.fromisoformat(record["created_at"])).total_seconds()
        if elapsed >= plan.request.max_total_seconds:
            self.cancel(record["id"], reason="已达研究总时间预算，不降低精度或继续提交；在途任务取消状态请查看实际记录")
            return
        index = record["stage_index"]
        stage = plan.stages[index]
        workflow = WorkflowRequest.model_validate(record["workflow"])
        if stage == "md_halfstep":
            workflow.md = halfstep_settings(workflow.md)
        child = next((c for c in record["children"] if c["stage"] == stage), None)
        if child is None:
            # Persist a deterministic identity before the potentially ambiguous
            # submission; both existing schedulers are idempotent across crashes.
            child = {"stage": stage, "id": f"research-{plan.id}-{index}", "kind": "study" if stage in {"cutoff", "kpoints"} else "run"}
            record["children"].append(child)
            self._save(record)
        try:
            if child["kind"] == "study":
                value = self.service.create_study(StudyRequest(study_id=child["id"], title="一句话研究 · " + stage,
                    workflow=workflow, variable="ecutwfc_ry" if stage == "cutoff" else "kpoints",
                    values=plan.cutoff_values if stage == "cutoff" else plan.kpoint_values,
                    energy_tolerance_ev_atom=plan.request.energy_tolerance_ev_atom))
            else:
                workflow.submission_id = child["id"]
                workflow.qe.calculation = plan.final_calculation
                value = self.service.submit(workflow)
                child["run_id"] = value["id"]
        except Exception as exc:
            record.update(state="NEEDS_ATTENTION", message=f"研究阶段待核对：{type(exc).__name__}；保留稳定编号，不构造新提交")
            self._save(record)
            return
        child["state"] = value["state"]
        record["message"] = f"{stage}：{value['state']} · 以真实任务记录更新"
        if child["kind"] == "study":
            child["completed_points"] = sum(p.get("convergence_point") is not None for p in value["points"])
            child["maximum_points"] = len(value["request"]["values"])
            record["message"] += f" · 已核验{child['completed_points']}个点，最多{child['maximum_points']}点"
        if value["state"] in {"UNKNOWN", "SUBMITTING", "NEEDS_ATTENTION"}:
            record["state"] = "NEEDS_ATTENTION"
        elif value["state"] in {"FAILED", "BLOCKED", "EXHAUSTED", "CANCELLED"}:
            record["state"] = "CANCELLED" if value["state"] == "CANCELLED" else "FAILED"
            record["message"] = f"{stage}未通过，停止后续阶段；" + value.get("message", "")
        elif value["state"] == "SUCCEEDED":
            if child["kind"] == "study":
                selected = (value.get("assessment") or {}).get("selected_value")
                if selected is None:
                    record.update(state="FAILED", message="研究阶段没有经过验证的选定参数")
                else:
                    workflow.qe = settings_for_point(workflow.qe, "ecutwfc_ry" if stage == "cutoff" else "kpoints", selected)
                    record["workflow"] = workflow.model_dump(mode="json")
            else:
                result = value.get("result") or {}
                if result.get("execution_complete") is not True or result.get("scientific_status") == "failed":
                    record.update(state="FAILED", message="最终任务没有完整求解证据；不生成完成结论")
                elif workflow.engine == "qe" and (result.get("scf_converged") is not True or result.get("energy_ev") is None
                        or plan.final_calculation == "relax" and result.get("ionic_converged") is not True):
                    record.update(state="FAILED", message="最终QE计算缺少对应SCF／弛豫终止证据，未通过研究核验")
                elif workflow.engine == "lammps" and result.get("metadata", {}).get("unit_style") != "metal":
                    record.update(state="FAILED", message="MD输出缺少可核对的metal单位证据，未通过研究核验")
            if record["state"] == "RUNNING":
                record["stage_index"] += 1
                if record["stage_index"] == len(plan.stages):
                    record.update(state="SUCCEEDED", message="计划内计算与证据核验完成；研究结论以报告范围为准")
        self._save(record)
        if record["state"] in {"SUCCEEDED", "FAILED", "CANCELLED"}:
            self._report(record)

    def tick(self):
        for value in self.list():
            if value["state"] == "RUNNING":
                self._advance(value)
            elif value["state"] in {"SUCCEEDED", "FAILED", "CANCELLED"} and not value.get("output_directory") and not value.get("report_error"):
                self._report(value)

    def enforce_limits(self):
        """Run BEFORE child studies can advance or admit another calculation."""
        for value in self.list():
            if value["state"] != "RUNNING":
                continue
            elapsed = (datetime.fromisoformat(utc_now()) - datetime.fromisoformat(value["created_at"])).total_seconds()
            if elapsed >= value["plan"]["request"]["max_total_seconds"]:
                self.cancel(value["id"], reason="已达研究总时间预算，不降低精度或继续提交；在途任务取消状态请查看实际记录")

    def cancel(self, identity, reason="研究取消已保存，不再提交后续阶段；实际任务状态独立核对"):
        with self.service._lock:
            record = self.get(identity)
            if record["state"] not in {"RUNNING", "NEEDS_ATTENTION"}:
                return record
            record.update(state="CANCELLED", message=reason)
            self._save(record)
            for child in record["children"]:
                if child["kind"] == "study":
                    try:
                        self.service.cancel_study(child["id"])
                    except KeyError:
                        pass
                else:
                    row = self.service.store.one("SELECT id FROM runs WHERE submission_id=?", (child["id"],))
                    if row:
                        self.service.cancel(row["id"])
            self._report(record)
            return self.get(identity)

    def evidence(self, identity):
        record = self.get(identity)
        studies, runs = [], {}
        for child in record["children"]:
            if child["kind"] == "study":
                try:
                    study = self.service.get_study(child["id"])
                except KeyError:
                    continue
                studies.append(study)
                for point in study["points"]:
                    if point["run_id"]:
                        runs[point["run_id"]] = self.service.get_run(point["run_id"])
            else:
                row = self.service.store.one("SELECT id FROM runs WHERE id=?", (child["run_id"],)) if child.get("run_id") else self.service.store.one("SELECT id FROM runs WHERE submission_id=?", (child["id"],))
                if row:
                    runs[row["id"]] = self.service.get_run(row["id"])
        return {"format": "matwork-research", "schema_version": "1.0", "research": record,
                "studies": studies, "runs": list(runs.values()), "synthetic_results": False,
                "scope": "计划内有限算例；连续相邻能量差不等于其他物性、基态、尺寸效应或动力学已验证"}

    def _report(self, record):
        if record.get("output_directory"):
            return
        try:
            from matwork.science.research_report import publish_research_report
            record["output_directory"] = str(publish_research_report(self.service.root, self.evidence(record["id"])))
            record["report_error"] = None
        except Exception as exc:
            record["report_error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            record["message"] += "；报告导出失败，计算证据保留，可重试生成报告"
        self._save(record)

    def retry_report(self, identity):
        with self.service._lock:
            record = self.get(identity)
            if record["state"] not in {"SUCCEEDED", "FAILED", "CANCELLED", "RESTORED"}:
                raise ValueError("研究尚在进行或待核对，不能生成最终报告")
            record["report_error"] = None
            self._report(record)
            return self.get(identity)
