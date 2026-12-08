"""Scientific AI operations with finite schemas and explicit review boundaries.

LLM output proposes data only. ASE makes coordinates, QE does electronic
structure, and application functions recheck current parameters and locks.
No API keys, generated programs, shell execution or automatic submission here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from matwork.ai.connections import AIClient, _check_cancel
from matwork.ai.provider import MAX_LOG_BYTES, MAX_LOG_EXCERPT_CHARS, AIProviderError
from matwork.ai.research import ResearchBundle
from matwork.models import QESettings, Structure
from matwork.science.recipes import StructureRecipe, build_recipe

QE_MANUAL = "https://www.quantum-espresso.org/Doc/INPUT_PW.html"
FieldName = Literal["ecutwfc_ry", "ecutrho_ry", "kpoints", "mixing_beta", "electron_maxstep"]
Value = float | int | list[Annotated[int, Field(ge=1, le=256)]]
ALLOWED_FIELDS = frozenset({"ecutwfc_ry", "ecutrho_ry", "kpoints", "mixing_beta", "electron_maxstep"})


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class _RecipeResponse(_Strict):
    recipe: StructureRecipe | None
    assumptions: list[str] = Field(max_length=20)
    refusal: str | None = Field(default=None, max_length=1200)

    @model_validator(mode="after")
    def recipe_or_refusal(self):
        if (self.recipe is None) == (not self.refusal):
            raise ValueError("必须给出配方或拒绝原因，不能同时给出或全部省略")
        return self


class RecipeProposal(_Strict):
    question: str
    recipe: StructureRecipe
    assumptions: list[str]
    mode: str
    model: str | None = None
    warnings: list[str] = Field(default_factory=list)
    automatic_execution: Literal[False] = False

    def build(self) -> Structure:
        result = build_recipe(self.recipe)
        result.metadata["recipe_provenance"] = {
            "question": self.question, "mode": self.mode, "model": self.model,
            "assumptions": self.assumptions, "notice": "预览配方由用户显式执行；未做能量优化"}
        return result


def _question(text: str) -> str:
    if not isinstance(text, str) or not text.strip() or len(text) > 2000 or "\0" in text:
        raise ValueError("建模指令须为1—2000字符")
    if re.search(r"[`{};]|(?:exec|eval|import|subprocess)\s*\(", text, re.I):
        raise ValueError("仅支持结构配方，不接受代码或任意脚本")
    return text.strip()


def _rule_recipe(text: str) -> tuple[StructureRecipe, list[str]]:
    """Consume a small grammar; leftover text is rejected rather than guessed."""
    working = text.lower().replace("（", "(").replace("）", ")").replace("×", "x")
    if not re.search(r"(?<![a-z])si(?![a-z])|硅", working):
        raise ValueError("离线规则仅支持Si；GaAs/GaN请填写完整严格配方或使用AI连接")
    slab = bool(re.search(r"slab|表面|薄片|001|100", working))
    if re.search(r"111|110|(?<!未)重构|二聚|缺陷|掺杂|空位|吸附|氢|钝化|adsorb|defect|dimer|(?<!un)reconstruct", working):
        raise ValueError("此配方生成器只支持Si体相和理想未重构Si(001)表面；该操作尚未实现")
    assumptions = []

    def take(pattern, default, label, cast=float):
        nonlocal working
        matches = list(re.finditer(pattern, working, re.I))
        if len(matches) > 1:
            raise ValueError(f"{label}重复或冲突；请只给出一个明确值")
        if matches:
            value = cast(matches[0].group(1))
            working = working[:matches[0].start()] + " " + working[matches[0].end():]
            return value
        assumptions.append(f"未指定{label}，采用可编辑初始值{default}；未优化、未验证收敛")
        return default

    a = take(r"(?:a\s*=|晶格常数\s*[=:：]?)\s*(\d+(?:\.\d+)?)\s*(?:angstrom|å|埃)?", 5.43, "a（Å）")
    repeats = re.findall(r"(?<!\d)(\d+)\s*x\s*(\d+)\s*x\s*(\d+)(?!\d)", working)
    if len(repeats) > 1:
        raise ValueError("超胞重复次数重复")
    if repeats:
        repeat = [int(x) for x in repeats[0]]
        working = re.sub(r"(?<!\d)\d+\s*x\s*\d+\s*x\s*\d+(?!\d)", " ", working)
    else:
        repeat = [2, 2, 1] if slab else [1, 1, 1]
        assumptions.append(f"未指定重复次数，采用{repeat}；可在预览配方修改")
    if slab:
        planes = take(r"(?:layers?|原子平面|层数)\s*[=:：]?\s*(\d+)", None, "原子平面数", int)
        if planes is None:
            planes = take(r"(\d+)\s*(?:层|planes?)", 8, "原子平面数", int)
            assumptions = [v for v in assumptions if "初始值None" not in v]
        vacuum = take(r"(?:vacuum|真空(?:间隙|层)?)\s*[=:：]?\s*(\d+(?:\.\d+)?)\s*(?:angstrom|å|埃)?",
                      15.0, "总真空间隙（Å）")
        fixed = take(r"(?:central_fixed_planes|固定中央层|中央固定层)\s*[=:：]?\s*(\d+)", 0, "中央固定原子平面数", int)
    else:
        planes, vacuum, fixed = None, None, 0
    working = re.sub(r"\(?\s*(?:001|100)\s*\)?", " ", working)
    working = re.sub(r"(?<![a-z])(?:si|bulk|slab|diamond|cubic|build|create|make|silicon|supercell|please|unreconstructed|ideal|a)(?![a-z])", " ", working)
    working = re.sub(r"(?:请|帮我|生成|建立|构建|一个|硅|金刚石|晶体|体相|立方|常规胞|表面|薄片|超胞|的|重复|大小|理想|未重构)", " ", working)
    if re.sub(r"[\s,，。.:：()=\-]", "", working):
        raise ValueError("指令包含离线规则不支持或未明确解析的内容；请编辑严格配方，或简写为Si bulk 2x2x2 / Si(001) slab layers=8 vacuum=15")
    if slab:
        assumptions.append("构建理想未重构Si(001)；总真空间隙指周期镜像间总空隙，ASE每侧各取一半；未假定稳定重构")
    else:
        assumptions.append("采用Si金刚石立方常规胞；未优化")
    return StructureRecipe(kind="si001_slab" if slab else "bulk", material="Si", crystal="diamond", a_angstrom=a,
        repeat=repeat, cubic=not slab, atomic_planes=planes, vacuum_gap_angstrom=vacuum, central_fixed_planes=fixed), assumptions


def propose_structure(question: str, *, client: AIClient | None = None, cancel_event=None) -> RecipeProposal:
    question = _question(question)
    _check_cancel(cancel_event)
    if re.search(r"缺陷|掺杂|空位|吸附|钝化|二聚|屈曲|adsorb|defect|vacanc|dimer|buckl|(?<!未)重构|(?<!un)reconstruct", question, re.I):
        raise ValueError("有限配方尚不支持缺陷、吸附或重构建模；请使用对应确定性结构操作")
    if re.search(r"(?:Si|硅)\s*[（(]?\s*(?:111|110)", question, re.I):
        raise ValueError("当前表面配方仅支持理想Si(001)，不会替换请求的晶面")
    if client is None:
        recipe, assumptions = _rule_recipe(question)
        return RecipeProposal(question=question, recipe=recipe, assumptions=assumptions, mode="deterministic_rule",
            warnings=["未调用任何AI模型；此结果来自有限离线语法规则。", "请先审阅/编辑配方，再显式执行建模；所有结构均未优化。"])
    result = client.generate_json("structure_recipe", {"question": question,
        "requirements": "只生成schema内的有限配方；未知操作拒绝。Si可用a=5.43Å初始值但须列入assumptions。"
            "GaAs必须从用户输入取得a，GaN必须从用户输入取得a/c/u和纤锌矿晶型，不能编造参数。"
            "表面仅支持理想未重构Si(001)，真空为总周期镜像间隙；其余缺陷/吸附/重构操作拒绝。"},
        _RecipeResponse, scopes={"question"}, cancel_event=cancel_event)
    value = _RecipeResponse.model_validate(result.value.model_dump())
    if value.recipe is None:
        raise AIProviderError("模型拒绝此建模指令：" + str(value.refusal))
    # Never allow a model to invent compound crystal lattice parameters.
    if value.recipe.material != "Si":
        crystal_pattern = "zincblende|闪锌矿" if value.recipe.material == "GaAs" else "wurtzite|纤锌矿"
        if not re.search(crystal_pattern, question, re.I):
            raise AIProviderError("化合物晶型须在用户指令中明确，不能由模型默认为某一晶型")
        for field, number in (("a", value.recipe.a_angstrom), ("c", value.recipe.c_angstrom), ("u", value.recipe.u)):
            if number is None:
                continue
            match = re.search(rf"\b{field}\s*=\s*(\d+(?:\.\d+)?)", question, re.I)
            if not match or not math.isclose(float(match[1]), number, rel_tol=1e-10):
                raise AIProviderError("化合物晶格参数必须由用户用a=、c=、u=显式给出，模型不得补全或修改")
    else:
        match = re.search(r"(?:\ba\s*=|晶格常数\s*[=:：]?)\s*(\d+(?:\.\d+)?)", question, re.I)
        expected_a = float(match[1]) if match else 5.43
        if not math.isclose(value.recipe.a_angstrom, expected_a, rel_tol=1e-10):
            raise AIProviderError("Si晶格常数必须使用用户明示值或标记的5.43Å初始值，模型不得另行编造")
        if not match:
            value.assumptions.append("未指定Si晶格常数，采用5.43Å未优化初始值；不能视为目标条件下平衡晶格常数")
    return RecipeProposal(question=question, recipe=value.recipe, assumptions=value.assumptions,
        mode=result.provider, model=result.model, warnings=["已调用真实AI连接；仅配方建议，未执行建模或计算。",
        "所有配方均为未优化种子；请核对晶型、原子层、真空定义和重复次数。"])


class ParameterSuggestion(_Strict):
    field: FieldName
    before: Value
    after: Value
    original_after: Value | None = None
    reason: str = Field(min_length=1, max_length=1600)
    source_ids: list[str] = Field(default_factory=list, max_length=8)
    evidence_quotes: list[str] = Field(default_factory=list, max_length=8)
    origin: Literal["llm", "rule", "upf_metadata", "user_edit"]
    requires_convergence: Literal[True] = True


class ParameterAdvice(_Strict):
    summary: str
    suggestions: list[ParameterSuggestion] = Field(max_length=10)
    settings_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    structure_id: str | None = None
    mode: str
    model: str | None = None
    warnings: list[str] = Field(default_factory=list, max_length=30)
    official_urls: list[str] = Field(default_factory=lambda: [QE_MANUAL])
    automatic_execution: Literal[False] = False


class _Candidate(_Strict):
    field: FieldName
    after: Value
    reason: str = Field(min_length=1, max_length=1200)
    source_ids: list[str] = Field(min_length=1, max_length=8)
    evidence_quotes: list[str] = Field(min_length=1, max_length=8)


class _AdviceResponse(_Strict):
    summary: str = Field(min_length=1, max_length=1200)
    suggestions: list[_Candidate] = Field(max_length=5)
    cautions: list[str] = Field(max_length=10)


def settings_fingerprint(settings: QESettings) -> str:
    return hashlib.sha256(json.dumps(settings.model_dump(), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _current(settings, field):
    value = getattr(settings, field)
    return list(value) if isinstance(value, tuple) else value


def _locks(fields: Iterable[str]) -> set[str]:
    values = set(fields)
    if not values <= set(QESettings.model_fields):
        raise ValueError("锁定列表含未知QE参数")
    return values


def research_goal_locks(*descriptions: str) -> set[str]:
    """Honor explicit keep-unchanged goals in both local and provider advice.

    This is a bounded recognizer for the five editable fields, not a claim to
    understand every research constraint. The UI exposes the resulting locks.
    """
    fields = set()
    aliases = {
        "ecutwfc_ry": r"波函数.{0,6}截断|ecutwfc(?:_ry)?|wavefunction.{0,6}cutoff",
        "ecutrho_ry": r"电荷密度.{0,6}截断|密度截断|ecutrho(?:_ry)?|charge.{0,8}cutoff",
        "kpoints": r"k\s*点|k\s*网格|k[-_ ]?points?|k[-_ ]?mesh",
        "mixing_beta": r"混合因子|密度混合|mixing[_ ]beta",
        "electron_maxstep": r"迭代(?:上限|步数)|电子(?:迭代)?步数|electron[_ ]maxstep",
    }
    restriction = (r"(?:不要|禁止|别|不允许)(?:再|随意|随便)?(?:修改|改变|调整|改|动|变)|"
                   r"不改|不动|保持.{0,60}不变|维持.{0,60}不变|锁定|固定|"
                   r"do\s+not\s+(?:change|modify|adjust)|don't\s+(?:change|modify|adjust)|"
                   r"keep.{0,60}(?:unchanged|fixed)|leave.{0,60}unchanged")
    for description in descriptions:
        if not isinstance(description, str) or len(description) > 6000 or "\0" in description:
            raise ValueError("研究目标须为不超过6000字符的文本")
        for clause in re.split(r"[,，。；;\n]", description):
            if re.search(r"(?:不要|别|无需|取消|解除)(?:再)?(?:锁定|固定)", clause):
                continue
            if not re.search(restriction, clause, re.I):
                continue
            found = {field for field, pattern in aliases.items() if re.search(pattern, clause, re.I)}
            if not found & {"ecutwfc_ry", "ecutrho_ry"} and re.search(r"截断(?:能|参数)?|\bcutoffs?\b", clause, re.I):
                found.update({"ecutwfc_ry", "ecutrho_ry"})
            fields.update(found)
    return fields


def _validate_change(settings: QESettings, field: str, after, *, structure=None, diagnostic=False):
    if field not in ALLOWED_FIELDS or isinstance(after, bool):
        raise ValueError("建议参数不在白名单或类型无效")
    data = settings.model_dump()
    if field == "kpoints":
        if not isinstance(after, list) or len(after) != 3 or any(type(v) is not int for v in after):
            raise ValueError("k点必须是三个正整数")
        if diagnostic:
            raise ValueError("SCF诊断不能改变k点")
        if any(after[i] < settings.kpoints[i] for i in range(3)):
            raise ValueError("可应用建议不能降低k网格密度；无效真空方向设置须另行人工修正")
        if structure is not None:
            if any(not p and after[i] != 1 for i, p in enumerate(structure.pbc)):
                raise ValueError("声明真空方向只能建议1个Gamma网格点")
            if any(p and after[i] < settings.kpoints[i] for i, p in enumerate(structure.pbc)):
                raise ValueError("建议不能降低周期方向k网格密度")
    elif field == "electron_maxstep":
        if type(after) is not int or not settings.electron_maxstep < after <= min(1000, settings.electron_maxstep * 2):
            raise ValueError("SCF迭代上限仅可增加，最多翻倍且不超过1000")
    elif field == "mixing_beta":
        if not isinstance(after, (int, float)) or not .05 <= after < settings.mixing_beta:
            raise ValueError("仅允许将mixing_beta减小至不低于0.05")
    else:
        if diagnostic:
            raise ValueError("SCF诊断不能改变截断能")
        if not isinstance(after, (int, float)) or after <= getattr(settings, field):
            raise ValueError("截断能建议只可增加，不能降低数值精度")
    data[field] = tuple(after) if field == "kpoints" else after
    checked = QESettings.model_validate(data)
    return _current(checked, field)


def _scientific_settings(settings: QESettings) -> dict:
    """Explicit disclosure allowlist: never transmit local asset references."""
    allowed = {"calculation", "ecutwfc_ry", "ecutrho_ry", "kpoints", "koffset", "conv_thr_ry",
        "mixing_beta", "electron_maxstep", "occupations", "smearing", "degauss_ry", "total_charge",
        "spin_polarized", "starting_magnetization", "force_threshold_ev_a"}
    data = settings.model_dump(mode="json", include=allowed)
    # A functional is a scientific identifier; paths/free-form annotations are
    # not scientific context and cannot pass through this disclosure boundary.
    if not re.fullmatch(r"[A-Za-z0-9+_. -]{1,80}", settings.functional):
        raise ValueError("泛函标识含路径或非科学标识内容；未发送参数")
    data["functional"] = settings.functional
    data["pseudopotential_elements"] = sorted(settings.pseudopotentials)
    return data


def _scientific_headers(metadata: dict[str, dict] | None, structure: Structure) -> dict:
    result = {}
    for element in sorted({site.symbol for site in structure.sites}):
        record = (metadata or {}).get(element, {})
        if record.get("element") != element:
            continue
        clean = {"element": element}
        for key in ("z_valence", "wfc_cutoff_ry", "rho_cutoff_ry"):
            value = record.get(key)
            if type(value) in (int, float) and math.isfinite(value) and value > 0:
                clean[key] = float(value)
        if record.get("pseudo_type") in {"NC", "US", "USPP", "PAW"}:
            clean["pseudo_type"] = record["pseudo_type"]
        for key in ('builtin_library_id', 'cutoff_source', 'rho_cutoff_source', 'library_source_url'):
            if isinstance(record.get(key), str):
                clean[key] = record[key][:512]
        result[element] = clean
    return result


def suggest_qe_parameters(bundle: ResearchBundle | dict, settings: QESettings, structure: Structure,
                          upf_metadata: dict[str, dict] | None = None, *, client: AIClient | None = None,
                          locked_fields: Iterable[str] = (), goal: str | None = None, cancel_event=None) -> ParameterAdvice:
    bundle = ResearchBundle.model_validate(bundle)
    settings = QESettings.model_validate(settings)
    structure = Structure.model_validate(structure)
    locked = _locks(locked_fields)
    if goal is not None:
        locked.update(research_goal_locks(goal))
    _check_cancel(cancel_event)
    suggestions = []
    warnings = ["数值建议是待验证的起点；来源ID和引文校验不等于来源已证明该参数适用于当前体系。",
                "泛函、赝势、电荷、自旋、占据和目标精度均不在可修改白名单。"]
    headers = _scientific_headers(upf_metadata, structure)
    if any(headers.get(element, {}).get("pseudo_type") is None for element in {site.symbol for site in structure.sites}):
        warnings.append("当前赝势类型尚未完整核对；手册中的NC/USPP/PAW比例不能视为当前赝势的已验证推荐值。")
    if goal:
        warnings.append("已保留用户确认的研究目标；复杂目标仍需对照建议逐项审阅。")
    if client is not None:
        payload = {"research": bundle.model_dump(), "settings": _scientific_settings(settings),
            "structure_summary": {"composition": sorted({s.symbol for s in structure.sites}),
                "atom_count": len(structure.sites), "pbc": structure.pbc, "cell_angstrom": structure.cell},
            "upf_metadata": headers, "locked_fields": sorted(locked),
            "requirements": "只建议白名单内未锁定参数；source_ids必须来自research，evidence_quotes与ID一一对应且逐字摘自excerpt。"
                "题录无摘要不能支持数值参数。截断能与周期k网格只可增大；混合因子只可降低至>=0.05，SCF步数最多翻倍且<=1000。"
                "没有足够证据可返回空suggestions。不得声称已验证收敛或加速。"}
        if goal:
            payload["confirmed_research_goal"] = goal
        result = client.generate_json("qe_parameter_research", payload, _AdviceResponse,
            scopes={"question", "research_metadata", "parameters", "structure_summary"}, cancel_event=cancel_event)
        value = _AdviceResponse.model_validate(result.value.model_dump())
        sources = {s.source_id: s for s in bundle.evidence}
        seen = set()
        for item in value.suggestions:
            if item.field in locked or item.field in seen:
                raise AIProviderError("AI建议包含锁定或重复参数；整批建议未采用")
            if len(item.source_ids) != len(item.evidence_quotes):
                raise AIProviderError("引用来源和摘录数量不一致；整批建议未采用")
            for sid, quote in zip(item.source_ids, item.evidence_quotes):
                source = sources.get(sid)
                normalized = " ".join(quote.split())
                if (source is None or source.kind == "metadata" or len(normalized) < 8
                        or normalized not in " ".join(source.excerpt.split())):
                    raise AIProviderError("AI引用了未取得的来源、仅题录或不存在的原文；整批建议未采用")
            after = _validate_change(settings, item.field, item.after, structure=structure)
            suggestions.append(ParameterSuggestion(field=item.field, before=_current(settings, item.field), after=after, original_after=after,
                reason=item.reason, source_ids=item.source_ids, evidence_quotes=item.evidence_quotes, origin="llm"))
            seen.add(item.field)
        warnings.extend(value.cautions)
        return ParameterAdvice(summary=value.summary, suggestions=suggestions, settings_fingerprint=settings_fingerprint(settings),
            structure_id=structure.id, mode=result.provider, model=result.model, warnings=warnings)
    # Never manufacture paper-backed numbers. Header recommendations are
    # explicitly asset metadata, not conclusions extracted from a paper.
    for field, metadata_key in (("ecutrho_ry", "rho_cutoff_ry"), ("ecutwfc_ry", "wfc_cutoff_ry")):
        values = []
        used = []
        for element in sorted({site.symbol for site in structure.sites}):
            record = (upf_metadata or {}).get(element, {})
            number = record.get(metadata_key)
            if record.get("element") == element and type(number) in (int, float) and math.isfinite(number) and number > 0:
                values.append(float(number))
                library_id = record.get('builtin_library_id')
                used.append(f"Library:{library_id}:{metadata_key}" if library_id else f"UPF:{element}:{metadata_key}")
        if values and field not in locked and max(values) > getattr(settings, field):
            try:
                after = _validate_change(settings, field, max(values), structure=structure)
            except ValueError:
                warnings.append(f"UPF头{field}建议需同时调整其他截断参数；本次未生成不兼容单项建议")
                continue
            suggestions.append(ParameterSuggestion(field=field, before=_current(settings, field), after=after, original_after=after,
                reason=("采用文件校验和匹配的内置资料建议值：PseudoDojo波函数Ha换算为Ry、密度取NC的4倍初始估计；SSSP使用其官方波函数和密度截断表（Ry）。仍需当前体系的收敛测试。"
                        if any(source.startswith('Library:') for source in used) else
                        "采用已检查UPF头提供的推荐截断能最大值作为收敛测试起点，不能证明当前体系已收敛。"),
                origin="upf_metadata", source_ids=used))
    warnings.append("未调用AI模型；离线模式读取已核对的赝势元数据和配套验证报告，不从题录推测数值。")
    return ParameterAdvice(summary="UPF元数据的可审阅收敛测试起点" if suggestions else "现有证据不足以给出可应用的数值建议",
        suggestions=suggestions, settings_fingerprint=settings_fingerprint(settings), structure_id=structure.id,
        mode="deterministic_rule", warnings=warnings)


def apply_qe_advice(settings: QESettings, advice: ParameterAdvice | dict, accepted_fields: Iterable[str], *,
                    locked_fields: Iterable[str] = (), structure: Structure | None = None) -> QESettings:
    settings = QESettings.model_validate(settings)
    advice = ParameterAdvice.model_validate(advice)
    locked = _locks(locked_fields)
    accepted = list(accepted_fields)
    if len(accepted) != len(set(accepted)):
        raise ValueError("接受的参数重复")
    if settings_fingerprint(settings) != advice.settings_fingerprint:
        raise ValueError("参数已在建议生成后改变；请重新生成建议，避免覆盖较新设置")
    lookup = {s.field: s for s in advice.suggestions}
    if len(lookup) != len(advice.suggestions) or not set(accepted) <= set(lookup) or set(accepted) & locked:
        raise ValueError("接受的参数不存在、重复或已锁定")
    if structure is not None:
        structure = Structure.model_validate(structure)
        if advice.structure_id is not None and structure.id != advice.structure_id:
            raise ValueError("建议生成后所选结构已改变；请重新调研参数")
    if "kpoints" in accepted and structure is None:
        raise ValueError("应用k点建议必须提供原结构并复核周期边界条件")
    data = settings.model_dump()
    for field in accepted:
        item = lookup[field]
        if _current(settings, field) != item.before:
            raise ValueError("参数before快照不匹配")
        if item.original_after is not None and item.after != item.original_after and item.origin != "user_edit":
            raise ValueError("建议值已手工修改；须标记origin=user_edit，原引文不直接支持修改后的值")
        after = _validate_change(settings, field, item.after, structure=structure)
        data[field] = tuple(after) if field == "kpoints" else after
    result = QESettings.model_validate(data)
    if result.ecutrho_ry < result.ecutwfc_ry:
        raise ValueError("部分接受后截断能组合不兼容，请审阅相关项")
    return result


def diagnose_qe_convergence(settings: QESettings, log: str, *, client: AIClient | None = None,
                            locked_fields: Iterable[str] = (), cancel_event=None) -> ParameterAdvice:
    """Bounded technical trial only; no change to physical model or tolerances."""
    settings = QESettings.model_validate(settings)
    locked = _locks(locked_fields)
    if not isinstance(log, str) or not log.strip() or "\0" in log or len(log.encode()) > MAX_LOG_BYTES:
        raise ValueError("请选择不超过1MiB的真实QE日志")
    _check_cancel(cancel_event)
    lines = log.splitlines()
    excerpt = "\n".join(lines[-200:])[-MAX_LOG_EXCERPT_CHARS:]
    failures = list(re.finditer(r"convergence\s+NOT\s+achieved|SCF\s+(?:has\s+)?not\s+converged", excerpt, re.I))
    successes = list(re.finditer(r"convergence\s+has\s+been\s+achieved", excerpt, re.I))
    other_fatal = re.search(r"Error\s+in\s+routine|file\s+not\s+found|cannot\s+open|MPI_ABORT|segmentation\s+fault", excerpt, re.I)
    detected = bool(failures and not other_fatal and (not successes or failures[-1].start() > successes[-1].start()))
    suggestions = []
    warnings = ["未提交任务，未改变泛函、赝势、电荷、自旋、占据、截断能、k点或收敛目标。",
                "策略仅为有限的SCF数值试验，不保证收敛或加速；需实际重新计算比较迭代数和时间。"]
    if detected:
        trials = []
        if settings.mixing_beta > .05:
            trials.append(("mixing_beta", max(.05, round(settings.mixing_beta / 2, 8)),
                "日志末次SCF未收敛；降低密度混合因子作为更保守数值试验，可能增加迭代数。"))
        if settings.electron_maxstep < 1000:
            trials.append(("electron_maxstep", min(1000, settings.electron_maxstep * 2),
                "日志末次SCF未收敛；增加迭代上限只允许更多步，不能纠正发散或证明精度。"))
        for field, after, reason in trials:
            if field not in locked:
                suggestions.append(ParameterSuggestion(field=field, before=_current(settings, field), after=after, original_after=after,
                    reason=reason, source_ids=["qe_input_pw_manual", "selected_log"], origin="rule"))
    else:
        warnings.append("未找到末次SCF不收敛的明确证据；不自动猜测修改。请核对日志完整性和具体错误。")
        if other_fatal:
            warnings.append("日志还有文件/程序错误或MPI终止，必须先排查具体故障；不把它作为单纯SCF迭代问题处理。")
    summary = "检测到末次SCF未收敛；提供保留物理与精度设定的有限数值试验" if detected else "无可确认的末次SCF不收敛证据"
    mode, model = "deterministic_rule", None
    if client is not None:
        # The LLM may explain the real log; only independent local rules can
        # produce executable parameter diffs in this initial protocol.
        narrative = client.diagnose("qe", excerpt, cancel_event=cancel_event)
        summary = str(narrative["summary"]) + "；参数差异仍由本地有界规则生成"
        mode, model = narrative.get("mode", "llm"), narrative.get("model")
        warnings.append("日志解释来自真实AI连接；可应用差异仍标记origin=rule，并非模型生成或已实测优化。")
    else:
        warnings.append("未调用AI模型；诊断与差异均来自明确标记的本地规则。")
    return ParameterAdvice(summary=summary, suggestions=suggestions, settings_fingerprint=settings_fingerprint(settings),
                           mode=mode, model=model, warnings=warnings)
