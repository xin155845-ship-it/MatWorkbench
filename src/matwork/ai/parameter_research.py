"""Literature-first parameter research, scoped requests and portable records."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from copy import copy
from pathlib import Path
from urllib.parse import quote, urlsplit
from uuid import uuid4

from matwork.ai import research
from matwork.ai.connections import AICancelled, ConnectionProfile, _check_cancel
from matwork.ai.operations import ParameterAdvice
from matwork.ai.provider import AIProviderError
from matwork.ai.research import ResearchBundle, ResearchClient, ResearchEvidence
from matwork.models import QESettings, Structure

PARAMETER_SCOPES = frozenset({"question", "research_metadata", "parameters", "structure_summary"})
FIELD_LABELS = {"ecutwfc_ry": "波函数截断（Ry）", "ecutrho_ry": "电荷密度截断（Ry）",
                "kpoints": "k点网格", "mixing_beta": "密度混合系数", "electron_maxstep": "最大SCF步数"}
METHOD_REFERENCES = (
    ("10.1038/s41524-018-0127-2", "赝势验证与截断能收敛测试方法参考"),
    ("10.1088/1361-648X/aa8f79", "Quantum ESPRESSO计算方法参考"),
)


def _method_sources(query: str, timeout: int, cancel_event=None):
    references = list(METHOD_REFERENCES)
    if re.search(r"GaAs", query, re.I) and re.search(r"surface|slab|表面|001", query, re.I):
        references.append(("10.1103/PhysRevB.59.15246", "GaAs(001)表面构型研究背景；旧文参数不可直接移植到当前赝势"))
    sources, warnings = [], []
    with research._research_http_client(timeout) as http:
        for doi, purpose in references:
            _check_cancel(cancel_event)
            try:
                raw = research._bounded_get(http, "https://api.crossref.org/works/" + quote(doi, safe="/"),
                                            cancel_event=cancel_event, timeout_seconds=timeout)
                document = research._strict_json(raw.decode("utf-8-sig"))
                item = document.get("message") if isinstance(document, dict) else None
                if not isinstance(item, dict) or str(item.get("DOI", "")).casefold() != doi.casefold():
                    raise AIProviderError("指定DOI的题录未匹配，未补造来源")
                titles = item.get("title")
                if not isinstance(titles, list) or not titles or not isinstance(titles[0], str):
                    raise AIProviderError("指定DOI的题名缺失")
                title = research._plain(titles[0], 1200)
                abstract = research._plain(item["abstract"], 8000) if isinstance(item.get("abstract"), str) else ""
                authors = [" ".join(str(person.get(key, ""))[:120] for key in ("given", "family")).strip()
                           for person in (item.get("author") or [])[:30] if isinstance(person, dict)]
                try:
                    year = item["published"]["date-parts"][0][0]
                    year = year if type(year) is int and 1600 <= year <= 2200 else None
                except (KeyError, TypeError, IndexError):
                    year = None
                sources.append(ResearchEvidence(source_id="crossref_" + hashlib.sha256(doi.casefold().encode()).hexdigest()[:20],
                    title=title, doi=doi, url="https://doi.org/" + quote(doi, safe="/():;._-"),
                    kind="abstract" if abstract else "metadata", year=year, authors=[name for name in authors if name],
                    excerpt=abstract, retrieved_at=research._now(),
                    provenance="按内置方法文献DOI实际读取Crossref题录；" + purpose +
                               "。只取得登记题录/可用摘要，未读取全文；方法参考不证明当前数值已收敛；SHA256:" + hashlib.sha256(raw).hexdigest()))
            except AICancelled:
                raise
            except (AIProviderError, UnicodeError, ValueError):
                warnings.append("方法文献题录未取得：" + doi + "；未用预置标题或模型记忆伪造检索结果。")
    return sources, warnings


def _parameter_relevant(source: ResearchEvidence) -> bool:
    text = source.title + " " + source.excerpt
    return bool(re.search(r"quantum\s+espresso|density[ -]functional|first[ -]principles|ab[ -]?initio|"
                          r"pseudopotential|kohn[ -]sham|\bDFT\b|(?:electronic|band).{0,80}plane[ -]wave|"
                          r"plane[ -]wave.{0,80}(?:electronic|band)", text, re.I))


def parameter_query(question: str, structure) -> str:
    """A visible local query; no provider call is needed to begin retrieval."""
    if not isinstance(question, str) or not question.strip() or "\0" in question or len(question) > 2000:
        raise ValueError("研究目标须为1—2000字符")
    question = question.strip()
    # Explicit technical/search wording remains the user's exact query.
    if len(question) <= 500 and re.search(r"quantum\s+espresso|\b(?:cutoff|convergence|pseudopotential|DFT)\b", question, re.I):
        return question
    elements = {site.symbol for site in structure.sites}
    compounds = ("GaAs", "GaN", "AlN", "AlAs", "InP", "SiC")
    material = next((value for value in compounds if set(re.findall(r"[A-Z][a-z]?", value)) == elements),
                    " ".join(sorted(elements)))
    topics = []
    for pattern, term in ((r"截断|cutoff", "plane wave cutoff"), (r"k\s*点|k[- ]?point|k网格", "k point sampling"),
                          (r"收敛|稳定|scf|混合|convergen", "SCF convergence")):
        if re.search(pattern, question, re.I):
            topics.append(term)
    if not topics:
        topics = ["plane wave cutoff", "k point convergence"]
    methods = re.findall(r"(?<![A-Za-z0-9])(?:HSE06|PBEsol|PBE|SCAN|LDA|SOC|GW)(?![A-Za-z0-9])", question, re.I)
    surface = " surface" if structure.pbc == (True, True, False) else ""
    return " ".join([material + surface, "Quantum ESPRESSO", *dict.fromkeys(methods + topics)])[:500]


def scoped_parameter_client(client, *, allow_data: bool, extended: bool):
    """Use a request copy; never alter saved credentials, permissions or thinking."""
    profile = getattr(client, "profile", None)
    if client is None or profile is None:
        return client
    if not allow_data:
        raise AIProviderError("文献已经取得；如需AI参数建议，请勾选“向AI发送文献与计算摘要”（公开文献、当前参数与结构摘要）。未发送AI请求。")
    result = copy(client)
    settings = {**profile.model_dump(), "allowed_scopes": sorted(set(profile.allowed_scopes) | PARAMETER_SCOPES)}
    if extended:
        settings.update(max_output_tokens=max(16384, profile.max_output_tokens), timeout_seconds=max(240, profile.timeout_seconds))
    result.profile = ConnectionProfile.model_validate(settings)
    result._check_access(set(PARAMETER_SCOPES))  # The external-network gate remains authoritative.
    return result


def retrieve_parameter_sources(query: str, client: ResearchClient, *, cancel_event=None) -> ResearchBundle:
    """A failed bibliographic service need not discard a reachable QE manual."""
    try:
        bundle = client.search(query, cancel_event=cancel_event)
    except AICancelled:
        raise
    except AIProviderError:
        if not client.network_enabled:
            raise
        warning = "Crossref文献检索未完成；已尝试独立读取QE官方手册，不用AI编造论文链接。"
        evidence = []
        title, url = research.OFFICIAL_MANUALS["qe"]
        with research._research_http_client(client.timeout_seconds) as http:
            try:
                raw = research._bounded_get(http, url, cancel_event=cancel_event, timeout_seconds=client.timeout_seconds)
                evidence, warnings = research._manual_evidence("qe", title, url, raw, research._now())
            except AICancelled:
                raise
            except (AIProviderError, UnicodeError):
                warnings = ["官方手册也未取得；请检查网络后重试。"]
        _check_cancel(cancel_event)
        bundle = ResearchBundle(query=query, evidence=evidence, warnings=[warning, *warnings],
                              sent_to=["api.crossref.org", "www.quantum-espresso.org"], retrieved_at=research._now())
    fixed, warnings = _method_sources(query, client.timeout_seconds, cancel_event)
    dynamic = [source for source in bundle.evidence if source.kind == "official_manual" or _parameter_relevant(source)]
    removed = len(bundle.evidence) - len(dynamic)
    seen = {source.doi.casefold() for source in fixed if source.doi}
    evidence = [*fixed, *(source for source in dynamic if not source.doi or source.doi.casefold() not in seen)]
    if removed:
        warnings.append(f"已过滤{removed}条未命中电子结构/DFT方法词的检索结果；这是有限相关性筛选，文献适用性仍须核对。")
    _check_cancel(cancel_event)
    return ResearchBundle(query=bundle.query, evidence=evidence[:24], warnings=[*bundle.warnings, *warnings][:20],
                          sent_to=bundle.sent_to, retrieved_at=research._now())


def convergence_trials(settings: QESettings, structure: Structure, upf_metadata=None, *, locked_fields=()) -> dict:
    """Engineering experiments around current settings, never converged values.

    Cutoff multipliers and k-grid increments are visible algorithmic choices,
    not values extracted from method papers. Nothing is applied or submitted.
    """
    settings = QESettings.model_validate(settings)
    structure = Structure.model_validate(structure)
    locked = set(locked_fields)
    if not locked <= set(FIELD_LABELS):
        raise ValueError("未知锁定参数")
    issues = []
    wfc, rho = settings.ecutwfc_ry, settings.ecutrho_ry
    headers = []
    for element in sorted({site.symbol for site in structure.sites}):
        data = (upf_metadata or {}).get(element, {})
        if data.get("element") != element:
            issues.append(element + "尚无已核对的赝势推荐值，不能确定最终截断能。")
            continue
        for key, field in (("wfc_cutoff_ry", "ecutwfc_ry"), ("rho_cutoff_ry", "ecutrho_ry")):
            value = data.get(key)
            if type(value) in (int, float) and math.isfinite(value) and value > 0:
                headers.append({"element": element, "parameter": field, "value": float(value),
                                "source": data.get('cutoff_source' if field == 'ecutwfc_ry' else 'rho_cutoff_source', 'UPF header'),
                                "url": data.get('library_source_url')})
                if field not in locked:
                    if field == "ecutwfc_ry":
                        wfc = max(wfc, value)
                    else:
                        rho = max(rho, value)
    mesh = [value if periodic else 1 for value, periodic in zip(settings.kpoints, structure.pbc)]
    if mesh != list(settings.kpoints):
        issues.append("当前非周期方向的k点数不是1；未锁定时试算表按表面边界列出1，锁定时保留原值。需先明确核对，不会自动回填。")
    cutoff_mesh = list(settings.kpoints) if "kpoints" in locked else mesh
    rows = []
    if {"ecutwfc_ry", "ecutrho_ry"} - locked:
        for multiplier in (1.0, 1.25, 1.5, 2.0):
            trial_wfc = settings.ecutwfc_ry if "ecutwfc_ry" in locked else math.ceil(wfc * multiplier * 100) / 100
            trial_rho = settings.ecutrho_ry if "ecutrho_ry" in locked else math.ceil(max(rho * multiplier, trial_wfc) * 100) / 100
            if trial_wfc <= 2000 and trial_wfc <= trial_rho <= 20000:
                rows.append({"phase": "cutoff", "ecutwfc_ry": trial_wfc, "ecutrho_ry": trial_rho,
                             "kpoints": cutoff_mesh, "origin": "engineering_trial"})
    if "kpoints" not in locked:
        for step in range(3):
            trial_mesh = [min(256, value + step) if periodic else 1 for value, periodic in zip(mesh, structure.pbc)]
            row = {"phase": "kpoints", "ecutwfc_ry": settings.ecutwfc_ry, "ecutrho_ry": settings.ecutrho_ry,
                   "kpoints": trial_mesh, "origin": "engineering_trial"}
            if row not in rows:
                rows.append(row)
    return {"schema_version": "1.0", "origin": "local_engineering_rules", "rows": rows, "issues": issues,
            "upf_header_values": headers, "locked_fields": sorted(locked),
            "notice": "本地规则生成的收敛试算组合，未验证、未应用、未运行；不是AI预测或论文报告的已收敛值。",
            "protocol": "先按1、1.25、1.5、2倍起点逐步测试截断能；确定截断能后再单独提高周期方向k网格。k点阶段表中的截断能仍为当前占位值，应替换为第一阶段实测选定值。",
            "evaluation": "按研究目标确定能量、力或势垒等比较量及容差；本程序未替用户设置收敛判据。表面厚度、真空、重构及赝势仍需独立核验。",
            "parameters_applied": False, "scientific_calculations_executed": False}


def safe_source_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        return (parts.scheme == "https" and bool(parts.hostname) and parts.username is None and parts.password is None
                and (parts.port is None or 1 <= parts.port <= 65535) and not any(ord(c) < 32 for c in url))
    except (ValueError, TypeError):
        return False


def source_citation(source: ResearchEvidence) -> str:
    author = "; ".join(source.authors[:3]) or "作者未登记"
    if len(source.authors) > 3:
        author += "; et al."
    year = str(source.year) if source.year is not None else "年份未登记"
    return f"{author}. {source.title}. {year}." + (f" DOI:{source.doi}." if source.doi else "") + f" {source.url}"


def export_parameter_record(question: str, bundle: ResearchBundle, advice: ParameterAdvice | None, path: str | Path, *,
                            error: str = "", trial_plan: dict | None = None, cancel_event=None) -> dict:
    """Export original reviewed suggestions and links, also when AI has failed."""
    bundle = ResearchBundle.model_validate(bundle.model_dump())
    advice = ParameterAdvice.model_validate(advice.model_dump()) if advice is not None else None
    path = Path(path)
    if path.suffix.lower() not in {".md", ".json"}:
        raise ValueError("调研记录支持Markdown或JSON")
    document = {"schema_version": "1.0", "question": question, "research": bundle.model_dump(mode="json"),
                "advice": advice.model_dump(mode="json") if advice else None, "advice_error": error, "trial_plan": trial_plan,
                "parameters_applied": False, "scientific_calculations_executed": False,
                "notice": "原始调研建议；手工编辑值、勾选状态及项目当前设置须在软件中分别核对。所有建议均需实际收敛验证。"}
    if path.suffix.lower() == ".json":
        text = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    else:
        lines = ["# 参数调研与文献", "", "研究目标：" + question, "", "实际检索词：" + bundle.query, "",
                 document["notice"], "", "## 参数建议", ""]
        if advice is not None:
            lines.extend([advice.summary, "", f"来源模式：{advice.mode}；模型：{advice.model or '本地规则'}", ""])
            sources = {source.source_id: source for source in bundle.evidence}
            for item in advice.suggestions:
                lines.extend([f"- {FIELD_LABELS[item.field]}：{item.before} → {item.after}", "  " + item.reason])
                for source_id, quote in zip(item.source_ids, item.evidence_quotes):
                    source = sources.get(source_id)
                    lines.append("  依据：" + (f"[{source.title}]({source.url})" if source and safe_source_url(source.url) else source_id))
                    lines.append("  摘录：" + quote)
            lines.extend(["", *["- " + value for value in advice.warnings]])
        else:
            lines.append("本次没有完成参数建议；以下实际取得的文献仍可使用。")
        if error:
            lines.extend(["", "本次建议状态：" + error])
        if trial_plan is not None:
            lines.extend(["", "## 本地规则生成的收敛试算组合", "", trial_plan["notice"], "", trial_plan["protocol"], "",
                          "| 阶段 | 波函数截断（Ry） | 密度截断（Ry） | k网格 |", "| --- | ---: | ---: | --- |"])
            for row in trial_plan["rows"]:
                lines.append(f"| {row['phase']} | {row['ecutwfc_ry']} | {row['ecutrho_ry']} | " + "×".join(map(str, row["kpoints"])) + " |")
            lines.extend(["", trial_plan["evaluation"], "", *["- " + issue for issue in trial_plan["issues"]]])
        lines.extend(["", "## 文献与官方资料", ""])
        for index, source in enumerate(bundle.evidence, 1):
            title = f"[{source.title}]({source.url})" if safe_source_url(source.url) else source.title
            lines.extend([f"{index}. " + title, "   " + source_citation(source),
                          f"   类型：{source.kind}；取得时间：{source.retrieved_at}", "   " + source.provenance, ""])
        lines.extend(["## 限制与提示", "", *["- " + value for value in bundle.warnings], ""])
        text = "\n".join(lines)
    _check_cancel(cancel_event)
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        _check_cancel(cancel_event)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": str(path), "sources": len(bundle.evidence), "suggestions": len(advice.suggestions) if advice else 0}
