"""User-triggered real Crossref metadata and fixed official manual retrieval.

No arbitrary URL fetch, PDF download, scraping of user files, or invented search.
The response distinguishes bibliographic metadata, available abstracts, and
actually fetched official manual excerpts. Metadata is never labelled full text.
"""
from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matwork.ai.connections import AIClient, _check_cancel
from matwork.ai.provider import AIProviderError, _strict_json

MAX_BODY_BYTES = 2 * 1024 * 1024
OFFICIAL_MANUALS = {
    "qe": ("Quantum ESPRESSO INPUT_PW参数手册", "https://www.quantum-espresso.org/Doc/INPUT_PW.html"),
    "lammps": ("LAMMPS Stillinger–Weber势手册", "https://docs.lammps.org/pair_sw.html"),
    "lammps_nvt": ("LAMMPS fix nvt/npt/nph参数手册", "https://docs.lammps.org/fix_nh.html"),
}
QE_SECTION_LIMITS = {
    "ecutwfc": 1000, "ecutrho": 2200, "K_POINTS": 1400, "nk1": 1400,
    "mixing_beta": 700, "electron_maxstep": 900, "conv_thr": 1400,
}
MAX_MANUAL_EXCERPT_CHARS = 10000


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class ResearchEvidence(_StrictModel):
    source_id: str = Field(pattern=r"^[a-z0-9_-]{1,80}$")
    title: str = Field(min_length=1, max_length=1200)
    url: str = Field(min_length=1, max_length=2000)
    kind: Literal["metadata", "abstract", "official_manual", "full_text"]
    retrieved_at: str
    doi: str | None = Field(default=None, max_length=500)
    year: int | None = Field(default=None, ge=1600, le=2200)
    authors: list[str] = Field(default_factory=list, max_length=30)
    excerpt: str = Field(default="", max_length=10000)
    provenance: str = Field(max_length=1000)


class ResearchBundle(_StrictModel):
    query: str = Field(min_length=1, max_length=500)
    evidence: list[ResearchEvidence] = Field(max_length=24)
    warnings: list[str] = Field(default_factory=list, max_length=20)
    sent_to: list[str]
    retrieved_at: str
    full_text_downloaded: Literal[False] = False

    @model_validator(mode="after")
    def unique_ids(self):
        identifiers = [item.source_id for item in self.evidence]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("来源ID重复")
        return self


class ResearchFinding(_StrictModel):
    text: str = Field(min_length=1, max_length=1200)
    source_ids: list[str] = Field(min_length=1, max_length=8)
    interpretation: Literal["source_summary", "inference"]


class ResearchSummary(_StrictModel):
    summary: str = Field(min_length=1, max_length=1500)
    findings: list[ResearchFinding] = Field(max_length=12)
    cautions: list[str] = Field(max_length=12)
    automatic_execution: Literal[False] = False


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.hidden += 1
        if tag in {"p", "br", "li", "h1", "h2", "h3", "tr", "pre"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"}:
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _plain(text: str, limit: int) -> str:
    parser = _TextExtractor()
    parser.feed(text[:2000000])
    return re.sub(r"\s+", " ", "".join(parser.parts)).strip()[:limit]


class _AnchoredTables(HTMLParser):
    """Extract visible, contiguous parameter tables from fixed named anchors.

    Nested targets are captured separately (K_POINTS contains nk1). The parser
    never searches user-controlled URLs or fabricates missing sections.
    """
    def __init__(self, anchors):
        super().__init__(convert_charrefs=True)
        self.anchors = {anchor.casefold(): anchor for anchor in anchors}
        self.waiting = set()
        self.active = {}
        self.parts = {}
        self.depth = 0
        self.heading_depth = 0
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag == "th":
            self.heading_depth += 1
        attributes = dict(attrs)
        for name in (attributes.get("name"), attributes.get("id")):
            if isinstance(name, str) and name.casefold() in self.anchors:
                key = self.anchors[name.casefold()]
                if key not in self.parts:
                    if self.heading_depth and self.depth:
                        # QE groups nk1/nk2/nk3 anchors inside the heading of
                        # their existing table, rather than before that table.
                        self.active[key] = self.depth
                        self.parts[key] = []
                    else:
                        self.waiting.add(key)
        if tag == "table":
            self.depth += 1
            for key in self.waiting:
                self.active[key] = self.depth
                self.parts[key] = []
            self.waiting.clear()
        if tag in {"script", "style", "noscript"}:
            self.hidden += 1
        if tag in {"p", "br", "li", "tr", "th", "td", "h1", "h2", "h3", "pre"}:
            for key in self.active:
                self.parts[key].append(" ")

    def handle_endtag(self, tag):
        if tag == "th":
            self.heading_depth = max(0, self.heading_depth - 1)
        if tag in {"script", "style", "noscript"}:
            self.hidden = max(0, self.hidden - 1)
        if tag == "table":
            for key, level in list(self.active.items()):
                if level == self.depth:
                    del self.active[key]
            self.depth = max(0, self.depth - 1)

    def handle_data(self, data):
        if not self.hidden:
            for key in self.active:
                self.parts[key].append(data)

    def sections(self):
        # Do not accept unterminated tables as completed scientific references.
        return {key: re.sub(r"\s+", " ", "".join(parts)).strip()
                for key, parts in self.parts.items() if key not in self.active}


def _manual_evidence(engine: str, title: str, url: str, content: bytes, retrieved_at: str):
    html = content.decode("utf-8-sig")
    digest = hashlib.sha256(content).hexdigest()
    if engine != "qe":
        excerpt = _plain(html, MAX_MANUAL_EXCERPT_CHARS)
        if len(excerpt) < 80:
            raise AIProviderError("官方手册没有返回可读内容")
        return [ResearchEvidence(source_id=f"official_{engine}", title=title, url=url,
                    kind="official_manual", excerpt=excerpt, retrieved_at=retrieved_at,
                    provenance="实际GET固定官方HTML手册，保留开头至多10000字符；参数定义不等于体系收敛值；HTML SHA256:" + digest)], []
    parser = _AnchoredTables(QE_SECTION_LIMITS)
    parser.feed(html)
    parser.close()
    sections = parser.sections()
    available = MAX_MANUAL_EXCERPT_CHARS
    evidence, missing = [], []
    version = re.search(r"version:\s*([0-9]+(?:\.[0-9]+){1,3})", html, re.I)
    version_note = "在线手册版本" + version[1] + "，本机引擎兼容性须另核对；" if version else "在线手册版本未识别；"
    for anchor, limit in QE_SECTION_LIMITS.items():
        text = sections.get(anchor, "")
        expected_prefix = "card: k_points" if anchor == "K_POINTS" else anchor.lower()
        if len(text) < 30 or not text.lower().startswith(expected_prefix):
            missing.append(anchor)
            continue
        excerpt = text[:min(limit, available)]
        available -= len(excerpt)
        evidence.append(ResearchEvidence(source_id="official_qe_" + anchor.lower(),
            title=title + " · " + anchor, url=url + "#" + anchor, kind="official_manual", excerpt=excerpt,
            retrieved_at=retrieved_at,
            provenance=f"实际GET固定官方HTML，按#{anchor}锚点取得连续参数表可见文本；归一化空白后至多{limit}字符；"
                       + version_note + "默认值或一般建议不证明当前材料、赝势及物理量已收敛；HTML SHA256:" + digest))
    if not evidence:
        raise AIProviderError("未找到固定参数锚点；未用目录或任意页首替代参数正文")
    warnings = ["官方手册未取得这些参数锚点，未补写正文：" + ", ".join(missing)] if missing else []
    return evidence, warnings


def _research_http_client(timeout_seconds: int) -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=min(10, timeout_seconds)),
                        trust_env=False, follow_redirects=False,
                        headers={"Accept-Encoding": "identity", "User-Agent": "MatWorkbench/0.2 (user-triggered research)"})


def _bounded_get(client, url, *, params=None, cancel_event=None, timeout_seconds=20) -> bytes:
    _check_cancel(cancel_event)
    started = time.monotonic()
    try:
        with client.stream("GET", url, params=params) as response:
            if response.status_code != 200:
                raise AIProviderError(f"调研来源返回HTTP{response.status_code}；未声称取得全文")
            if response.headers.get("content-encoding", "identity").lower() not in {"", "identity"}:
                raise AIProviderError("调研来源返回不支持的压缩响应")
            declared = response.headers.get("content-length")
            if declared and (not declared.isdigit() or int(declared) > MAX_BODY_BYTES):
                raise AIProviderError("调研来源响应超过2MiB上限")
            data = bytearray()
            for chunk in response.iter_bytes():
                _check_cancel(cancel_event)
                if time.monotonic() - started > timeout_seconds:
                    raise AIProviderError("调研来源超过总时间限制")
                if len(data) + len(chunk) > MAX_BODY_BYTES:
                    raise AIProviderError("调研来源响应超过2MiB上限")
                data.extend(chunk)
        _check_cancel(cancel_event)
        return bytes(data)
    except httpx.TimeoutException:
        _check_cancel(cancel_event)
        raise AIProviderError("调研来源超时；已有输入保留") from None
    except httpx.HTTPError:
        _check_cancel(cancel_event)
        raise AIProviderError("无法连接调研来源；未生成虚构搜索结果") from None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResearchClient:
    def __init__(self, *, network_enabled: bool = False, timeout_seconds: int = 20):
        if type(timeout_seconds) is not int or not 5 <= timeout_seconds <= 60:
            raise ValueError("调研超时须为5—60秒整数")
        self.network_enabled = network_enabled
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, *, engine: str = "qe", rows: int = 6,
               include_manual: bool = True, cancel_event=None) -> ResearchBundle:
        if not self.network_enabled:
            raise AIProviderError("尚未启用联网调研；此操作只向Crossref发送查询词，并按需读取固定官方手册")
        if not isinstance(query, str) or not query.strip() or len(query) > 500 or "\0" in query:
            raise ValueError("调研查询须为1—500字符的材料名称、方法或研究任务，不应包含秘密或完整坐标")
        if engine not in {"qe", "lammps"}:
            raise ValueError("仅支持QE或LAMMPS调研手册")
        if type(rows) is not int or not 1 <= rows <= 12:
            raise ValueError("检索数量须为1—12")
        query = query.strip()
        retrieved_at = _now()
        evidence, warnings = [], []
        sent_to = ["api.crossref.org"]
        with _research_http_client(self.timeout_seconds) as client:
            raw = _bounded_get(client, "https://api.crossref.org/works", params={"query.bibliographic": query, "rows": rows,
                "filter": "type:journal-article", "select": "DOI,title,author,published,abstract,type"},
                cancel_event=cancel_event, timeout_seconds=self.timeout_seconds)
            retrieved_at = _now()
            try:
                document = _strict_json(raw.decode("utf-8-sig"))
            except UnicodeDecodeError:
                raise AIProviderError("Crossref响应不是UTF-8") from None
            if not isinstance(document, dict) or not isinstance(document.get("message"), dict):
                raise AIProviderError("Crossref响应格式无效")
            items = document["message"].get("items")
            if not isinstance(items, list) or len(items) > rows:
                raise AIProviderError("Crossref题录列表无效")
            seen = set()
            for item in items:
                if not isinstance(item, dict):
                    continue
                if item.get("type") != "journal-article":
                    continue
                doi = item.get("DOI")
                titles = item.get("title")
                if (not isinstance(doi, str) or len(doi) > 500 or not re.fullmatch(r"10\.\d{4,9}/\S+", doi, re.I)
                        or not isinstance(titles, list) or not titles or not isinstance(titles[0], str)):
                    continue
                if doi.lower() in seen:
                    continue
                seen.add(doi.lower())
                title = _plain(titles[0], 1200)
                if not title:
                    continue
                abstract = item.get("abstract")
                abstract = _plain(abstract, 8000) if isinstance(abstract, str) else ""
                authors = []
                for author in (item.get("author") or [])[:30]:
                    if isinstance(author, dict):
                        name = " ".join(str(author.get(part, ""))[:120] for part in ("given", "family")).strip()
                        if name:
                            authors.append(name)
                year = None
                try:
                    candidate = item["published"]["date-parts"][0][0]
                    if type(candidate) is int and 1600 <= candidate <= 2200:
                        year = candidate
                except (KeyError, IndexError, TypeError):
                    pass
                evidence.append(ResearchEvidence(source_id="crossref_" + hashlib.sha256(doi.lower().encode()).hexdigest()[:20],
                    title=title, doi=doi, url="https://doi.org/" + quote(doi, safe="/():;._-"), kind="abstract" if abstract else "metadata",
                    year=year, authors=authors, excerpt=abstract, retrieved_at=retrieved_at,
                    provenance="Crossref公开题录API实际返回；限定journal-article期刊文章，排除component补充材料；"
                               "摘要仅在登记记录含abstract字段时提供；未读取全文，相关性及参数适用性需人工核对"))
            if not evidence:
                warnings.append("没有取得可用题录；请调整关键词，空结果不表示不存在相关研究")
            if include_manual:
                title, url = OFFICIAL_MANUALS[engine]
                sent_to.append("www.quantum-espresso.org" if engine == "qe" else "docs.lammps.org")
                try:
                    manual = _bounded_get(client, url, cancel_event=cancel_event, timeout_seconds=self.timeout_seconds)
                    # Engine reference pages are UTF-8/ASCII. A failed decode is
                    # a source failure, never replaced by model-generated text.
                    sections, missing_warnings = _manual_evidence(engine, title, url, manual, _now())
                    evidence.extend(sections)
                    warnings.extend(missing_warnings)
                except (AIProviderError, UnicodeError) as exc:
                    from matwork.ai.connections import AICancelled
                    if isinstance(exc, AICancelled):
                        raise
                    warnings.append("官方手册读取未完成；题录结果仍保留，不用模型内容替代手册")
        _check_cancel(cancel_event)
        warnings.append("题录、摘要与手册均不能自动证明参数已收敛；引用关联与事实正确性需要分别核对")
        return ResearchBundle(query=query, evidence=evidence, warnings=warnings, sent_to=sent_to, retrieved_at=_now())

    @staticmethod
    def summarize(bundle: ResearchBundle | dict, client: AIClient, *, cancel_event=None) -> dict:
        bundle = ResearchBundle.model_validate(bundle)
        if not bundle.evidence:
            raise AIProviderError("没有可核对来源，不能生成带引用的调研总结")
        payload = {"query": bundle.query, "evidence": [item.model_dump() for item in bundle.evidence],
                   "instructions": "只能引用给定source_id；metadata仅可归纳题录，不能推断实验或计算结果。"
                                   "明确区分原来源摘要和自己的推断，不得把手册默认值当收敛值。"}
        result = client.generate_json("evidence_based_research", payload, ResearchSummary,
                                     scopes={"research_metadata"}, cancel_event=cancel_event).as_dict()
        known = {item.source_id: item for item in bundle.evidence}
        for finding in result["findings"]:
            identifiers = finding["source_ids"]
            if len(identifiers) != len(set(identifiers)) or any(key not in known for key in identifiers):
                raise AIProviderError("AI调研引用了未取得或重复来源，拒绝采用")
            finding["sources"] = [known[key].model_dump() for key in identifiers]
            finding["requires_review"] = True
        return {**result, "research_bundle": bundle.model_dump(),
                "evidence_note": "引用来源ID已核对；来源是否支持具体结论仍需人工审阅"}
