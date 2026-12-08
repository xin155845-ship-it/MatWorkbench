"""Actual retrieval protocol, provenance and citation validation, no fake search."""
import json
import threading

import httpx
import pytest

from matwork.ai import connections, research
from matwork.ai.connections import AICancelled, AIClient, profile_from_preset
from matwork.ai.provider import AIProviderError
from matwork.ai.research import ResearchClient

CROSSREF = {"status": "ok", "message": {"items": [
    {"DOI": "10.1234/fixture-meta", "type": "journal-article", "title": ["Fixture metadata only"], "author": [{"given": "A", "family": "Fixture"}],
     "published": {"date-parts": [[2020, 1, 1]]}},
    {"DOI": "10.1234/fixture-abstract", "type": "journal-article", "title": ["Fixture abstract"],
     "abstract": "<jats:p>Actual fixture abstract <script>do not include this</script>text.</jats:p>",
     "published": {"date-parts": [[2021]]}},
    {"DOI": "10.1234/fixture-meta", "type": "journal-article", "title": ["Duplicate removed"]},
]}}

MANUAL = "<html><p>version: 7.5</p><div>Unrelated directory, not an excerpt</div>" + "".join(
    f'<a name="{anchor}"></a><table><tr><th>{"Card: " if anchor == "K_POINTS" else ""}{anchor}</th><td>Actual fixture definition and default, '
    'not a converged material parameter. <script>hidden text</script></td></tr></table>'
    for anchor in research.QE_SECTION_LIMITS) + "</html>"


def install(monkeypatch, handler):
    monkeypatch.setattr(research, "_research_http_client", lambda timeout: httpx.Client(
        transport=httpx.MockTransport(handler), trust_env=False, follow_redirects=False))


def test_network_off_never_issues_requests(monkeypatch):
    install(monkeypatch, lambda request: pytest.fail("no network permission"))
    with pytest.raises(AIProviderError, match="尚未启用"):
        ResearchClient().search("Si SCF convergence")


def test_real_request_contract_metadata_abstract_manual_and_no_user_files(monkeypatch):
    requests = []
    def handler(request):
        requests.append(request)
        if request.url.host == "api.crossref.org":
            return httpx.Response(200, json=CROSSREF)
        assert str(request.url) == "https://www.quantum-espresso.org/Doc/INPUT_PW.html"
        return httpx.Response(200, text=MANUAL)
    install(monkeypatch, handler)
    bundle = ResearchClient(network_enabled=True).search("silicon SCF cutoff convergence")
    assert len(requests) == 2 and requests[0].url.params["query.bibliographic"] == "silicon SCF cutoff convergence"
    assert requests[0].url.params["filter"] == "type:journal-article"
    assert "api_key" not in requests[0].headers and not requests[0].content
    assert [item.kind for item in bundle.evidence] == ["metadata", "abstract"] + ["official_manual"] * 7
    assert bundle.evidence[0].excerpt == "" and bundle.evidence[0].authors == ["A Fixture"]
    assert "do not include this" not in bundle.evidence[1].excerpt
    assert bundle.evidence[2].source_id == "official_qe_ecutwfc" and bundle.full_text_downloaded is False
    assert all("Unrelated directory" not in item.excerpt and "hidden text" not in item.excerpt for item in bundle.evidence[2:])
    assert all("SHA256:" in item.provenance and "7.5" in item.provenance for item in bundle.evidence[2:])
    assert len({item.retrieved_at for item in bundle.evidence[2:]}) == 1
    assert "全文" in bundle.evidence[0].provenance
    assert bundle.sent_to == ["api.crossref.org", "www.quantum-espresso.org"]


def test_manual_failure_keeps_retrieved_metadata_with_explicit_warning(monkeypatch):
    install(monkeypatch, lambda request: httpx.Response(200, json=CROSSREF) if request.url.host == "api.crossref.org"
            else httpx.Response(503, text="unavailable"))
    bundle = ResearchClient(network_enabled=True).search("fixture")
    assert len(bundle.evidence) == 2
    assert any("手册读取未完成" in item for item in bundle.warnings)


def test_empty_search_is_empty_not_ai_generated_placeholder(monkeypatch):
    install(monkeypatch, lambda request: httpx.Response(200, json={"message": {"items": []}}))
    bundle = ResearchClient(network_enabled=True).search("fixture", include_manual=False)
    assert bundle.evidence == [] and any("没有取得" in item for item in bundle.warnings)


def test_bad_doi_skipped_and_arbitrary_crossref_urls_never_followed(monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"message": {"items": [
            {"DOI": "../../etc/passwd", "type": "journal-article", "title": ["bad"]},
            {"DOI": "10.1234/actual", "type": "journal-article", "title": ["good"], "URL": "http://169.254.169.254/secret",
             "link": [{"URL": "http://localhost/private"}]}
        ]}})
    install(monkeypatch, handler)
    bundle = ResearchClient(network_enabled=True).search("fixture", include_manual=False)
    assert len(calls) == 1 and len(bundle.evidence) == 1
    assert bundle.evidence[0].url == "https://doi.org/10.1234/actual"


def test_query_and_rows_validation(monkeypatch):
    install(monkeypatch, lambda request: pytest.fail("invalid input"))
    client = ResearchClient(network_enabled=True)
    for query in ("", " " * 20, "a" * 501, "fixture\0"):
        with pytest.raises(ValueError):
            client.search(query)
    for rows in (0, 13, True, "6"):
        with pytest.raises(ValueError):
            client.search("fixture", rows=rows)


def test_cancelled_retrieval_does_not_continue_or_return_partial(monkeypatch):
    event = threading.Event()
    calls = []
    def handler(request):
        calls.append(request)
        event.set()
        return httpx.Response(200, json=CROSSREF)
    install(monkeypatch, handler)
    with pytest.raises(AICancelled):
        ResearchClient(network_enabled=True).search("fixture", cancel_event=event)
    assert len(calls) == 1


def test_research_summary_only_known_source_ids_and_scoped_metadata(monkeypatch):
    install(monkeypatch, lambda request: httpx.Response(200, json=CROSSREF))
    bundle = ResearchClient(network_enabled=True).search("fixture", include_manual=False)
    calls = []
    output = {"summary": "Fixture review", "findings": [{"text": "题录信息", "source_ids": [bundle.evidence[0].source_id],
              "interpretation": "source_summary"}], "cautions": ["未阅读全文"], "automatic_execution": False}
    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"model": "fixture", "choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": json.dumps(output)}}]})
    monkeypatch.setattr(connections, "_make_http_client", lambda profile: httpx.Client(transport=httpx.MockTransport(handler)))
    profile = profile_from_preset("deepseek", model="fixture", external_network_enabled=True, allowed_scopes=["research_metadata"])
    answer = ResearchClient.summarize(bundle, AIClient(profile, api_key="fixture-key"))
    assert answer["findings"][0]["sources"][0]["source_id"] == bundle.evidence[0].source_id
    assert answer["findings"][0]["requires_review"]
    assert "fixture" in json.loads(calls[0].content)["messages"][1]["content"]
    output["findings"][0]["source_ids"] = ["invented-paper"]
    with pytest.raises(AIProviderError, match="未取得"):
        ResearchClient.summarize(bundle, AIClient(profile, api_key="fixture-key"))


def test_crossref_nonjson_and_redirect_are_explicit_failures(monkeypatch):
    for response in (httpx.Response(302, headers={"Location": "http://localhost/secret"}),
                     httpx.Response(200, content=b"not json")):
        install(monkeypatch, lambda request: response)
        with pytest.raises(AIProviderError):
            ResearchClient(network_enabled=True).search("fixture")


def test_component_supplementary_record_rejected_even_if_server_ignores_filter(monkeypatch):
    install(monkeypatch, lambda request: httpx.Response(200, json={"message": {"items": [
        {"DOI": "10.1234/paper.s001", "type": "component", "title": ["Supplementary material"]},
        {"DOI": "10.1234/paper", "type": "journal-article", "title": ["Main article"]},
    ]}}))
    bundle = ResearchClient(network_enabled=True).search("fixture", include_manual=False)
    assert len(bundle.evidence) == 1 and bundle.evidence[0].doi == "10.1234/paper"


def test_qe_nested_named_anchor_sections_keep_contiguous_text_and_total_bound():
    html = ('<a name="K_POINTS"></a><table><tr><td>Card: K_POINTS actual description. '
            '<a name="nk1"></a><table><tr><td>nk1 nk2 nk3 integer grid definition ' + 'x' * 12000 +
            '</td></tr></table> End of actual card.</td></tr></table>')
    items, warnings = research._manual_evidence("qe", "fixture manual", "https://official.example/manual", html.encode(), "fixture-time")
    assert {item.source_id for item in items} == {"official_qe_k_points", "official_qe_nk1"}
    assert all(item.retrieved_at == "fixture-time" for item in items)
    assert items[0].url.endswith("#K_POINTS") and items[1].url.endswith("#nk1")
    assert items[1].excerpt.startswith("nk1 nk2 nk3 integer grid definition")
    assert sum(len(item.excerpt) for item in items) <= research.MAX_MANUAL_EXCERPT_CHARS
    assert any("ecutwfc" in warning for warning in warnings)


def test_missing_manual_anchors_never_substitute_table_of_contents():
    with pytest.raises(AIProviderError, match="未找到固定参数锚点"):
        research._manual_evidence("qe", "fixture", "https://official.example/manual",
                                  b"<h1>Contents ecutwfc ecutrho mixing_beta</h1>" * 50, "fixture-time")


def test_unterminated_manual_table_not_accepted_as_complete_source():
    with pytest.raises(AIProviderError, match="未找到固定参数锚点"):
        research._manual_evidence("qe", "fixture", "https://official.example/manual",
            b'<a name="ecutwfc"></a><table><tr><td>partial official text without a closing table', "fixture-time")


def test_inline_nk1_anchor_captures_own_table_not_next_grid_offset_table():
    html = ('<table><tr><th><a name="nk1"></a>nk1, nk2, nk3</th><td>INTEGER</td></tr>'
            '<tr><td>These parameters specify the k-point grid.</td></tr></table>'
            '<table><tr><th>sk1 sk2 sk3</th><td>Grid offsets, not k-point counts.</td></tr></table>')
    items, _ = research._manual_evidence("qe", "fixture", "https://official.example/manual", html.encode(), "fixture-time")
    assert len(items) == 1 and items[0].source_id == "official_qe_nk1"
    assert items[0].excerpt.startswith("nk1, nk2, nk3 INTEGER")
    assert "k-point grid" in items[0].excerpt and "Grid offsets" not in items[0].excerpt


def test_wrong_parameter_heading_never_accepted_under_another_anchor():
    with pytest.raises(AIProviderError, match="未找到固定参数锚点"):
        research._manual_evidence("qe", "fixture", "https://official.example/manual",
            b'<a name="ecutwfc"></a><table><tr><th>different parameter</th><td>unrelated definition</td></tr></table>', "fixture-time")
