"""Ollama protocol mocks verify boundaries, not model quality or acceleration."""
import json

import httpx
import pytest
from pydantic import ValidationError

from matwork.ai import provider
from matwork.ai.provider import AIProviderError, AISettings, diagnose_with_model, list_models, plan_with_model
from matwork.science.structures import build_si_bulk

LOCAL_DETAIL = {"details": {"format": "gguf"}, "model_info": {"general.architecture": "fixture"}, "capabilities": ["completion"]}
PLAN = {"summary": "协议测试响应，未实测模型", "steps": ["人工核查结构与赝势", "按同精度协议验证收敛"], "cautions": ["建议须审阅"], "automatic_execution": False}
DIAGNOSIS = {"summary": "协议测试诊断", "suggestions": [{"message": "审阅电子收敛", "evidence_line_numbers": [2]}], "cautions": [], "automatic_execution": False}


class ModelProtocol:
    def __init__(self, output=None, detail=None):
        self.output = output if output is not None else PLAN
        self.detail = detail if detail is not None else LOCAL_DETAIL
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if request.url.path == "/api/show":
            return httpx.Response(200, json=self.detail)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": "fixture:latest", "model": "fixture:latest", "size": 1024, "digest": "a" * 64, "details": {"parameter_size": "fixture", "quantization_level": "fixture"}},
                {"name": "remote:cloud", "size": 0, "remote_host": "https://ollama.com", "remote_model": "remote"},
            ]})
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"model": "fixture:latest", "done": True, "done_reason": "stop",
                                             "message": {"role": "assistant", "content": json.dumps(self.output, ensure_ascii=False)}})
        raise AssertionError("Unexpected endpoint: " + str(request.url))


def install_protocol(monkeypatch, protocol):
    monkeypatch.setattr(provider, "_create_client", lambda settings: httpx.Client(
        base_url=settings.base_url, transport=httpx.MockTransport(protocol), trust_env=False, follow_redirects=False))
    return protocol


@pytest.mark.parametrize("address", ["https://example.org", "http://127.0.0.1.evil:11434", "http://127.0.0.2:11434",
                                     "http://user:password@127.0.0.1:11434", "http://127.0.0.1:11434/api", "http://127.0.0.1:11434?x=1",
                                     "http://127.0.0.1:11434#x", "file:///tmp/ollama", "http://127.0.0.1:99999", "http://localhost:11434?"])
def test_settings_reject_nonloopback_or_ambiguous_addresses(address):
    with pytest.raises(ValidationError):
        AISettings(base_url=address)


def test_settings_pin_localhost_and_enforce_timeout_and_model_limits():
    assert AISettings(base_url="http://localhost:11434/").base_url == "http://127.0.0.1:11434"
    assert AISettings(base_url="http://[::1]:11434").base_url == "http://[::1]:11434"
    for timeout in (0, 121, True, float("nan"), "90"):
        with pytest.raises(ValidationError):
            AISettings(timeout_seconds=timeout)
    with pytest.raises(ValidationError):
        AISettings(model="example:cloud")


def test_real_client_disables_environment_proxy_and_redirects(monkeypatch):
    captured = {}
    original = httpx.Client
    def capture(*args, **kwargs):
        captured.update(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(provider.httpx, "Client", capture)
    with provider._create_client(AISettings()):
        pass
    assert captured["trust_env"] is False
    assert captured["follow_redirects"] is False
    assert captured["headers"]["Accept-Encoding"] == "identity"


def test_model_listing_calls_real_tags_protocol_and_filters_cloud(monkeypatch):
    protocol = install_protocol(monkeypatch, ModelProtocol())
    models = list_models(AISettings())
    assert [model["name"] for model in models] == ["fixture:latest"]
    assert models[0]["size_bytes"] == 1024
    assert [request.url.path for request in protocol.requests] == ["/api/tags"]


def test_plan_uses_structured_chat_with_readonly_summary_and_no_tool_or_download(monkeypatch):
    protocol = install_protocol(monkeypatch, ModelProtocol())
    structure = build_si_bulk()
    structure.metadata["private_path"] = "do-not-transmit-this-file-path"
    result = plan_with_model("检查Si体相方案", structure, AISettings(model="fixture:latest"))
    assert result["mode"] == "ollama" and result["automatic_execution"] is False
    assert result["model"] == "fixture:latest"
    assert result["steps"] == PLAN["steps"]
    assert "OLLAMA_NO_CLOUD=1" in result["disclaimer"]
    assert [r.url.path for r in protocol.requests] == ["/api/show", "/api/chat"]
    first = json.loads(protocol.requests[0].content)
    assert set(first) == {"model", "verbose"}
    payload = json.loads(protocol.requests[1].content)
    assert payload["stream"] is False
    assert payload["format"]["additionalProperties"] is False
    assert "tools" not in payload and payload["keep_alive"] == 0
    context = json.loads(payload["messages"][1]["content"])
    assert context["structure_summary"]["atom_count"] == len(structure.sites)
    assert "sites" not in context["structure_summary"]
    assert "do-not-transmit" not in payload["messages"][1]["content"]
    assert "functional" in result["protected_fields"]


@pytest.mark.parametrize("remote", [{"remote_host": "https://ollama.com"}, {"remote_model": "renamed-cloud-model"}])
def test_remote_alias_is_rejected_before_question_or_log_is_sent(monkeypatch, remote):
    protocol = install_protocol(monkeypatch, ModelProtocol(detail={**LOCAL_DETAIL, **remote}))
    with pytest.raises(AIProviderError, match="阻止发送科研上下文"):
        plan_with_model("sensitive-question", None, AISettings(model="innocent-alias"))
    assert len(protocol.requests) == 1
    assert b"sensitive-question" not in protocol.requests[0].content


@pytest.mark.parametrize("output", [
    {**PLAN, "automatic_execution": True},
    {**PLAN, "patch": {"conv_thr_ry": .1}},
    {**PLAN, "steps": []},
    {**PLAN, "summary": "x" * 801},
    {**PLAN, "steps": [1]},
])
def test_plan_rejects_invalid_or_executable_response_schema(monkeypatch, output):
    install_protocol(monkeypatch, ModelProtocol(output=output))
    with pytest.raises(AIProviderError, match="schema"):
        plan_with_model("审阅方案", None, AISettings(model="fixture:latest"))


def test_diagnosis_evidence_is_copied_from_original_lines(monkeypatch):
    install_protocol(monkeypatch, ModelProtocol(output=DIAGNOSIS))
    log = "Program PWSCF\nconvergence NOT achieved after 100 iterations\nJOB DONE."
    result = diagnose_with_model("qe", log, AISettings(model="fixture:latest"))
    assert result["suggestions"][0]["evidence"] == [log.splitlines()[1]]
    assert result["suggestions"][0]["requires_review"] is True
    assert result["patch"] == {} and result["automatic_execution"] is False
    assert result["log_excerpt"]["included_line_numbers"] == [1, 2, 3]


@pytest.mark.parametrize("numbers", [[99], [1, 1], [True], [1.0]])
def test_diagnosis_rejects_invented_duplicate_or_wrongly_typed_line_numbers(monkeypatch, numbers):
    output = {**DIAGNOSIS, "suggestions": [{"message": "审阅", "evidence_line_numbers": numbers}]}
    install_protocol(monkeypatch, ModelProtocol(output=output))
    with pytest.raises(AIProviderError):
        diagnose_with_model("qe", "genuine line\nreal evidence", AISettings(model="fixture:latest"))


def test_diagnosis_does_not_accept_model_fabricated_evidence_text(monkeypatch):
    output = {**DIAGNOSIS, "suggestions": [{"message": "审阅", "evidence_line_numbers": [1], "evidence": ["invented"]}]}
    install_protocol(monkeypatch, ModelProtocol(output=output))
    with pytest.raises(AIProviderError, match="schema"):
        diagnose_with_model("qe", "original", AISettings(model="fixture:latest"))


def test_diagnosis_tail_uses_absolute_original_indexes_and_discloses_omission(monkeypatch):
    output = {**DIAGNOSIS, "suggestions": [{"message": "审阅", "evidence_line_numbers": [500]}]}
    protocol = install_protocol(monkeypatch, ModelProtocol(output=output))
    log = "\n".join(f"line {i}" for i in range(1, 501))
    result = diagnose_with_model("lammps", log, AISettings(model="fixture:latest"))
    assert result["log_excerpt"]["omitted_lines"] == 300
    assert result["suggestions"][0]["evidence"] == ["line 500"]
    sent = json.loads(json.loads(protocol.requests[-1].content)["messages"][1]["content"])["numbered_log_lines"]
    assert sent[0]["line_number"] == 301 and sent[-1]["line_number"] == 500


def test_no_model_or_invalid_input_never_issues_chat(monkeypatch):
    protocol = install_protocol(monkeypatch, ModelProtocol())
    with pytest.raises(ValueError, match="选择模型"):
        plan_with_model("问题", None, AISettings())
    with pytest.raises(ValueError):
        plan_with_model("x" * 8001, None, AISettings(model="fixture"))
    with pytest.raises(ValueError):
        diagnose_with_model("qe", "x" * (1024 * 1024 + 1), AISettings(model="fixture"))
    assert protocol.requests == []


@pytest.mark.parametrize("response", [httpx.Response(302, headers={"Location": "https://example.org"}),
                                     httpx.Response(503, json={"error": "offline"}),
                                     httpx.Response(200, content=b'{"models":NaN}'),
                                     httpx.Response(200, content=b'{"models":[],"models":[]}')])
def test_http_failure_redirect_and_invalid_json_are_errors_not_rule_fallback(monkeypatch, response):
    requests = []
    def handler(request):
        requests.append(request)
        return response
    install_protocol(monkeypatch, handler)
    with pytest.raises(AIProviderError):
        list_models(AISettings())
    assert len(requests) == 1


def test_response_size_and_timeout_are_explicit_errors(monkeypatch):
    monkeypatch.setattr(provider, "MAX_RESPONSE_BYTES", 100)
    install_protocol(monkeypatch, lambda request: httpx.Response(200, content=b"x" * 101))
    with pytest.raises(AIProviderError, match="上限"):
        list_models(AISettings())
    def timeout(request):
        raise httpx.ReadTimeout("protocol timeout", request=request)
    install_protocol(monkeypatch, timeout)
    with pytest.raises(AIProviderError, match="超时"):
        list_models(AISettings())
