"""HTTP contract fixtures are not claims of live cloud-model validation."""
from __future__ import annotations

import json
import sys
import threading

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from matwork.ai import connections, secrets
from matwork.ai.connections import (
    PRESETS,
    AICancelled,
    AIClient,
    ConnectionProfile,
    ProfileStore,
    profile_from_preset,
)
from matwork.ai.provider import AIProviderError
from matwork.ai.secrets import DPAPISecretStore, SecretStoreError
from matwork.science.structures import build_si_bulk


class Output(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    summary: str


def install(monkeypatch, handler):
    monkeypatch.setattr(connections, "_make_http_client", lambda profile: httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False, trust_env=False))


def enabled(provider="deepseek", **kw):
    return profile_from_preset(provider, model="fixture-model", external_network_enabled=True, **kw)


def chat_result(output=None, **kwargs):
    return {"id": "fixture-id", "model": "fixture-actual-model", "choices": [{"finish_reason": "stop", "message": {
        "role": "assistant", "content": json.dumps(output if output is not None else {"summary": "fixture"})}}], **kwargs}


def test_output_exhaustion_preserves_budget_and_does_not_automatically_retry(monkeypatch):
    calls = []
    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=chat_result(choices=[{
            "finish_reason": "length", "message": {"role": "assistant", "content": ""}}]))
    install(monkeypatch, handler)
    profile = enabled(max_output_tokens=4096)
    with pytest.raises(AIProviderError, match="4096 tokens.*被截断") as error:
        AIClient(profile, api_key="fixture-key").generate_json("test", {"question": "fixture"}, Output, scopes={"question"})
    assert "高级选项" in str(error.value) and "延长超时" in str(error.value)
    assert len(calls) == 1 and calls[0]["max_tokens"] == 4096
    assert profile.max_output_tokens == 4096 and "thinking" not in calls[0]


@pytest.mark.parametrize("name,root,path", [
    ("deepseek", "https://api.deepseek.com", "/chat/completions"),
    ("qwen", "https://dashscope.aliyuncs.com/compatible-mode/v1", "/compatible-mode/v1/chat/completions"),
    ("ark", "https://ark.cn-beijing.volces.com/api/v3", "/api/v3/chat/completions"),
    ("zhipu", "https://open.bigmodel.cn/api/paas/v4", "/api/paas/v4/chat/completions"),
    ("moonshot", "https://api.moonshot.cn/v1", "/v1/chat/completions"),
    ("minimax", "https://api.minimax.cn/v1", "/v1/chat/completions"),
    ("siliconflow", "https://api.siliconflow.cn/v1", "/v1/chat/completions"),
    ("openrouter", "https://openrouter.ai/api/v1", "/api/v1/chat/completions"),
    ("xai", "https://api.x.ai/v1", "/v1/chat/completions"),
    ("groq", "https://api.groq.com/openai/v1", "/openai/v1/chat/completions"),
    ("mistral", "https://api.mistral.ai/v1", "/v1/chat/completions"),
])
def test_exact_provider_paths_no_blind_v1_or_endpoint_concatenation(monkeypatch, name, root, path):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=chat_result())
    install(monkeypatch, handler)
    profile = enabled(name)
    assert profile.base_url == root
    result = AIClient(profile, api_key="fixture-key").generate_json("test", {"question": "fixture"}, Output, scopes={"question"})
    assert result.value.summary == "fixture" and result.model == "fixture-actual-model"
    assert requests[0].url.path == path
    assert requests[0].headers["authorization"] == "Bearer fixture-key"
    body = json.loads(requests[0].content)
    assert body["stream"] is False and "tools" not in body


@pytest.mark.parametrize("address", ["http://example.com/v1", "https://user:pass@example.com/v1", "https://x.test/v1?key=secret",
    "https://x.test/v1#secret", "https://x.test/v1/../other", "https://x.test/v1//other", "https://x.test/%2e%2e",
    "https://x.test/v1/chat/completions", "file:///tmp/service", "https://x.test:99999/v1", "https://x.test/v1?", " https://x.test"])
def test_ambiguous_insecure_or_credential_endpoints_are_rejected(address):
    with pytest.raises(ValidationError):
        ConnectionProfile(base_url=address)


def test_custom_root_localhost_pinning_and_immutable_safe_metadata():
    profile = profile_from_preset("custom", base_url="http://localhost:4321/api/v7/")
    assert profile.base_url == "http://127.0.0.1:4321/api/v7"
    assert not profile.is_external
    with pytest.raises(ValidationError):
        ConnectionProfile(api_key="never-serialize")
    assert all(p.documentation_url.startswith("https://") for p in PRESETS.values())
    with pytest.raises(ValidationError, match="本机原生协议"):
        profile_from_preset("ollama", protocol="openai_chat")


def test_cloud_disabled_and_data_scope_permission_before_network_or_credential(monkeypatch):
    install(monkeypatch, lambda request: pytest.fail("must not issue HTTP"))
    with pytest.raises(AIProviderError, match="外部网络"):
        AIClient(profile_from_preset("openai", model="fixture")).test_connection()
    with pytest.raises(AIProviderError, match="发送这些数据范围"):
        AIClient(enabled(), api_key="key").generate_json("test", {"positions": []}, Output, scopes={"coordinates"})


def test_openai_responses_native_payload_and_completed_text(monkeypatch):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"id": "resp_fixture", "model": "actual-model", "status": "completed", "output": [
            {"type": "reasoning", "summary": []}, {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": '{"summary":"real protocol fixture"}'}]}]})
    install(monkeypatch, handler)
    answer = AIClient(enabled("openai"), api_key="fixture-key").generate_json("test", {}, Output, scopes=set())
    payload = json.loads(requests[0].content)
    assert requests[0].url.path == "/v1/responses"
    assert payload["store"] is False and "tools" not in payload
    assert payload["text"]["format"]["schema"]["additionalProperties"] is False
    assert answer.value.summary == "real protocol fixture"


def test_anthropic_separate_system_version_header_and_no_oai_format(monkeypatch):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"id": "msg_fixture", "model": "claude-fixture", "stop_reason": "end_turn",
                                         "content": [{"type": "text", "text": '{"summary":"claude fixture"}'}]})
    install(monkeypatch, handler)
    value = AIClient(enabled("anthropic"), api_key="fixture-key").generate_json("test", {}, Output, scopes=set())
    request = requests[0]
    assert request.url.path == "/v1/messages"
    assert request.headers["x-api-key"] == "fixture-key"
    assert request.headers["anthropic-version"] == "2023-06-01" and "authorization" not in request.headers
    payload = json.loads(request.content)
    assert isinstance(payload["system"], str) and payload["messages"][0]["role"] == "user"
    assert "response_format" not in payload and value.value.summary == "claude fixture"


def test_gemini_model_header_no_key_in_url_and_native_generation_config(monkeypatch):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"modelVersion": "gemini-fixture", "candidates": [{"finishReason": "STOP",
            "content": {"parts": [{"text": '{"summary":"gemini fixture"}'}]}}]})
    install(monkeypatch, handler)
    AIClient(enabled("gemini"), api_key="fixture-key").generate_json("test", {}, Output, scopes=set())
    request = requests[0]
    assert request.url.path == "/v1beta/models/fixture-model:generateContent"
    assert request.headers["x-goog-api-key"] == "fixture-key"
    assert "fixture-key" not in str(request.url)
    payload = json.loads(request.content)
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in payload["generationConfig"]


@pytest.mark.parametrize("provider,response", [
    ("anthropic", {"stop_reason": "tool_use", "content": [{"type": "tool_use"}]}),
    ("gemini", {"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "{}"}]}}]}),
    ("openai", {"status": "incomplete", "output": []}),
    ("deepseek", chat_result(choices=[{"finish_reason": "tool_calls", "message": {"tool_calls": [{}]}}])),
    ("deepseek", chat_result(choices=[{"finish_reason": "length", "message": {"content": "{}"}}])),
])
def test_truncation_tools_or_incomplete_are_never_accepted(monkeypatch, provider, response):
    install(monkeypatch, lambda request: httpx.Response(200, json=response))
    with pytest.raises(AIProviderError):
        AIClient(enabled(provider), api_key="fixture-key").generate_json("test", {}, Output, scopes=set())


@pytest.mark.parametrize("text", ['{"summary":"ok","extra":1}', '{"summary":1}', '{"summary":"a","summary":"b"}',
                                   '{"summary":NaN}', '```json\n{"summary":"a"}\n```'])
def test_strict_json_schema_duplicate_and_nonfinite_rejection(monkeypatch, text):
    data = chat_result()
    data["choices"][0]["message"]["content"] = text
    install(monkeypatch, lambda request: httpx.Response(200, json=data))
    with pytest.raises(AIProviderError):
        AIClient(enabled(), api_key="fixture-key").generate_json("test", {}, Output, scopes=set())


def test_cancel_before_and_late_response_never_adopts(monkeypatch):
    event = threading.Event()
    def handler(request):
        event.set()
        return httpx.Response(200, json=chat_result())
    install(monkeypatch, handler)
    with pytest.raises(AICancelled):
        AIClient(enabled(), api_key="key").generate_json("test", {}, Output, scopes=set(), cancel_event=event)
    install(monkeypatch, lambda request: pytest.fail("already cancelled"))
    with pytest.raises(AICancelled):
        AIClient(enabled(), api_key="key").generate_json("test", {}, Output, scopes=set(), cancel_event=event)


@pytest.mark.parametrize("response", [httpx.Response(302, headers={"Location": "https://evil.test"}),
    httpx.Response(401, text="fixture-secret sensitive server echo"), httpx.Response(200, content=b"x", headers={"Content-Length": "9999999"}),
    httpx.Response(200, content=b"x", headers={"Content-Encoding": "br"})])
def test_http_errors_are_bounded_redacted_no_redirect_or_retry(monkeypatch, response):
    requests = []
    def handler(request):
        requests.append(request)
        return response
    install(monkeypatch, handler)
    with pytest.raises(AIProviderError) as error:
        AIClient(enabled(), api_key="fixture-secret").generate_json("test", {}, Output, scopes=set())
    assert "fixture-secret" not in str(error.value) and "sensitive" not in str(error.value)
    assert len(requests) == 1


def test_timeout_no_auto_retry(monkeypatch):
    requests = []
    def handler(request):
        requests.append(request)
        raise httpx.ReadTimeout("secret echo", request=request)
    install(monkeypatch, handler)
    with pytest.raises(AIProviderError, match="超时") as error:
        AIClient(enabled(), api_key="fixture-key").test_connection()
    assert "secret" not in str(error.value) and len(requests) == 1


def test_model_list_and_generation_tests_are_distinct(monkeypatch):
    install(monkeypatch, lambda request: httpx.Response(200, json={"data": [{"id": "model-A"}, {"id": "model-B"}]}))
    result = AIClient(enabled(), api_key="key").test_connection()
    assert result["models"] == ["model-A", "model-B"] and result["generation_tested"] is False
    install(monkeypatch, lambda request: httpx.Response(200, json=chat_result({"status": "ok"})))
    assert AIClient(enabled(), api_key="key").test_generation().value.status == "ok"
    with pytest.raises(AIProviderError, match="模型ID"):
        AIClient(enabled("ark"), api_key="key").test_connection()


def test_planning_uploads_summary_not_coordinates_or_metadata_paths(monkeypatch):
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=chat_result({"summary": "fixture", "steps": ["review"], "cautions": [], "automatic_execution": False}))
    install(monkeypatch, handler)
    profile = enabled(allowed_scopes=["question", "structure_summary"])
    structure = build_si_bulk()
    structure.metadata["secret_path"] = "private-file-path"
    result = AIClient(profile, api_key="key").plan("fixture question", structure)
    payload = json.loads(json.loads(requests[0].content)["messages"][1]["content"])["data"]
    assert payload["structure_summary"]["atom_count"] == 8
    assert "sites" not in payload["structure_summary"] and "private-file-path" not in requests[0].content.decode()
    assert result["automatic_execution"] is False


def test_diagnosis_requires_log_optin_and_original_evidence(monkeypatch):
    output = {"summary": "fixture", "suggestions": [{"message": "review", "evidence_line_numbers": [2]}], "cautions": [], "automatic_execution": False}
    install(monkeypatch, lambda request: httpx.Response(200, json=chat_result(output)))
    with pytest.raises(AIProviderError, match="log_excerpt"):
        AIClient(enabled(), api_key="key").diagnose("qe", "real line\nreal failure")
    result = AIClient(enabled(allowed_scopes=["log_excerpt"]), api_key="key").diagnose("qe", "real line\nreal failure")
    assert result["suggestions"][0]["evidence"] == ["real failure"]
    output["suggestions"][0]["evidence_line_numbers"] = [30]
    with pytest.raises(AIProviderError, match="不存在"):
        AIClient(enabled(allowed_scopes=["log_excerpt"]), api_key="key").diagnose("qe", "original")


def test_profile_persistence_roundtrip_research_permission_no_key(tmp_path):
    profile = enabled()
    store = ProfileStore(tmp_path / "connections.json")
    store.save([profile], profile.id, research_network_enabled=True)
    loaded = store.load()
    assert loaded.profiles == [profile] and loaded.active_profile_id == profile.id and loaded.research_network_enabled
    assert "api_key" not in store.path.read_text() and "Authorization" not in store.path.read_text()
    store.path.write_text('{"schema_version":2}', encoding="utf-8")
    with pytest.raises(AIProviderError, match="保留"):
        store.load()
    assert '"schema_version":2' in store.path.read_text()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows real current-user DPAPI contract")
def test_real_dpapi_ciphertext_roundtrip_binding_delete_and_no_plaintext(tmp_path):
    profile = enabled()
    store = DPAPISecretStore(tmp_path / "secrets")
    store.set(profile, "fixture-secret-key-do-not-ship")
    ciphertext = (tmp_path / "secrets" / f"{profile.id}.dpapi").read_bytes()
    assert b"fixture-secret-key-do-not-ship" not in ciphertext
    assert store.has(profile) and store.get(profile) == "fixture-secret-key-do-not-ship"
    redirected = ConnectionProfile.model_validate({**profile.model_dump(), "base_url": "https://other.example/v1"})
    with pytest.raises(SecretStoreError, match="地址或协议"):
        store.get(redirected)
    store.delete(profile)
    assert not store.has(profile) and store.get(profile) == ""


def test_nonwindows_secrets_never_fall_back_to_plaintext(monkeypatch, tmp_path):
    monkeypatch.setattr(secrets.sys, "platform", "linux")
    store = DPAPISecretStore(tmp_path / "secrets")
    with pytest.raises(SecretStoreError, match="不保存明文"):
        store.set(enabled(), "fixture-key")
    assert not (tmp_path / "secrets").exists()


@pytest.mark.parametrize("provider,response", [
    ("gemini", {"candidates": [1]}),
    ("gemini", {"candidates": [{"finishReason": "STOP", "content": None}]}),
    ("gemini", {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": 42}]}}]}),
    ("anthropic", {"stop_reason": "end_turn", "content": [{"type": "text", "text": 42}]}),
    ("openai", {"status": "completed", "output": [{"type": "message", "role": "assistant", "content": None}]}),
    ("openai", {"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": 42}]}]}),
    ("deepseek", chat_result(choices=[{"finish_reason": "stop", "message": {"role": "user", "content": '{"summary":"bad role"}'}}])),
])
def test_malformed_nested_response_is_safe_failure_not_attribute_error(monkeypatch, provider, response):
    install(monkeypatch, lambda request: httpx.Response(200, json=response))
    with pytest.raises(AIProviderError):
        AIClient(enabled(provider), api_key="fixture").generate_json("test", {}, Output, scopes=set())


def test_claude_thinking_blocks_are_not_exposed_or_confused_with_final_json(monkeypatch):
    response = {"model": "fixture", "stop_reason": "end_turn", "content": [
        {"type": "thinking", "thinking": "do-not-expose-reasoning"},
        {"type": "text", "text": '{"summary":"final only"}'}]}
    install(monkeypatch, lambda request: httpx.Response(200, json=response))
    result = AIClient(enabled("anthropic"), api_key="fixture").generate_json("test", {}, Output, scopes=set())
    assert result.value.summary == "final only" and "do-not-expose" not in str(result.as_dict())


def test_mistral_compatible_text_blocks_are_validated_without_tools(monkeypatch):
    response = chat_result()
    response["choices"][0]["message"]["content"] = [{"type": "text", "text": '{"summary":"text block"}'}]
    install(monkeypatch, lambda request: httpx.Response(200, json=response))
    result = AIClient(enabled("mistral"), api_key="fixture").generate_json("test", {}, Output, scopes=set())
    assert result.value.summary == "text block"


def test_native_gemini_model_listing_skips_non_generation_and_malformed_names(monkeypatch):
    install(monkeypatch, lambda request: httpx.Response(200, json={"models": [
        {"name": "models/gemini-fixture", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/embedding-fixture", "supportedGenerationMethods": ["embedContent"]},
        {"name": 42, "supportedGenerationMethods": ["generateContent"]},
    ]}))
    assert AIClient(enabled("gemini"), api_key="fixture").list_models() == ["gemini-fixture"]


def test_reported_model_identity_cannot_inject_html_into_native_ui(monkeypatch):
    install(monkeypatch, lambda request: httpx.Response(200, json=chat_result(model='<img src="file:///sensitive.png">')))
    with pytest.raises(AIProviderError, match="模型标识"):
        AIClient(enabled(), api_key="fixture").generate_json("test", {}, Output, scopes=set())
