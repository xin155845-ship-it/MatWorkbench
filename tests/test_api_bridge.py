"""Real loopback HTTP integration; all engines are explicit protocol fixtures.

These tests never access the installed app's workspace or execute QE/LAMMPS.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from matwork import __version__
from matwork.api_bridge import run_api
from matwork.backend.api import create_app
from matwork.backend.client import data_identity
from matwork.backend.service import Service
from matwork.models import ParsedResult


class ProtocolRuntime:
    """Synthetic admission protocol only: no numerical/scientific results."""
    def __init__(self):
        self.submissions = []
        self.cancellations = []
        self.state = "RUNNING"

    def configure(self, settings):
        pass

    def health(self):
        return {"ready": False, "engines": {}, "message": "API protocol fixture; no scientific engine execution"}

    def submit(self, request, bundle, assets):
        self.submissions.append(request.submission_id)
        return {"state": "RUNNING", "workflow_uuid": "protocol-fixture-" + request.submission_id}

    def poll(self, workflow_uuid):
        return {"state": self.state, "workflow_uuid": workflow_uuid, "log": "PROTOCOL FIXTURE ONLY; no engine executed",
                "result": ParsedResult(engine="qe", execution_complete=self.state == "SUCCEEDED",
                                       metadata={"protocol_fixture": True}).model_dump(mode="json")}

    def cancel(self, workflow_uuid):
        self.cancellations.append(workflow_uuid)
        return {"state": "CANCELLED", "workflow_uuid": workflow_uuid}


@pytest.fixture
def local_http(tmp_path):
    runtime = ProtocolRuntime()
    service = Service(tmp_path / "isolated-data", runtime=runtime)
    token = "test-only-api-bridge-token-never-a-real-credential"
    app = create_app(service, token=token)

    @app.get("/system/identity")
    def identity():
        return {"version": __version__, "pid": os.getpid(), "data_identity": data_identity(service.root)}

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(128)
    port = sock.getsockname()[1]
    (service.root / "endpoint.json").write_text(json.dumps({"port": port, "pid": os.getpid(), "version": __version__}), encoding="utf-8")
    (service.root / "api.token").write_text(token, encoding="utf-8")
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, log_config=None))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started and time.monotonic() < deadline:
        time.sleep(.01)
    assert server.started
    yield service, runtime, f"http://127.0.0.1:{port}", token
    server.should_exit = True
    thread.join(timeout=5)
    sock.close()
    assert not thread.is_alive()


def call(root, directory, method, route, payload=None, *, name="response"):
    request = directory / (name + "-request.json")
    output = directory / (name + ".json")
    if payload is not None:
        request.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    code = run_api(root, method, route, body_file=request if payload is not None else None,
                   output_file=output, start=False)
    return code, json.loads(output.read_text(encoding="utf-8"))


def recipe_plan():
    return {"plan": {"source": "recipe", "recipe": {"kind": "bulk", "material": "Si", "crystal": "diamond",
                    "a_angstrom": 5.43, "repeat": [1, 1, 1], "cubic": True}, "operations": []}}


def test_real_http_discovery_and_openapi_are_authenticated(local_http, tmp_path):
    service, runtime, url, token = local_http
    with httpx.Client(base_url=url, trust_env=False) as client:
        assert client.get("/health").json() == {"status": "ok", "version": __version__}
        assert client.get("/system/capabilities").status_code == 401
        assert client.get("/openapi.json").status_code == 401
        assert client.get("/system/capabilities", headers={"Authorization": "Bearer invalid"}).status_code == 401
    code, response = call(service.root, tmp_path, "GET", "/system/capabilities")
    assert code == 0 and response["ok"] and response["result"]["api_contract_version"] == "1.0"
    assert response["result"]["submission"]["idempotency_field"] == "submission_id"
    code, response = call(service.root, tmp_path, "GET", "/openapi.json")
    assert code == 0 and "/workflows/submit" in response["result"]["paths"]
    assert "WorkflowRequest" in response["result"]["components"]["schemas"]
    assert "StructurePlan" in response["result"]["components"]["schemas"]
    assert response["result"]["security"] == [{"LocalBearer": []}]
    assert response["result"]["paths"]["/health"]["get"]["security"] == []
    assert token not in json.dumps(response)
    assert not runtime.submissions


def test_real_http_build_preview_submit_poll_cancel_and_idempotency(local_http, tmp_path):
    service, runtime, _, token = local_http
    code, response = call(service.root, tmp_path, "POST", "/projects", {"name": "合成API协议测试，无科学计算"})
    project_id = response["result"]["id"]
    assert code == 0
    code, response = call(service.root, tmp_path, "POST", "/structures/build", recipe_plan())
    assert code == 0 and response["result"]["saved"] is False
    structure = response["result"]["structure"]
    assert len(structure["sites"]) == 8 and service.list_structures(project_id) == []
    code, response = call(service.root, tmp_path, "POST", f"/projects/{project_id}/structures", structure)
    assert code == 0 and response["result"]["id"] == structure["id"]
    # This is inspection-only UPF syntax, never supplied to a scientific engine.
    pseudo = tmp_path / "protocol-only-Si.UPF"
    pseudo.write_text('<UPF version="2.0.1"><PP_HEADER element="Si" functional="PBE" z_valence="4.0" pseudo_type="NC"/>'
                      '<PP_MESH><PP_R>0.1 0.2</PP_R></PP_MESH><PP_LOCAL>0.0 0.0</PP_LOCAL><PP_RHOATOM>1.0 1.0</PP_RHOATOM></UPF>', encoding="utf-8")
    payload = {"submission_id": "api-protocol-submit-001", "project_id": project_id, "structure_id": structure["id"],
               "engine": "qe", "qe": {"pseudopotentials": {"Si": str(pseudo)}}}
    code, preview = call(service.root, tmp_path, "POST", "/workflows/preview", payload)
    assert code == 0 and not any(check["level"] == "error" for check in preview["result"]["checks"])
    code, response = call(service.root, tmp_path, "POST", "/workflows/submit", payload)
    run_id = response["result"]["id"]
    assert code == 0 and response["result"]["state"] == "RUNNING"
    _, repeated = call(service.root, tmp_path, "POST", "/workflows/submit", payload)
    assert repeated["result"]["id"] == run_id and len(runtime.submissions) == 1
    changed = {**payload, "resources": {"mpi_ranks": 2}}
    code, conflict = call(service.root, tmp_path, "POST", "/workflows/submit", changed)
    assert code == 2 and conflict["ok"] is False and len(runtime.submissions) == 1
    _, events = call(service.root, tmp_path, "GET", f"/runs/{run_id}/events?after=0")
    assert events["result"] and events["result"][-1]["id"] >= 1
    _, cancelled = call(service.root, tmp_path, "POST", f"/runs/{run_id}/cancel")
    assert cancelled["result"]["state"] == "CANCELLED" and len(runtime.cancellations) == 1
    payload["submission_id"] = "api-protocol-submit-002"
    _, response = call(service.root, tmp_path, "POST", "/workflows/submit", payload)
    second_id = response["result"]["id"]
    runtime.state = "SUCCEEDED"
    service.tick()  # Mirrors the existing background reconciler; no database edits.
    _, polled = call(service.root, tmp_path, "GET", f"/runs/{second_id}")
    assert polled["result"]["state"] == "SUCCEEDED"
    assert polled["result"]["result"]["metadata"]["protocol_fixture"] is True
    assert polled["result"]["result"]["energy_ev"] is None
    assert "no engine executed" in polled["result"]["log"]
    assert token not in json.dumps(polled)


def test_real_http_invalid_assets_block_submission_without_engine(local_http, tmp_path):
    service, runtime, _, _ = local_http
    _, project = call(service.root, tmp_path, "POST", "/projects", {"name": "缺失资产协议测试"})
    _, built = call(service.root, tmp_path, "POST", "/structures/build", recipe_plan())
    structure = built["result"]["structure"]
    call(service.root, tmp_path, "POST", f"/projects/{project['result']['id']}/structures", structure)
    request = {"submission_id": "api-blocked-test", "project_id": project["result"]["id"], "structure_id": structure["id"],
               "qe": {"pseudopotentials": {"Si": str(tmp_path / "absent.UPF")}}}
    _, preview = call(service.root, tmp_path, "POST", "/workflows/preview", request)
    assert any(check["level"] == "error" for check in preview["result"]["checks"])
    code, submitted = call(service.root, tmp_path, "POST", "/workflows/submit", request)
    assert code == 0 and submitted["result"]["state"] == "BLOCKED"
    assert not runtime.submissions


def test_build_source_contract_and_operation_bounds(tmp_path):
    service = Service(tmp_path / "data", runtime=ProtocolRuntime())
    token = "build-test-token-that-is-only-a-fixture"
    client = TestClient(create_app(service, token=token), headers={"Authorization": "Bearer " + token})
    invalid = recipe_plan()
    invalid["current_structure_id"] = "unknown"
    assert client.post("/structures/build", json=invalid).status_code == 422
    invalid = recipe_plan()
    invalid["plan"]["operations"] = [{"op": "execute", "command": "anything"}]
    assert client.post("/structures/build", json=invalid).status_code == 422
    assert service.list_projects() == [] and service.list_runs() == []


@pytest.mark.parametrize("method,route", [
    ("GET", "https://example.com/"), ("GET", "//example.com/path"), ("GET", "/%2fexample.com/path"),
    ("GET", "/../settings"), ("GET", "/%2e%2e/settings"), ("GET", "/settings#fragment"),
    ("GET", "/settings\r\nAuthorization:secret"), ("TRACE", "/health"),
])
def test_bridge_rejects_remote_or_ambiguous_paths_before_connect(tmp_path, monkeypatch, method, route):
    import matwork.api_bridge as bridge
    monkeypatch.setattr(bridge, "BackendClient", lambda *a, **kw: pytest.fail("Must not connect"))
    code, response = call(tmp_path / "data", tmp_path, method, route)
    assert code == 2 and response["ok"] is False


@pytest.mark.parametrize("payload", ['{"name":"one","name":"two"}', '{"value": NaN}', '[]', 'not-json'])
def test_bridge_rejects_ambiguous_request_json_before_connect(tmp_path, monkeypatch, payload):
    import matwork.api_bridge as bridge
    monkeypatch.setattr(bridge, "BackendClient", lambda *a, **kw: pytest.fail("Must not connect"))
    source = tmp_path / "request.json"
    source.write_text(payload, encoding="utf-8")
    assert run_api(tmp_path / "data", "POST", "/projects", body_file=source, output_file=tmp_path / "response.json") == 2


@pytest.mark.parametrize("route", ["/workflows/submit", "/%77orkflows/submit", "/studies"])
def test_bridge_requires_persisted_idempotency_identifier_before_submit(tmp_path, monkeypatch, route):
    import matwork.api_bridge as bridge
    monkeypatch.setattr(bridge, "BackendClient", lambda *a, **kw: pytest.fail("Must not connect"))
    code, response = call(tmp_path / "data", tmp_path, "POST", route, {})
    assert code == 2 and "显式保存" in response["error"]["message"]


def test_bridge_never_overwrites_request_or_auth_file_on_output_error(tmp_path, monkeypatch):
    import matwork.api_bridge as bridge
    monkeypatch.setattr(bridge, "BackendClient", lambda *a, **kw: pytest.fail("Must not connect"))
    original = '{"name":"keep-this-request"}'
    source = tmp_path / "request.json"
    source.write_text(original, encoding="utf-8")
    assert run_api(tmp_path / "data", "POST", "/projects", body_file=source, output_file=source) == 2
    assert source.read_text(encoding="utf-8") == original
    token = tmp_path / "api.token"
    token.write_text("test-only-preserved-token", encoding="utf-8")
    assert run_api(tmp_path, "GET", "/health", output_file=token) == 2
    assert token.read_text() == "test-only-preserved-token"


@pytest.mark.parametrize("relative", ["appearance.json", "drafts.json", "catalog.sqlite3-wal", "ai-secrets/profile.dpapi"])
def test_bridge_protects_user_settings_drafts_and_credential_directory(tmp_path, monkeypatch, relative):
    import matwork.api_bridge as bridge
    monkeypatch.setattr(bridge, "BackendClient", lambda *a, **kw: pytest.fail("Must not connect"))
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"user-state-must-remain")
    assert run_api(tmp_path, "GET", "/health", output_file=target) == 2
    assert target.read_bytes() == b"user-state-must-remain"


def test_cli_dispatches_api_before_importing_desktop(local_http, tmp_path):
    from matwork.__main__ import main
    service, _, _, _ = local_http
    output = tmp_path / "entrypoint.json"
    assert main(["--data-dir", str(service.root), "--api", "GET", "/system/capabilities",
                 "--api-no-start", "--api-output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["result"]["application"] == "MatWorkbench"


def test_no_start_does_not_launch_backend(tmp_path, monkeypatch):
    import matwork.backend.client as client_module
    monkeypatch.setattr(client_module.subprocess, "Popen", lambda *a, **kw: pytest.fail("Must not start"))
    code, response = call(tmp_path / "absent-data", tmp_path, "GET", "/health")
    assert code == 2 and "后台未运行" in response["error"]["message"]


def test_request_timeout_is_not_automatically_retried_and_token_is_redacted(tmp_path, monkeypatch):
    import matwork.api_bridge as bridge
    token = "test-only-sensitive-token-must-not-appear"
    calls = []

    class TimeoutClient:
        def __init__(self, *args, **kwargs):
            self._http = type("Headers", (), {"headers": {"authorization": "Bearer " + token}})()

        def _request(self, *args, **kwargs):
            calls.append((args, kwargs))
            raise RuntimeError("response timeout; Bearer " + token)

        def close(self):
            pass

    monkeypatch.setattr(bridge, "BackendClient", TimeoutClient)
    source = tmp_path / "request.json"
    source.write_text('{"submission_id":"keep-the-same-id"}', encoding="utf-8")
    output = tmp_path / "response.json"
    assert run_api(tmp_path, "POST", "/workflows/submit", body_file=source, output_file=output) == 2
    value = output.read_text(encoding="utf-8")
    assert token not in value and len(calls) == 1
    assert json.loads(value)["error"]["submission_id"] == "keep-the-same-id"
