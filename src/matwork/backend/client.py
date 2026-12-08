"""Desktop API client: GUI lifetime is independent of the persistent backend."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from matwork import __version__
from matwork.models import InputBundle, Structure, WorkflowRequest


class BackendVersionMismatch(RuntimeError):
    """An authenticated older backend must be quiesced, never shadow-launched."""


def data_identity(data_dir: Path) -> str:
    return hashlib.sha256(str(data_dir.resolve()).encode("utf-8")).hexdigest()


class BackendClient:
    def __init__(self, data_dir: str | Path, *, start: bool = True, allow_version_mismatch: bool = False):
        self.data_dir = Path(data_dir).resolve()
        self.root = self.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._http = None
        self._allow_version_mismatch = allow_version_mismatch
        if start:
            self._connect_or_start()

    def _connect(self) -> bool:
        endpoint_file = self.data_dir / "endpoint.json"
        token_file = self.data_dir / "api.token"
        if not endpoint_file.exists() or not token_file.exists():
            return False
        client = None
        accepted = False
        try:
            endpoint = json.loads(endpoint_file.read_text(encoding="utf-8"))
            port = int(endpoint["port"])
            if not 1024 <= port <= 65535:
                return False
            token = token_file.read_text(encoding="utf-8").strip()
            client = httpx.Client(base_url=f"http://127.0.0.1:{port}",
                                  headers={"Authorization": f"Bearer {token}"},
                                  timeout=35, trust_env=False)
            response = client.get("/system/identity", timeout=1)
            response.raise_for_status()
            identity = response.json()
            if identity["data_identity"] != data_identity(self.data_dir):
                client.close()
                return False
            if not self._allow_version_mismatch and identity.get("version") != __version__:
                raise BackendVersionMismatch(
                    f"此数据目录仍在运行MatWorkbench {identity.get('version', '未知版本')}后台，"
                    f"当前界面为{__version__}。请等待活动计算结束，安全停止旧后台后重新启动；不会另建第二个后台。")
            if self._http:
                self._http.close()
            self._http = client
            accepted = True
            return True
        except (OSError, ValueError, KeyError, httpx.HTTPError):
            return False
        finally:
            if client is not None and not accepted:
                client.close()

    def _connect_or_start(self) -> None:
        with self._lock:
            if self._connect():
                return
            command = [sys.executable]
            if not getattr(sys, "frozen", False):
                command += ["-m", "matwork"]
            command += ["--serve", "--data-dir", str(self.data_dir)]
            environment = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}
            log_dir = self.data_dir / "logs"
            log_dir.mkdir(exist_ok=True)
            with (log_dir / "backend-launch.log").open("ab") as log:
                subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                 env=environment,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                                               getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                if self._connect():
                    return
                time.sleep(0.15)
            raise RuntimeError(f"后台服务没有启动，请查看诊断日志：{log_dir / 'backend-launch.log'}")

    def _request(self, method: str, route: str, **kwargs):
        if self._http is None:
            with self._lock:
                # Another first request may already have connected while we
                # waited. Replacing its client would close an in-flight socket.
                if self._http is None:
                    self._connect_or_start()
        try:
            response = self._http.request(method, route, **kwargs)
        except httpx.ConnectError:
            # Connection refused means the HTTP request never reached a server.
            self._connect_or_start()
            response = self._http.request(method, route, **kwargs)
        except (httpx.ReadTimeout, httpx.WriteTimeout) as exc:
            raise RuntimeError("后台响应超时。提交任务时请保留原提交编号并刷新核对，勿重新创建相同任务。") from exc
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
                if isinstance(detail, list):
                    detail = "；".join(str(item.get("msg", item)) for item in detail)
            except ValueError:
                detail = response.text[:1000]
            raise ValueError(str(detail))
        return response.json()

    def list_projects(self):
        return self._request("GET", "/projects")

    def create_project(self, name):
        return self._request("POST", "/projects", json={"name": name})

    def save_structure(self, project_id, structure):
        result = self._request("POST", f"/projects/{project_id}/structures", json=structure.model_dump(mode="json"))
        return Structure.model_validate(result)

    def list_structures(self, project_id):
        return [Structure.model_validate(item) for item in self._request("GET", f"/projects/{project_id}/structures")]

    def get_structure(self, structure_id):
        return Structure.model_validate(self._request("GET", f"/structures/{structure_id}"))

    def preview(self, request: WorkflowRequest):
        return InputBundle.model_validate(self._request("POST", "/workflows/preview", json=request.model_dump(mode="json")))

    def submit(self, request: WorkflowRequest):
        return self._request("POST", "/workflows/submit", json=request.model_dump(mode="json"))

    def list_runs(self, project_id):
        return self._request("GET", "/runs", params={"project_id": project_id})

    def create_study(self, request):
        payload = request.model_dump(mode="json") if hasattr(request, "model_dump") else request
        return self._request("POST", "/studies", json=payload)

    def preview_research(self, request):
        payload = request.model_dump(mode="json") if hasattr(request, "model_dump") else request
        return self._request("POST", "/research/preview", json=payload)

    def create_research(self, plan):
        payload = plan.model_dump(mode="json") if hasattr(plan, "model_dump") else plan
        return self._request("POST", "/research", json=payload)

    def list_research(self, project_id=None):
        return self._request("GET", "/research", params={"project_id": project_id} if project_id else {})

    def get_research(self, identity):
        return self._request("GET", f"/research/{identity}")

    def cancel_research(self, identity):
        return self._request("POST", f"/research/{identity}/cancel")

    def research_evidence(self, identity):
        return self._request("GET", f"/research/{identity}/evidence")

    def retry_research_report(self, identity):
        return self._request("POST", f"/research/{identity}/report")

    def list_studies(self, project_id=None):
        return self._request("GET", "/studies", params={"project_id": project_id} if project_id else {})

    def get_study(self, study_id):
        return self._request("GET", f"/studies/{study_id}")

    def cancel_study(self, study_id):
        return self._request("POST", f"/studies/{study_id}/cancel")

    def export_study(self, study_id, destination):
        return self._request("POST", f"/studies/{study_id}/export", json={"path": str(destination)})

    def get_run(self, run_id):
        return self._request("GET", f"/runs/{run_id}")

    def monitor(self, run_id):
        return self._request("GET", f"/runs/{run_id}/monitor", timeout=25)

    def cancel(self, run_id):
        return self._request("POST", f"/runs/{run_id}/cancel")

    def events(self, run_id, after=0):
        return self._request("GET", f"/runs/{run_id}/events", params={"after": after})

    def import_result(self, project_id, structure_id, engine, path):
        return self._request("POST", "/results/import", json={"project_id": project_id,
                             "structure_id": structure_id, "engine": engine, "path": str(path)})

    def health(self):
        return self._request("GET", "/system/health")

    def export_project(self, project_id, destination):
        return self._request("POST", f"/projects/{project_id}/export", json={"path": str(destination)})

    def restore_project(self, path):
        return self._request("POST", "/projects/restore", json={"path": str(path)}, timeout=300)

    def export_inputs(self, request: WorkflowRequest, directory):
        return self._request("POST", "/workflows/export-inputs",
                             json={"request": request.model_dump(mode="json"), "directory": str(directory)})

    def register_asset(self, path, kind, name="", license_text="", **kwargs):
        return self._request("POST", "/assets", json={"path": str(path), "kind": kind,
                             "name": name, "license_text": license_text, **kwargs})

    def list_assets(self):
        return self._request("GET", "/assets")

    def library_catalog(self):
        return self._request("GET", "/library")

    def import_library(self, identities):
        return self._request("POST", "/library/import", json={"ids": identities}, timeout=90)

    def get_settings(self):
        return self._request("GET", "/settings")

    def set_settings(self, values):
        return self._request("PATCH", "/settings", json=values)

    def shutdown(self):
        return self._request("POST", "/system/shutdown")

    def install_runtime(self):
        return self._request("POST", "/system/runtime/install")

    def installation_status(self):
        return self._request("GET", "/system/runtime/installation")

    def close(self):
        if self._http:
            self._http.close()
