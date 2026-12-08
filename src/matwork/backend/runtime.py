"""Bounded argv-only bridge to the single AiiDA execution backend."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

from matwork.models import InputBundle, WorkflowRequest

MARKER = "MATWORK_JSON:"


class RuntimeUnavailable(RuntimeError):
    pass


class SubmissionUnknownError(RuntimeError):
    """A request might have been accepted: reconcile, never blindly resubmit."""


def decode_output(data: bytes) -> str:
    if b"\x00" in data[:200]:
        return data.decode("utf-16-le", errors="replace").lstrip("\ufeff")
    return data.decode("utf-8", errors="replace")


class RuntimeBridge:
    def __init__(self, data_dir: str | Path | None = None, **settings):
        self.data_dir = Path(data_dir or Path.cwd() / "data")
        self.settings = {
            "distribution": "Ubuntu-24.04", "linux_python": "/opt/matwork/venv/bin/python",
            "profile": "matwork", "linux_user": "matwork", **settings,
        }
        self._holder = None
        self._holder_identity = None
        self._retired_holders = []
        self._lifetime_id = uuid4().hex
        self._lifetime_lock = threading.RLock()
        self._lifetime_enabled = False

    def configure(self, settings: dict) -> None:
        with self._lifetime_lock:
            for key in ("distribution", "linux_python", "profile", "linux_user"):
                if key in settings:
                    self.settings[key] = str(settings[key])

    def _prefix(self) -> list[str]:
        profile = self.settings["profile"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", profile):
            raise RuntimeUnavailable("计算配置名称只允许字母、数字、下划线和连字符")
        if platform.system() == "Windows":
            if not shutil.which("wsl.exe"):
                raise RuntimeUnavailable("未安装Windows计算环境，请在环境管理中安装WSL")
            if not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", self.settings["linux_user"]):
                raise RuntimeUnavailable("Linux执行用户名无效")
            return ["wsl.exe", "--distribution", self.settings["distribution"],
                    "--user", self.settings["linux_user"], "--exec",
                    self.settings["linux_python"], "-m", "matwork.aiida_worker", "--profile", profile]
        return [sys.executable, "-m", "matwork.aiida_worker", "--profile", profile]

    def _call(self, action: str, *args: str, timeout: float = 15) -> dict:
        try:
            completed = subprocess.run(
                [*self._prefix(), action, *args], capture_output=True, timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as exc:
            if action == "submit":
                raise SubmissionUnknownError("提交响应超时，必须先按提交编号核对已有计算，不能重复提交") from exc
            raise RuntimeUnavailable("计算环境响应超时，请运行环境诊断") from exc
        except OSError as exc:
            raise RuntimeUnavailable(f"无法启动计算环境：{exc.strerror or type(exc).__name__}") from exc
        stdout = decode_output(completed.stdout)
        for line in reversed(stdout.splitlines()):
            if line.startswith(MARKER):
                result = json.loads(line[len(MARKER):])
                if result.get("error"):
                    if result.get("submission_unknown"):
                        raise SubmissionUnknownError(result["error"])
                    raise RuntimeUnavailable(result["error"])
                return result
        message = (stdout + "\n" + decode_output(completed.stderr)).strip()[-1800:]
        if action == "submit":
            raise SubmissionUnknownError("提交未返回可验证的过程编号，需先核对已有计算。" + message)
        raise RuntimeUnavailable(message or "计算环境尚未配置，请运行环境诊断")

    def health(self) -> dict:
        basic = {
            "ready": False, "backend": "aiida", "distribution": self.settings["distribution"],
            "profile": self.settings["profile"], "engines": {},
        }
        try:
            self._keep_wsl_alive()
            result = {**basic, **self._call("health", timeout=25)}
            if result.get("ready"):
                self._keep_wsl_alive(persistent=True)
            return result
        except (RuntimeUnavailable, ValueError, OSError) as exc:
            return {**basic, "message": str(exc), "action": "在环境管理中安装并检查计算环境"}

    def _linux_path(self, path: str | Path) -> str:
        resolved = Path(path).resolve()
        if platform.system() != "Windows":
            return str(resolved)
        # Explicit drive paths avoid shell interpolation and wslpath startup side effects.
        value = resolved.as_posix()
        if not re.match(r"^[A-Za-z]:/", value):
            raise RuntimeUnavailable("计算暂不支持UNC共享路径，请将项目放在本机磁盘")
        return f"/mnt/{value[0].lower()}/{value[3:]}"

    def submit(self, request: WorkflowRequest, bundle: InputBundle, assets: dict[str, str] | None = None) -> dict:
        staging = self.data_dir / "runtime_staging"
        staging.mkdir(parents=True, exist_ok=True)
        payload = {
            "request": request.model_dump(mode="json"), "bundle": bundle.model_dump(mode="json"),
            "assets": {name: self._linux_path(value) for name, value in (assets or {}).items()},
        }
        payload_path = staging / f"{uuid4().hex}.json"
        payload_path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        self._keep_wsl_alive(persistent=True)
        return self._call("submit", self._linux_path(payload_path), timeout=30)

    def _heartbeat_path(self) -> Path:
        identity = hashlib.sha256(json.dumps(self.settings, sort_keys=True).encode()).hexdigest()[:16]
        return self.data_dir / "runtime_lifetime" / f"{self._lifetime_id}-{identity}.json"

    def _write_heartbeat(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"schema_version": "1.0", "profile": self.settings["profile"],
            "backend_pid": os.getpid(), "updated_at": time.time()}), encoding="utf-8")
        temporary.replace(path)

    def _keep_wsl_alive(self, persistent: bool = False):
        if platform.system() != "Windows":
            return
        with self._lifetime_lock:
            heartbeat = self._heartbeat_path()
            self._write_heartbeat(heartbeat)
            identity = str(heartbeat)
            if self._holder is None or self._holder.poll() is not None or self._holder_identity != identity:
                logs = self.data_dir / "logs"
                logs.mkdir(parents=True, exist_ok=True)
                prefix = self._prefix()
                prefix[prefix.index("matwork.aiida_worker")] = "matwork.keepalive"
                prefix += ["--heartbeat", self._linux_path(heartbeat)]
                if self._holder is not None:
                    self._retired_holders.append(self._holder)
                with (logs / "wsl-lifetime.log").open("ab") as output:
                    self._holder = subprocess.Popen(prefix, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                                      getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
                self._holder_identity = identity
            self._retired_holders = [holder for holder in self._retired_holders if holder.poll() is None]
            if persistent:
                self._lifetime_enabled = True

    def maintain_lifetime(self):
        """Called by the persistent Windows backend, even when its queue is idle."""
        if self._lifetime_enabled:
            try:
                self._keep_wsl_alive()
            except (RuntimeUnavailable, OSError, ValueError):
                # A heartbeat I/O fault must not suppress task reconciliation.
                logging.getLogger(__name__).warning("Could not renew WSL lifetime heartbeat", exc_info=True)
                return False
        return True

    def close(self):
        # Stop only our heartbeat. A holder with real active work remains alive;
        # no WSL distribution or scientific process is terminated here.
        self._lifetime_enabled = False

    def poll(self, workflow_uuid: str) -> dict:
        self._keep_wsl_alive(persistent=True)
        return self._call("poll", workflow_uuid, timeout=10)

    def monitor(self, workflow_uuid: str) -> dict:
        """Deploy a content-addressed read-only reader, without changing a live worker."""
        from importlib.resources import files
        from uuid import UUID
        identity = str(UUID(workflow_uuid))
        source = files("matwork").joinpath("telemetry_worker.py").read_bytes()
        directory = self.data_dir / "runtime_monitor"
        directory.mkdir(parents=True, exist_ok=True)
        script = directory / (hashlib.sha256(source).hexdigest() + ".py")
        if not script.exists() or script.read_bytes() != source:
            temporary = directory / (uuid4().hex + ".tmp")
            temporary.write_bytes(source)
            os.replace(temporary, script)
        prefix = self._prefix()
        command = prefix[:prefix.index("-m")] + [self._linux_path(script), "--profile", self.settings["profile"], identity]
        try:
            completed = subprocess.run(command, capture_output=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeUnavailable("实时读取暂不可用") from error
        for line in reversed(decode_output(completed.stdout).splitlines()):
            if line.startswith(MARKER):
                value = json.loads(line[len(MARKER):])
                if value.get("error"):
                    raise RuntimeUnavailable(value["error"])
                if value.get("workflow_uuid") != identity:
                    raise RuntimeUnavailable("实时输出所属任务不匹配")
                return value
        raise RuntimeUnavailable("实时读取没有返回有效数据")

    def cancel(self, workflow_uuid: str) -> dict:
        self._keep_wsl_alive(persistent=True)
        return self._call("cancel", workflow_uuid, timeout=15)

    def reconcile(self, submission_id: str) -> dict:
        self._keep_wsl_alive(persistent=True)
        return self._call("reconcile", submission_id, timeout=15)


def content_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()
