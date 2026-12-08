"""Explicit, logged installation of the local computational environment."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import psutil
from filelock import FileLock, Timeout

from matwork.models import utc_now


def _paths(root):
    folder = Path(root) / "installation"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "status.json", folder / "runtime-install.log"


def _write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def status(root) -> dict:
    status_file, log = _paths(root)
    record = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {"state": "idle"}
    if record["state"] == "running":
        try:
            process = psutil.Process(record["pid"])
            alive = abs(process.create_time() - record["process_started_at"]) < .01
        except (psutil.NoSuchProcess, KeyError):
            alive = False
        if not alive:
            record.update(state="failed", message="安装进程已退出，请查看日志后重新执行环境检查。")
    if log.exists():
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 24000))
            record["log_tail"] = handle.read().decode("utf-8", errors="replace")
    record.update(log_path=str(log), status_path=str(status_file))
    return record


def start(root, settings: dict) -> dict:
    if sys.platform != "win32":
        raise ValueError("请在Windows桌面中启动计算环境安装")
    status_file, _ = _paths(root)
    with FileLock(status_file.parent / "launch.lock", timeout=10):
        return _start_locked(root, settings)


def _start_locked(root, settings):
    status_file, log = _paths(root)
    if status(root)["state"] == "running":
        raise ValueError("环境安装正在进行，请查看现有日志")
    config = status_file.parent / "settings.json"
    config.write_text(json.dumps({key: settings[key] for key in ("distribution", "profile", "linux_python", "linux_user")}), encoding="utf-8")
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command += ["-m", "matwork"]
    command += ["--install-runtime", "--data-dir", str(Path(root).resolve())]
    try:
        with log.open("ab") as output:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                              getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        # The child waits on launch.lock before writing any status. Its real
        # identity is recorded before releasing the lock, so startup crashes
        # cannot be masked by the still-running desktop parent.
        _write(status_file, {"state": "running", "pid": process.pid,
                            "process_started_at": psutil.Process(process.pid).create_time(),
                            "started_at": utc_now(), "message": "正在启动计算环境安装器"})
    except psutil.NoSuchProcess:
        _write(status_file, {"state": "failed", "message": "安装子进程在启动阶段退出，请查看日志。"})
    except OSError as exc:
        _write(status_file, {"state": "failed", "message": str(exc)})
        raise
    return {"started": True, "pid": process.pid, "log_path": str(log), "status_path": str(status_file)}


def run(root) -> int:
    status_file, log = _paths(root)
    lock = FileLock(status_file.parent / "install.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return 2
    record = {"state": "running", "pid": os.getpid(), "process_started_at": psutil.Process().create_time(),
              "started_at": utc_now(), "message": "正在检查Windows与Linux计算环境"}
    with FileLock(status_file.parent / "launch.lock", timeout=10):
        _write(status_file, record)
    try:
        resources = Path(sys._MEIPASS) / "resources" if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2] / "scripts"
        wheels = sorted((resources / "wheels").glob("matworkbench-*.whl"))
        if not wheels:
            raise RuntimeError("安装资源中缺少Linux控制组件wheel，请使用完整安装包")
        settings = json.loads((status_file.parent / "settings.json").read_text(encoding="utf-8"))
        command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(resources / "setup_runtime.ps1"), "-WheelPath", str(wheels[-1]),
                   "-Distribution", settings["distribution"], "-Profile", settings["profile"],
                   "-LinuxUser", settings["linux_user"],
                   "-LinuxPython", settings["linux_python"], "-LogDirectory", str(status_file.parent),
                   "-InstallDistribution"]
        with log.open("ab") as output:
            completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        code = completed.returncode
        state = "succeeded" if code == 0 else "reboot_required" if code in (3010, 194) else "failed"
        message = {"succeeded": "安装脚本完成，请刷新环境检查以确认实际可用状态。",
                   "reboot_required": "WSL前置条件尚未就绪，请按日志完成系统组件、发行版配置或手动重启后重新检查。",
                   "failed": "安装未完成，请查看日志并按具体原因处理。"}[state]
        record.update(state=state, exit_code=code, message=message)
    except Exception as exc:
        record.update(state="failed", exit_code=1, message=str(exc))
    finally:
        record["finished_at"] = utc_now()
        _write(status_file, record)
        lock.release()
    return 0 if record["state"] == "succeeded" else 1
