"""Desktop entry point, persistent local backend and operational diagnostics."""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import secrets
import socket
import sys
import threading
from pathlib import Path

from matwork import __version__


def default_data_dir() -> Path:
    if os.environ.get("MATWORK_DATA_DIR"):
        return Path(os.environ["MATWORK_DATA_DIR"])
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\MatWorkbench") as key:
                configured, _ = winreg.QueryValueEx(key, "DataDirectory")
            candidate = Path(configured)
            if candidate.is_absolute():
                return candidate
        except (OSError, TypeError, ValueError):
            pass
        return Path(os.environ["LOCALAPPDATA"]) / "MatWorkbench"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "MatWorkbench"


def setup_logging(root: Path, name: str) -> None:
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(logs / f"{name}.log", maxBytes=2_000_000,
                                                  backupCount=5, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger().addHandler(handler)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def serve(root: Path) -> int:
    import hmac

    import psutil
    import uvicorn
    from fastapi import Header, HTTPException
    from filelock import FileLock, Timeout

    from matwork.backend.api import create_app
    from matwork.backend.client import data_identity
    from matwork.backend.service import Service

    setup_logging(root, "backend")
    lock = FileLock(root / "backend.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return 0
    endpoint_file = root / "endpoint.json"
    stop = threading.Event()
    socket_handle = None
    try:
        token_file = root / "api.token"
        if token_file.exists():
            token = token_file.read_text(encoding="utf-8").strip()
        else:
            token = secrets.token_hex(32)
            descriptor = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(token)
        if len(token) < 32:
            raise ValueError("本地服务令牌文件损坏，请从备份恢复或通过诊断工具重置")
        service = Service(root)
        app = create_app(service, token=token)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0,
                                             log_level="warning", log_config=None, access_log=False))

        def authorized(authorization: str | None):
            if not authorization or not hmac.compare_digest(authorization, "Bearer " + token):
                raise HTTPException(status_code=401, detail="需要有效的本机访问令牌")

        @app.get("/system/identity")
        def identity(authorization: str | None = Header(default=None)):
            authorized(authorization)
            return {"version": __version__, "pid": os.getpid(), "data_identity": data_identity(root)}

        @app.post("/system/shutdown")
        def shutdown(authorization: str | None = Header(default=None)):
            authorized(authorization)
            gate = service.begin_shutdown()
            if not gate["ready"]:
                raise HTTPException(status_code=409, detail=gate.get("message") or "仍有运行中或待核对任务，请先在队列中处理")
            stop.set()
            server.should_exit = True
            return {"stopping": True}

        def tick():
            while not stop.wait(5):
                try:
                    maintain = getattr(service.runtime, "maintain_lifetime", None)
                    if maintain is not None:
                        maintain()
                    service.tick()
                except Exception:
                    logging.exception("Background reconciliation failed")

        threading.Thread(target=tick, name="matwork-admission", daemon=True).start()
        socket_handle = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        socket_handle.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        socket_handle.bind(("127.0.0.1", 0))
        socket_handle.listen(128)
        endpoint = {"port": socket_handle.getsockname()[1], "pid": os.getpid(),
                    "process_started_at": psutil.Process().create_time(),
                    "version": __version__, "data_identity": data_identity(root)}
        temporary = endpoint_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(endpoint), encoding="utf-8")
        temporary.replace(endpoint_file)
        server.run(sockets=[socket_handle])
    finally:
        stop.set()
        if socket_handle:
            socket_handle.close()
        if endpoint_file.exists():
            try:
                if json.loads(endpoint_file.read_text()).get("pid") == os.getpid():
                    endpoint_file.unlink()
            except (OSError, ValueError):
                pass
        lock.release()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MatWorkbench 材料计算工作台")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--serve", action="store_true", help="运行独立本机后台")
    parser.add_argument("--doctor", action="store_true", help="输出运行诊断")
    parser.add_argument("--stop-backend", action="store_true")
    parser.add_argument("--install-runtime", action="store_true", help="安装计算环境，状态写入用户日志")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--exit-after", type=int, default=0)
    parser.add_argument("--no-welcome", action="store_true")
    parser.add_argument("--api", nargs=2, metavar=("METHOD", "PATH"), help="调用已认证本机API，例如GET /system/capabilities；不打开界面")
    parser.add_argument("--api-body", type=Path, help="UTF-8 JSON请求文件，提交任务须显式包含submission_id")
    parser.add_argument("--api-output", type=Path, help="UTF-8 JSON响应文件，Windows安装版必须指定")
    parser.add_argument("--api-no-start", action="store_true", help="仅连接已运行后台，不自动启动")
    parser.add_argument("--api-timeout", type=int, default=120, help="单次API请求超时秒数（5—600）")
    args = parser.parse_args(argv)
    root = args.data_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.api:
        if args.serve or args.doctor or args.stop_backend or args.install_runtime or args.screenshot or args.exit_after:
            parser.error("--api不能与桌面、安装或后台管理启动选项同时使用")
        from matwork.api_bridge import run_api
        return run_api(root, *args.api, body_file=args.api_body, output_file=args.api_output,
                       start=not args.api_no_start, timeout_seconds=args.api_timeout)
    if args.api_body or args.api_output or args.api_no_start:
        parser.error("--api-body/--api-output/--api-no-start须与--api一起使用")
    if args.serve:
        try:
            return serve(root)
        except Exception:
            logging.exception("Local backend startup failed")
            return 1
    if args.install_runtime:
        from matwork.installation import run
        return run(root)
    if args.doctor:
        import psutil

        from matwork.backend.service import Service
        print(json.dumps({"version": __version__, "platform": sys.platform,
                          "logical_cpus": psutil.cpu_count(), "memory_gb": round(psutil.virtual_memory().total / 1024**3, 1),
                          "health": Service(root).health()}, ensure_ascii=False, indent=2))
        return 0
    from matwork.backend.client import BackendClient
    if args.stop_backend:
        import psutil
        client = BackendClient(root, start=False, allow_version_mismatch=True)
        try:
            if client._connect():
                backend_pid = client._request("GET", "/system/identity")["pid"]
                process = psutil.Process(backend_pid)
                client.shutdown()
                client.close()
                try:
                    process.wait(timeout=30)
                except psutil.NoSuchProcess:
                    pass
                except psutil.TimeoutExpired:
                    return 3
                return 0
            endpoint = root / "endpoint.json"
            if endpoint.exists():
                record = json.loads(endpoint.read_text())
                try:
                    process = psutil.Process(int(record["pid"]))
                    if abs(process.create_time() - record.get("process_started_at", process.create_time())) < .01:
                        return 2  # A live unresponsive backend must not be overwritten.
                except psutil.NoSuchProcess:
                    pass
            return 0
        except (ValueError, OSError, KeyError):
            return 2
        finally:
            client.close()
    setup_logging(root, "desktop")
    from PySide6.QtCore import QLockFile, QTimer
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication(sys.argv[:1])
    app.setApplicationName("MatWorkbench")
    app.setOrganizationName("MatWorkbench")
    app.setApplicationVersion(__version__)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setStyle("Fusion")
    desktop_lock = QLockFile(str(root / "desktop.lock"))
    if not desktop_lock.tryLock(0):
        QMessageBox.information(None, "MatWorkbench已运行", "此数据目录已经有一个工作台窗口，请切换到现有窗口。")
        return 0
    mutex_handle = None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        ctypes.windll.kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        ctypes.windll.kernel32.CreateMutexW.restype = wintypes.HANDLE
        mutex_handle = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\MatWorkbench.Desktop")
    try:
        client = BackendClient(root)
        from matwork.ui import style
        from matwork.ui.window import MainWindow
        stylesheet = getattr(style, "STYLE", None) or getattr(style, "STYLESHEET", None) or getattr(style, "QSS", None)
        if stylesheet:
            app.setStyleSheet(stylesheet)
        window = MainWindow(client)
        if args.no_welcome:
            window.settings.setValue("onboarding_seen", True)
        window.show()
        if args.screenshot:
            def capture():
                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                window.capture_screenshot(args.screenshot)
            QTimer.singleShot(3500, capture)
        if args.exit_after:
            QTimer.singleShot(args.exit_after * 1000, app.quit)
        result = app.exec()
        client.close()
        return result
    except Exception as exc:
        logging.exception("Desktop startup failed")
        if not args.exit_after:
            QMessageBox.critical(None, "无法启动MatWorkbench", f"{exc}\n\n诊断日志：{root / 'logs'}")
        return 1
    finally:
        desktop_lock.unlock()
        if mutex_handle:
            ctypes.windll.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            ctypes.windll.kernel32.CloseHandle(mutex_handle)


if __name__ == "__main__":
    raise SystemExit(main())
