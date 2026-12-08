"""Machine-readable CLI bridge to the existing authenticated local backend.

The bridge never imports Service, opens the catalog database, reads AI keys, or
executes an engine. BackendClient manages local discovery and authentication.
Windows windowed executables use an explicit UTF-8 output file because stdout is
not reliably attached. The same command from Python can write JSON to stdout.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

from matwork import __version__
from matwork.backend.client import BackendClient, BackendVersionMismatch

BRIDGE_CONTRACT_VERSION = "1.0"
MAX_BODY_BYTES = 32 * 1024 * 1024


def _route(method: str, route: str) -> tuple[str, str]:
    method = method.upper()
    if method not in {"GET", "POST", "PATCH", "PUT", "DELETE"}:
        raise ValueError("API方法须为GET、POST、PATCH、PUT或DELETE")
    if (not isinstance(route, str) or not route.startswith("/") or route.startswith("//")
            or len(route) > 4096 or "\\" in route or any(ord(char) < 33 for char in route)):
        raise ValueError("API路径须为以单个/开头的本机相对路径，不接受完整网址")
    parsed = urlsplit(route)
    decoded = unquote(parsed.path)
    if (parsed.scheme or parsed.netloc or parsed.fragment or "\\" in decoded
            or decoded.startswith("//") or any(segment in {".", ".."} for segment in decoded.split("/"))
            or any(ord(char) < 32 for char in decoded)):
        raise ValueError("API路径包含不允许的地址、路径跳转或控制字符")
    return method, route


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("请求JSON包含重复字段：" + key[:100])
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("请求不接受NaN或Infinity")


def _read_body(path: Path | None, method: str, route: str) -> dict | None:
    if path is None:
        body = None
    else:
        if method == "GET":
            raise ValueError("GET请求不接受JSON请求体；请使用路径中的查询参数")
        if not path.is_file() or path.stat().st_size > MAX_BODY_BYTES:
            raise ValueError("请求文件不存在或超过32MiB限制")
        with path.open("r", encoding="utf-8-sig") as stream:
            try:
                body = json.load(stream, object_pairs_hook=_reject_duplicates,
                                 parse_constant=_reject_constant)
            except (UnicodeError, json.JSONDecodeError):
                raise ValueError("请求文件须为有效的UTF-8 JSON对象") from None
        if not isinstance(body, dict):
            raise ValueError("请求JSON的顶层须为对象")
    route_path = unquote(urlsplit(route).path).rstrip("/")
    identifier = "submission_id" if route_path == "/workflows/submit" else "study_id" if route_path == "/studies" else None
    if method == "POST" and identifier and (body is None or not isinstance(body.get(identifier), str) or len(body[identifier].strip()) < 8):
        raise ValueError(f"提交前请在请求文件中显式保存至少8字符的{identifier}；重试须复用同一编号和相同输入")
    return body


def _write_json(value: dict, output: Path | None) -> None:
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if output is None:
        if sys.stdout is None:
            raise ValueError("Windows安装版请使用--api-output指定JSON响应文件")
        sys.stdout.write(serialized)
        sys.stdout.flush()
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(prefix="." + output.name + ".", suffix=".tmp", dir=output.parent)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def _safe_error(error: Exception, client: BackendClient | None) -> str:
    message = str(error)[:2000] or type(error).__name__
    if client is not None and client._http is not None:
        authorization = client._http.headers.get("authorization", "")
        if authorization:
            message = message.replace(authorization, "[redacted]").replace(authorization.removeprefix("Bearer "), "[redacted]")
    return re.sub(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{16,}", "Bearer [redacted]", message)


def run_api(data_dir: Path, method: str, route: str, *, body_file: Path | None = None,
            output_file: Path | None = None, start: bool = True, timeout_seconds: int = 120) -> int:
    """Issue exactly one requested HTTP operation and emit a JSON envelope.

    Automatic connection-refused recovery is inherited from BackendClient.
    Requests with an ambiguous timeout are never resubmitted by this bridge.
    Exit 0 means HTTP operation succeeded; a BLOCKED/FAILED scientific task is
    still a valid response and callers must inspect its state and result.
    """
    client = None
    body = None
    envelope = {"bridge_contract_version": BRIDGE_CONTRACT_VERSION, "application_version": __version__,
                "method": str(method).upper(), "path": str(route), "ok": False}
    exit_code = 2
    unsafe_output = False
    try:
        method, route = _route(method, route)
        if type(timeout_seconds) is not int or not 5 <= timeout_seconds <= 600:
            raise ValueError("API超时须为5—600秒")
        if output_file is None and (getattr(sys, "frozen", False) or sys.stdout is None):
            raise ValueError("Windows安装版请使用--api-output指定JSON响应文件")
        if body_file is not None and output_file is not None and body_file.resolve() == output_file.resolve():
            unsafe_output = True
            raise ValueError("请求文件与响应文件不能相同，以免覆盖重试所需的原始输入")
        if output_file is not None:
            resolved_output = output_file.resolve()
            data_root = data_dir.resolve()
            protected_root_file = resolved_output.parent == data_root and resolved_output.name.lower() in {
                "api.token", "endpoint.json", "matwork.db", "catalog.sqlite3", "catalog.sqlite3-wal", "catalog.sqlite3-shm",
                "settings.json", "ui.ini", "ai-connections.json", "appearance.json", "drafts.json",
                "backend.lock", "desktop.lock", "admission.lock",
            }
            protected_credentials = resolved_output.is_relative_to(data_root / "ai-secrets")
            if protected_root_file or protected_credentials:
                unsafe_output = True
                raise ValueError("响应文件不能覆盖工作台的数据、设置或认证文件，请另选输出路径")
        body = _read_body(body_file, method, route)
        client = BackendClient(data_dir, start=start)
        if not start and not client._connect():
            raise RuntimeError("此数据目录的后台未运行；可移除--api-no-start允许启动本机后台")
        kwargs = {"timeout": timeout_seconds}
        if body is not None:
            kwargs["json"] = body
        result = client._request(method, route, **kwargs)
        envelope.update({"ok": True, "result": result})
        exit_code = 0
    except Exception as error:
        category = "backend_version_mismatch" if isinstance(error, BackendVersionMismatch) else "invalid_request" if isinstance(error, (ValueError, OSError)) else "backend_error"
        envelope["error"] = {"type": category, "message": _safe_error(error, client)}
        if method.upper() == "POST" and body is not None:
            for key in ("submission_id", "study_id"):
                if key in body:
                    envelope["error"][key] = body[key]
            envelope["error"]["retry_guidance"] = "若提交响应超时，先查询任务；重试必须复用原请求文件及相同submission_id/study_id。"
    finally:
        if client is not None:
            client.close()
    if unsafe_output:
        if sys.stderr is not None:
            sys.stderr.write(envelope["error"]["message"] + "\n")
        return 2
    try:
        _write_json(envelope, output_file)
    except (OSError, ValueError) as error:
        if sys.stderr is not None:
            sys.stderr.write("API响应无法保存：" + str(error) + "\n")
        return 3
    return exit_code
