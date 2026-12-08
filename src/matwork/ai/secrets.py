"""Windows current-user DPAPI secrets; never a plaintext fallback or export path.

Profile files contain only connection metadata. Each key is bound to the profile
identifier, exact API root and protocol to prevent an edited profile redirecting
an existing key to another server. Backups must exclude this directory.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path

from filelock import FileLock


class SecretStoreError(RuntimeError):
    pass


def _binding(profile) -> str:
    return hashlib.sha256(f"{profile.id}\n{profile.protocol}\n{profile.base_url}".encode()).hexdigest()


def _dpapi(data: bytes, *, decrypt: bool) -> bytes:
    if sys.platform != "win32":
        raise SecretStoreError("持久密钥存储仅支持Windows用户范围DPAPI；其他平台不保存明文密钥")
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

    raw = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    incoming = DATA_BLOB(len(data), ctypes.cast(raw, ctypes.POINTER(ctypes.c_ubyte)))
    outgoing = DATA_BLOB()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL
    if decrypt:
        function = crypt32.CryptUnprotectData
        function.argtypes = [ctypes.POINTER(DATA_BLOB), ctypes.c_void_p, ctypes.POINTER(DATA_BLOB),
                             ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DATA_BLOB)]
        args = (ctypes.byref(incoming), None, None, None, None, 1, ctypes.byref(outgoing))
    else:
        function = crypt32.CryptProtectData
        function.argtypes = [ctypes.POINTER(DATA_BLOB), wintypes.LPCWSTR, ctypes.POINTER(DATA_BLOB),
                             ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DATA_BLOB)]
        # No CRYPTPROTECT_LOCAL_MACHINE: the current Windows user owns the key.
        args = (ctypes.byref(incoming), "MatWorkbench API credential", None, None, None, 1, ctypes.byref(outgoing))
    function.restype = wintypes.BOOL
    if not function(*args):
        raise SecretStoreError("Windows用户密钥保护失败；未读取或写入明文密钥")
    try:
        return ctypes.string_at(outgoing.pbData, outgoing.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(outgoing.pbData, wintypes.HLOCAL))


class DPAPISecretStore:
    """Small atomic store. A caller must supply an actual validated profile."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()

    def _path(self, profile) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", profile.id):
            raise SecretStoreError("连接标识无效")
        return self.directory / f"{profile.id}.dpapi"

    def has(self, profile) -> bool:
        return self._path(profile).is_file()

    @staticmethod
    def prepare(profile, secret: str) -> bytes:
        """Validate/encrypt without mutating files, for an all-or-none UI save."""
        if (not isinstance(secret, str) or not secret.strip() or len(secret) > 8192
                or any(ord(char) < 33 or ord(char) > 126 for char in secret)):
            raise SecretStoreError("API密钥必须是非空、无空白的ASCII文本，长度不超过8192字符")
        payload = json.dumps({"version": 1, "binding": _binding(profile), "secret": secret}).encode()
        return _dpapi(payload, decrypt=False)

    def set(self, profile, secret: str) -> None:
        self.write_prepared(profile, self.prepare(profile, secret))

    def write_prepared(self, profile, encrypted: bytes) -> None:
        if not isinstance(encrypted, bytes) or not encrypted or len(encrypted) > 32768:
            raise SecretStoreError("预备凭据密文无效")
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self._path(profile)
        temporary = self.directory / f".{profile.id}.{uuid.uuid4().hex}.tmp"
        with FileLock(str(self.directory / ".lock"), timeout=5):
            try:
                with temporary.open("xb") as stream:
                    stream.write(encrypted)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)

    def get(self, profile) -> str:
        target = self._path(profile)
        if not target.is_file():
            return ""
        if target.stat().st_size > 32768:
            raise SecretStoreError("受保护凭据文件异常")
        try:
            payload = json.loads(_dpapi(target.read_bytes(), decrypt=True))
        except (ValueError, UnicodeError) as exc:
            raise SecretStoreError("受保护凭据无法读取；请重新填写API密钥") from exc
        if payload.get("version") != 1 or payload.get("binding") != _binding(profile):
            raise SecretStoreError("连接地址或协议已变化；为避免密钥发送至错误服务，请重新填写密钥")
        secret = payload.get("secret")
        if not isinstance(secret, str) or not secret or len(secret) > 8192:
            raise SecretStoreError("受保护凭据内容无效")
        return secret

    def delete(self, profile) -> None:
        self._path(profile).unlink(missing_ok=True)
