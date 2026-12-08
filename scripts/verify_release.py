"""Exercise the frozen executable over real loopback HTTP and native Qt/VTK."""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from matwork.backend.client import BackendClient
from matwork.science.structures import build_si_bulk


def connect(root):
    client = BackendClient(root, start=False)
    deadline = time.monotonic() + 50
    while time.monotonic() < deadline:
        if client._connect():
            return client
        time.sleep(.2)
    raise RuntimeError(f"Frozen backend startup failed: {root / 'logs'}")


def cleanup_owned_backend(process, data):
    """Best-effort shutdown of this QA process only, including failure paths."""
    if process.poll() is not None:
        return
    client = None
    try:
        endpoint = data / "endpoint.json"
        if not endpoint.is_file():
            # A startup failure that never published its endpoint cannot be
            # left as a hidden QA process. This is exactly the PID we spawned.
            process.terminate()
            process.wait(timeout=5)
            return
        if json.loads(endpoint.read_text())["pid"] != process.pid:
            return  # Never stop a pre-existing backend in the same directory.
        client = BackendClient(data, start=False)
        if client._connect():
            client.shutdown()  # Refuses active/ambiguous scientific work.
            process.wait(timeout=25)
    except Exception as exc:
        print(f"QA backend cleanup requires inspection: {data}: {exc}", file=sys.stderr)
    finally:
        if client is not None:
            client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--qa-root", type=Path, required=True)
    args = parser.parse_args()
    args.executable = args.executable.resolve(strict=True)
    with args.executable.open("rb") as handle:
        executable_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    root = args.qa_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    data = root / "frozen-user-data"
    command = [str(args.executable.resolve())]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    backend = subprocess.Popen([*command, "--serve", "--data-dir", str(data)], creationflags=flags)
    atexit.register(cleanup_owned_backend, backend, data)
    client = connect(data)
    if json.loads((data / "endpoint.json").read_text())["pid"] != backend.pid:
        raise RuntimeError("Verification connected to an existing backend instead of the executable launched for this test")
    project = client.create_project("安装包验收 · Si晶体")
    structure = client.save_structure(project["id"], build_si_bulk())
    screenshot = root / "MatWorkbench-真实程序界面.png"
    screenshot.unlink(missing_ok=True)
    gui = subprocess.run([*command, "--data-dir", str(data), "--no-welcome",
                          "--screenshot", str(screenshot), "--exit-after", "10"],
                         timeout=90, creationflags=flags,
                         env={**os.environ, "MATWORK_SKIP_ONBOARDING": "1"})
    if gui.returncode != 0 or not screenshot.exists():
        raise RuntimeError("Frozen native GUI did not render successfully")
    first_pid = json.loads((data / "endpoint.json").read_text())["pid"]
    if first_pid != backend.pid:
        raise RuntimeError("Verification connected to an existing backend instead of the executable launched for this test")
    assert psutil.pid_exists(first_pid), "Closing GUI terminated the backend"
    assert client.get_structure(structure.id).id == structure.id
    client.shutdown()
    client.close()
    backend.wait(timeout=25)
    restarted = subprocess.Popen([*command, "--serve", "--data-dir", str(data)], creationflags=flags)
    atexit.register(cleanup_owned_backend, restarted, data)
    client = connect(data)
    try:
        if json.loads((data / "endpoint.json").read_text())["pid"] != restarted.pid:
            raise RuntimeError("Restart verification connected to a different existing backend")
        assert any(item["id"] == project["id"] for item in client.list_projects())
        assert client.get_structure(structure.id).model_dump() == structure.model_dump()
        health = client.health()
    finally:
        client.shutdown()
        client.close()
        restarted.wait(timeout=25)
    with args.executable.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != executable_sha256:
            raise RuntimeError("The executable changed while verification was running")
    report = {"executable": str(args.executable), "executable_sha256": executable_sha256,
              "native_gui_exit": gui.returncode,
              "screenshot": str(screenshot), "backend_survived_gui_close": True,
              "catalog_survived_restart": True, "data_directory": str(data),
              "engine_execution_tested": False, "health": health}
    (root / "frozen-verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "health"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
