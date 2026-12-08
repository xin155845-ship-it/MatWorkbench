"""Read-only AiiDA telemetry. Can run beside an older, frozen engine worker.

Only the selected MatWorkbench workflow's local CalcJob files are read. This
module neither imports the execution plugin nor starts/stops a daemon or engine.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

LIMIT = 512 * 1024
HEAD = 32 * 1024
FILES = ("engine.stdout", "engine.stderr", "log.lammps", "trajectory.lammpstrj")


def excerpt(handle):
    size = handle.seek(0, 2)
    start = max(0, size - LIMIT)
    handle.seek(start)
    tail = handle.read(LIMIT)
    if start:
        # Discard the first partial line; never turn a chopped number into data.
        tail = tail.partition(b"\n")[2]
    head = b""
    if start:
        handle.seek(0)
        head = handle.read(min(HEAD, start)).rsplit(b"\n", 1)[0]
    return {"size_bytes": size, "tail_offset": start, "truncated": bool(start),
            "text": tail.decode("utf-8", errors="replace"),
            "header": head.decode("utf-8", errors="replace")}


def collect(node):
    if not node.label.startswith("matwork:"):
        raise ValueError("只读取MatWorkbench任务")
    children = [child for child in node.called if child.process_type == "aiida.calculations:matwork.raw"]
    value = {"workflow_uuid": str(node.uuid), "observed_at": datetime.now(timezone.utc).isoformat(),
             "files": {}, "available": False, "terminated": bool(node.is_terminated)}
    if len(children) != 1:
        return {**value, "message": "等待计算目录"}
    calc = children[0]
    value["calcjob_uuid"] = str(calc.uuid)
    if "retrieved" in calc.outputs:
        repository = calc.outputs.retrieved.base.repository
        names = set(repository.list_object_names())
        for name in FILES:
            if name in names:
                with repository.open(name, mode="rb") as handle:
                    value["files"][name] = excerpt(handle)
        value.update(source="aiida_repository", retrieved_uuid=str(calc.outputs.retrieved.uuid))
    elif "remote_folder" in calc.outputs:
        folder = calc.outputs.remote_folder
        computer = folder.computer
        if computer.transport_type != "core.local" or computer.hostname not in {"localhost", "127.0.0.1"}:
            return {**value, "message": "当前实时监控仅支持本机Ubuntu计算"}
        root = Path(folder.get_remote_path()).resolve(strict=True)
        for name in FILES:
            path = root / name
            if path.is_file() and not path.is_symlink() and path.resolve().parent == root:
                with path.open("rb") as handle:
                    value["files"][name] = excerpt(handle)
                value["files"][name]["modified_at"] = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        value.update(source="active_calcjob_directory")
    value["available"] = bool(value["files"])
    value["message"] = "" if value["available"] else "等待引擎输出"
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", required=True)
    parser.add_argument("workflow_uuid")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.profile):
        raise ValueError("配置名称无效")
    identity = str(UUID(args.workflow_uuid))
    from aiida import load_profile, orm
    load_profile(args.profile)
    node = orm.load_node(identity)
    if not isinstance(node, orm.ProcessNode):
        raise ValueError("目标不是计算过程")
    print("MATWORK_JSON:" + json.dumps(collect(node), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("MATWORK_JSON:" + json.dumps({"error": str(error)[:600], "available": False}))
        raise SystemExit(1)
