"""JSON control protocol executed in WSL; AiiDA owns every scientific process."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock, Timeout

from matwork.backend.runtime import MARKER, content_hash
from matwork.models import InputBundle, WorkflowRequest

_SUBMISSION_CONTEXT = {}
_QE_INSTALL_ROOT = Path("/opt/matwork/engines/qe-7.6")
_QE_SOURCE_COMMIT = "9f93ddec427d2b9a45bb72d828c6d324f62fcabd"
_QE_SOURCE_URL = f"https://gitlab.com/QEF/q-e/-/archive/{_QE_SOURCE_COMMIT}/q-e-{_QE_SOURCE_COMMIT}.tar.gz"
_QE_SOURCE_SHA256 = "103c721557c7f1bd96ec62e158e2bd4eb0c9c4e2033bc70b14822e2c52889fa8"


def qe_engine_identity() -> dict:
    """Select the versioned source build and reject missing/stale provenance.

    Ubuntu24's packaged QE6.7 aborts before this reference input can be read.
    Its presence in PATH must therefore not silently stand in for the build
    installed and checked by this release's runtime installer.
    """
    binary = _QE_INSTALL_ROOT / "bin" / "pw.x"
    manifest_path = _QE_INSTALL_ROOT / "build-manifest.json"
    result = {"ready": False, "required_version": "7.6", "binary_path": str(binary),
              "manifest_path": str(manifest_path), "binary_matches_build_manifest": False}
    try:
        if (not binary.is_file() or not os.access(binary, os.X_OK)
                or binary.stat().st_size > 512 * 1024 * 1024
                or manifest_path.stat().st_size > 2 * 1024 * 1024):
            raise ValueError("缺少受管的QE7.6可执行文件或有效构建记录")
        record = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = record.get("binary_sha256")
        if (record.get("format") != "matwork-qe-build" or record.get("schema_version") != "1.0"
                or record.get("version") != "7.6" or record.get("source_commit") != _QE_SOURCE_COMMIT
                or record.get("source_url") != _QE_SOURCE_URL
                or record.get("binary_path") != str(binary)
                or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)
                or record.get("source_sha256") != _QE_SOURCE_SHA256):
            raise ValueError("QE构建记录版本、来源或哈希不符合本版协议")
        with binary.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        result.update({"build_manifest": record, "actual_binary_sha256": digest,
                       "binary_matches_build_manifest": digest == expected})
        if digest != expected:
            raise ValueError("QE可执行文件已改变，与构建记录SHA256不匹配")
        result["ready"] = True
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        result["message"] = str(exc)
    return result


def configure_control_environment() -> None:
    """Set PATH before AiiDA caches the verdi location at module import."""
    control_bin = str(Path(sys.executable).parent)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if control_bin not in path_entries:
        os.environ["PATH"] = os.pathsep.join([control_bin, *path_entries])


def emit(result: dict) -> None:
    print(MARKER + json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


def runtime_identity() -> dict:
    """Report pip's installed-wheel provenance alongside the installer receipt.

    Matching version strings alone cannot distinguish two preview builds. A
    missing or stale receipt remains visible instead of inventing a build hash.
    This provenance does not attest that installed source files are unmodified.
    """
    from importlib import metadata

    receipt_path = Path(sys.prefix) / ".matwork-runtime.json"
    result = {"python_executable": sys.executable, "module_path": str(Path(__file__).resolve()),
              "manifest_path": str(receipt_path), "wheel_sha256": None,
              "manifest_wheel_sha256": None, "manifest_matches_installed_wheel": False}
    try:
        distribution = metadata.distribution("matworkbench")
        result["package_version"] = distribution.version
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
        digest = direct.get("archive_info", {}).get("hashes", {}).get("sha256")
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
            result["wheel_sha256"] = digest
        result["dependencies"] = {entry.metadata["Name"]: entry.version
                                  for entry in metadata.distributions() if entry.metadata.get("Name")}
        if receipt_path.stat().st_size <= 1024 * 1024:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("format") == "matwork-runtime-install" and receipt.get("schema_version") == "1.0":
                result["manifest_wheel_sha256"] = receipt.get("wheel_sha256")
                result["installed_at"] = receipt.get("installed_at")
                result["manifest_matches_installed_wheel"] = bool(
                    result["wheel_sha256"] and result["wheel_sha256"] == receipt.get("wheel_sha256"))
    except (metadata.PackageNotFoundError, OSError, ValueError, TypeError, AttributeError):
        result["identity_note"] = "安装来源或回执不完整；未据此推断已验证的发行构建"
    return result


def _label(submission_id: str) -> str:
    return "matwork:" + hashlib.sha256(submission_id.encode()).hexdigest()


def _find(orm, submission_id: str):
    matches = orm.QueryBuilder().append(orm.ProcessNode, filters={"label": _label(submission_id)},
                                       project="*").all(flat=True)
    if len(matches) > 1:
        raise RuntimeError("提交编号存在多条过程记录，需要人工核对；不会自动重提")
    return matches[0] if matches else None


_LOG_TAIL_BYTES = 200_000


def _retrieved_log_tail(node) -> dict:
    """Return bounded real logs from the one protocol CalcJob, after termination.

    Repository identifiers preserve the source of this UI excerpt. The complete
    original stays in AiiDA and is not silently equated with this tail.
    """
    if not node.is_terminated:
        return {}
    try:
        children = [child for child in node.called if child.process_type == "aiida.calculations:matwork.raw"]
        if len(children) != 1:
            return {"log_availability": "没有唯一可核实的Matwork CalcJob，未推断日志来源"}
        calculation = children[0]
        if "retrieved" not in calculation.outputs:
            return {"log_availability": "AiiDA尚未取得该计算的检索文件"}
        retrieved = calculation.outputs.retrieved
        repository = retrieved.base.repository
        names = set(repository.list_object_names())
        stdout_name = "log.lammps" if "log.lammps" in names else "engine.stdout"
        tails, files = {}, {}
        for role, filename in (("stdout_tail", stdout_name), ("stderr_tail", "engine.stderr")):
            if filename not in names:
                continue
            with repository.open(filename, mode="rb") as handle:
                size = handle.seek(0, 2)
                handle.seek(max(0, size - _LOG_TAIL_BYTES))
                data = handle.read(_LOG_TAIL_BYTES)
            tails[role] = data.decode("utf-8", errors="replace")
            files[role] = {"repository_path": filename, "size_bytes": size,
                           "truncated": size > _LOG_TAIL_BYTES}
        stdout = tails.get("stdout_tail", "")
        stderr = tails.get("stderr_tail", "")
        if tails:
            tails["log"] = stdout + (("\n\n[真实stderr尾部]\n" + stderr) if stderr else "")
            tails["artifact_source"] = {"backend": "aiida", "workflow_uuid": node.uuid,
                "calcjob_uuid": calculation.uuid, "retrieved_uuid": retrieved.uuid,
                "files": files, "tail_limit_bytes_per_file": _LOG_TAIL_BYTES,
                "scope": "terminated_calcjob_retrieved_log_excerpt"}
        return tails
    except (AttributeError, KeyError, OSError, ValueError):
        return {"log_availability": "真实日志读取失败；原始记录仍应通过AiiDA单独核对"}


def _status(node, boot_id: str | None = None) -> dict:
    try:
        recorded_boot = json.loads(node.description).get("boot_id")
    except (ValueError, TypeError):
        recorded_boot = None
    recorded_boot = recorded_boot or node.base.extras.get("matwork_boot_id", None)
    if boot_id and not node.is_terminated and recorded_boot != boot_id:
        return {"workflow_uuid": node.uuid, "state": "UNKNOWN",
                "message": "计算环境已重启或缺少启动身份，需核对检查点后创建新的续算"}
    state = "RUNNING"
    if node.is_killed:
        state = "CANCELLED"
    elif node.is_excepted:
        state = "FAILED"
    elif node.is_finished:
        state = "SUCCEEDED" if node.is_finished_ok else "FAILED"
    result = {"workflow_uuid": node.uuid, "state": state,
              "process_state": node.process_state.value if node.process_state else None,
              "exit_status": node.exit_status, "message": node.process_status or ""}
    if "result" in node.outputs:
        result["result"] = node.outputs.result.get_dict()
        result["scientific_status"] = result["result"].get("scientific_status", "not_checked")
    result.update(_retrieved_log_tail(node))
    return result


def _control_paths(profile: str, submission_id: str):
    root = Path.home() / "matwork" / "locks"
    root.mkdir(parents=True, exist_ok=True)
    revoked = root / (profile + "-revoked")
    revoked.mkdir(exist_ok=True)
    return root / f"{profile}.lock", revoked / hashlib.sha256(submission_id.encode()).hexdigest()


def _stage_assets(folder, bundle: InputBundle, assets: dict, safe_relative) -> None:
    expected = bundle.metadata.get("asset_targets", {})
    if not isinstance(expected, dict) or set(expected) != set(assets):
        raise ValueError("模型资产清单与已验证的输入包不一致")
    destinations = set(bundle.files) | {"watchdog.py", "execution.json"}
    for target, source in assets.items():
        destination = safe_relative(target)
        if any(destination == p or destination.startswith(p + "/") or p.startswith(destination + "/")
               for p in destinations):
            raise ValueError("模型资产不能覆盖输入文件或执行文件")
        destinations.add(destination)
        source_path = Path(source)
        if not source_path.is_absolute() or not source_path.is_file():
            raise ValueError(f"资产文件不存在：{destination}")
        if source_path.stat().st_size > 256 * 1024 * 1024:
            raise ValueError("单个模型资产超过首版256MiB限制")
        # Copy the very bytes that were hashed, preventing a check/copy race.
        with source_path.open("rb") as source_handle:
            data = source_handle.read(256 * 1024 * 1024 + 1)
        if len(data) > 256 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != expected[target]:
            raise ValueError(f"模型资产已改变或SHA256不匹配：{destination}")
        folder.put_object_from_filelike(io.BytesIO(data), destination)


def probe_daemon(client, timeout: int = 2) -> dict:
    """Require a responsive active Circus watcher and at least one worker.

    AiiDA 2.9's is_daemon_running only reads its PID file. A stale PID file
    must never be accepted as proof that submitted tasks can be consumed.
    """
    try:
        if not client.is_daemon_running:
            return {"ready": False, "responsive": False, "workers": 0,
                    "message": "AiiDA后台尚未启动"}
        status = client.get_status(timeout=timeout)
        if status.get("status") != "active":
            return {"ready": False, "responsive": True, "workers": 0,
                    "message": "AiiDA后台未处于active状态"}
        workers = client.get_number_of_workers(timeout=timeout)
        if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
            return {"ready": False, "responsive": True, "workers": 0,
                    "message": "AiiDA后台没有可核实的运行worker"}
        return {"ready": True, "responsive": True, "workers": workers,
                "message": "AiiDA后台通信与worker检查通过"}
    except Exception as exc:
        return {"ready": False, "responsive": False, "workers": 0,
                "error_type": type(exc).__name__,
                "message": "AiiDA后台通信失败；请检查后台状态并通过安装修复流程处理，不按PID盲目终止进程"}


def ensure_daemon(client, orm, profile: str) -> dict:
    """Safely start an idle profile after its WSL instance has stopped.

    Starting a daemon can resume persisted AiiDA processes. Therefore automatic
    recovery is forbidden if *any* unfinished process exists in this profile.
    AiiDA's own 2.9 stale-PID identity checks perform file cleanup; this code
    never kills a numeric PID or deletes its PID file itself.
    """
    evidence = probe_daemon(client, timeout=1)
    if evidence["ready"]:
        return evidence
    try:
        if client.is_daemon_running and not client._is_pid_file_stale:
            return evidence  # A live but unresponsive daemon is not replaced.
        lock_path, _ = _control_paths(profile, "daemon-recovery")
        with FileLock(lock_path, timeout=0):
            evidence = probe_daemon(client, timeout=1)
            if evidence["ready"]:
                return evidence
            if client.is_daemon_running and not client._is_pid_file_stale:
                return evidence
            unfinished = orm.QueryBuilder().append(orm.ProcessNode, filters={
                "attributes.process_state": {"in": ["created", "running", "waiting"]},
            }).count()
            if unfinished:
                return {**evidence, "recovery_blocked": True, "unfinished_processes": unfinished,
                        "message": "profile仍有未完成过程，禁止自动启动后台或续算；请先核对原过程及boot身份"}
            client.start_daemon(number_workers=1, wait=True, timeout=8)
            for _ in range(3):
                evidence = probe_daemon(client, timeout=1)
                if evidence["ready"]:
                    return {**evidence, "recovered_idle_daemon": True}
                time.sleep(.3)
            return {**evidence, "message": "空闲后台已请求启动，尚未通过真实通信/worker检查"}
    except Timeout:
        return {**evidence, "message": "计算控制锁正在使用，稍后重新检查后台；未启动新任务"}
    except Exception as exc:
        return {**evidence, "ready": False, "recovery_error_type": type(exc).__name__,
                "message": "空闲后台安全启动未完成，请查看环境诊断；未删除PID或重提任何任务"}


def initialize(profile: str) -> dict:
    configure_control_environment()
    from aiida import load_profile, orm
    from aiida.common.exceptions import NotExistent
    from aiida.manage.configuration import load_config
    executable = str(Path(sys.executable).parent / "verdi")
    # Do not cache the pre-presto configuration: the subprocess writes the
    # profile, and load_profile must read that new file in this process.
    if profile not in load_config(create=True).profile_names:
        subprocess.run([executable, "presto", "--profile-name", profile, "--use-zeromq",
                        "--email", "local@matwork.invalid", "--non-interactive"], check=True, timeout=60)
    load_profile(profile)
    try:
        computer = orm.load_computer("matwork-local")
    except NotExistent:
        scratch = Path.home() / "matwork" / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        computer = orm.Computer(label="matwork-local", hostname="localhost",
                                transport_type="core.local", scheduler_type="core.direct",
                                workdir=str(scratch / "{username}"))
        computer.store().configure(safe_interval=0)
        computer.set_minimum_job_poll_interval(1)
        computer.set_default_mpiprocs_per_machine(1)
    if computer.transport_type != "core.local" or computer.scheduler_type != "core.direct" or computer.hostname not in {"localhost", "127.0.0.1"}:
        raise RuntimeError("matwork-local不是本机direct计算配置；不能覆盖现有科学环境，请另建专用profile")
    try:
        code = orm.load_code("matwork-python@matwork-local")
        if str(code.filepath_executable) != sys.executable or code.computer.uuid != computer.uuid:
            raise RuntimeError("现有AiiDA代码指向不同控制环境，请创建新profile，不能改写旧任务环境")
    except NotExistent:
        orm.InstalledCode(label="matwork-python", computer=computer,
                          filepath_executable=sys.executable,
                          default_calc_job_plugin="matwork.raw").store()
    from aiida.engine.daemon.client import get_daemon_client
    client = get_daemon_client()
    evidence = ensure_daemon(client, orm, profile)
    if not evidence["ready"]:
        raise RuntimeError(evidence["message"])
    return {"initialized": True, "profile": profile, "daemon": evidence}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="matwork")
    parser.add_argument("action", choices=["health", "initialize", "submit", "poll", "cancel", "reconcile"])
    parser.add_argument("value", nargs="?")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.profile):
        raise ValueError("Invalid profile name")
    configure_control_environment()
    if args.action == "initialize":
        emit(initialize(args.profile))
        return 0
    from aiida import load_profile, orm
    from aiida.engine.daemon.client import get_daemon_client
    load_profile(args.profile)
    client = get_daemon_client()
    daemon = ensure_daemon(client, orm, args.profile) if args.action in {"health", "submit"} else probe_daemon(client)
    daemon_running = daemon["ready"]
    qe_build = qe_engine_identity()
    engines = {"qe": qe_build["binary_path"] if qe_build["ready"] else None,
               "lammps": shutil.which("lmp") or shutil.which("lammps")}
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if args.action == "health":
        try:
            orm.load_code("matwork-python@matwork-local")
            configured = True
        except Exception:
            configured = False
        emit({"ready": bool(daemon_running and configured and all(engines.values())),
              "daemon_running": daemon_running, "daemon": daemon, "engines": engines, "profile": args.profile,
              "runtime_identity": runtime_identity(),
              "engine_builds": {"qe": qe_build},
              "boot_id": boot_id, "message": "计算环境就绪" if configured and daemon_running and all(engines.values()) else (daemon["message"] if not daemon_running else "缺少计算代码配置或引擎，请检查安装")})
        return 0
    if args.action == "reconcile":
        lock_path, tombstone = _control_paths(args.profile, args.value)
        with FileLock(lock_path, timeout=10):
            node = _find(orm, args.value)
            if node:
                emit(_status(node, boot_id))
            else:
                # The same lock serializes late submitters. Persist before releasing it.
                tombstone.write_text(json.dumps({"submission_id": args.value, "boot_id": boot_id}),
                                     encoding="utf-8")
                emit({"found": False, "state": "UNKNOWN", "submission_id": args.value,
                      "safe_not_submitted": True, "submission_revoked": True})
        return 0
    if args.action in ("poll", "cancel"):
        node = orm.load_node(args.value)
        if not isinstance(node, orm.ProcessNode) or not node.label.startswith("matwork:"):
            raise ValueError("只能管理MatWorkbench创建的计算")
        status = _status(node, boot_id)
        if status["state"] == "UNKNOWN":
            emit(status)
            return 0
        if args.action == "cancel" and not node.is_terminated:
            from aiida.engine.processes.control import kill_processes
            kill_processes([node], timeout=10)
        emit(_status(node, boot_id))
        return 0
    if not daemon_running:
        raise RuntimeError("AiiDA后台未启动，尚未提交任何计算")
    payload_path = Path(args.value)
    if payload_path.stat().st_size > 100 * 1024 * 1024:
        raise ValueError("计算包过大")
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    request = WorkflowRequest.model_validate(payload["request"])
    bundle = InputBundle.model_validate(payload["bundle"])
    if request.engine != bundle.engine or any(c.level == "error" for c in bundle.checks):
        raise ValueError("计算包未通过校验")
    if not engines[request.engine]:
        raise RuntimeError("所需计算引擎未安装，尚未提交计算")
    from matwork.aiida_plugin import LocalStudyWorkChain, safe_relative
    digest = content_hash(payload)
    lock_path, tombstone = _control_paths(args.profile, request.submission_id)
    with FileLock(lock_path, timeout=10):
        existing = _find(orm, request.submission_id)
        if existing:
            description = json.loads(existing.description)
            if description["payload_sha256"] != digest:
                raise ValueError("提交编号不能复用于不同输入")
            emit(_status(existing, boot_id))
            return 0
        if tombstone.exists():
            raise ValueError("此提交编号已通过对账撤销，请创建新的提交编号")
        active = orm.QueryBuilder().append(orm.WorkChainNode,
                filters={"attributes.process_label": "LocalStudyWorkChain", "attributes.process_state":
                         {"in": ["created", "running", "waiting"]}}, project="*").all(flat=True)
        if active:
            emit({"state": "QUEUED", "workflow_uuid": None, "message": "本机已有重计算，等待准入"})
            return 0
        folder = orm.FolderData()
        _stage_assets(folder, bundle, payload.get("assets", {}), safe_relative)
        if request.engine == "qe":
            input_file = "pw.in" if "pw.in" in bundle.files else "qe.in"
            settings = {"stdin": input_file, "args": [], "calculation": request.qe.calculation}
        else:
            input_file = "in.lammps"
            settings = {"stdin": None, "args": ["-in", input_file], "calculation": request.md.mode}
        if input_file not in bundle.files:
            raise ValueError(f"缺少引擎主输入：{input_file}")
        settings.update({"executable": engines[request.engine], "mpi_ranks": request.resources.mpi_ranks,
                         "omp_threads": request.resources.omp_threads,
                         "timeout_seconds": request.resources.max_attempt_seconds, "memory_limit_gb": 28})
        from aiida.engine import submit
        _SUBMISSION_CONTEXT.update({"submission_unknown": True, "submission_id": request.submission_id})
        node = submit(LocalStudyWorkChain, code=orm.load_code("matwork-python@matwork-local"),
                      bundle=orm.Dict(dict=bundle.model_dump(mode="json")), settings=orm.Dict(dict=settings),
                      assets=folder,
                      metadata={"label": _label(request.submission_id), "description": json.dumps({
                          "submission_id": request.submission_id, "payload_sha256": digest,
                          "boot_id": boot_id})})
        _SUBMISSION_CONTEXT["workflow_uuid"] = node.uuid
        node.base.extras.set_many({"matwork_boot_id": boot_id, "submission_id": request.submission_id,
                                  "project_id": request.project_id, "structure_id": request.structure_id})
        emit(_status(node, boot_id))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        emit({"error": str(exc)[:1800], "error_type": type(exc).__name__, **_SUBMISSION_CONTEXT})
        raise SystemExit(1)
