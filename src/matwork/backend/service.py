"""Persistent product facade; AiiDA is the sole simulation executor.

The SQLite ledger admits work and records immutable inputs. It never launches an
engine. An ambiguous submission consumes the single heavy-work slot until its
existing AiiDA process has been reconciled, preventing accidental duplicates.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath

import psutil
from filelock import FileLock, Timeout

from matwork import __version__, installation
from matwork.backend.research import ResearchManager, ResearchPlan
from matwork.backend.runtime import RuntimeBridge, RuntimeUnavailable, SubmissionUnknownError, content_hash
from matwork.backend.store import Store, json_text
from matwork.backend.studies import StudyManager, StudyRecord, StudyRequest
from matwork.models import Check, InputBundle, ParsedResult, Structure, WorkflowRequest, new_id, utc_now
from matwork.science.assets import inspect_model_asset
from matwork.science.engines import generate_lammps, generate_qe
from matwork.science.parsers import parse_lammps, parse_qe

ACTIVE = {"SUBMITTING", "SUBMITTED", "RUNNING", "PARSING", "VALIDATING", "CANCELLING", "UNKNOWN"}
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED", "IMPORTED", "BLOCKED"}
RUNTIME_STATES = ACTIVE | {"QUEUED", "SUCCEEDED", "FAILED", "CANCELLED"}
DEFAULT_SETTINGS = {"distribution": "Ubuntu-24.04", "linux_python": "/opt/matwork/venv/bin/python", "profile": "matwork", "linux_user": "matwork"}

RESTORE_MAX_TOTAL = 2 * 1024 ** 3
RESTORE_MAX_FILE = 256 * 1024 ** 2
RESTORE_MAX_ENTRIES = 10000
RESTORE_MAX_RATIO = 200


def _restore_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("项目包JSON存在重复字段")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError("项目包JSON不允许NaN或Infinity")
    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("项目包JSON包含超出有限范围的数值")
        return number
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique, parse_constant=invalid, parse_float=finite)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("项目包JSON无法完整解析") from exc


def _safe_archive_name(name: str) -> bool:
    path = PurePosixPath(name)
    return (bool(name) and len(name) <= 240 and not path.is_absolute() and not any(c in name for c in '\\:<>|?*')
            and all(ord(c) >= 32 for c in name)
            and all(part not in {"", ".", ".."} and not part.endswith((".", " ")) for part in name.split("/"))
            and all(not re.fullmatch(r"(?i)(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part) for part in path.parts))


class ServiceClosingError(ValueError):
    """The service has atomically stopped admission and is shutting down."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _publish_restore_directory(staging: Path, destination: Path) -> None:
    """Publish verified files before the catalog transaction, or raise.

    Windows may briefly deny a directory rename while another process scans
    recently closed files. Retry only those native lock/access errors; all
    failures still reach the caller's original rollback. Total backoff is 1.35s.
    """
    delays = iter((0.05, 0.10, 0.20, 0.40, 0.60))
    while True:
        try:
            os.replace(staging, destination)
            return
        except OSError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            delay = next(delays, None)
            if delay is None:
                raise
            time.sleep(delay)


class Service:
    def __init__(self, data_dir: str | Path, runtime=None):
        self.store = Store(data_dir)
        self.root = self.data_dir = self.store.root
        self.asset_root = self.root / "assets"
        self.asset_root.mkdir(exist_ok=True)
        self._lock = FileLock(self.root / "admission.lock", timeout=45)
        self.runtime = runtime or RuntimeBridge(self.root, **self.get_settings())
        self.studies = StudyManager(self)
        self.research = ResearchManager(self)
        self._monitor_lock = threading.Lock()
        self._monitor_cache = {}

    def _is_closing(self) -> bool:
        """Read under the admission lock; a dead owner cannot wedge a restart."""
        row = self.store.one("SELECT value FROM service_control WHERE key='quiesce'")
        if not row:
            return False
        record = json.loads(row["value"])
        try:
            owner = psutil.Process(int(record["pid"]))
            alive = abs(owner.create_time() - float(record["process_started_at"])) < .01
        except psutil.NoSuchProcess:
            alive = False
        except psutil.AccessDenied:
            # An inaccessible owner may still be stopping. Failing closed is
            # safer than admitting work while another service controls shutdown.
            alive = True
        if not alive:
            self.store.execute("DELETE FROM service_control WHERE key='quiesce'")
        return alive

    def begin_shutdown(self) -> dict:
        """Atomically stop admission, or refuse shutdown without wedging it.

        All facades for this catalog observe the guard. The backend caller may
        terminate its HTTP server only when ready is true. On process death the
        next service recognizes the stale owner and safely admits work again.
        """
        with self._lock:
            states = sorted(ACTIVE | {"QUEUED"})
            placeholders = ",".join("?" for _ in states)
            pending = self.store.rows(f"SELECT id FROM runs WHERE state IN ({placeholders}) ORDER BY created_at,id", states)
            active_studies = self.studies.active_ids()
            active_research = self.research.active_ids()
            installing = self.installation_status().get("state") == "running"
            if pending or installing or active_studies or active_research:
                self.store.execute("DELETE FROM service_control WHERE key='quiesce'")
                response = {"ready": False, "pending_run_ids": [row["id"] for row in pending]}
                if installing:
                    response["message"] = "计算环境安装正在进行，暂不能停止后台；请等待安装结束并查看日志"
                if active_studies:
                    response.update(pending_study_ids=active_studies, message="收敛实验仍在进行；请等待完成或显式取消实验")
                if active_research:
                    response.update(pending_research_ids=active_research, message="研究流程仍在进行；请等待完成或显式取消研究")
                return response
            record = {"pid": os.getpid(), "process_started_at": psutil.Process().create_time(), "requested_at": utc_now()}
            self.store.execute("INSERT INTO service_control(key,value) VALUES('quiesce',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (json_text(record),))
            return {"ready": True, "pending_run_ids": []}

    def installation_status(self) -> dict:
        """The installer child PID and birth time determine whether it is live."""
        return installation.status(self.root)

    def install_runtime(self) -> dict:
        """Start maintenance atomically with scientific task admission.

        start() holds its own launch lock until status.json names the real
        child. Lock ordering is admission -> launch; the child takes launch
        only, so a closed desktop does not interrupt installation.
        """
        with self._lock:
            if self._is_closing():
                raise ServiceClosingError("后台服务正在停止，未启动计算环境安装；请重新启动服务后再安装")
            states = sorted(ACTIVE | {"QUEUED"})
            placeholders = ",".join("?" for _ in states)
            if self.store.one(f"SELECT id FROM runs WHERE state IN ({placeholders}) LIMIT 1", states):
                raise ValueError("存在待核对、排队或运行中的任务，不能安装或修复计算环境；请先处理这些任务")
            if self.installation_status().get("state") == "running":
                raise ValueError("计算环境安装正在进行，请查看现有安装日志")
            if self.studies.active_ids() or self.research.active_ids():
                raise ValueError("存在活动收敛实验，不能安装或修复计算环境；请等待完成或取消实验")
            return installation.start(self.root, self.get_settings())

    def _project(self, project_id):
        value = self.store.one("SELECT * FROM projects WHERE id=?", (project_id,))
        if value is None:
            raise KeyError("项目不存在")
        return value

    def create_project(self, name: str) -> dict:
        name = name.strip()
        if not name or len(name) > 160 or any(ord(c) < 32 for c in name):
            raise ValueError("项目名称须为1—160个可见字符")
        record = {"id": new_id(), "name": name, "created_at": utc_now()}
        self.store.execute("INSERT INTO projects(id,name,created_at) VALUES(?,?,?)", tuple(record.values()))
        return record

    def list_projects(self) -> list[dict]:
        return self.store.rows("SELECT * FROM projects ORDER BY created_at DESC,id")

    def save_structure(self, project_id: str, structure: Structure | dict) -> Structure:
        value = Structure.model_validate(structure)
        payload = json_text(value.model_dump(mode="json"))
        with self._lock, self.store.connect() as db:
            if not db.execute("SELECT id FROM projects WHERE id=?", (project_id,)).fetchone():
                raise KeyError("项目不存在")
            existing = db.execute("SELECT project_id,payload FROM structures WHERE id=?", (value.id,)).fetchone()
            if existing:
                if existing["project_id"] != project_id or existing["payload"] != payload:
                    raise ValueError("结构版本不可改写；修改结构后必须创建新id并记录parent_id")
                return value
            if value.parent_id:
                parent = db.execute("SELECT project_id FROM structures WHERE id=?", (value.parent_id,)).fetchone()
                if not parent or parent["project_id"] != project_id:
                    raise ValueError("父结构必须属于同一项目")
            db.execute("INSERT INTO structures VALUES(?,?,?,?)", (value.id, project_id, payload, value.created_at))
        return value

    def list_structures(self, project_id: str) -> list[Structure]:
        self._project(project_id)
        return [Structure.model_validate_json(r["payload"]) for r in self.store.rows(
            "SELECT payload FROM structures WHERE project_id=? ORDER BY created_at,id", (project_id,))]

    def get_structure(self, structure_id: str) -> Structure:
        row = self.store.one("SELECT payload FROM structures WHERE id=?", (structure_id,))
        if not row:
            raise KeyError("结构版本不存在")
        return Structure.model_validate_json(row["payload"])

    def _structure_for(self, project_id: str, structure_id: str) -> Structure:
        self._project(project_id)
        row = self.store.one("SELECT project_id,payload FROM structures WHERE id=?", (structure_id,))
        if not row or row["project_id"] != project_id:
            raise ValueError("结构不属于当前项目")
        return Structure.model_validate_json(row["payload"])

    def register_asset(self, path: str, kind="potential", name: str = "",
                       license_text: str = "未核实；使用与分发前须核对上游许可", metadata: dict | None = None) -> dict:
        if kind not in {"potential", "pseudopotential", "model"}:
            raise ValueError("不支持的资产类型")
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise ValueError("资产文件不存在")
        if source.stat().st_size > 8 * 1024 ** 3:
            raise ValueError("单项资产不得超过8GiB")
        name = name.strip() or source.name
        if len(name) > 160 or any(ord(c) < 32 for c in name):
            raise ValueError("资产名称必须不超过160个可见字符")
        metadata_text = json_text(metadata or {})
        with self._lock:
            # Hash the copied bytes, not a prior source read; a changing source
            # can never make the catalog describe different stored content.
            with tempfile.NamedTemporaryFile(dir=self.asset_root, prefix=".copy-", delete=False) as tmp:
                temporary = Path(tmp.name)
                digest = hashlib.sha256()
                try:
                    with source.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(chunk)
                            tmp.write(chunk)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                except BaseException:
                    tmp.close()
                    temporary.unlink(missing_ok=True)
                    raise
            checksum = digest.hexdigest()
            existing = self.store.one("SELECT * FROM assets WHERE sha256=? AND kind=? ORDER BY created_at LIMIT 1", (checksum, kind))
            if existing:
                temporary.unlink(missing_ok=True)

                self._verify_asset(existing)
                return self._asset_record(existing)
            destination = self.asset_root / checksum
            try:
                if destination.exists():
                    if sha256_file(destination) != checksum:
                        raise ValueError("资产仓库内容损坏；请先恢复原始文件")
                    temporary.unlink()
                else:
                    os.replace(temporary, destination)
                record = {"id": new_id(), "kind": kind, "name": name, "filename": source.name,
                          "sha256": checksum, "path": str(destination), "size_bytes": destination.stat().st_size,
                          "license_text": str(license_text)[:12000], "created_at": utc_now(), "metadata": metadata_text}
                self.store.execute("INSERT INTO assets(id,kind,name,filename,sha256,path,size_bytes,license_text,created_at,metadata) VALUES(?,?,?,?,?,?,?,?,?,?)", tuple(record.values()))
                return self._asset_record(record)
            finally:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _asset_record(row):
        result = dict(row)
        result["metadata"] = json.loads(result.get("metadata") or "{}")
        return result

    def library_catalog(self):
        from matwork.science.library import catalog
        return catalog()

    def import_library(self, identities):
        from matwork.science.library import verified_item
        if not identities or len(identities) > 256:
            raise ValueError('请选择1～256个内置资料')
        verified = [verified_item(identity) for identity in dict.fromkeys(identities)]
        records = []
        for item, path in verified:
            inspect_model_asset(path, item['kind'], item['element'])
        for item, path in verified:
            record = self.register_asset(str(path), kind=item['kind'], name=item['name'],
                license_text=f"{item['license']} · {item['attribution']}\n{item['license_url']}\n{item['source_url']}",
                metadata={'builtin_library': item})
            records.append({'library_id': item['id'], 'asset': record})
        return records

    def _verify_asset(self, row):
        path = Path(row["path"]).resolve()
        if path.parent != self.asset_root or not path.is_file() or sha256_file(path) != row["sha256"]:
            raise ValueError("资产文件丢失或SHA-256不匹配，计算未提交")

    def list_assets(self, kind: str | None = None) -> list[dict]:
        query = "SELECT * FROM assets" + (" WHERE kind=?" if kind else "") + " ORDER BY created_at DESC,id"
        return [self._asset_record(row) for row in self.store.rows(query, (kind,) if kind else ())]

    def _resolve_asset(self, reference: str, kind: str, directory: str | None = None) -> dict:
        candidate = Path(reference).expanduser()
        if not candidate.is_absolute() and directory:
            candidate = Path(directory).expanduser() / candidate
        if candidate.is_file():
            return self.register_asset(str(candidate), kind=kind)
        rows = self.store.rows("SELECT * FROM assets WHERE kind=? AND (path=? OR filename=? OR id=?)", (kind, reference, reference, reference))
        unique = {r["sha256"]: r for r in rows}
        if len(unique) != 1:
            raise ValueError("缺少可唯一确定的真实资产：" + str(reference))
        row = next(iter(unique.values()))
        self._verify_asset(row)
        return self._asset_record(row)

    def _prepare(self, request: WorkflowRequest):
        structure = self._structure_for(request.project_id, request.structure_id)
        normalized = request.model_copy(deep=True)
        assets, records, errors = {}, [], []
        if request.engine == "qe":
            mapping = {}
            species_elements = {site.species_label or site.symbol: site.symbol for site in structure.sites}
            for symbol, reference in request.qe.pseudopotentials.items():
                try:
                    asset = self._resolve_asset(reference, "pseudopotential", request.qe.pseudo_dir)
                    asset["content_inspection"] = inspect_model_asset(asset["path"], "pseudopotential", expected_element=species_elements.get(symbol, symbol))
                    from matwork.science.library import canonical_functional
                    requested_xc = canonical_functional(request.qe.functional)
                    actual_xc = canonical_functional(asset['content_inspection'].get('functional'))
                    if requested_xc and actual_xc and requested_xc != actual_xc:
                        raise ValueError(f'所选泛函{request.qe.functional}与赝势泛函{actual_xc}不一致，请更换匹配的赝势')
                    expected_valence = 1.0 if symbol == "H" else None
                    passivation = structure.metadata.get("passivation", {})
                    if isinstance(passivation, dict) and passivation.get("label") == symbol:
                        declared = passivation.get("z_valence")
                        if type(declared) not in (int, float):
                            raise ValueError("钝化物种价电子数声明缺失或不是数值")
                        expected_valence = float(declared)
                        if symbol == "H" and expected_valence != 1:
                            raise ValueError("普通H的价电子数应为1，分数价电子钝化须使用单独物种标签")
                    if symbol != "H" and species_elements.get(symbol) == "H" and expected_valence is None:
                        raise ValueError("自定义氢物种缺少结构元数据中的价电子数声明，不能当作普通H提交")
                    if expected_valence is not None:
                        actual_valence = asset["content_inspection"].get("z_valence")
                        if (not math.isfinite(expected_valence) or expected_valence <= 0 or actual_valence is None
                                or not math.isclose(actual_valence, expected_valence, abs_tol=1e-8, rel_tol=0)):
                            raise ValueError(f"物种{symbol}要求Z={expected_valence}，UPF实际价电子数为{actual_valence}，未提交")
                    filename = asset["sha256"][:16] + ".UPF"
                    mapping[symbol] = filename
                    assets["pseudo/" + filename] = asset["path"]
                    records.append(asset)
                except (ValueError, OSError) as exc:
                    errors.append(Check(code="ASSET_UNAVAILABLE", level="error", message=f"{symbol}赝势：{exc}"))
            normalized.qe.pseudopotentials = mapping
            normalized.qe.pseudo_dir = "./pseudo"
            bundle = generate_qe(structure, normalized.qe)
        else:
            try:
                asset = self._resolve_asset(request.md.potential_file, "potential")
                asset["content_inspection"] = inspect_model_asset(asset["path"], "potential", expected_element="Si")
                filename = asset["sha256"][:16] + ".sw"
                normalized.md.potential_file = filename
                assets[filename] = asset["path"]
                records.append(asset)
            except (ValueError, OSError) as exc:
                errors.append(Check(code="ASSET_UNAVAILABLE", level="error", message=str(exc)))
            bundle = generate_lammps(structure, normalized.md)
        bundle.checks.extend(errors)
        model_cautions = dict.fromkeys(caution for asset in records
            for caution in asset.get('content_inspection', {}).get('library_cautions', []))
        bundle.checks.extend(Check(code='ASSET_MODEL_SCOPE', level='warning', message=caution) for caution in model_cautions)
        bundle.metadata["assets"] = [{key: asset[key] for key in ("id", "kind", "sha256", "filename", "license_text", "content_inspection")} for asset in records]
        # The Linux boundary verifies these exact immutable bytes again while
        # importing them into AiiDA, closing the Windows-to-WSL handoff gap.
        digest_by_source = {asset["path"]: asset["sha256"] for asset in records}
        bundle.metadata["asset_targets"] = {target: digest_by_source[source] for target, source in assets.items()}
        return normalized, bundle, assets

    def preview(self, request: WorkflowRequest | dict) -> InputBundle:
        request = WorkflowRequest.model_validate(request)
        with self._lock:
            return self._prepare(request)[1]

    def export_inputs(self, request: WorkflowRequest | dict, directory: str) -> dict:
        """Export a complete, hash-verified engine bundle into an empty folder.

        The manifest is written last; its absence indicates an interrupted
        export. No calculation is submitted and existing files are not replaced.
        """
        request = WorkflowRequest.model_validate(request)
        destination = Path(directory).expanduser().resolve()
        with self._lock:
            normalized, bundle, assets = self._prepare(request)
            if any(c.level == "error" for c in bundle.checks):
                raise ValueError("输入未通过检查，无法导出完整计算包：" + "；".join(c.message for c in bundle.checks if c.level == "error"))
            if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
                raise ValueError("完整输入包须导出到空文件夹，以免混入或覆盖其他计算文件")
            destination.mkdir(parents=True, exist_ok=True)
            files = {}
            # The generator produces safe names; check again at the file I/O
            # boundary so future plugin paths cannot escape the selected folder.
            def target(name):
                result = (destination / name).resolve()
                if not result.is_relative_to(destination) or result == destination or "\\" in name or ":" in name:
                    raise ValueError("输入包包含不安全的文件路径")
                result.parent.mkdir(parents=True, exist_ok=True)
                return result
            for name, content in bundle.files.items():
                data = content.encode("utf-8")
                target(name).write_bytes(data)
                files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data), "kind": "generated_input"}
            for name, source in assets.items():
                asset = next((a for a in self.list_assets() if a["path"] == source), None)
                if asset is None:
                    raise ValueError("计算资产未登记")
                self._verify_asset(asset)
                copied = target(name)
                shutil.copyfile(source, copied)
                if sha256_file(copied) != asset["sha256"]:
                    raise ValueError("资产复制校验失败；本次输入包未完成")
                evidence = next((a.get("content_inspection", {}) for a in bundle.metadata.get("assets", []) if a["sha256"] == asset["sha256"]), {})
                files[name] = {"sha256": asset["sha256"], "size_bytes": copied.stat().st_size,
                               "kind": asset["kind"], "source_name": asset["filename"], "license_text": asset["license_text"],
                               "content_inspection": evidence}
            manifest = {"format": "matwork-input-bundle", "schema_version": "1.0", "engine": request.engine,
                        "request": normalized.model_dump(mode="json"), "checks": [c.model_dump(mode="json") for c in bundle.checks],
                        "files": files, "exported_at": utc_now(), "scientific_convergence_validated": False}
            (destination / "manifest.json").write_text(json_text(manifest) + "\n", encoding="utf-8")
        return {"directory": str(destination), "files": len(files), "manifest": str(destination / "manifest.json")}

    def _event(self, db, run_id, type_, message, payload=None):
        db.execute("INSERT INTO events(run_id,timestamp,type,message,payload) VALUES(?,?,?,?,?)",
                   (run_id, utc_now(), type_, message, json_text(payload or {})))

    def submit(self, request: WorkflowRequest | dict) -> dict:
        request = WorkflowRequest.model_validate(request)
        digest = content_hash(request.model_dump(mode="json"))
        with self._lock:
            if self._is_closing():
                raise ServiceClosingError("后台服务正在停止，未接收新提交；请重新启动服务后再提交")
            if self.installation_status().get("state") == "running":
                raise ValueError("计算环境安装正在进行，未接收新提交；请等待安装结束并检查环境")
            existing = self.store.one("SELECT * FROM runs WHERE submission_id=?", (request.submission_id,))
            if existing:
                if existing["payload_hash"] != digest:
                    # payload_hash covers the original request; request itself
                    # stores the normalized asset references for execution.
                    # Expand old optional defaults only with a verified original.
                    original = json.loads(existing["extra"]).get("original_request")
                    if (not isinstance(original, dict) or content_hash(original) != existing["payload_hash"]
                            or content_hash(WorkflowRequest.model_validate(original).model_dump(mode="json")) != digest):
                        raise ValueError("同一提交编号不能用于不同输入，或原始输入完整性校验失败")
                return self._run_record(existing)
            normalized, bundle, assets = self._prepare(request)
            errors = [c.message for c in bundle.checks if c.level == "error"]
            state = "BLOCKED" if errors else "QUEUED"
            run_id, now = new_id(), utc_now()
            extra = {"assets": assets, "asset_records": bundle.metadata.get("assets", []),
                     "original_request": request.model_dump(mode="json"),
                     "runtime_settings": self.get_settings()}
            with self.store.connect() as db:
                db.execute("INSERT INTO runs(id,project_id,structure_id,submission_id,payload_hash,request,bundle,state,message,extra,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
                    run_id, request.project_id, request.structure_id, request.submission_id, digest,
                    json_text(normalized.model_dump(mode="json")), json_text(bundle.model_dump(mode="json")), state,
                    "；".join(errors) if errors else "等待本机计算准入", json_text(extra), now, now))
                self._event(db, run_id, state, "输入或资产未通过检查，计算未启动" if errors else "输入已持久化，等待准入")
            if not errors:
                self._admit()
            return self.get_run(run_id)

    @staticmethod
    def _run_record(row):
        value = dict(row)
        for field in ("request", "bundle", "extra", "result"):
            value[field] = json.loads(value[field]) if value.get(field) else None
        value["engine"] = value["request"]["engine"]
        value["scientific_status"] = (value.get("result") or {}).get("scientific_status", "not_checked")
        value["read_only"] = bool((value.get("extra") or {}).get("restored_history"))
        for field in ("log", "stdout_tail", "process_state", "exit_status"):
            if field in (value.get("extra") or {}):
                value[field] = value["extra"][field]
        return value

    def list_runs(self, project_id: str | None = None) -> list[dict]:
        if project_id:
            self._project(project_id)
        query = "SELECT * FROM runs" + (" WHERE project_id=?" if project_id else "") + " ORDER BY created_at DESC,id"
        return [self._run_record(row) for row in self.store.rows(query, (project_id,) if project_id else ())]

    def get_run(self, run_id: str) -> dict:
        row = self.store.one("SELECT * FROM runs WHERE id=?", (run_id,))
        if not row:
            raise KeyError("任务不存在")
        return self._run_record(row)

    def monitor(self, run_id: str) -> dict:
        """Read-only telemetry, bounded and independent of execution admission."""
        from matwork.science.telemetry import snapshot
        run = self.get_run(run_id)
        empty = {"run_id": run_id, "state": run["state"], "available": False,
                 "series": {}, "structure": None, "errors": [], "progress_percent": None}
        if run["read_only"] or not run.get("workflow_uuid"):
            return {**empty, "message": "历史记录" if run["read_only"] else "等待任务启动"}
        if not self._monitor_lock.acquire(timeout=.1):
            cached = self._monitor_cache.get(run_id)
            return {**(cached[1] if cached else empty), "stale": True, "message": "正在读取计算输出"}
        try:
            cached = self._monitor_cache.get(run_id)
            if cached and time.monotonic() - cached[0] < 3:
                return {**cached[1], "state": run["state"]}
            try:
                runtime = self.runtime
                if isinstance(runtime, RuntimeBridge):
                    settings = (run.get("extra") or {}).get("runtime_settings")
                    if not settings:
                        raise RuntimeUnavailable("任务缺少原始计算环境记录")
                    runtime = RuntimeBridge(self.root, **settings)
                if not hasattr(runtime, "monitor"):
                    return {**empty, "message": "当前计算环境尚未提供实时读取"}
                raw = runtime.monitor(run["workflow_uuid"])
                if raw.get("workflow_uuid") != run["workflow_uuid"]:
                    raise RuntimeUnavailable("实时输出所属任务不匹配")
                value = snapshot(raw, run, self.get_structure(run["structure_id"]))
                value["stale"] = False
            except (RuntimeUnavailable, OSError, ValueError) as error:
                value = {**(cached[1] if cached else empty), "state": run["state"],
                         "stale": True, "message": "实时连接中断：" + str(error)}
            if len(self._monitor_cache) >= 8 and run_id not in self._monitor_cache:
                del self._monitor_cache[next(iter(self._monitor_cache))]
            self._monitor_cache[run_id] = (time.monotonic(), value)
            return value
        finally:
            self._monitor_lock.release()

    def events(self, run_id: str, after: int = 0) -> list[dict]:
        self.get_run(run_id)
        if after < 0:
            raise ValueError("事件游标不能为负")
        rows = self.store.rows("SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id LIMIT 10000", (run_id, after))
        for row in rows:
            row["payload"] = json.loads(row["payload"])
        return rows

    def _update(self, run_id: str, state: str, message: str, response: dict | None = None):
        if state not in RUNTIME_STATES | TERMINAL:
            raise ValueError("未识别的运行状态")
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if not row:
                raise KeyError("任务不存在")
            extra = json.loads(row["extra"])
            response = response or {}
            extra.update({key: value for key, value in response.items()
                          if key not in {"result", "state", "workflow_uuid", "message", "runtime_settings"}})
            result = json_text(response["result"]) if "result" in response else row["result"]
            workflow_uuid = response.get("workflow_uuid") or row["workflow_uuid"]
            db.execute("UPDATE runs SET state=?,message=?,workflow_uuid=?,result=?,extra=?,updated_at=? WHERE id=?",
                       (state, message, workflow_uuid, result, json_text(extra), utc_now(), run_id))
            if row["state"] != state or row["message"] != message:
                self._event(db, run_id, state, message, {"workflow_uuid": workflow_uuid})

    def _admit(self):
        if self._is_closing():
            return
        if self.installation_status().get("state") == "running":
            return
        placeholders = ",".join("?" for _ in ACTIVE)
        if self.store.one(f"SELECT id FROM runs WHERE state IN ({placeholders}) LIMIT 1", tuple(ACTIVE)):
            return
        row = self.store.one("SELECT * FROM runs WHERE state='QUEUED' ORDER BY created_at,id LIMIT 1")
        if not row:
            return
        run = self._run_record(row)
        settings = self.get_settings()
        if run["extra"].get("runtime_settings") != settings:
            self._update(run["id"], "BLOCKED", "排队任务的计算环境快照缺失或与当前配置不一致，未提交；请核对环境后创建新提交")
            return
        try:
            for record in run["extra"].get("asset_records", []):
                asset = self.store.one("SELECT * FROM assets WHERE id=?", (record["id"],))
                if not asset:
                    raise ValueError("登记资产记录不存在")
                self._verify_asset(asset)
        except (ValueError, OSError) as exc:
            self._update(run["id"], "BLOCKED", str(exc))
            return
        # Persist before crossing the execution boundary. Any interruption here
        # must reconcile by submission_id; it cannot blindly issue submit again.
        self._update(run["id"], "SUBMITTING", "正在向AiiDA提交，提交编号已保存")
        try:
            # A separate facade may have saved settings while this runtime
            # object was idle. Use the catalog's verified snapshot, never an
            # old in-memory profile or an automatic switch to a foreign one.
            if hasattr(self.runtime, "configure"):
                self.runtime.configure(settings)
            response = self.runtime.submit(WorkflowRequest.model_validate(run["request"]), InputBundle.model_validate(run["bundle"]), run["extra"].get("assets", {}))
            self._accept_status(run["id"], response)
        except SubmissionUnknownError as exc:
            self._update(run["id"], "UNKNOWN", str(exc))
        except RuntimeUnavailable as exc:
            self._update(run["id"], "BLOCKED", str(exc))
        except Exception as exc:
            self._update(run["id"], "UNKNOWN", f"提交结果待核对：{type(exc).__name__}；不会自动重提")

    def _accept_status(self, run_id, response):
        state = response.get("state", "UNKNOWN")
        if state not in RUNTIME_STATES:
            state = "UNKNOWN"
        if state in {"SUBMITTED", "RUNNING", "PARSING", "VALIDATING", "SUCCEEDED", "FAILED", "CANCELLED"} and not response.get("workflow_uuid") and not self.get_run(run_id).get("workflow_uuid"):
            state = "UNKNOWN"
        self._update(run_id, state, response.get("message") or {"RUNNING": "AiiDA计算运行中", "QUEUED": "AiiDA已有活动重任务，等待准入", "UNKNOWN": "执行状态待核对，暂停新增重任务"}.get(state, "AiiDA状态已更新"), response)

    def tick(self) -> bool:
        """Bounded background reconciliation, independent from an open GUI."""
        try:
            with self._lock.acquire(timeout=0):
                self.research.enforce_limits()
                for run in self.list_runs():
                    if run["state"] not in ACTIVE:
                        continue
                    try:
                        if hasattr(self.runtime, "configure"):
                            self.runtime.configure(self.get_settings())
                        if run["state"] in {"UNKNOWN", "SUBMITTING"} and not run.get("workflow_uuid"):
                            response = self.runtime.reconcile(run["submission_id"])
                            if response.get("found") is False:
                                if (response.get("safe_not_submitted") is True and response.get("submission_revoked") is True
                                        and response.get("submission_id", run["submission_id"]) == run["submission_id"]):
                                    self._update(run["id"], "BLOCKED", "已核实未提交，旧编号撤销，可创建新提交；不会自动重提", response)
                                else:
                                    self._update(run["id"], "UNKNOWN", "未找到提交记录；需核实服务与profile后再处理，不自动重复提交")
                                continue
                        else:
                            response = self.runtime.poll(run["workflow_uuid"])
                        if run["extra"].get("cancel_requested") and response.get("workflow_uuid") and response.get("state") not in TERMINAL:
                            response = self.runtime.cancel(response["workflow_uuid"])
                        self._accept_status(run["id"], response)
                    except (RuntimeUnavailable, SubmissionUnknownError) as exc:
                        self._update(run["id"], "UNKNOWN", "运行状态暂不可核对：" + str(exc))
                    except Exception as exc:
                        self._update(run["id"], "UNKNOWN", f"状态响应无效：{type(exc).__name__}；保留准入锁定")
                self.studies.tick()
                self.research.tick()
                self._admit()
            return True
        except Timeout:
            return False

    def create_study(self, request: StudyRequest | dict) -> dict:
        return self.studies.create(request)

    def preview_research(self, request):
        return self.research.preview(request)

    def create_research(self, plan):
        return self.research.create(plan)

    def list_research(self, project_id=None):
        return self.research.list(project_id)

    def get_research(self, identity):
        return self.research.get(identity)

    def cancel_research(self, identity):
        return self.research.cancel(identity)

    def research_evidence(self, identity):
        return self.research.evidence(identity)

    def retry_research_report(self, identity):
        return self.research.retry_report(identity)

    def list_studies(self, project_id: str | None = None) -> list[dict]:
        return self.studies.list(project_id)

    def get_study(self, study_id: str) -> dict:
        return self.studies.get(study_id)

    def cancel_study(self, study_id: str) -> dict:
        return self.studies.cancel(study_id)

    def export_study(self, study_id: str, path: str) -> dict:
        return self.studies.export(study_id, path)

    def cancel(self, run_id: str) -> dict:
        with self._lock:
            run = self.get_run(run_id)
            if run["state"] in TERMINAL:
                return run
            if run["state"] == "QUEUED":
                self._update(run_id, "CANCELLED", "已取消尚未提交的排队任务")
                return self.get_run(run_id)
            with self.store.connect() as db:
                extra = run["extra"]
                extra["cancel_requested"] = True
                db.execute("UPDATE runs SET extra=? WHERE id=?", (json_text(extra), run_id))
                self._event(db, run_id, "CANCEL_REQUESTED", "已记录取消请求；以AiiDA确认结果为准")
            if not run.get("workflow_uuid"):
                self._update(run_id, "UNKNOWN", "取消请求已记录；须先核对含糊提交的真实过程")
            else:
                self._update(run_id, "CANCELLING", "已请求取消AiiDA工作流")
                try:
                    if hasattr(self.runtime, "configure"):
                        self.runtime.configure(self.get_settings())
                    self._accept_status(run_id, self.runtime.cancel(run["workflow_uuid"]))
                except Exception as exc:
                    self._update(run_id, "UNKNOWN", "取消结果待核对：" + str(exc))
            return self.get_run(run_id)

    def import_result(self, project_id: str, structure_id: str, engine: str, path: str) -> dict:
        self._structure_for(project_id, structure_id)
        if engine not in {"qe", "lammps"}:
            raise ValueError("不支持的输出引擎")
        source = Path(path).expanduser().resolve()
        if not source.is_file() or source.stat().st_size > 64 * 1024 ** 2:
            raise ValueError("输出文件不存在或超过64MiB导入上限")
        data = source.read_bytes()
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("gb18030", errors="replace")
        result = (parse_qe if engine == "qe" else parse_lammps)(text).model_dump(mode="json")
        checksum = hashlib.sha256(data).hexdigest()
        output_root = self.root / "imported_outputs"
        output_root.mkdir(exist_ok=True)
        destination = output_root / checksum
        with self._lock:
            if destination.exists() and sha256_file(destination) != checksum:
                raise ValueError("导入输出仓库文件损坏")
            if not destination.exists():
                destination.write_bytes(data)
            request = WorkflowRequest(project_id=project_id, structure_id=structure_id, engine=engine)
            run_id, now = new_id(), utc_now()
            extra = {"imported": True, "source_name": source.name, "source_sha256": checksum,
                     "source_artifact": str(destination), "log": text[-200000:],
                     "linkage_status": "user_declared_not_verified", "message": "导入文件与结构的关联由用户声明，未独立校验"}
            result["metadata"]["source_sha256"] = checksum
            result["metadata"]["structure_linkage"] = "user_declared_not_verified"
            with self.store.connect() as db:
                db.execute("INSERT INTO runs(id,project_id,structure_id,submission_id,payload_hash,request,bundle,state,message,result,extra,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (run_id, project_id, structure_id, request.submission_id, content_hash(request.model_dump(mode="json")), json_text(request.model_dump(mode="json")), json_text({"engine": engine, "files": {}, "checks": [], "metadata": {"imported": True}}), "IMPORTED", "真实输出已导入；结构关联由用户声明", json_text(result), json_text(extra), now, now))
                self._event(db, run_id, "IMPORTED", "已保存原始输出及哈希，未启动任何计算", {"sha256": checksum})
        return self.get_run(run_id)

    def get_settings(self) -> dict:
        return {**DEFAULT_SETTINGS, **{row["key"]: json.loads(row["value"]) for row in self.store.rows("SELECT * FROM settings")}}

    def set_settings(self, settings: dict) -> dict:
        if set(settings) - set(DEFAULT_SETTINGS):
            raise ValueError("包含未支持的设置项")
        for key, value in settings.items():
            if not isinstance(value, str) or not value or len(value) > 300 or any(ord(c) < 32 for c in value):
                raise ValueError("设置项必须是非空且有限长度的文本")
            if key == "profile" and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
                raise ValueError("profile仅允许字母、数字、下划线与连字符")
            if key == "linux_user" and not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", value):
                raise ValueError("Linux执行用户名无效")
            if key == "linux_python" and not value.startswith("/"):
                raise ValueError("Linux Python必须使用绝对路径")
        with self._lock:
            current = self.get_settings()
            changes = {key: value for key, value in settings.items() if current[key] != value}
            if not changes:
                return current
            if self._is_closing():
                raise ServiceClosingError("后台服务正在停止，不能切换计算环境；请重新启动服务后再修改")
            if self.installation_status().get("state") == "running":
                raise ValueError("计算环境安装正在进行，不能切换计算环境；请等待安装结束并检查环境")
            if self.studies.active_ids() or self.research.active_ids():
                raise ValueError("存在活动收敛实验，不能切换计算环境；请等待完成或取消实验")
            states = sorted(ACTIVE | {"QUEUED"})
            placeholders = ",".join("?" for _ in states)
            if self.store.one(f"SELECT id FROM runs WHERE state IN ({placeholders}) LIMIT 1", states):
                raise ValueError("存在活动任务，不能切换计算环境；请先处理待核对、排队或运行中的任务")
            with self.store.connect() as db:
                for key, value in changes.items():
                    db.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json_text(value)))
            if hasattr(self.runtime, "configure"):
                self.runtime.configure(self.get_settings())
        return self.get_settings()

    def health(self) -> dict:
        runtime = self.runtime.health()
        memory = psutil.virtual_memory()
        disk = shutil.disk_usage(self.root)
        return {"version": __version__, "platform": platform.platform(), "python": sys.version.split()[0],
                "data_dir": str(self.root), "ready": bool(runtime.get("ready")), "backend": "aiida",
                "engines": runtime.get("engines", {}), "runtime": runtime, "settings": self.get_settings(),
                "resources": {"logical_cpus": psutil.cpu_count(), "memory_total_gb": round(memory.total / 1024 ** 3, 2),
                              "memory_available_gb": round(memory.available / 1024 ** 3, 2), "disk_free_gb": round(disk.free / 1024 ** 3, 2),
                              "max_active_heavy_workflows": 1, "cpu_budget": 12, "memory_budget_gb": 28}}

    def export_project(self, project_id: str, path: str) -> dict:
        project = self._project(project_id)
        destination = Path(path).expanduser().resolve()
        if destination.suffix.lower() != ".zip":
            raise ValueError("项目包必须使用.zip扩展名")
        if destination == self.store.path or destination.is_relative_to(self.asset_root) or destination.is_relative_to(self.root / "imported_outputs"):
            raise ValueError("不能覆盖科研数据仓库中的原始文件")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            structures = self.list_structures(project_id)
            runs = self.list_runs(project_id)
            entries = {"project.json": (json_text(project) + "\n").encode(),
                       "structures.json": (json_text([s.model_dump(mode="json") for s in structures]) + "\n").encode(),
                       "runs.json": (json_text(runs) + "\n").encode()}
            studies = self.list_studies(project_id)
            if studies:
                entries["studies.json"] = (json_text(studies) + "\n").encode()
            research = self.list_research(project_id)
            if research:
                entries["research.json"] = (json_text(research) + "\n").encode()
            files = {}
            for run in runs:
                entries[f"events/{run['id']}.json"] = (json_text(self.events(run["id"])) + "\n").encode()
                for record in run["extra"].get("asset_records", []):
                    asset = self.store.one("SELECT * FROM assets WHERE id=?", (record["id"],))
                    if not asset:
                        raise ValueError("项目引用的资产记录不存在")
                    self._verify_asset(asset)
                    files[f"assets/{asset['sha256']}"] = Path(asset["path"])
                if run["extra"].get("source_artifact"):
                    artifact = Path(run["extra"]["source_artifact"])
                    if not artifact.is_file() or sha256_file(artifact) != run["extra"]["source_sha256"]:
                        raise ValueError("项目引用的原始输出已损坏")
                    files[f"outputs/{run['extra']['source_sha256']}"] = artifact
            manifest = {"format": "matwork-project", "schema_version": "1.0", "application_version": __version__,
                        "project_id": project_id, "exported_at": utc_now(), "contains_full_aiida_repository": False,
                        "scope": "product metadata, immutable inputs, available parsed results, events and referenced local assets; full AiiDA archive requires separate export",
                        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)} for name, data in entries.items()}}
            manifest["files"].update({name: {"sha256": sha256_file(source), "size_bytes": source.stat().st_size} for name, source in files.items()})
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".matwork-export-", suffix=".zip", delete=False) as tmp:
                temporary = Path(tmp.name)
            try:
                with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
                    for name, data in entries.items():
                        archive.writestr(name, data)
                    for name, source in files.items():
                        archive.write(source, name)
                    archive.writestr("manifest.json", json_text(manifest) + "\n")
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        return {"path": str(destination), "sha256": sha256_file(destination), "files": len(manifest["files"])}

    def restore_project(self, path: str) -> dict:
        """Validate a product archive completely, then restore isolated history.

        This is not an AiiDA repository import. Restored run UUIDs are historical
        references only; no restored run is admitted, polled or automatically
        resumed. The verified source snapshot remains in the local audit folder.
        """
        source = Path(path).expanduser().resolve()
        if not source.is_file() or source.stat().st_size > RESTORE_MAX_TOTAL:
            raise ValueError("项目ZIP不存在或超过2GiB上限")
        restoration_id, project_id, now = new_id(), new_id(), utc_now()
        warnings = ["项目ZIP不包含完整AiiDA仓库；恢复的运行仅作为只读历史，不能据此自动续算。",
                    "资产哈希验证确认字节一致；再次计算前仍须检查模型适用范围和科学收敛。"]
        with tempfile.TemporaryDirectory(prefix=".restore-", dir=self.root) as temporary:
            staging = Path(temporary)
            snapshot = staging / "source.zip"
            with source.open("rb") as incoming, snapshot.open("wb") as outgoing:
                copied = 0
                for chunk in iter(lambda: incoming.read(1024 * 1024), b""):
                    copied += len(chunk)
                    if copied > RESTORE_MAX_TOTAL:
                        raise ValueError("项目ZIP超过2GiB上限")
                    outgoing.write(chunk)
            archive_sha = sha256_file(snapshot)
            contents = staging / "contents"
            contents.mkdir()
            try:
                with zipfile.ZipFile(snapshot) as archive:
                    infos = archive.infolist()
                    if not infos or len(infos) > RESTORE_MAX_ENTRIES:
                        raise ValueError("项目ZIP条目数量必须为1—10000")
                    names, folded, total = {}, set(), 0
                    for info in infos:
                        name = info.filename
                        mode = stat.S_IFMT(info.external_attr >> 16)
                        if (not _safe_archive_name(name) or info.orig_filename != name or info.is_dir() or mode not in {0, stat.S_IFREG}
                                or info.flag_bits & 1 or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}):
                            raise ValueError("项目ZIP包含不安全路径、链接、加密或不支持的文件条目")
                        if name.casefold() in folded:
                            raise ValueError("项目ZIP包含重复或大小写冲突的条目")
                        folded.add(name.casefold())
                        names[name] = info
                        if info.file_size < 0 or info.file_size > RESTORE_MAX_FILE:
                            raise ValueError("项目ZIP单文件超过256MiB上限")
                        total += info.file_size
                        if total > RESTORE_MAX_TOTAL:
                            raise ValueError("项目ZIP解压总量超过2GiB上限")
                        if info.file_size > 1024 ** 2 and info.file_size > max(info.compress_size, 1) * RESTORE_MAX_RATIO:
                            raise ValueError("项目ZIP压缩比异常，拒绝可能的压缩炸弹")
                    if "manifest.json" not in names or names["manifest.json"].file_size > 8 * 1024 ** 2:
                        raise ValueError("缺少有效项目manifest")
                    if shutil.disk_usage(self.root).free < copied + total * 2 + 16 * 1024 ** 2:
                        raise ValueError("可用磁盘空间不足以安全校验和恢复此项目")
                    # Each file is written to a newly-created quarantine file,
                    # never ZipFile.extract/extractall or an incoming path root.
                    for name, info in names.items():
                        target = contents.joinpath(*PurePosixPath(name).parts)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        size = 0
                        with archive.open(info) as incoming, target.open("xb") as outgoing:
                            for chunk in iter(lambda: incoming.read(1024 * 1024), b""):
                                size += len(chunk)
                                if size > info.file_size or size > RESTORE_MAX_FILE:
                                    raise ValueError("ZIP实际解压长度超出声明")
                                outgoing.write(chunk)
                        if size != info.file_size:
                            raise ValueError("ZIP文件不完整")
            except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error, EOFError) as exc:
                raise ValueError("项目ZIP损坏或无法安全读取") from exc

            manifest = _restore_json(contents / "manifest.json")
            if (not isinstance(manifest, dict) or manifest.get("format") != "matwork-project"
                    or manifest.get("schema_version") != "1.0" or manifest.get("contains_full_aiida_repository") is not False
                    or not isinstance(manifest.get("files"), dict)):
                raise ValueError("项目包格式或schema版本不兼容；需要matwork-project 1.0")
            declared = manifest["files"]
            if set(declared) != set(names) - {"manifest.json"}:
                raise ValueError("项目manifest与实际ZIP条目不完全一致")
            for name, evidence in declared.items():
                if (not isinstance(evidence, dict) or not isinstance(evidence.get("sha256"), str)
                        or not re.fullmatch(r"[a-f0-9]{64}", evidence["sha256"])
                        or type(evidence.get("size_bytes")) is not int or evidence["size_bytes"] != names[name].file_size
                        or sha256_file(contents / name) != evidence["sha256"]):
                    raise ValueError("项目manifest中的文件长度或SHA-256不匹配：" + name)
                if (name not in {"project.json", "structures.json", "runs.json", "studies.json", "research.json"}
                        and not re.fullmatch(r"(?:assets|outputs)/[a-f0-9]{64}", name)
                        and not re.fullmatch(r"events/[A-Za-z0-9_-]{1,128}\.json", name)):
                    raise ValueError("项目包包含schema未定义的附件")
                if name.startswith(("assets/", "outputs/")) and PurePosixPath(name).name != evidence["sha256"]:
                    raise ValueError("内容寻址附件名称与哈希不一致")
            if not {"project.json", "structures.json", "runs.json"} <= set(declared):
                raise ValueError("项目包缺少项目、结构或运行目录")
            project = _restore_json(contents / "project.json")
            raw_structures = _restore_json(contents / "structures.json")
            raw_runs = _restore_json(contents / "runs.json")
            if (not isinstance(project, dict) or not isinstance(project.get("id"), str)
                    or project["id"] != manifest.get("project_id") or not isinstance(project.get("name"), str)
                    or not project["name"].strip() or len(project["name"]) > 160
                    or any(ord(c) < 32 for c in project["name"])):
                raise ValueError("项目元数据无效")
            if not isinstance(raw_structures, list) or len(raw_structures) > 10000 or not isinstance(raw_runs, list) or len(raw_runs) > 10000:
                raise ValueError("结构或历史运行目录超出支持范围")
            structures = [Structure.model_validate(value) for value in raw_structures]
            by_id = {value.id: value for value in structures}
            if len(by_id) != len(structures):
                raise ValueError("项目结构版本id重复")
            validated = set()
            for structure in structures:
                visited, current = set(), structure
                while current.id not in validated:
                    if current.id in visited or current.parent_id not in by_id:
                        if current.parent_id is not None:
                            raise ValueError("结构版本链存在循环或缺失父版本")
                    visited.add(current.id)
                    if current.parent_id is None:
                        break
                    current = by_id[current.parent_id]
                validated.update(visited)
            structure_map = {old: new_id() for old in by_id}
            renamed = []
            for structure in structures:
                value = structure.model_copy(deep=True)
                value.id = structure_map[structure.id]
                value.parent_id = structure_map.get(structure.parent_id)
                value.metadata = {**value.metadata, "restoration": {"source_structure_id": structure.id, "archive_sha256": archive_sha}}
                renamed.append(value)

            histories, asset_descriptions, old_run_ids, event_count = [], {}, set(), 0
            for run in raw_runs:
                if (not isinstance(run, dict) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(run.get("id", "")))
                        or run["id"] in old_run_ids or run.get("project_id") != project["id"] or run.get("structure_id") not in structure_map):
                    raise ValueError("历史运行的标识或项目/结构关联无效")
                old_run_ids.add(run["id"])
                request = WorkflowRequest.model_validate(run.get("request"))
                bundle = InputBundle.model_validate(run.get("bundle"))
                if (request.project_id != project["id"] or request.structure_id != run["structure_id"] or request.engine != bundle.engine):
                    raise ValueError("历史运行输入与其关联不一致")
                if any(not _safe_archive_name(name) for name in bundle.files):
                    raise ValueError("历史输入文件包含不安全路径")
                result = ParsedResult.model_validate(run["result"]).model_dump(mode="json") if run.get("result") is not None else None
                if result is not None and result["engine"] != request.engine:
                    raise ValueError("历史结果的引擎与运行输入不一致")
                extra = run.get("extra") or {}
                if not isinstance(extra, dict) or not isinstance(extra.get("asset_records", []), list):
                    raise ValueError("历史运行元数据无效")
                assets = []
                for descriptor in extra.get("asset_records", []):
                    if (not isinstance(descriptor, dict) or descriptor.get("kind") not in {"potential", "pseudopotential", "model"}
                            or not isinstance(descriptor.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", descriptor["sha256"])
                            or "assets/" + descriptor["sha256"] not in declared):
                        raise ValueError("历史运行引用的资产不完整")
                    filename = descriptor.get("filename", "")
                    if (not isinstance(filename, str) or not filename or len(filename) > 160
                            or "/" in filename or "\\" in filename or any(ord(c) < 32 for c in filename)):
                        raise ValueError("资产名称无效")
                    license_text = descriptor.get("license_text", "未核实；恢复保留源资产字节")
                    if not isinstance(license_text, str) or len(license_text) > 12000:
                        raise ValueError("资产许可字段无效")
                    key = descriptor["kind"], descriptor["sha256"]
                    asset_descriptions.setdefault(key, {**descriptor, "license_text": license_text})
                    assets.append(key)
                output_sha = extra.get("source_sha256")
                if output_sha is not None and (not isinstance(output_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", output_sha) or "outputs/" + output_sha not in declared):
                    raise ValueError("历史输出引用缺失或无效")
                event_name = f"events/{run['id']}.json"
                events = _restore_json(contents / event_name) if event_name in declared else []
                if not isinstance(events, list) or any(not isinstance(event, dict) or event.get("run_id") != run["id"] for event in events):
                    raise ValueError("历史事件关联无效")
                event_count += len(events)
                if event_count > 100000:
                    raise ValueError("恢复历史事件超过100000条上限")
                histories.append({"source": run, "request": request, "bundle": bundle, "result": result,
                                  "assets": assets, "output_sha": output_sha, "events": events})
            if any(name.startswith("events/") and PurePosixPath(name).stem not in old_run_ids for name in declared):
                raise ValueError("项目包含无法关联到历史运行的事件")
            raw_studies = _restore_json(contents / "studies.json") if "studies.json" in declared else []
            if not isinstance(raw_studies, list) or len(raw_studies) > 1000:
                raise ValueError("历史收敛实验目录超出支持范围")
            studies = [StudyRecord.model_validate(value) for value in raw_studies]
            if len({value.id for value in studies}) != len(studies):
                raise ValueError("历史实验ID重复")
            for study in studies:
                if (study.project_id != project["id"] or study.structure_id not in structure_map
                        or study.request.workflow.project_id != project["id"]
                        or study.request.workflow.structure_id != study.structure_id
                        or any(p.run_id is not None and p.run_id not in old_run_ids for p in study.points)):
                    raise ValueError("历史收敛实验与项目、结构或实际任务关联不一致")
            research = _restore_json(contents / "research.json") if "research.json" in declared else []
            if not isinstance(research, list) or len(research) > 1000:
                raise ValueError("历史研究流程目录超出支持范围")
            seen_research = set()
            study_ids = {s.id for s in studies}
            for value in research:
                if not isinstance(value, dict) or value.get("id") in seen_research:
                    raise ValueError("历史研究流程记录无效或重复")
                plan = ResearchPlan.model_validate(value.get("plan"))
                if (plan.id != value.get("id") or plan.plan_hash != plan.digest()
                        or value.get("project_id") != project["id"] or plan.request.project_id != project["id"]
                        or plan.structure.id not in structure_map or not isinstance(value.get("children"), list)):
                    raise ValueError("历史研究计划与项目或结构关联不一致")
                seen_research.add(value["id"])
                for child in value["children"]:
                    if (not isinstance(child, dict) or child.get("kind") not in {"study", "run"}
                            or child.get("stage") not in plan.stages
                            or child["kind"] == "study" and child.get("id") not in study_ids
                            or child["kind"] == "run" and child.get("run_id") is not None and child["run_id"] not in old_run_ids):
                        raise ValueError("历史研究流程与实际计算任务关联不一致")
            if {name for name in declared if name.startswith("assets/")} != {"assets/" + key[1] for key in asset_descriptions}:
                raise ValueError("项目资产附件缺少可审计的类型和许可记录")

            # Nothing has entered the user catalog before all semantic/hash
            # checks above. Files are staged under a generated root only.
            audit_root = self.root / "restored_projects"
            audit_root.mkdir(exist_ok=True)
            if audit_root.is_symlink() or audit_root.resolve().parent != self.root:
                raise ValueError("恢复审计目录不安全")
            audit_path = audit_root / restoration_id
            installed_files, asset_records = [], {}
            run_map = {history["source"]["id"]: new_id() for history in histories}
            study_map = {study.id: new_id() for study in studies}
            project_name = project["name"][:156] + "（恢复）"
            with self._lock:
                if self._is_closing():
                    raise ServiceClosingError("后台服务正在停止，未开始项目恢复")
                try:
                    for key, description in asset_descriptions.items():
                        existing = self.store.one("SELECT * FROM assets WHERE kind=? AND sha256=? ORDER BY created_at LIMIT 1", key)
                        if existing:
                            self._verify_asset(existing)
                            asset_records[key] = self._asset_record(existing)
                        else:
                            stored = self.asset_root / key[1]
                            if stored.exists():
                                if sha256_file(stored) != key[1]:
                                    raise ValueError("本地资产仓库相同哈希的字节已损坏")
                            else:
                                shutil.copyfile(contents / "assets" / key[1], stored)
                                installed_files.append(stored)
                                if sha256_file(stored) != key[1]:
                                    raise ValueError("恢复资产复制后的SHA-256校验失败")
                            asset_records[key] = {"id": new_id(), "kind": key[0], "name": description["filename"],
                                "filename": description["filename"], "sha256": key[1], "path": str(stored), "size_bytes": stored.stat().st_size,
                                "license_text": description["license_text"], "created_at": now,
                                "metadata": {"restored_from_archive": archive_sha, "source_asset_record": description}}
                    receipt = {"format": "matwork-restoration-receipt", "schema_version": "1.0", "restored_at": now,
                               "archive_sha256": archive_sha, "source_project_id": project["id"], "project_id": project_id,
                               "structure_id_map": structure_map, "run_id_map": run_map, "warnings": warnings, "restored_run_execution_enabled": False}
                    (staging / "receipt.json").write_text(json_text(receipt) + "\n", encoding="utf-8")
                    _publish_restore_directory(staging, audit_path)
                    with self.store.connect() as db:
                        db.execute("INSERT INTO projects(id,name,created_at) VALUES(?,?,?)", (project_id, project_name, now))
                        for structure in renamed:
                            db.execute("INSERT INTO structures VALUES(?,?,?,?)", (structure.id, project_id, json_text(structure.model_dump(mode="json")), structure.created_at))
                        for record in asset_records.values():
                            if not db.execute("SELECT id FROM assets WHERE id=?", (record["id"],)).fetchone():
                                db.execute("INSERT INTO assets(id,kind,name,filename,sha256,path,size_bytes,license_text,created_at,metadata) VALUES(?,?,?,?,?,?,?,?,?,?)", tuple(record[key] if key != "metadata" else json_text(record[key]) for key in ("id", "kind", "name", "filename", "sha256", "path", "size_bytes", "license_text", "created_at", "metadata")))
                        for history in histories:
                            old, request, bundle = history["source"], history["request"].model_copy(deep=True), history["bundle"].model_copy(deep=True)
                            run_id = run_map[old["id"]]
                            request.project_id, request.structure_id, request.submission_id = project_id, structure_map[old["structure_id"]], new_id()
                            bundle.metadata["structure_id"] = request.structure_id
                            descriptors = [{**asset_descriptions[key], "id": asset_records[key]["id"], "license_text": asset_descriptions[key]["license_text"]} for key in history["assets"]]
                            bundle.metadata["assets"] = descriptors
                            extra = {"restored_history": True, "read_only": True, "original_state": old.get("state"),
                                     "original_workflow_uuid": old.get("workflow_uuid") or (old.get("extra") or {}).get("original_workflow_uuid"), "original_run_id": old["id"],
                                     "original_submission_id": old.get("submission_id"), "source_archive_sha256": archive_sha,
                                     "restoration_id": restoration_id, "audit_path": str(audit_path), "asset_records": descriptors,
                                     "log": str(old.get("log") or (old.get("extra") or {}).get("log") or "")[-200000:]}
                            if history["output_sha"]:
                                extra.update({"source_sha256": history["output_sha"], "source_artifact": str(audit_path / "contents" / "outputs" / history["output_sha"])})
                            result = history["result"]
                            if result is not None:
                                result["metadata"] = {**result["metadata"], "restored_history": True, "source_archive_sha256": archive_sha,
                                                      "restoration_validation_scope": "archive_integrity_only", "scientific_values_recomputed": False}
                            db.execute("INSERT INTO runs(id,project_id,structure_id,submission_id,payload_hash,request,bundle,state,workflow_uuid,message,result,extra,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                                run_id, project_id, request.structure_id, request.submission_id, content_hash(request.model_dump(mode="json")),
                                json_text(request.model_dump(mode="json")), json_text(bundle.model_dump(mode="json")), "IMPORTED", None,
                                "已恢复为只读历史；原AiiDA标识仅供溯源，未提交或自动续算", json_text(result) if result is not None else None,
                                json_text(extra), str(old.get("created_at") or now), now))
                            for event in history["events"]:
                                self._event(db, run_id, "RESTORED_HISTORY", "原项目历史事件", {"original_event": event})
                            self._event(db, run_id, "RESTORED_IMPORTED", "项目包已核验并恢复为只读历史，未执行计算", {"archive_sha256": archive_sha})
                        for source_study in studies:
                            restored = source_study.model_copy(deep=True)
                            restored.id = study_map[source_study.id]
                            restored.project_id, restored.structure_id = project_id, structure_map[source_study.structure_id]
                            restored.state, restored.read_only = "RESTORED", True
                            restored.message = "已恢复为只读实验历史；阈值结果未重新计算，不会自动续算"
                            restored.provenance = f"只读恢复；原实验{source_study.id}；源包SHA256={archive_sha}"
                            restored.request = restored.request.model_copy(update={"study_id": restored.id}, deep=True)
                            for workflow in (restored.request.workflow, restored.effective_workflow):
                                workflow.project_id, workflow.structure_id = restored.project_id, restored.structure_id
                            for point in restored.points:
                                point.run_id = run_map.get(point.run_id)
                                if point.convergence_point:
                                    point.convergence_point = point.convergence_point.model_copy(update={
                                        "structure_id": restored.structure_id, "job_id": point.run_id or point.convergence_point.job_id})
                            restored.request_hash = content_hash(restored.request.model_dump(mode="json"))
                            restored.updated_at = now
                            db.execute("INSERT INTO service_control(key,value) VALUES(?,?)",
                                       ("study:" + restored.id, restored.model_dump_json()))
                        renamed_by_id = {s.id: s for s in renamed}
                        for source_research in research:
                            restored = json.loads(json_text(source_research))
                            restored["id"], restored["project_id"] = new_id(), project_id
                            restored.update(state="RESTORED", read_only=True, output_directory=None, report_error=None,
                                message="恢复为只读研究历史；未重新计算，不会自动续算", updated_at=now,
                                original_research_id=source_research["id"], source_archive_sha256=archive_sha)
                            plan = ResearchPlan.model_validate(restored["plan"])
                            plan.id, plan.request.project_id = restored["id"], project_id
                            plan.structure = renamed_by_id[structure_map[plan.structure.id]]
                            if plan.request.structure_id:
                                plan.request.structure_id = structure_map[plan.request.structure_id]
                            plan.plan_hash = plan.digest()
                            restored["plan"] = plan.model_dump(mode="json")
                            restored["workflow"]["project_id"] = project_id
                            restored["workflow"]["structure_id"] = plan.structure.id
                            for child in restored["children"]:
                                if child["kind"] == "study":
                                    child["id"] = study_map[child["id"]]
                                if child.get("run_id"):
                                    child["run_id"] = run_map[child["run_id"]]
                                child["state"] = "RESTORED"
                            db.execute("INSERT INTO service_control(key,value) VALUES(?,?)",
                                       ("research:" + restored["id"], json_text(restored)))
                except BaseException:
                    for installed in installed_files:
                        if installed.parent == self.asset_root:
                            installed.unlink(missing_ok=True)
                    if audit_path.is_dir() and audit_path.resolve().parent == audit_root.resolve():
                        shutil.rmtree(audit_path)
                    raise
        return {"id": project_id, "project_id": project_id, "name": project_name, "structures": len(renamed),
                "historical_runs": len(histories), "assets": len(asset_records), "warnings": warnings, "audit_path": str(audit_path)}
