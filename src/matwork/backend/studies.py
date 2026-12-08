"""Persistent sequential SCF convergence studies using Service/AiiDA only.

The control ledger schedules existing immutable WorkflowRequests. It is not an
engine executor. Point submission IDs survive process death; UNKNOWN never
triggers another point or an unverified retry. Restored studies are history.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from matwork.backend.runtime import content_hash
from matwork.models import WorkflowRequest, new_id, utc_now
from matwork.science.convergence import (
    ConvergenceAssessment,
    ConvergencePoint,
    PointValue,
    Variable,
    assess_convergence,
    convergence_fingerprint,
    settings_for_point,
    validate_values,
)

ACTIVE_STUDIES = {"RUNNING"}
StudyState = Literal["RUNNING", "SUCCEEDED", "EXHAUSTED", "FAILED", "CANCELLED", "NEEDS_ATTENTION", "RESTORED"]


class StudyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)
    study_id: str = Field(default_factory=new_id, pattern=r"^[A-Za-z0-9_-]{8,80}$")
    title: str = Field(default="SCF能量收敛扫描", min_length=1, max_length=160)
    workflow: WorkflowRequest
    variable: Variable = "ecutwfc_ry"
    values: list[PointValue] = Field(min_length=3, max_length=8)
    energy_tolerance_ev_atom: float = Field(default=.001, gt=0, le=1)

    @model_validator(mode="after")
    def valid_study(self):
        if self.workflow.engine != "qe" or self.workflow.qe.calculation != "scf":
            raise ValueError("收敛扫描仅支持固定结构QE SCF，不会暗中把弛豫/MD改成SCF")
        validate_values(self.values, self.variable)
        for value in self.values:
            settings_for_point(self.workflow.qe, self.variable, value)
        return self


class StudyPoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    index: int = Field(ge=0, le=7)
    value: PointValue
    run_id: str | None = None
    state: str = "PREPARING"
    energy_ev: float | None = None
    convergence_point: ConvergencePoint | None = None


class StudyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    id: str
    project_id: str
    structure_id: str
    state: StudyState
    message: str
    request: StudyRequest
    request_hash: str
    effective_workflow: WorkflowRequest
    runtime_settings: dict[str, str]
    points: list[StudyPoint] = Field(default_factory=list, max_length=8)
    assessment: ConvergenceAssessment | None = None
    created_at: str
    updated_at: str
    read_only: bool = False
    provenance: str = "实际任务由Service的单重任务准入及AiiDA执行；无生成或补齐的能量"


class StudyManager:
    def __init__(self, service):
        self.service = service

    def _save(self, record: StudyRecord):
        record.updated_at = utc_now()
        self.service.store.execute("INSERT INTO service_control(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                                  ("study:" + record.id, record.model_dump_json()))

    def _get(self, study_id: str) -> StudyRecord:
        row = self.service.store.one("SELECT value FROM service_control WHERE key=?", ("study:" + study_id,))
        if not row:
            raise KeyError("收敛实验不存在")
        return StudyRecord.model_validate_json(row["value"])

    def get(self, study_id: str) -> dict:
        return self._get(study_id).model_dump(mode="json")

    def list(self, project_id: str | None = None) -> list[dict]:
        if project_id is not None:
            self.service._project(project_id)
        records = [StudyRecord.model_validate_json(row["value"]) for row in self.service.store.rows(
            "SELECT value FROM service_control WHERE key LIKE 'study:%' ORDER BY key")]
        return [r.model_dump(mode="json") for r in sorted(records, key=lambda r: (r.created_at, r.id), reverse=True)
                if project_id is None or r.project_id == project_id]

    def active_ids(self) -> list[str]:
        return [r["id"] for r in self.list() if r["state"] in ACTIVE_STUDIES]

    def _point_request(self, record: StudyRecord, index: int) -> WorkflowRequest:
        request = record.effective_workflow.model_copy(deep=True)
        request.submission_id = f"study-{record.id}-{index}"
        request.qe = settings_for_point(request.qe, record.request.variable, record.request.values[index])
        return WorkflowRequest.model_validate(request.model_dump())

    def create(self, request: StudyRequest | dict) -> dict:
        value = StudyRequest.model_validate(request)
        value = StudyRequest.model_validate(value.model_dump())
        digest = content_hash(value.model_dump(mode="json"))
        with self.service._lock:
            old = self.service.store.one("SELECT value FROM service_control WHERE key=?", ("study:" + value.study_id,))
            if old:
                record = StudyRecord.model_validate_json(old["value"])
                if record.request_hash != digest:
                    raise ValueError("同一实验ID不能用于不同参数；请核对原实验，不要重复计算")
                return record.model_dump(mode="json")
            if self.service._is_closing():
                raise ValueError("后台服务正在停止，未创建收敛实验")
            if self.service.installation_status().get("state") == "running":
                raise ValueError("计算环境安装期间不能创建收敛实验")
            structure = self.service._structure_for(value.workflow.project_id, value.workflow.structure_id)
            effective = value.workflow.model_copy(deep=True)
            # Freeze the exact registered asset bytes now. Later source-file
            # edits or another asset with the same filename cannot change points.
            _, bundle, _ = self.service._prepare(effective)
            errors = [c.message for c in bundle.checks if c.level == "error"]
            if errors:
                raise ValueError("初始输入未通过检查：" + "；".join(errors))
            assets = {a["content_inspection"]["element"]: a["id"] for a in bundle.metadata["assets"]}
            effective.qe.pseudopotentials = assets
            effective.qe.pseudo_dir = "./pseudo"
            for point in value.values:
                candidate = effective.model_copy(deep=True)
                candidate.qe = settings_for_point(effective.qe, value.variable, point)
                _, preview, _ = self.service._prepare(candidate)
                errors = [c.message for c in preview.checks if c.level == "error"]
                if errors:
                    raise ValueError("扫描点未通过检查：" + "；".join(errors))
            if len(structure.sites) < 1:
                raise ValueError("实验结构为空")
            record = StudyRecord(id=value.study_id, project_id=effective.project_id, structure_id=effective.structure_id,
                state="RUNNING", message="实验已持久化；将顺序执行真实SCF测试点", request=value, request_hash=digest,
                effective_workflow=effective, runtime_settings=self.service.get_settings(), created_at=utc_now(), updated_at=utc_now())
            self._save(record)
            self._advance(record)
            return self.get(record.id)

    def _advance(self, record: StudyRecord) -> None:
        if record.state != "RUNNING" or record.read_only:
            return
        if record.runtime_settings != self.service.get_settings():
            record.state, record.message = "NEEDS_ATTENTION", "计算环境快照已改变；停止扩展，不自动切换或重复提交"
            self._save(record)
            return
        if record.points and record.points[-1].run_id:
            point = record.points[-1]
            run = self.service.get_run(point.run_id)
            point.state = run["state"]
            if run["state"] in {"UNKNOWN", "SUBMITTING"}:
                record.state, record.message = "NEEDS_ATTENTION", "实际任务提交/运行状态不明确；停止扩展并保留原任务核对"
                self._save(record)
                return
            if run["state"] in {"FAILED", "CANCELLED", "BLOCKED", "IMPORTED"}:
                record.state = "CANCELLED" if run["state"] == "CANCELLED" else "FAILED"
                record.message = "测试点未成功完成；不自动重试或继续其他点：" + run.get("message", "")
                self._save(record)
                return
            if run["state"] != "SUCCEEDED":
                self._save(record)
                return
            if point.convergence_point is None:
                result = run.get("result") or {}
                if (result.get("scf_converged") is not True or result.get("execution_complete") is not True
                        or result.get("energy_ev") is None or result.get("scientific_status") == "failed"):
                    record.state, record.message = "FAILED", "测试点缺少完整执行、SCF收敛或有效能量证据；不补造数据"
                    self._save(record)
                    return
                structure = self.service.get_structure(record.structure_id)
                params = self._point_request(record, point.index).qe
                try:
                    point.convergence_point = ConvergencePoint(value=point.value, energy_ev=result["energy_ev"],
                        atom_count=len(structure.sites), scf_converged=True, execution_complete=True,
                        structure_id=structure.id, job_id=run["id"],
                        settings_fingerprint=convergence_fingerprint(params, structure, record.request.variable))
                except ValueError:
                    record.state, record.message = "FAILED", "任务返回无效数值；未采用此测试点或继续计算"
                    self._save(record)
                    return
                point.energy_ev = point.convergence_point.energy_ev
            completed = [p.convergence_point for p in record.points if p.convergence_point is not None]
            record.assessment = assess_convergence(completed, record.request.energy_tolerance_ev_atom,
                                                  variable=record.request.variable)
            if record.assessment.converged:
                record.state, record.message = "SUCCEEDED", "连续两次能量差满足预设条件，提前停止；其他物性和更高参数确认仍需验证"
                self._save(record)
                return
            if len(record.points) >= len(record.request.values):
                record.state, record.message = "EXHAUSTED", "已完成全部计划点，但未满足连续两次阈值；未降低目标精度"
                self._save(record)
                return
        if not record.points or record.points[-1].run_id:
            index = len(record.points)
            record.points.append(StudyPoint(index=index, value=record.request.values[index]))
            self._save(record)  # persist intent BEFORE submitting the stable ID
        point = record.points[-1]
        try:
            run = self.service.submit(self._point_request(record, point.index))
        except Exception as exc:
            record.state, record.message = "NEEDS_ATTENTION", f"测试点提交待核对：{type(exc).__name__}；保留稳定提交编号，不自动重试"
            self._save(record)
            return
        point.run_id, point.state = run["id"], run["state"]
        record.message = f"测试点{point.index + 1}/{len(record.request.values)}：{run['state']}；等待真实结果"
        if run["state"] in {"UNKNOWN", "SUBMITTING"}:
            record.state = "NEEDS_ATTENTION"
        elif run["state"] in {"FAILED", "BLOCKED", "CANCELLED"}:
            record.state = "FAILED" if run["state"] != "CANCELLED" else "CANCELLED"
        self._save(record)

    def tick(self) -> None:
        # Called while holding the SAME reentrant service admission lock.
        for item in self.list():
            if item["state"] == "RUNNING":
                self._advance(self._get(item["id"]))

    def cancel(self, study_id: str) -> dict:
        with self.service._lock:
            record = self._get(study_id)
            if record.state not in {"RUNNING", "NEEDS_ATTENTION"} or record.read_only:
                return record.model_dump(mode="json")
            # Persist stop intent before attempting a possibly ambiguous kill.
            record.state, record.message = "CANCELLED", "实验取消已持久化，不再扩展；实际任务取消仍以AiiDA状态为准"
            self._save(record)
            if record.points and not record.points[-1].run_id:
                # Recover the intent/ledger crash window before cancelling;
                # this lookup never submits or constructs a replacement task.
                index = record.points[-1].index
                existing = self.service.store.one("SELECT id FROM runs WHERE submission_id=?",
                                                  (f"study-{record.id}-{index}",))
                if existing:
                    record.points[-1].run_id = existing["id"]
            if record.points and record.points[-1].run_id:
                try:
                    run = self.service.cancel(record.points[-1].run_id)
                    record.points[-1].state = run["state"]
                except Exception as exc:
                    record.message += f"；取消结果待核对：{type(exc).__name__}"
                self._save(record)
            return record.model_dump(mode="json")

    def export(self, study_id: str, path: str) -> dict:
        destination = Path(path).expanduser().resolve()
        if destination.suffix.lower() != ".json":
            raise ValueError("实验导出文件须为.json")
        if destination.is_relative_to(self.service.root):
            raise ValueError("实验导出须选择科研数据仓库以外的路径，避免覆盖运行数据")
        with self.service._lock:
            record = self._get(study_id).model_dump(mode="json")
            evidence = {"format": "matwork-convergence-study", "schema_version": "1.0", "exported_at": utc_now(),
                        "read_only": True, "study": record,
                        "runs": [self.service.get_run(p["run_id"]) for p in record["points"] if p["run_id"]]}
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        return {"path": str(destination), "run_count": len(evidence["runs"])}
