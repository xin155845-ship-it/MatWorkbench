"""Authenticated loopback HTTP surface shared by desktop and integrations."""
from __future__ import annotations

import secrets
from typing import Any, Literal

from fastapi import Body, FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from matwork import __version__
from matwork.backend.research import ResearchPlan, ResearchRequest
from matwork.backend.service import ServiceClosingError
from matwork.backend.studies import StudyRequest
from matwork.models import Structure, WorkflowRequest
from matwork.science.modeling import StructurePlan, describe_plan, execute_plan

API_CONTRACT_VERSION = "1.0"


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectPayload(Payload):
    name: str = Field(min_length=1, max_length=160)


class ImportPayload(Payload):
    project_id: str
    structure_id: str
    engine: str
    path: str


class PathPayload(Payload):
    path: str


class AssetPayload(PathPayload):
    kind: str = "potential"
    name: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    license_text: str = "未核实；使用与分发前须核对上游许可"


class LibraryPayload(Payload):
    ids: list[str] = Field(min_length=1, max_length=256)


class InputExportPayload(Payload):
    request: WorkflowRequest
    directory: str


class BuildStructurePayload(Payload):
    plan: StructurePlan
    current_structure_id: str | None = None



def create_app(service, token: str | None = None) -> FastAPI:
    """Build an app. An omitted token is generated, never an auth bypass.

    Server bootstrap must persist the generated token in a user-only credential
    file and bind uvicorn to loopback. The root app state is intentionally not an
    HTTP route and never exposes the token in health or OpenAPI responses.
    """
    token = token or secrets.token_urlsafe(48)
    if len(token) < 16:
        raise ValueError("本地服务token至少需要16个字符")
    app = FastAPI(title="MatWorkbench Local API", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service, app.state.token = service, token

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        host = request.headers.get("host", "").lower()
        if host not in {"testserver", "localhost", "127.0.0.1", "[::1]"} and not host.startswith(("localhost:", "127.0.0.1:", "[::1]:")):
            return JSONResponse({"detail": "只允许本机服务域名"}, status_code=400)
        if request.method == "GET" and request.url.path == "/health":
            return await call_next(request)
        value = request.headers.get("authorization", "")
        provided = value[7:] if value.startswith("Bearer ") else ""
        if not secrets.compare_digest(provided, token):
            return JSONResponse({"detail": "需要有效的本地服务访问令牌"}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        length = request.headers.get("content-length")
        if length:
            try:
                if int(length) < 0 or int(length) > 32 * 1024 ** 2:
                    return JSONResponse({"detail": "请求体超过32MiB限制"}, status_code=413)
            except ValueError:
                return JSONResponse({"detail": "无效请求长度"}, status_code=400)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc).strip("'")}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(ServiceClosingError)
    async def closing(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(OSError)
    async def filesystem_error(request, exc):
        return JSONResponse({"detail": "本地文件操作失败：" + str(exc)}, status_code=400)

    @app.get("/health")
    def basic_health():
        return {"status": "ok", "version": __version__}

    @app.get("/system/health")
    def system_health():
        return service.health()

    @app.get("/openapi.json", include_in_schema=False)
    def authenticated_openapi():
        """Schema discovery has the same authentication as scientific data."""
        schema = app.openapi()
        schema.setdefault("components", {}).setdefault("securitySchemes", {})["LocalBearer"] = {
            "type": "http", "scheme": "bearer", "description": "本机令牌由MatWorkbench API bridge管理；不要复制到命令行或发布日志。"}
        schema["security"] = [{"LocalBearer": []}]
        schema["paths"]["/health"]["get"]["security"] = []
        return schema

    @app.get("/system/capabilities")
    def capabilities():
        return {
            "application": "MatWorkbench", "version": __version__, "api_contract_version": API_CONTRACT_VERSION,
            "transport": "authenticated_loopback_http", "openapi": "/openapi.json",
            "authentication": {"scheme": "bearer", "managed_by": "MatWorkbench local API bridge",
                               "credential_in_response": False},
            "engines": ["qe", "lammps"],
            "engine_readiness_endpoint": "/system/health",
            "workflow": [
                {"action": "create_project", "method": "POST", "path": "/projects"},
                {"action": "build_structure_preview", "method": "POST", "path": "/structures/build"},
                {"action": "discover_modeling_operations", "method": "GET", "path": "/structures/operations"},
                {"action": "list_bundled_assets_and_element_coverage", "method": "GET", "path": "/library"},
                {"action": "import_bundled_assets", "method": "POST", "path": "/library/import"},
                {"action": "save_structure", "method": "POST", "path": "/projects/{project_id}/structures"},
                {"action": "validate_and_preview_inputs", "method": "POST", "path": "/workflows/preview"},
                {"action": "submit", "method": "POST", "path": "/workflows/submit"},
                {"action": "poll_log_and_result", "method": "GET", "path": "/runs/{run_id}"},
                {"action": "live_output_and_geometry", "method": "GET", "path": "/runs/{run_id}/monitor"},
                {"action": "incremental_events", "method": "GET", "path": "/runs/{run_id}/events?after={event_id}"},
                {"action": "cancel", "method": "POST", "path": "/runs/{run_id}/cancel"},
                {"action": "preview_research", "method": "POST", "path": "/research/preview"},
                {"action": "start_research", "method": "POST", "path": "/research"},
                {"action": "poll_research", "method": "GET", "path": "/research/{identity}"},
                {"action": "research_evidence", "method": "GET", "path": "/research/{identity}/evidence"},
                {"action": "cancel_research", "method": "POST", "path": "/research/{identity}/cancel"},
            ],
            "research": {"tasks": ["qe_convergence", "md_check"],
                         "persists_across_gui_close": True, "deduplication_field": "id",
                         "budget_field": "request.max_total_seconds", "automatic_cloud_requests": False,
                         "preview_then_submit_exact_plan": True, "report_generation": "automatic_on_terminal_state",
                         "completion_scope": "bounded_plan_not_complete_scientific_problem"},
            "submission": {"idempotency_field": "submission_id", "persist_before_submit": True,
                           "reuse_same_id_and_identical_payload_after_uncertain_response": True,
                           "input_errors_block_engine_execution": True},
            "run_state": {"terminal": ["SUCCEEDED", "FAILED", "CANCELLED", "IMPORTED", "BLOCKED"],
                          "needs_reconciliation": ["UNKNOWN"], "poll_interval_seconds": 5,
                          "log_field": "log", "result_field": "result", "scientific_status_field": "scientific_status"},
            "notices": ["结构构建返回未保存、未优化预览；另行调用保存接口才进入项目。",
                        "SUCCEEDED表示任务流程完成；科研有效性仍需检查scientific_status、结果警告和收敛性。",
                        "UNKNOWN表示提交或运行状态待核对；不要更换submission_id重复提交。"],
        }

    @app.post("/system/runtime/install", status_code=202)
    def install_runtime():
        return service.install_runtime()

    @app.get("/system/runtime/installation")
    def installation_status():
        return service.installation_status()

    @app.get("/projects")
    def projects():
        return service.list_projects()

    @app.post("/projects", status_code=201)
    def create_project(payload: ProjectPayload):
        return service.create_project(payload.name)

    @app.post("/projects/restore", status_code=201)
    def restore_project(payload: PathPayload):
        return service.restore_project(payload.path)

    @app.get("/projects/{project_id}/structures")
    def structures(project_id: str):
        return service.list_structures(project_id)

    @app.post("/projects/{project_id}/structures", status_code=201)
    def save_structure(project_id: str, payload: Structure):
        return service.save_structure(project_id, payload)

    @app.get("/structures/operations")
    def modeling_operations():
        from matwork.science.modeling import operation_catalog
        return operation_catalog()

    @app.get("/structures/{structure_id}")
    def structure(structure_id: str):
        return service.get_structure(structure_id)

    @app.post("/structures/build")
    def build_structure(payload: BuildStructurePayload):
        """Reuse deterministic finite modeling; no AI, database write or job."""
        if (payload.plan.source == "current") != bool(payload.current_structure_id):
            raise ValueError("编辑当前结构须指定current_structure_id；新建配方不能绑定当前结构")
        current = service.get_structure(payload.current_structure_id) if payload.current_structure_id else None
        structure = execute_plan(payload.plan, current=current)
        return {"structure": structure.model_dump(mode="json"), "steps": describe_plan(payload.plan),
                "saved": False, "optimized": False, "calculation_submitted": False,
                "notice": "确定性几何预览，尚未保存或弛豫；保存后仍需通过计算输入检查。"}

    @app.get("/runs/{run_id}/monitor")
    def monitor_run(run_id: str):
        return service.monitor(run_id)



    @app.post("/workflows/preview")
    def preview(payload: WorkflowRequest):
        return service.preview(payload)

    @app.post("/workflows/submit", status_code=202)
    def submit(payload: WorkflowRequest):
        return service.submit(payload)

    @app.post("/studies", status_code=202)
    def create_study(payload: StudyRequest):
        return service.create_study(payload)

    @app.get("/studies")
    def list_studies(project_id: str | None = None):
        return service.list_studies(project_id)

    @app.post("/research/preview")
    def preview_research(payload: ResearchRequest):
        return service.preview_research(payload)

    @app.post("/research", status_code=202)
    def create_research(payload: ResearchPlan):
        return service.create_research(payload)

    @app.get("/research")
    def list_research(project_id: str | None = None):
        return service.list_research(project_id)

    @app.get("/research/{identity}")
    def get_research(identity: str):
        return service.get_research(identity)

    @app.post("/research/{identity}/cancel")
    def cancel_research(identity: str):
        return service.cancel_research(identity)

    @app.get("/research/{identity}/evidence")
    def research_evidence(identity: str):
        return service.research_evidence(identity)

    @app.post("/research/{identity}/report")
    def retry_research_report(identity: str):
        return service.retry_research_report(identity)

    @app.get("/studies/{study_id}")
    def get_study(study_id: str):
        return service.get_study(study_id)

    @app.post("/studies/{study_id}/cancel")
    def cancel_study(study_id: str):
        return service.cancel_study(study_id)

    @app.post("/studies/{study_id}/export")
    def export_study(study_id: str, payload: PathPayload):
        return service.export_study(study_id, payload.path)

    @app.post("/workflows/export-inputs")
    def export_inputs(payload: InputExportPayload):
        return service.export_inputs(payload.request, payload.directory)

    @app.get("/runs")
    def runs(project_id: str | None = None):
        return service.list_runs(project_id)

    @app.get("/runs/{run_id}")
    def run(run_id: str):
        return service.get_run(run_id)

    @app.post("/runs/{run_id}/cancel")
    def cancel(run_id: str):
        return service.cancel(run_id)

    @app.get("/runs/{run_id}/events")
    def events(run_id: str, after: int = Query(default=0, ge=0)):
        return service.events(run_id, after)

    @app.post("/results/import", status_code=201)
    def import_result(payload: ImportPayload):
        return service.import_result(payload.project_id, payload.structure_id, payload.engine, payload.path)

    @app.post("/projects/{project_id}/export")
    def export_project(project_id: str, payload: PathPayload):
        return service.export_project(project_id, payload.path)

    @app.get("/assets")
    def assets(kind: str | None = None):
        return service.list_assets(kind)

    @app.get("/library")
    def library():
        return service.library_catalog()

    @app.post("/library/import")
    def library_import(payload: LibraryPayload):
        return service.import_library(payload.ids)

    @app.post("/assets", status_code=201)
    def register_asset(payload: AssetPayload):
        return service.register_asset(payload.path, payload.kind, name=payload.name, metadata=payload.metadata, license_text=payload.license_text)

    @app.get("/settings")
    def settings():
        return service.get_settings()

    @app.patch("/settings")
    def set_settings(payload: dict = Body(...)):
        return service.set_settings(payload)

    return app
