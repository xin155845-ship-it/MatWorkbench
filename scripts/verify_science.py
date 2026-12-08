"""Real small Si QE/MD integration checks; never a convergence/AI benchmark.

Requires the exact release wheel. Source, installed Linux wheel provenance,
retrieved AiiDA artifacts and every failure are retained in an atomic report.
This script is an explicit operator action that submits real calculations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import sys
import time
import zipfile
from email.parser import BytesParser
from pathlib import Path
from uuid import UUID

import matwork
from matwork.backend.client import BackendClient
from matwork.models import MDSettings, QESettings, Resources, WorkflowRequest, utc_now
from matwork.science.structures import build_si_bulk, make_supercell

TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED", "BLOCKED", "IMPORTED"}


def write_report(path: Path, report: dict):
    report["updated_at"] = utc_now()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def file_identity(path: Path) -> dict:
    path = path.expanduser().resolve()
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(), "size_bytes": size}


def windows_identity() -> dict:
    root = Path(matwork.__file__).resolve().parent
    sources = {"matwork/" + path.relative_to(root).as_posix(): file_identity(path)["sha256"]
               for path in sorted(root.rglob("*.py"))}
    tree_hash = hashlib.sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"platform": platform.platform(), "python_executable": sys.executable,
            "module_path": str(root / "__init__.py"), "package_version": matwork.__version__,
            "distribution_version": importlib.metadata.version("matworkbench"),
            "source_tree_sha256": tree_hash, "python_source_sha256": sources,
            "verifier": file_identity(Path(__file__))}


def wheel_identity(path: Path) -> dict:
    path = path.expanduser().resolve()
    if path.suffix.lower() != ".whl":
        raise ValueError("--wheel must be the exact released MatWorkbench wheel")
    with path.open("rb") as handle:
        data = handle.read(256 * 1024 ** 2 + 1)
    if len(data) > 256 * 1024 ** 2:
        raise ValueError("Control wheel exceeds the 256MiB verification limit")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Wheel contains duplicate paths")
        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            raise ValueError("Wheel must have one distribution identity")
        metadata = BytesParser().parsebytes(archive.read(metadata_names[0]))
        if str(metadata.get("Name", "")).lower().replace("_", "-") != "matworkbench":
            raise ValueError("Wheel is not the MatWorkbench distribution")
        sources = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in sorted(names)
                   if name.startswith("matwork/") and name.endswith(".py")}
        if not sources or "matwork/__init__.py" not in sources:
            raise ValueError("Wheel lacks the scientific control Python sources")
    return {"path": str(path), "name": path.name, "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data), "package_version": str(metadata.get("Version", "")),
            "python_source_sha256": sources}


def verify_windows_wheel(windows: dict, wheel: dict):
    if (not wheel["package_version"] or windows["package_version"] != wheel["package_version"]
            or windows["distribution_version"] != wheel["package_version"]):
        raise ValueError("Windows package/distribution version does not match the release wheel")
    if windows["python_source_sha256"] != wheel["python_source_sha256"]:
        raise ValueError("Windows imported sources differ from the release wheel; rebuild/reinstall before verification")


def verify_runtime_identity(health: dict, wheel: dict) -> dict:
    runtime = health.get("runtime", health)
    identity = runtime.get("runtime_identity")
    if not isinstance(identity, dict):
        raise ValueError("Worker lacks runtime_identity; installed wheel provenance cannot be verified")
    if (identity.get("wheel_sha256") != wheel["sha256"]
            or identity.get("manifest_wheel_sha256") != wheel["sha256"]
            or identity.get("manifest_matches_installed_wheel") is not True):
        raise ValueError("Actual Linux pip wheel origin/installation manifest does not match the release wheel SHA-256")
    if identity.get("package_version") != wheel["package_version"]:
        raise ValueError("Linux installed package version differs from the release wheel")
    for key in ("python_executable", "module_path", "manifest_path", "installed_at"):
        if not isinstance(identity.get(key), str) or not identity[key]:
            raise ValueError("Worker identity lacks actual installation source: " + key)
    if not isinstance(identity.get("dependencies"), dict) or not identity["dependencies"]:
        raise ValueError("Worker identity lacks actual dependency versions")
    if health.get("settings", {}).get("linux_python", identity["python_executable"]) != identity["python_executable"]:
        raise ValueError("Worker Python executable differs from the selected runtime")
    return identity


def verify_run_evidence(run: dict, request: WorkflowRequest):
    allowed_statuses = {"passed"} if request.engine == "qe" else {"passed", "warning"}
    if (run.get("state") != "SUCCEEDED" or run.get("scientific_status") not in allowed_statuses
            or run.get("read_only") or run.get("extra", {}).get("imported")
            or run.get("extra", {}).get("restored_history")):
        raise RuntimeError("Case did not produce a successful new, solver-checked execution")
    UUID(run["workflow_uuid"])
    if (run.get("submission_id") != request.submission_id or run.get("structure_id") != request.structure_id
            or run.get("engine") != request.engine):
        raise ValueError("Returned run identity does not match this verification request")
    result = run.get("result") or {}
    if (result.get("execution_complete") is not True or result.get("scientific_status") not in allowed_statuses
            or result.get("scientific_status") != run.get("scientific_status")):
        raise ValueError("Parser has not confirmed solver termination")
    if type(result.get("energy_ev")) not in {int, float} or not math.isfinite(result["energy_ev"]):
        raise ValueError("Real case lacks a finite parsed energy")
    if request.engine == "qe" and result.get("scf_converged") is not True:
        raise ValueError("QE case lacks explicit SCF convergence evidence")
    if request.engine == "lammps":
        metadata = result.get("metadata", {})
        if (metadata.get("fatal_error") is not False or metadata.get("nonfinite_thermo") is not False
                or metadata.get("completion_sentinel") is not True or metadata.get("unit_style") != "metal"):
            raise ValueError("MD case lacks finite, nonfatal, metal-unit execution and an actual completion sentinel")
        if metadata.get("phases") != ["minimize", "nvt", "nve"]:
            raise ValueError("MD integration case must complete minimize/NVT/NVE in order")
        if result.get("ionic_converged") is not True:
            raise ValueError("MD case lacks explicit successful minimization termination evidence")
        if result.get("scientific_status") == "warning" and result.get("warnings") != ["MD执行结束；时间步、能量漂移、平衡化和有效样本量尚未验证"]:
            raise ValueError("MD warning contains an additional or unrecognized scientific concern")
        series = result.get("series", {})
        phase_rows = series.get("phase_index", [])
        energies = series.get("potential_energy_ev", [])
        temperatures = series.get("temperature_k", [])
        steps = series.get("step", [])
        if (not isinstance(phase_rows, list) or not isinstance(energies, list) or not isinstance(temperatures, list)
                or not isinstance(steps, list)
                or not phase_rows or len(phase_rows) != len(energies) or len(phase_rows) != len(temperatures)
                or len(phase_rows) != len(steps)
                or any(type(value) not in {int, float} or not math.isfinite(value) or value not in {0, 1, 2} for value in phase_rows)
                or set(phase_rows) != {0, 1, 2} or phase_rows != sorted(phase_rows) or phase_rows[-1] != 2):
            raise ValueError("MD case lacks aligned thermo rows across all phases ending in NVE")
        if any(type(step) not in {int, float} or not math.isfinite(step) or step < 0 or step != int(step) for step in steps):
            raise ValueError("MD thermo steps must be finite nonnegative integers")
        by_phase = [[steps[index] for index, phase in enumerate(phase_rows) if phase == expected]
                    for expected in (0, 1, 2)]
        if any(values != sorted(values) for values in by_phase):
            raise ValueError("MD thermo step order regresses within a phase")
        eq, production = request.md.equilibration_steps, request.md.production_steps
        if (request.md.mode != "nvt_nve" or len(set(by_phase[1])) < 2 or len(set(by_phase[2])) < 2
                or by_phase[1][0] != 0 or by_phase[1][-1] != eq
                or by_phase[2][0] != eq or by_phase[2][-1] != eq + production):
            raise ValueError("MD NVT/NVE thermo rows do not span the exact requested phase steps")
        nve_rows = [index for index, phase in enumerate(phase_rows) if phase == 2]
        if any(type(values[index]) not in {int, float} or not math.isfinite(values[index])
               for values in (energies, temperatures) for index in nve_rows):
            raise ValueError("Final NVE phase lacks finite energy/temperature thermo rows")
        if result["energy_ev"] != energies[-1]:
            raise ValueError("MD final energy does not match the last NVE thermo row")
    execution = result.get("metadata", {}).get("execution_evidence", {})
    if (type(execution.get("returncode")) is not int or execution["returncode"] != 0
            or any(execution.get(key) is not False for key in ("timed_out", "cancelled", "memory_exceeded"))):
        raise ValueError("Watchdog evidence is missing or reports execution failure/resource limits")
    source = run.get("artifact_source") or run.get("extra", {}).get("artifact_source") or {}
    if (source.get("backend") != "aiida" or source.get("workflow_uuid") != run["workflow_uuid"]
            or source.get("scope") != "terminated_calcjob_retrieved_log_excerpt"):
        raise ValueError("Case lacks the actual terminated AiiDA CalcJob retrieved provenance")
    UUID(source["calcjob_uuid"])
    UUID(source["retrieved_uuid"])
    stdout = source.get("files", {}).get("stdout_tail", {})
    if (not stdout.get("repository_path") or type(stdout.get("size_bytes")) is not int or stdout["size_bytes"] <= 0
            or not (run.get("stdout_tail") or run.get("extra", {}).get("stdout_tail"))):
        raise ValueError("Case lacks a nonempty actual retrieved engine stdout")


def run_verification(args, client_factory=None) -> int:
    report = {"format": "matwork-real-engine-verification", "schema_version": "1.0",
              "status": "running", "stage": "initialization", "started_at": utc_now(),
              "scope": "real_engine_integration_and_solver_termination", "integration_passed": False,
              "parameter_convergence_checked": False, "material_accuracy_validated": False,
              "thermodynamic_sampling_validated": False, "ai_acceleration_measured": False,
              "md_scientific_quality_passed": False,
              "integration_note": "MD may retain scientific_status=warning after complete execution; integration success does not validate drift, equilibration, sampling, or material accuracy.",
              "runs": [], "cases": []}
    client = None
    write_report(args.report, report)
    try:
        if args.timeout < 1:
            raise ValueError("--timeout must be positive")
        report["stage"] = "release_identity"
        report["windows_identity"] = windows_identity()
        report["release_wheel"] = wheel_identity(args.wheel)
        write_report(args.report, report)
        verify_windows_wheel(report["windows_identity"], report["release_wheel"])
        report["assets"] = {"pseudopotential": file_identity(args.pseudo), "potential": file_identity(args.potential)}
        report["stage"] = "runtime_health"
        write_report(args.report, report)
        client = (client_factory or BackendClient)(args.data_dir)
        report["health"] = client.health()
        write_report(args.report, report)
        runtime = report["health"].get("runtime", report["health"])
        if runtime.get("ready") is not True:
            raise RuntimeError("Real AiiDA/QE/LAMMPS runtime is not ready; inspect the recorded health")
        report["runtime_identity"] = verify_runtime_identity(report["health"], report["release_wheel"])
        report["stage"] = "create_verification_project"
        write_report(args.report, report)
        project = client.create_project("真实引擎集成验收 · Si")
        report["project_id"] = project["id"]
        write_report(args.report, report)
        qe_structure = client.save_structure(project["id"], build_si_bulk(cubic=False))
        report["structures"] = {"qe": qe_structure.id}
        write_report(args.report, report)
        md_base = client.save_structure(project["id"], build_si_bulk())
        report["structures"]["md_base"] = md_base.id
        write_report(args.report, report)
        md_structure = client.save_structure(project["id"], make_supercell(md_base, (2, 2, 2)))
        report["structures"]["lammps"] = md_structure.id
        resources = Resources(mpi_ranks=2, omp_threads=1, estimated_memory_gb=8, max_attempt_seconds=600)
        requests = [
            WorkflowRequest(project_id=project["id"], structure_id=qe_structure.id, engine="qe", resources=resources,
                            qe=QESettings(ecutwfc_ry=50, ecutrho_ry=400, kpoints=(2, 2, 2),
                                          conv_thr_ry=1e-8, pseudopotentials={"Si": str(args.pseudo.resolve())})),
            WorkflowRequest(project_id=project["id"], structure_id=md_structure.id, engine="lammps", resources=resources,
                            md=MDSettings(mode="nvt_nve", potential_file=str(args.potential.resolve()),
                                          equilibration_steps=100, production_steps=100, dump_every=20)),
        ]
        for request in requests:
            case = {"engine": request.engine, "request": request.model_dump(mode="json"), "status": "preview"}
            report["cases"].append(case)
            report["stage"] = request.engine + "_preview"
            write_report(args.report, report)
            bundle = client.preview(request)
            case["bundle"] = bundle.model_dump(mode="json")
            write_report(args.report, report)
            if any(check.level == "error" for check in bundle.checks):
                raise RuntimeError("Real case failed input validation; inspect recorded checks")
            report["stage"] = request.engine + "_submit"
            case["status"] = "submitting"
            write_report(args.report, report)
            # This persists submission_id before a possibly ambiguous response.
            # A failed HTTP response must never construct a duplicate request.
            run = client.submit(request)
            run_index = len(report["runs"])
            report["runs"].append(run)
            case.update(run_id=run["id"], status="monitoring")
            report["stage"] = request.engine + "_monitor"
            write_report(args.report, report)
            deadline = time.monotonic() + args.timeout
            while run["state"] not in TERMINAL:
                print(f'{request.engine}: {run["state"]} {run.get("message", "")}', flush=True)
                if time.monotonic() > deadline:
                    case["status"] = "timeout"
                    case["cancellation"] = {"requested": True, "confirmed": False, "requested_at": utc_now()}
                    write_report(args.report, report)
                    try:
                        response = client.cancel(run["id"])
                        case["cancellation"]["response"] = response
                        case["cancellation"]["confirmed"] = response.get("state") == "CANCELLED"
                        report["runs"][run_index] = response
                    except Exception as exc:
                        case["cancellation"]["error"] = {"type": type(exc).__name__, "message": str(exc)}
                    write_report(args.report, report)
                    raise TimeoutError("Case exceeded the test budget; cancellation was requested, not assumed complete. Check the persisted queue.")
                time.sleep(4)
                run = client.get_run(run["id"])
                report["runs"][run_index] = run
                write_report(args.report, report)
            case["status"] = "checking_evidence"
            report["stage"] = request.engine + "_evidence"
            write_report(args.report, report)
            verify_run_evidence(run, request)
            case.update(status="passed", completed_at=utc_now(), validation_scope="integration_and_execution_evidence_only",
                        solver_status=run["scientific_status"])
            if request.engine == "lammps":
                case["scientific_quality_passed"] = False
            write_report(args.report, report)
            print(f'{request.engine}: terminal={run["state"]}, solver={run["scientific_status"]}', flush=True)
        report.update(status="passed", stage="completed", integration_passed=True)
        return 0
    except BaseException as exc:
        report["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "stage": report["stage"]}
        if report["cases"] and report["cases"][-1]["status"] != "passed":
            report["cases"][-1]["error"] = report["error"]
        print(f'Verification {report["status"]}: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        report["completed_at"] = utc_now()
        if client is not None:
            try:
                client.close()
            except Exception as exc:
                report["client_close_error"] = {"type": type(exc).__name__, "message": str(exc)}
        write_report(args.report, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True, help="Exact release wheel to match on Windows and Linux")
    parser.add_argument("--pseudo", type=Path, required=True)
    parser.add_argument("--potential", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900)
    return run_verification(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
