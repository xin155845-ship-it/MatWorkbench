"""Check the public frozen desktop and both engines against a disposable workspace."""
import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4


def run(root, workspace, report_path):
    exe = root / "desktop/MatWorkbench.exe"
    library = root / "desktop/_internal/matwork/resources/library"
    workspace.mkdir(parents=True, exist_ok=True)
    def api(method, route, payload=None):
        with tempfile.TemporaryDirectory(dir=workspace) as tmp:
            tmp = Path(tmp)
            out = tmp / "result.json"
            cmd = [str(exe), "--data-dir", str(workspace),"--api",method,route,"--api-output",str(out)]
            if payload is not None:
                body = tmp / "body.json"
                body.write_text(json.dumps(payload),encoding="utf-8")
                cmd += ["--api-body",str(body)]
            proc=subprocess.run(cmd,timeout=180)
            result=json.loads(out.read_text(encoding="utf-8"))
            if proc.returncode or not result["ok"]:
                raise RuntimeError(result.get("error",proc.returncode))
            return result["result"]
    config=json.loads((root/"user-data/portable-runtime.json").read_text(encoding="utf-8-sig"))
    api("PATCH","/settings",config)
    assert api("GET","/system/health")["ready"]
    project=api("POST","/projects",{"name":"Silicon engine checks"})["id"]
    manifest=json.loads((library/"manifest.json").read_text(encoding="utf-8"))
    pseudo=next(x for x in manifest["items"] if x["id"]=="nc-sr-05_pbe_standard-Si")
    lattice=5.43
    report={"engines":{}}
    for engine in ("qe","lammps"):
        n=1 if engine=="qe" else 2
        side=lattice*n
        motif=[(x+d,y+d,z+d) for x,y,z in [(0,0,0),(0,.5,.5),(.5,0,.5),(.5,.5,0)] for d in [0,.25]]
        sites=[{"symbol":"Si","position":[lattice*(i+x),lattice*(j+y),lattice*(k+z)]}
               for i in range(n) for j in range(n) for k in range(n) for x,y,z in motif]
        structure=api("POST",f"/projects/{project}/structures",{"name":"Silicon","sites":sites,
                      "cell":[[side,0,0],[0,side,0],[0,0,side]],"pbc":[True]*3})
        request={"project_id":project,"structure_id":structure["id"],"submission_id":str(uuid4()),"engine":engine,
                 "resources":{"mpi_ranks":1,"omp_threads":1,"estimated_memory_gb":2,"max_attempt_seconds":600}}
        if engine=="qe":
            request["qe"]={"calculation":"scf","ecutwfc_ry":40,"ecutrho_ry":160,"kpoints":[2,2,2],
                           "pseudopotentials":{"Si":str((library/pseudo["path"]).resolve())}}
        else:
            request["md"]={"mode":"nvt_nve","potential_file":str((library/"Si.sw").resolve()),
                           "equilibration_steps":100,"production_steps":100,"dump_every":20}
        row=api("POST","/workflows/submit",request)
        deadline=time.monotonic()+720
        while row["state"] not in ("SUCCEEDED","FAILED","CANCELLED","BLOCKED"):
            if time.monotonic()>deadline:
                raise TimeoutError(row["id"])
            time.sleep(3)
            row=api("GET","/runs/"+row["id"])
        result=row.get("result") or {}
        assert row["state"]=="SUCCEEDED", (row["state"],row.get("message"))
        assert result["execution_complete"] and math.isfinite(result["energy_ev"])
        if engine=="qe":
            assert result["scf_converged"] is True
        report["engines"][engine]={"atoms":len(sites),"run_id":row["id"],"energy_eV":result["energy_ev"],
                                   "workflow_uuid":row["workflow_uuid"],"state":row["state"]}
        report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(engine,row["state"],result["energy_ev"],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("package","scratch","report"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.package.resolve(),args.scratch.resolve(),args.report.resolve())
