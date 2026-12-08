"""The only scientific execution path. Imported only in the Linux AiiDA environment."""
from __future__ import annotations

import importlib.resources
import json
from pathlib import PurePosixPath

from aiida import orm
from aiida.common import CalcInfo, CodeInfo
from aiida.engine import CalcJob, ToContext, WorkChain
from aiida.parsers import Parser


def safe_relative(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
        raise ValueError(f"不安全的计算包相对路径：{name}")
    return str(path)


class MatworkCalcJob(CalcJob):
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("bundle", valid_type=orm.Dict)
        spec.input("settings", valid_type=orm.Dict)
        spec.input("assets", valid_type=orm.FolderData, required=False)
        spec.input("metadata.options.parser_name", default="matwork.raw")
        spec.output("result", valid_type=orm.Dict)
        spec.exit_code(310, "ERROR_EXECUTION", message="Engine execution did not finish normally")
        spec.exit_code(320, "ERROR_SCIENCE", message="Required scientific convergence was not achieved")
        spec.exit_code(330, "ERROR_OUTPUT", message="Output or completion evidence is missing")

    def prepare_for_submission(self, folder):
        bundle, settings = self.inputs.bundle.get_dict(), self.inputs.settings.get_dict()
        for name, content in bundle["files"].items():
            relative = safe_relative(name)
            if "/" in relative:
                folder.get_subfolder(str(PurePosixPath(relative).parent), create=True)
            with folder.open(relative, "w", encoding="utf-8") as handle:
                handle.write(content)
        with folder.open("watchdog.py", "w", encoding="utf-8") as handle:
            handle.write(importlib.resources.files("matwork").joinpath("watchdog.py").read_text(encoding="utf-8"))
        with folder.open("execution.json", "w", encoding="utf-8") as handle:
            json.dump(settings, handle, ensure_ascii=False)
        code_info = CodeInfo()
        code_info.code_uuid = self.inputs.code.uuid
        code_info.cmdline_params = ["watchdog.py", "--spec", "execution.json"]
        code_info.stdout_name = "engine.stdout"
        code_info.stderr_name = "engine.stderr"
        code_info.withmpi = False
        info = CalcInfo()
        info.codes_info = [code_info]
        if "assets" in self.inputs:
            info.local_copy_list = [(self.inputs.assets.uuid, ".", ".")]
        info.retrieve_list = ["engine.stdout", "engine.stderr", "watchdog_result.json",
                              "log.lammps", "*.json", "*.xyz", "*.cif", "final.restart",
                              "trajectory.lammpstrj"]
        return info


class MatworkParser(Parser):
    def parse(self, **kwargs):
        from matwork.science.parsers import annotate_mobile_forces, parse_lammps, parse_qe
        names = set(self.retrieved.base.repository.list_object_names())
        if "watchdog_result.json" not in names:
            return self.exit_codes.ERROR_OUTPUT
        try:
            evidence = json.loads(self.retrieved.base.repository.get_object_content("watchdog_result.json"))
            engine = self.node.inputs.bundle.get_dict()["engine"]
            output_file = "log.lammps" if engine == "lammps" and "log.lammps" in names else "engine.stdout"
            text = self.retrieved.base.repository.get_object_content(output_file)
            mode = self.node.inputs.settings.get_dict().get("calculation", "scf")
            parsed = parse_qe(text, calculation=mode) if engine == "qe" else parse_lammps(text)
            parsed.metadata["execution_evidence"] = evidence
            parsed.metadata["input_settings"] = self.node.inputs.settings.get_dict()
            bundle_metadata = self.node.inputs.bundle.get_dict().get("metadata", {})
            if engine == "qe" and "fixed_components" in bundle_metadata:
                annotate_mobile_forces(parsed, bundle_metadata["fixed_components"])
            for key in ("atom_id_map", "coordinate_transform", "structure_id"):
                if key in bundle_metadata:
                    parsed.metadata[key] = bundle_metadata[key]
            if evidence.get("timed_out") or evidence.get("cancelled") or evidence.get("memory_exceeded") or evidence.get("returncode") != 0:
                parsed.execution_complete = False
                parsed.scientific_status = "failed"
            self.out("result", orm.Dict(dict=parsed.model_dump(mode="json")))
        except (ValueError, KeyError, OSError):
            return self.exit_codes.ERROR_OUTPUT
        if not parsed.execution_complete:
            return self.exit_codes.ERROR_EXECUTION
        if parsed.scientific_status == "failed":
            return self.exit_codes.ERROR_SCIENCE
        mode = self.node.inputs.settings.get_dict().get("calculation", "scf")
        if engine == "qe" and (parsed.scf_converged is not True or
                                (mode in ("relax", "vc-relax") and parsed.ionic_converged is not True)):
            return self.exit_codes.ERROR_SCIENCE


class LocalStudyWorkChain(WorkChain):
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("code", valid_type=orm.AbstractCode)
        spec.input("bundle", valid_type=orm.Dict)
        spec.input("settings", valid_type=orm.Dict)
        spec.input("assets", valid_type=orm.FolderData, required=False)
        spec.output("result", valid_type=orm.Dict, required=False)
        spec.outline(cls.run_calculation, cls.collect)
        spec.exit_code(410, "ERROR_CALCULATION", message="The child calculation failed; inspect its evidence")

    def run_calculation(self):
        options = {"resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
                   "withmpi": False,
                   "max_wallclock_seconds": int(self.inputs.settings.get_dict()["timeout_seconds"]) + 120}
        inputs = {"code": self.inputs.code, "bundle": self.inputs.bundle, "settings": self.inputs.settings,
                  "metadata": {"options": options}}
        if "assets" in self.inputs:
            inputs["assets"] = self.inputs.assets
        return ToContext(calculation=self.submit(MatworkCalcJob, **inputs))

    def collect(self):
        calculation = self.ctx.calculation
        if "result" in calculation.outputs:
            self.out("result", calculation.outputs.result)
        if not calculation.is_finished_ok:
            return self.exit_codes.ERROR_CALCULATION
