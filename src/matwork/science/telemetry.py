"""Display-only snapshots from real output; never scientific completion evidence."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re

import numpy as np
from ase.units import Rydberg

from matwork.models import Structure
from matwork.science.parsers import _qe_last_structure, parse_lammps

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"


def number(value):
    value = float(value.replace("D", "E").replace("d", "e"))
    if not np.isfinite(value):
        raise ValueError("非有限监控数据")
    return value


def qe_energy_rows(text):
    """Pair energy and residual inside an actual SCF iteration, never by list index."""
    rows, cycle, iteration, previous, pending = [], 0, None, None, None
    for line_number, line in enumerate(text.splitlines(), 1):
        match = re.search(r"iteration #\s*(\d+)", line)
        if match:
            iteration = int(match[1])
            if iteration == 1:
                cycle += 1
                previous = None
            pending = None
        match = re.match(r"\s*(!?)\s*total energy\s*=\s*(" + NUMBER + r")\s+Ry", line)
        if match:
            energy = number(match[2])
            pending = {"sample": len(rows) + 1, "scf_cycle_in_excerpt": cycle or None,
                       "scf_iteration": iteration, "kind": "scf_final_output" if match[1] else "scf_iteration",
                       "energy_ry": energy, "energy_ev": energy * Rydberg,
                       "delta_energy_ev": None if previous is None else (energy - previous) * Rydberg,
                       "scf_error_ry": None, "line_in_excerpt": line_number, "raw_line": line.strip()}
            rows.append(pending)
            previous = energy
        match = re.search(r"estimated scf accuracy\s*<\s*(" + NUMBER + r")\s+Ry", line)
        if match and pending is not None:
            pending["scf_error_ry"] = number(match[1])
    return rows[-2000:]


def energy_export(value, format="text"):
    """Export the visible snapshot with units and provenance, never pretend it is full history."""
    rows = value.get("energy_rows", [])
    metadata = {k: value.get(k) for k in ("run_id", "engine", "state", "observed_at", "source",
                                         "truncated", "tail_offset", "scope")}
    if format == "json":
        return json.dumps({**metadata, "energy_rows": rows}, ensure_ascii=False, indent=2, allow_nan=False)
    if format == "csv":
        stream = io.StringIO(newline="")
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=[*metadata, *fields])
        writer.writeheader()
        for row in rows:
            writer.writerow({**metadata, **row})
        return stream.getvalue()
    lines = [f"# run_id: {metadata['run_id'] or '—'}", f"# observed_at: {metadata['observed_at'] or '—'}",
             "# 读取片段内的迭代记录；非收敛证明。SCF轮次不等同于离子优化步。",
             "# 范围：" + ("近期输出片段" if metadata["truncated"] else "当前已读取输出"),
             "# 缺失字段记为null；delta_energy_ev只在同一SCF轮次或MD阶段内计算。"]
    lines.extend(json.dumps(row, ensure_ascii=False, separators=(", ", ": "), allow_nan=False) for row in rows)
    return "\n".join(lines) + "\n"


def qe_frame(text, header, original, calculation):
    cards = list(re.finditer(r"(?mi)^\s*ATOMIC_POSITIONS\b", text))
    # An active writer may have printed half the next frame. Use the most recent
    # complete frame, explicitly as a live observation, never a final result.
    ends = [len(text), *(card.start() for card in reversed(cards))]
    for end in ends[:4]:
        try:
            frame = _qe_last_structure(header + "\n" + text[:end], len(original.sites), [])
        except (ValueError, TypeError):
            continue
        if not frame or frame.get("species_labels") != [s.species_label or s.symbol for s in original.sites]:
            continue
        if calculation != "vc-relax" and frame.get("source_coordinate_unit") == "angstrom":
            frame["cell_angstrom"] = original.cell
        return frame
    return None


def md_frame(text, original):
    """Accept complete sorted-id Cartesian dump frames, including restricted triclinic cells."""
    for part in reversed(text.split("ITEM: TIMESTEP\n")[1:]):
        try:
            rows = part.splitlines()
            step = int(rows[0])
            if rows[1] != "ITEM: NUMBER OF ATOMS" or int(rows[2]) != len(original.sites):
                continue
            if not rows[3].startswith("ITEM: BOX BOUNDS") or not rows[7].startswith("ITEM: ATOMS "):
                continue
            bounds = [[number(v) for v in row.split()] for row in rows[4:7]]
            triclinic = rows[3].split()[3:6] == ["xy", "xz", "yz"]
            if any(len(row) != (3 if triclinic else 2) for row in bounds):
                continue
            xy, xz, yz = (bounds[0][2], bounds[1][2], bounds[2][2]) if triclinic else (0, 0, 0)
            xlo, xhi = bounds[0][:2]
            ylo, yhi = bounds[1][:2]
            zlo, zhi = bounds[2][:2]
            xlo, xhi = xlo - min(0, xy, xz, xy + xz), xhi - max(0, xy, xz, xy + xz)
            ylo, yhi = ylo - min(0, yz), yhi - max(0, yz)
            cell = [[xhi - xlo, 0, 0], [xy, yhi - ylo, 0], [xz, yz, zhi - zlo]]
            columns = rows[7].split()[2:]
            required = [columns.index(k) for k in ("id", "x", "y", "z")]
            atoms = rows[8:8 + len(original.sites)]
            if len(atoms) != len(original.sites):
                continue
            positions = {}
            for row in atoms:
                fields = row.split()
                if len(fields) != len(columns):
                    raise ValueError("不完整轨迹")
                atom_id = int(fields[required[0]])
                if atom_id in positions:
                    raise ValueError("重复轨迹ID")
                positions[atom_id] = [number(fields[i]) - offset for i, offset in zip(required[1:], (xlo, ylo, zlo))]
            if set(positions) != set(range(1, len(original.sites) + 1)) or np.linalg.det(cell) <= 0:
                continue
            return {"cell_angstrom": cell, "positions_angstrom": [positions[i] for i in sorted(positions)],
                    "step": step, "source_coordinate_unit": "angstrom"}
        except (ValueError, IndexError, KeyError, TypeError):
            continue
    return None


def snapshot(raw, run, original: Structure):
    files = raw.get("files", {})
    engine = run["engine"]
    output = files.get("log.lammps" if engine == "lammps" else "engine.stdout", {})
    text, header = output.get("text", ""), output.get("header", "")
    series, frame, iteration, energy_rows = {}, None, None, []
    if engine == "qe":
        energy_rows = qe_energy_rows(text)
        energies = re.findall(r"(?m)^\s*!?\s*total energy\s*=\s*(" + NUMBER + r")\s+Ry", text)
        errors = re.findall(r"estimated scf accuracy\s*<\s*(" + NUMBER + r")\s+Ry", text)
        iterations = re.findall(r"iteration #\s*(\d+)", text)
        if energies:
            series["energy_ev"] = [number(v) * Rydberg for v in energies][-2000:]
        if errors:
            series["scf_error_ry"] = [number(v) for v in errors][-2000:]
        iteration = int(iterations[-1]) if iterations else None
        frame = qe_frame(text, header, original, (run.get("request", {}).get("qe") or {}).get("calculation"))
    elif engine == "lammps":
        # Never concatenate header thermo rows with tail rows (false curves).
        unit = "MATWORK_UNITS metal\n" if "MATWORK_UNITS metal" in header else ""
        parsed = parse_lammps(unit + text)
        series = {k: v[-2000:] for k, v in parsed.series.items()}
        if "total_energy_ev" in series:
            series["energy_ev"] = series["total_energy_ev"]
            previous, phase_before = None, None
            for index, energy in enumerate(series["energy_ev"]):
                phase = (series.get("phase_index") or [None] * len(series["energy_ev"]))[index]
                if phase != phase_before:
                    previous = None
                energy_rows.append({"sample": index + 1, "kind": "md_thermo", "phase_index": phase,
                                    "step": (series.get("step") or [None] * len(series["energy_ev"]))[index],
                                    "energy_ev": energy, "delta_energy_ev": None if previous is None else energy - previous})
                previous, phase_before = energy, phase
        frame = md_frame(files.get("trajectory.lammpstrj", {}).get("text", ""), original)
        iteration = frame.get("step") if frame else None
    structure = None
    if frame:
        positions = frame.get("positions_angstrom", [])
        cell = frame.get("cell_angstrom")
        if len(positions) == len(original.sites) and cell is not None:
            value = original.model_dump(mode="json")
            value["cell"] = cell
            for site, position in zip(value["sites"], positions, strict=True):
                site["position"] = position
            value["metadata"].update(optimized=False, live_observation=True, source_run_id=run["id"])
            structure = Structure.model_validate(value).model_dump(mode="json")
    errors = [line.strip() for line in text.splitlines()
              if re.search(r"Error in routine|^\s*ERROR[: ]|convergence NOT achieved", line)]
    stderr = files.get("engine.stderr", {}).get("text", "").strip()
    if stderr:
        errors.append(stderr[-4000:])
    fingerprint = hashlib.sha256((text + str(frame) + json.dumps(errors)).encode()).hexdigest()
    return {"run_id": run["id"], "engine": engine, "state": run["state"], "available": raw.get("available", False),
            "observed_at": raw.get("observed_at"), "source": raw.get("source"),
            "calcjob_uuid": raw.get("calcjob_uuid"), "message": raw.get("message", ""),
            "fingerprint": fingerprint, "series": series, "iteration": iteration, "energy_rows": energy_rows,
            "structure": structure, "errors": errors[-20:], "log": text[-100000:],
            "truncated": bool(output.get("truncated")), "tail_offset": output.get("tail_offset", 0),
            "scope": "monitoring_observation_not_convergence_certificate", "progress_percent": None}
