"""Preserve actual installed wheel license texts for this release build."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path


def copy_qt_license_snapshot(target: Path) -> dict:
    """The pinned wheel omits its offered open-source license full texts.

    Preserve a reviewed, byte-for-byte snapshot from the matching official Qt
    source tag. Builds are offline and fail if versions or hashes drift.
    """
    source = Path(__file__).parent / "license_sources" / "Qt-6.12.0"
    manifest = json.loads((source / "source_manifest.json").read_text(encoding="utf-8"))
    for package in ("PySide6_Essentials", "shiboken6"):
        if importlib.metadata.version(package) != manifest["verified_for"][package]:
            raise RuntimeError(f"Revalidate the Qt license snapshot for the installed {package} version")
    expected = {"LGPL-3.0-only.txt", "GPL-3.0-only.txt", "GPL-2.0-only.txt"}
    if {record["file"] for record in manifest["files"]} != expected:
        raise RuntimeError("The pinned Qt open-source license snapshot is incomplete")
    relative_files = []
    for record in manifest["files"]:
        name = record["file"]
        original = source / name
        data = original.read_bytes()
        if len(data) != record["size_bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise RuntimeError(f"The original Qt license text changed: {name}")
        if record["source_url"] != f"https://raw.githubusercontent.com/pyside/pyside-setup/v6.12.0/LICENSES/{name}":
            raise RuntimeError(f"Unrecognized official Qt license source: {name}")
        destination = target / "Qt-6.12.0" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)
        relative_files.append(destination.relative_to(target).as_posix())
    provenance = target / "Qt-6.12.0" / "source_manifest.json"
    shutil.copy2(source / "source_manifest.json", provenance)
    relative_files.append(provenance.relative_to(target).as_posix())
    return {"name": "Qt/PySide6 open-source license originals", "version": "6.12.0",
            "source_tag": manifest["source_tag"], "files": relative_files,
            "provenance": "Qt-6.12.0/source_manifest.json"}


def main():
    target = Path(__file__).parent / "third_party_licenses"
    target.mkdir(exist_ok=True)
    for legacy_code in target.rglob("*.py"):
        if legacy_code.resolve().is_relative_to(target.resolve()):
            legacy_code.unlink()
    inventory = []
    for distribution in sorted(importlib.metadata.distributions(), key=lambda item: item.metadata["Name"].lower()):
        name = distribution.metadata["Name"]
        if name.lower() == "matworkbench":
            continue
        record = {"name": name, "version": distribution.version,
                  "license_expression": distribution.metadata.get("License-Expression"), "files": []}
        for item in distribution.files or []:
            lowered = str(item).lower()
            if ".." not in item.parts and any(part in lowered for part in ("license", "copying", "notice")):
                source = Path(distribution.locate_file(item))
                if source.is_file() and source.suffix.lower() not in (".py", ".pyc", ".pyd", ".dll", ".so"):
                    relative = Path(name) / Path(*item.parts)
                    destination = target / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
                    record["files"].append(relative.as_posix())
        inventory.append(record)
    for filename in ("LICENSE.txt", "LICENSE"):
        interpreter_license = Path(sys.base_prefix) / filename
        if interpreter_license.is_file():
            shutil.copy2(interpreter_license, target / "Python-LICENSE.txt")
            inventory.append({"name": "CPython", "version": sys.version.split()[0], "files": ["Python-LICENSE.txt"]})
            break
    inventory.append(copy_qt_license_snapshot(target))
    (target / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
