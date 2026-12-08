# PyInstaller onedir deliberately keeps Qt/VTK dynamic libraries replaceable.
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata
import ase

project = Path(SPECPATH).parent
control_wheels = Path(os.environ.get("MATWORK_CONTROL_WHEEL_DIR", project / "scripts" / "wheels"))
if sys.platform == "win32":
    # Scope the native search path to this build process. Never inherit native
    # PDF/image/science toolchains from a developer's ambient PATH.
    windows = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    clean_path = [windows / "System32", windows, Path(sys.base_prefix),
                  Path(sys.base_prefix) / "DLLs", Path(sys.executable).parent]
    os.environ["PATH"] = os.pathsep.join(dict.fromkeys(str(path) for path in clean_path if path.is_dir()))
resources = [(str(project / "scripts" / "setup_runtime.ps1"), "resources"),
             (str(project / "scripts" / "setup_windows_prerequisite.ps1"), "resources"),
             (str(project / "scripts" / "setup_runtime.sh"), "resources"),
             (str(project / "scripts" / "setup_qe.sh"), "resources"),
             (str(project / "scripts" / "runtime-constraints.txt"), "resources"),
             (str(control_wheels), "resources/wheels"),
             (str(project / "LICENSE"), "resources"),
             (str(project / "NOTICE"), "resources"),
             (str(project / "THIRD_PARTY_NOTICES.md"), "resources"),
             (str(project / "README.md"), "resources"),
             (str(project / "docs"), "resources/docs"),
             (str(project / "scripts" / "third_party_licenses"), "resources/third_party_licenses")]
# CIF symmetry import uses this ASE database by filesystem path.
resources.append((str(Path(ase.__file__).parent / "spacegroup" / "spacegroup.dat"), "ase/spacegroup"))
# The telemetry reader runs as a standalone file alongside a frozen old Linux
# worker, so retain its source as data as well as its importable module.
resources.append((str(project / "src" / "matwork" / "telemetry_worker.py"), "matwork"))
resources.append((str(project / "src" / "matwork" / "resources" / "library"), "matwork/resources/library"))
# Small vector form glyphs are resolved relative to the packaged UI module.
resources.append((str(project / "src" / "matwork" / "ui" / "icons"), "matwork/ui/icons"))
metadata = []
for package in ["matworkbench", "ase", "numpy", "scipy", "matplotlib", "pydantic", "fastapi",
                "starlette", "uvicorn", "httpx", "psutil", "filelock", "PySide6-Essentials", "shiboken6", "vtk"]:
    metadata += copy_metadata(package)
a = Analysis([str(project / "scripts" / "desktop_entry.py")], pathex=[str(project / "src")],
             binaries=[], datas=resources + metadata,
             hiddenimports=["matwork.ui.window", "matwork.backend.api", "uvicorn.logging",
                            "uvicorn.loops.auto", "uvicorn.protocols.http.auto", "uvicorn.lifespan.on",
                            # ASE resolves these product-supported formats by
                            # name at runtime; static import analysis misses them.
                            "ase.io.lammpsdata", "ase.io.cif", "ase.io.extxyz", "ase.io.xyz", "ase.io.vasp",
                            "matplotlib.backends.backend_agg", "matplotlib.backends.backend_pdf", "matplotlib.backends.backend_svg",
                            "vtkmodules.vtkRenderingOpenGL2", "vtkmodules.vtkInteractionStyle"],
             excludes=["tkinter", "IPython", "jupyter", "pytest", "aiida", "pymatgen", "PySide6.QtWebEngineCore",
                       "PySide6.QtWebEngineWidgets", "PySide6.QtQuick", "PySide6.QtQml"],
             noarchive=False)

# Qt 6.12 uses the Windows 10/11 ICU API (unversioned exports such as
# ucnv_open). A scientific-tools PATH can contain an unrelated ICU build that
# exports ucnv_open_78 instead. PyInstaller's transitive DLL search otherwise
# collects that same-named DLL and Qt fails with ERROR_PROC_NOT_FOUND (127).
# These are Windows-provided system components on this product's supported OS;
# they must resolve through the Windows loader, not a development tool's PATH.
def _windows_system_component(destination):
    basename = destination.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return (basename in {"icuuc.dll", "icuin.dll", "icudt78.dll", "ucrtbase.dll"}
            or basename.startswith(("api-ms-win-", "ext-ms-win-")))

a.binaries = [entry for entry in a.binaries if not _windows_system_component(entry[0])]

if sys.platform == "win32":
    import pefile

    trusted_roots = [windows.resolve(), Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve(), project.resolve()]
    external = [source for _, source, _ in a.binaries
                if not any(Path(source).resolve().is_relative_to(root) for root in trusted_roots)]
    if external:
        raise RuntimeError("Native build dependency escaped the isolated environment: " + "; ".join(external))
    # Verify the OS ICU ABI instead of merely assuming matching DLL names.
    icu = pefile.PE(str(windows / "System32" / "icuuc.dll"), fast_load=True, max_symbol_exports=100000)
    icu.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
    symbols = {entry.name for entry in icu.DIRECTORY_ENTRY_EXPORT.symbols}
    icu.close()
    if not {b"ucnv_open", b"ucnv_close", b"ucnv_toUnicode"}.issubset(symbols):
        raise RuntimeError("Windows ICU does not expose the unversioned API required by the pinned Qt build")

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MatWorkbench", debug=False,
          bootloader_ignore_signals=False, strip=False, upx=False, console=False,
          version=str(project / "scripts" / "windows_version.txt"))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="MatWorkbench")
