"""Create the downloadable directory from a frozen desktop and a clean rootfs."""
import argparse
import hashlib
import shutil
from pathlib import Path

def assemble(desktop, image, output):
    project = Path(__file__).resolve().parents[1]
    if not (desktop / "MatWorkbench.exe").is_file() or not image.is_file():
        raise ValueError("Missing frozen desktop or prepared image")
    output.mkdir(parents=True, exist_ok=True)
    def filter_desktop(folder, names):
        if Path(folder) == desktop / "_internal/resources":
            return {"docs", "README.md"}
        if Path(folder).name.startswith("matworkbench-") and Path(folder).suffix == ".dist-info":
            # Editable build environments record their local checkout in these files.
            return {"direct_url.json", "RECORD"}
        return set()
    shutil.copytree(desktop, output / "desktop", ignore=filter_desktop, dirs_exist_ok=True)
    resources = output / "desktop/_internal/resources"
    shutil.copytree(project / "docs", resources / "docs", dirs_exist_ok=True)
    shutil.copy2(project / "README.md", resources)
    for name in ("start.ps1", "start.cmd"):
        shutil.copy2(project / "portable" / name, output / name)
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "README.md"):
        shutil.copy2(project / name, output / name)
    target = output / "runtime.tar.gz"
    if image.resolve() != target.resolve():
        shutil.copy2(image, target)
    with target.open("rb") as stream:
        (output / "runtime.sha256").write_text(hashlib.file_digest(stream, "sha256").hexdigest()+"\n", encoding="ascii")

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for key in ("desktop", "image", "output"):
        parser.add_argument(key, type=Path)
    args=parser.parse_args()
    assemble(args.desktop, args.image, args.output)
