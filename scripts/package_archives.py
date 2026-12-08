"""Package the tested onedir application and reviewable project source."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from matwork import __version__


def archive(root: Path, destination: Path, prefix: str, *, source=False):
    excluded = {".git", ".pytest_cache", ".ruff_cache", "__pycache__", ".venv", "build", "dist"}
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or any(part in excluded for part in relative.parts):
            continue
        if path.is_symlink() or path.suffix in {".pyc", ".log", ".disabled"}:
            continue
        if source and relative.parts[0] not in {"src", "tests", "scripts", "docs", "pyproject.toml", ".gitignore", ".gitattributes",
                                                "README.md", "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"}:
            continue
        files.append((path, prefix + "/" + relative.as_posix()))
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for path, name in files:
            output.write(path, name)
    with zipfile.ZipFile(temporary) as check:
        corrupt = check.testzip()
        if corrupt:
            raise ValueError("Archive verification failed: " + corrupt)
    temporary.replace(destination)
    with destination.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"filename": destination.name, "files": len(files), "size_bytes": destination.stat().st_size,
            "sha256": digest}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--desktop-dir", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    args.release_dir.mkdir(parents=True, exist_ok=True)
    records = [archive(args.desktop_dir, args.release_dir / f"MatWorkbench-{__version__}-Windows-x64.zip", "MatWorkbench"),
               archive(project, args.release_dir / f"MatWorkbench-{__version__}-Source.zip", "MatWorkbench", source=True)]
    (args.release_dir / "MatWorkbench-归档清单.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False))


if __name__ == "__main__":
    main()
