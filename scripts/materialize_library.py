"""Restore public upstream data and verify every byte against the shipped manifest."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
library = root.parent / "src/matwork/resources/library"
manifest = library / "manifest.json"
locked = manifest.read_bytes()
items = json.loads(locked)["items"]
def verified():
    for item in items:
        target = library / item["path"]
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != item["sha256"]:
            return False
    return True
if not verified():
    try:
        for script in ("fetch_builtin_library.py", "fetch_sssp_library.py"):
            subprocess.run([sys.executable, str(root/script)], check=True)
    finally:
        manifest.write_bytes(locked)
    if not verified():
        raise SystemExit("Material database differs from the release manifest")
print(f"{len(items)} library entries verified")
