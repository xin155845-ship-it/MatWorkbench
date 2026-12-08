#!/bin/bash
# Run only inside a clean Ubuntu 24.04 image reserved for distribution.
set -euo pipefail
wheel=$(realpath "$1")
qe=$(realpath "$2")
constraints=$(realpath "$3")
shift 3
[[ $(id -u) == 0 && -f "$wheel" && -f "$qe" ]]
target=/opt/matwork/engines/qe-7.6
mkdir -p "$target"
tar -xzf "$qe" -C "$target" bin/pw.x build-manifest.json
id matwork >/dev/null 2>&1 || useradd -m -s /bin/bash matwork
# A wheel installed from a build-machine mount would record its private path.
install -d /tmp/matwork-package
install -m 0644 "$wheel" /tmp/matwork-package/
wheel="/tmp/matwork-package/$(basename "$wheel")"
python3 -m venv /opt/matwork/venv
links=()
for wheelhouse in "$@"; do links+=(--find-links "$wheelhouse"); done
PIP_DISABLE_PIP_VERSION_CHECK=1 /opt/matwork/venv/bin/pip install --no-cache-dir --retries 2 --timeout 60 "${links[@]}" -c "$constraints" "${wheel}[aiida]"
/opt/matwork/venv/bin/python - <<'PY'
import json
import shutil
from pathlib import Path
from matwork.aiida_worker import qe_engine_identity, runtime_identity
assert qe_engine_identity()["ready"] and shutil.which("lmp")
identity = runtime_identity()
assert identity["wheel_sha256"]
Path("/opt/matwork/venv/.matwork-runtime.json").write_text(json.dumps({"wheel_sha256": identity["wheel_sha256"]}))
PY
