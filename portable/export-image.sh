#!/bin/bash
# Run inside a newly provisioned distribution before creating any profile.
set -euo pipefail
[[ $(id -u) = 0 && -x /opt/matwork/venv/bin/python && -x /opt/matwork/engines/qe-7.6/bin/pw.x ]]
[[ ! -e /home/matwork/.aiida && ! -e /root/.aiida ]]
out=$(realpath -m "$1")
[[ $out == /mnt/* ]]
umask 022
dpkg-query -W -f='${binary:Package}\t${Version}\t${source:Package}\t${source:Version}\n' >/opt/matwork/debian-packages.tsv
/opt/matwork/venv/bin/python -m pip list --format=json >/opt/matwork/python-packages.json
manifest=opt/matwork/engines/qe-7.6/build-manifest.json
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/$(dirname "$manifest")"
/opt/matwork/venv/bin/python - "$manifest" "$stage/$manifest" <<'PY'
import json
import sys
from pathlib import Path
from matwork.aiida_worker import qe_engine_identity

if not qe_engine_identity()["ready"]:
    raise SystemExit("QE executable and build manifest do not match")
record = json.loads((Path("/") / sys.argv[1]).read_text())
keys = ("format", "schema_version", "version", "source_commit", "source_url",
        "source_sha256", "binary_path", "binary_sha256")
Path(sys.argv[2]).write_text(json.dumps({k: record[k] for k in keys}, indent=2) + "\n")
PY
tar --one-file-system --numeric-owner --use-compress-program='gzip -1' -C / -cf "$out.part" \
  --exclude="./$manifest" --exclude='./etc/landscape/client.conf*' --exclude='./var/lib/landscape/*' \
  --exclude='./root/*' --exclude='./home/*/.*history' --exclude='./home/*/.cache' \
  --exclude='./boot/*' --exclude='./dev/*' --exclude='./proc/*' --exclude='./sys/*' \
  --exclude='./tmp/*' --exclude='./run/*' --exclude='./mnt/*' --exclude='./media/*' \
  --exclude='./var/cache/*' --exclude='./var/lib/apt/lists/*' --exclude='./var/log/*' \
  --exclude='./var/lib/cloud/*' --exclude='./var/lib/dbus/machine-id' --exclude='./var/lib/systemd/random-seed' \
  --exclude='./etc/machine-id' --exclude='./etc/ssh/ssh_host_*' --exclude='./etc/resolv.conf' \
  --exclude='./etc/hosts' --exclude='./etc/hostname' . -C "$stage" "$manifest"
gzip -t "$out.part"
mv "$out.part" "$out"
