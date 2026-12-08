#!/usr/bin/env bash
# Real Ubuntu runtime provisioning. Called by setup_runtime.ps1 with argv only.
# No default-user changes, VM shutdown, password prompts or unverified success.
set -Eeuo pipefail
umask 022

stage=''
owner='matwork'
venv='/opt/matwork/venv'
wheel=''
profile='matwork'
constraints=''
while (($#)); do
    case "$1" in
        --stage|--owner|--venv|--wheel|--profile|--constraints)
            (($# >= 2)) || { printf 'Missing value for %s\n' "$1" >&2; exit 64; }
            case "$1" in
                --stage) stage=$2 ;; --owner) owner=$2 ;; --venv) venv=$2 ;;
                --wheel) wheel=$2 ;; --profile) profile=$2 ;; --constraints) constraints=$2 ;;
            esac
            shift 2 ;;
        *) printf 'Unknown setup option\n' >&2; exit 64 ;;
    esac
done
[[ $owner =~ ^[a-z_][a-z0-9_-]{0,30}$ && $owner != root ]] || { printf 'Invalid non-root runtime account\n' >&2; exit 64; }
[[ $venv =~ ^/opt/matwork/[A-Za-z0-9._-]+$ && $venv != */. && $venv != */.. ]] || { printf 'Invalid dedicated runtime path\n' >&2; exit 64; }
[[ $profile =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { printf 'Invalid profile\n' >&2; exit 64; }
[[ $stage =~ ^(account|preflight|system|user)$ ]] || { printf 'Invalid setup stage\n' >&2; exit 64; }
trap 'matwork_exit=$?; printf "Runtime setup failed in stage %s at line %s (exit %s).\n" "$stage" "$LINENO" "$matwork_exit" >&2; exit "$matwork_exit"' ERR

if [[ $stage == account || $stage == system ]]; then
    [[ $(id -u) == 0 ]] || { printf 'System stages must run as WSL root\n' >&2; exit 1; }
    # shellcheck disable=SC1091
    source /etc/os-release
    [[ ${ID:-} == ubuntu && ${VERSION_ID:-} == 24.04 ]] || { printf 'This runtime release requires Ubuntu 24.04\n' >&2; exit 1; }
    [[ ! -L /opt/matwork && ! -L $venv ]] || { printf 'Runtime directories cannot be symlinks\n' >&2; exit 1; }
    if [[ $stage == account ]]; then
        if ! getent passwd "$owner" >/dev/null; then
            useradd --create-home --shell /bin/bash "$owner"
        fi
        matwork_uid=$(id -u "$owner")
        matwork_gid=$(id -g "$owner")
        [[ $matwork_uid -ne 0 ]] || { printf 'The runtime account must not map to UID 0\n' >&2; exit 1; }
        matwork_home=$(getent passwd "$owner" | cut -d: -f6)
        [[ $matwork_home == /* && -d $matwork_home && $(stat -c %u "$matwork_home") == "$matwork_uid" ]] || { printf 'Runtime account requires its own existing home directory\n' >&2; exit 1; }
        install -d -m 0755 /opt/matwork
        if [[ -e $venv ]]; then
            [[ -d $venv && $(stat -c %u "$venv") == "$matwork_uid" ]] || { printf 'Existing runtime belongs to another account; it will not be overwritten\n' >&2; exit 1; }
        else
            install -d -m 0755 -o "$matwork_uid" -g "$matwork_gid" "$venv"
            printf '{"managed_by":"MatWorkbench","schema_version":"1.0"}\n' > "$venv/.matwork-managed"
            chown "$matwork_uid:$matwork_gid" "$venv/.matwork-managed"
        fi
        printf 'Dedicated Linux account and runtime directory verified; default WSL user unchanged.\n'
        exit 0
    fi
    command -v flock >/dev/null || { printf 'Ubuntu util-linux/flock is required\n' >&2; exit 1; }
    exec 9>/var/lock/matwork-runtime-system.lock
    flock -w 1800 9
    export DEBIAN_FRONTEND=noninteractive
    apt-get -o DPkg::Lock::Timeout=1800 update
    # Install missing official Ubuntu packages, without requesting upgrades of
    # already-installed engines or a distribution-wide apt upgrade.
    apt-get -o DPkg::Lock::Timeout=1800 install --yes --no-upgrade --no-install-recommends \
        ca-certificates python3 python3-venv python3-dev gcc lammps openmpi-bin
    qe_helper="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/setup_qe.sh"
    [[ -f $qe_helper ]] || { printf 'Bundled QE source-build helper is missing\n' >&2; exit 1; }
    /bin/bash "$qe_helper" --stage system --owner "$owner" --jobs 8
    { command -v lmp >/dev/null || command -v lammps >/dev/null; }
    command -v mpirun >/dev/null
    printf 'Official Ubuntu LAMMPS/MPI and fixed QE source-build prerequisites verified.\n'
    exit 0
fi

[[ $(id -un) == "$owner" && $(id -u) -ne 0 ]] || { printf 'User stages must run as the dedicated non-root account\n' >&2; exit 1; }
matwork_home=$(getent passwd "$owner" | cut -d: -f6)
[[ -d $matwork_home && -w $venv && ! -L $venv ]] || { printf 'Runtime account cannot safely access its home/environment\n' >&2; exit 1; }
cd "$matwork_home"
mkdir -p "$matwork_home/.cache/matwork"
exec 8>"$matwork_home/.cache/matwork/runtime-setup.lock"
flock -w 1800 8

if [[ $stage == preflight ]]; then
    if [[ -x $venv/bin/python ]]; then
        "$venv/bin/python" - "$venv/bin/verdi" "$venv/.matwork-managed" <<'PY'
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

if importlib.util.find_spec('matwork') is None and not Path(sys.argv[2]).is_file():
    raise SystemExit('Existing Python environment is not a managed MatWorkbench runtime; refusing to overwrite it')
if importlib.util.find_spec('psutil') is not None:
    import psutil
    for process in psutil.process_iter(['uids', 'name']):
        identity = process.info.get('uids')
        if identity and identity.real == os.getuid() and process.info.get('name') in {'pw.x', 'lmp', 'lammps', 'mpirun', 'orted', 'prted'}:
            raise SystemExit('Scientific engine/MPI processes are still active under the runtime account; runtime update refused')
if importlib.util.find_spec('aiida') is None:
    print('Prior MatWorkbench installation has no AiiDA yet; package repair may proceed')
    raise SystemExit(0)
from aiida import orm, profile_context
from aiida.manage.configuration import get_config
from aiida.engine.daemon.client import get_daemon_client
profiles = list(get_config(create=True).profile_names)
running_daemons = []
for name in profiles:
    with profile_context(name):
        active = orm.QueryBuilder().append(orm.ProcessNode, filters={
            'attributes.process_state': {'in': ['created', 'running', 'waiting']}
        }).count()
        if active:
            raise SystemExit('Active AiiDA processes exist; finish or cancel them before changing the runtime')
        daemon = get_daemon_client()
        # AiiDA2.9's is_daemon_running only parses the PID file. A WSL
        # reboot can leave it stale; do not block an idle repair on an RPC
        # stop against a dead daemon, and never kill that numeric PID.
        # initialize later uses AiiDA's official stale-file cleanup/start.
        if daemon.is_daemon_running and not daemon._is_pid_file_stale:
            running_daemons.append(name)
for name in running_daemons:
    subprocess.run([sys.argv[1], '--profile', name, 'daemon', 'stop'], check=True)
print('Existing AiiDA profiles have no active processes; idle daemons stopped before installation')
PY
    elif [[ -e $venv/pyvenv.cfg ]]; then
        if [[ ! -f $venv/.matwork-managed ]]; then
            printf 'Existing unmanaged environment is incomplete; refusing to overwrite it.\n' >&2
            exit 1
        fi
        printf 'Managed partial installation detected; setup will repair its virtual environment.\n'
    fi
    printf 'Runtime update preflight passed.\n'
    exit 0
fi

[[ -f $wheel && $wheel == /* && $wheel == *.whl ]] || { printf 'A real absolute bundled wheel path is required\n' >&2; exit 1; }
[[ -z $constraints || ( $constraints == /* && -f $constraints ) ]] || { printf 'Constraints file is missing\n' >&2; exit 1; }
python3 -m venv "$venv"
pip_args=(--disable-pip-version-check --no-input --timeout 120 --retries 10 install --upgrade --index-url https://pypi.org/simple)
if [[ -n $constraints ]]; then
    pip_args+=(--constraint "$constraints")
else
    printf 'No constraints file supplied; dependency ranges are resolved and actual versions will be recorded.\n'
fi
"$venv/bin/python" -m pip "${pip_args[@]}" --report "$venv/.matwork-dependency-install.json" "${wheel}[aiida]"
# A preview repair can carry different bytes under the same 0.1.0 version.
# Resolve dependencies above, then replace only our local control package so
# pip cannot silently retain an older same-version build and stamp a new hash.
"$venv/bin/python" -m pip --disable-pip-version-check --no-input install \
    --no-index --no-deps --force-reinstall --report "$venv/.matwork-control-install.json" "$wheel"
"$venv/bin/python" -m pip check
qe_helper="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/setup_qe.sh"
[[ -f $qe_helper ]] || { printf 'Bundled QE source-build helper is missing\n' >&2; exit 1; }
/bin/bash "$qe_helper" --stage build --owner "$owner" --jobs 8
"$venv/bin/python" -m matwork.aiida_worker --profile "$profile" initialize
"$venv/bin/python" - "$wheel" "$profile" "$venv" <<'PY'
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

source, profile, environment = sys.argv[1:]
packages = {entry.metadata['Name']: entry.version for entry in importlib.metadata.distributions() if entry.metadata.get('Name')}
apt = subprocess.check_output(['dpkg-query', '-W', '-f=${Package}=${Version}\n', 'lammps', 'openmpi-bin', 'gfortran', 'cmake', 'libfftw3-dev', 'libopenblas-dev', 'liblapack-dev'], text=True)
qe_manifest_path = Path('/opt/matwork/engines/qe-7.6/build-manifest.json')
qe_build = json.loads(qe_manifest_path.read_text(encoding='utf-8'))
record = {'format': 'matwork-runtime-install', 'schema_version': '1.0',
          'installed_at': datetime.now(timezone.utc).isoformat(), 'profile': profile,
          'python': sys.version, 'python_executable': sys.executable,
          'wheel_name': Path(source).name, 'wheel_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
          'packages': packages, 'apt_packages': apt.splitlines(),
          'engine_builds': {'qe': {'manifest_path': str(qe_manifest_path), 'build_manifest': qe_build}},
          'scientific_reference_calculations_passed': False}
target = Path(environment) / '.matwork-runtime.json'
temporary = target.with_suffix('.tmp')
temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
temporary.replace(target)
(Path(environment) / '.matwork-managed').write_text('{"managed_by":"MatWorkbench","schema_version":"1.0"}\n', encoding='utf-8')
print('Runtime package identities recorded. Worker health is checked by the Windows installer next.')
PY
