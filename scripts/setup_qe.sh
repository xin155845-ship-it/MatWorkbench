#!/usr/bin/env bash
# Build the fixed official CPU/MPI QE release without replacing Ubuntu packages.
# No scientific calculation, daemon stop, WSL shutdown or reboot is performed.
set -euo pipefail

version='7.6'
source_commit='9f93ddec427d2b9a45bb72d828c6d324f62fcabd'
source_url="https://gitlab.com/QEF/q-e/-/archive/$source_commit/q-e-$source_commit.tar.gz"
# Filled from the release archive after its Git blobs are checked against QEF's
# official commit tree. This is a product pin, not a claimed upstream signature.
source_sha256='103c721557c7f1bd96ec62e158e2bd4eb0c9c4e2033bc70b14822e2c52889fa8'
stage='build'
owner='matwork'
jobs='8'
archive=''
while (($#)); do
    case "$1" in
        --stage|--owner|--jobs|--archive)
            (($# >= 2)) || { printf 'Missing argument\n' >&2; exit 64; }
            case "$1" in
                --stage) stage=$2 ;; --owner) owner=$2 ;; --jobs) jobs=$2 ;; --archive) archive=$2 ;;
            esac
            shift 2 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 64 ;;
    esac
done
[[ $stage == system || $stage == fetch || $stage == build ]] || exit 64
[[ $owner =~ ^[a-z_][a-z0-9_-]{0,30}$ && $owner != root ]] || exit 64
[[ $jobs =~ ^[1-8]$ ]] || { printf 'Build jobs must be1-8\n' >&2; exit 64; }
prefix="/opt/matwork/engines/qe-$version"

run() { printf '+ '; printf '%q ' "$@"; printf '\n'; "$@"; }
if [[ $stage == system ]]; then
    [[ $EUID == 0 ]] || { printf 'System stage requires root\n' >&2; exit 1; }
    id "$owner" >/dev/null
    if [[ -d $prefix/bin && ! -f $prefix/build-manifest.json ]]; then
        printf 'Unmanaged engine directory exists; refusing to overwrite it\n' >&2
        exit 1
    fi
    run install -d -m 0755 -o "$owner" -g "$(id -gn "$owner")" "$prefix" "$prefix/build-logs"
    exec > >(tee -a "$prefix/build-logs/system.log") 2>&1
    export DEBIAN_FRONTEND=noninteractive
    run apt-get install -y --no-install-recommends --no-upgrade build-essential gfortran cmake ninja-build \
        libopenmpi-dev openmpi-bin libfftw3-dev libopenblas-dev liblapack-dev git ca-certificates curl
    exit 0
fi
[[ $EUID != 0 && $(id -un) == "$owner" ]] || { printf 'Build/fetch must use the dedicated Linux user\n' >&2; exit 1; }
[[ -d $prefix && -w $prefix ]] || { printf 'Run the system stage first\n' >&2; exit 1; }
cache="$HOME/.cache/matwork/qe-$version"
mkdir -p "$cache" "$prefix/build-logs"
exec 9>"$cache/build.lock"
flock -w 30 9 || { printf 'Another QE build is active\n' >&2; exit 1; }
log="$prefix/build-logs/${stage}-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$log") 2>&1
trap 'code=$?; printf "QE helper failed: stage=%s line=%s exit=%s log=%s\n" "$stage" "$LINENO" "$code" "$log" >&2; exit "$code"' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

self_sha=$(sha256sum "$0" | cut -d ' ' -f 1)
if [[ $stage == build && -f $prefix/build-manifest.json && -x $prefix/bin/pw.x ]]; then
    if python3 - "$prefix" "$source_sha256" "$self_sha" "$source_commit" "$source_url" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
source, script, commit, url = sys.argv[2:]
record = json.loads((root / 'build-manifest.json').read_text())
binary = root / 'bin/pw.x'
valid = (record.get('format') == 'matwork-qe-build' and record.get('schema_version') == '1.0'
         and record.get('version') == '7.6' and record.get('source_commit') == commit
         and record.get('source_url') == url and record.get('binary_path') == str(binary)
         and record.get('source_sha256') == source and record.get('script_sha256') == script
         and record.get('binary_sha256') == hashlib.sha256(binary.read_bytes()).hexdigest())
raise SystemExit(0 if valid else 1)
PY
    then
        printf 'Existing managed QE binary matches source, helper and binary hashes\n'
        exit 0
    fi
fi

# Exact commits are the gitlinks in the official qe-7.6 parent commit.
modules=(devxlib mbd)
module_urls=('https://gitlab.com/max-centre/components/devicexlib.git' \
    'https://github.com/libmbd/libmbd.git')
module_commits=('a6b89ef77b1ceda48e967921f1f5488d2df9226d' \
    '89a3cc199c0a200c9f0f688c3229ef6b9a8d63bd')
mkdir -p "$cache/submodules"
for index in "${!modules[@]}"; do
    name=${modules[$index]}; url=${module_urls[$index]}; commit=${module_commits[$index]}
    directory="$cache/submodules/$name"
    if [[ ! -d $directory/.git ]]; then
        [[ ! -e $directory ]] || { printf 'Unmanaged submodule cache: %s\n' "$directory" >&2; exit 1; }
        run git init "$directory"
        run git -C "$directory" remote add origin "$url"
    fi
    [[ $(git -C "$directory" remote get-url origin) == "$url" ]] || exit 1
    if ! git -C "$directory" cat-file -e "$commit^{commit}" 2>/dev/null; then
        run git -C "$directory" -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=120 \
            fetch --depth 1 --no-tags origin "$commit"
    fi
    if [[ $(git -C "$directory" rev-parse --verify HEAD 2>/dev/null || true) != "$commit" ]]; then
        run git -C "$directory" checkout --detach "$commit"
    fi
    [[ $(git -C "$directory" rev-parse HEAD) == "$commit" ]] || exit 1
    run git -C "$directory" diff --exit-code
    run git -C "$directory" diff --cached --exit-code
    run git -C "$directory" fsck --no-reflogs
done
if [[ $stage == fetch ]]; then
    printf 'Pinned external source commits verified; no binary built yet\n'
    exit 0
fi
[[ $source_sha256 =~ ^[a-f0-9]{64}$ ]] || { printf 'Official source archive has not been pinned yet\n' >&2; exit 1; }
if [[ -z $archive ]]; then
    archive="$cache/qe-$version.tar.gz"
    if [[ ! -f $archive ]] || [[ $(sha256sum "$archive" | cut -d ' ' -f 1) != "$source_sha256" ]]; then
        run curl --fail --location --proto '=https' --tlsv1.2 --retry 3 --connect-timeout 30 --max-time 1800 \
            --output "$archive.partial" "$source_url"
        printf '%s  %s\n' "$source_sha256" "$archive.partial" | sha256sum --check -
        mv -- "$archive.partial" "$archive"
    fi
fi
[[ -f $archive && $archive == /* ]] || exit 1
printf '%s  %s\n' "$source_sha256" "$archive" | sha256sum --check -
source_dir="$cache/source"
run python3 - "$archive" "$source_dir" "$source_sha256" "$source_commit" <<'PY'
import os, sys, tarfile, tempfile
from pathlib import Path
archive, target = Path(sys.argv[1]), Path(sys.argv[2])
digest, commit = sys.argv[3:]
marker = target / '.matwork-source-sha256'
if target.exists():
    if not marker.is_file() or marker.read_text().strip() != digest:
        raise ValueError('Existing source tree has a different/unverified archive identity')
else:
    staging = Path(tempfile.mkdtemp(prefix='extract-', dir=target.parent))
    with tarfile.open(archive, 'r:gz') as handle:
        handle.extractall(staging, filter='data')
    roots = list(staging.iterdir())
    if len(roots) != 1 or roots[0].name != 'q-e-' + commit:
        raise ValueError('Unexpected official source archive root')
    (roots[0] / marker.name).write_text(digest + '\n')
    os.replace(roots[0], target)
    staging.rmdir()
PY
for index in "${!modules[@]}"; do
    name=${modules[$index]}; commit=${module_commits[$index]}
    destination="$source_dir/external/$name"
    if [[ ! -d $destination/.git ]]; then
        mkdir -p "$destination"
        run cp -a "$cache/submodules/$name/." "$destination/"
    fi
    [[ $(git -C "$destination" rev-parse HEAD) == "$commit" ]] || exit 1
    run git -C "$destination" diff --exit-code
    run git -C "$destination" diff --cached --exit-code
done
build_dir="$source_dir"
# Upstream's PW-only make target avoids configuring unused Wannier90 sources.
# Generated make.inc/configure logs remain in the managed build tree.
cd "$source_dir"
if [[ -f make.inc && $(cat .matwork-build-helper-sha256 2>/dev/null || true) != "$self_sha" ]]; then
    run make -C "$source_dir" clean
fi
# Let upstream detect FFTW3 and select both its library and preprocessing macro.
# Defining FFT_LIBS alone bypasses that detection in the official configure.
configure=(env MPIF90=mpifort F90=gfortran CC=mpicc BLAS_LIBS=-lopenblas LAPACK_LIBS=-lopenblas \
    ./configure --prefix="$prefix" --enable-parallel --enable-openmp --with-scalapack=no --with-libxc=no --with-fox=no)
run "${configure[@]}"
grep -q -- '-D__FFTW3' make.inc || { printf 'System FFTW3 detection failed\n' >&2; exit 1; }
printf '%s\n' "$self_sha" > .matwork-build-helper-sha256
for index in "${!modules[@]}"; do
    [[ $(git -C "$source_dir/external/${modules[$index]}" rev-parse HEAD) == "${module_commits[$index]}" ]] || exit 1
done
run make -C "$build_dir" -j "$jobs" pw
run ldd "$build_dir/bin/pw.x"
if ldd "$build_dir/bin/pw.x" | grep -q 'not found'; then exit 1; fi
# QE does not implement a help/version flag. Empty stdin probes only startup;
# the expected missing-input rejection is recorded, never called a calculation.
probe_log="$prefix/build-logs/binary-startup.txt"
if run timeout 20 "$build_dir/bin/pw.x" </dev/null >"$probe_log" 2>&1; then
    probe_rc=0
else
    probe_rc=$?
fi
cat "$probe_log"
[[ $probe_rc == 1 ]] && grep -Eq 'Program PWSCF v\.7\.6' "$probe_log" \
    && grep -Fq 'could not find namelist &control' "$probe_log" \
    || { printf 'Unexpected startup probe result: exit=%s\n' "$probe_rc" >&2; exit 1; }
mkdir -p "$prefix/bin"
run install -m 0755 "$build_dir/bin/pw.x" "$prefix/bin/pw.x.new"
mv -- "$prefix/bin/pw.x.new" "$prefix/bin/pw.x"
run python3 - "$prefix" "$source_url" "$source_commit" "$source_sha256" "$self_sha" "$source_dir" "$build_dir" "$log" "$jobs" <<'PY'
from datetime import datetime, timezone
import hashlib, json, subprocess, sys
from pathlib import Path
prefix, url, commit, source_sha, script_sha, source, build, log, jobs = sys.argv[1:]
root, source, build = Path(prefix), Path(source), Path(build)
def output(*command):
    return subprocess.check_output(command, text=True).strip()
submodules = []
for name in ('devxlib', 'mbd'):
    path = source / 'external' / name
    archive = subprocess.check_output(['git', '-C', str(path), 'archive', '--format=tar', 'HEAD'])
    submodules.append({'name': name, 'source_url': output('git', '-C', str(path), 'remote', 'get-url', 'origin'),
                      'source_commit': output('git', '-C', str(path), 'rev-parse', 'HEAD'),
                      'source_tree': output('git', '-C', str(path), 'rev-parse', 'HEAD^{tree}'),
                      'archive_sha256': hashlib.sha256(archive).hexdigest()})
binary = root / 'bin/pw.x'
record = {'format': 'matwork-qe-build', 'schema_version': '1.0', 'version': '7.6',
          'source_commit': commit, 'source_url': url, 'source_sha256': source_sha,
          'script_sha256': script_sha, 'binary_path': str(binary),
          'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
          'built_at': datetime.now(timezone.utc).isoformat(), 'build_user': output('id', '-un'),
          'build_jobs': int(jobs), 'build_log': log, 'submodules': submodules,
          'compiler_version': output('gfortran', '--version'), 'cmake_version': output('cmake', '--version'),
          'libraries': output('ldd', str(binary)),
          'make_inc_sha256': hashlib.sha256((build / 'make.inc').read_bytes()).hexdigest(),
          'startup_probe': {'returncode': 1, 'expected_rejection': 'missing_input_namelist_control',
                            'scientific_calculation': False,
                            'output': (root / 'build-logs/binary-startup.txt').read_text()},
          'build_commands': ['Full exact argv and stdout/stderr are recorded in build_log',
                             'make -C ' + str(build) + ' -j ' + jobs + ' pw'],
          'scientific_calculations_passed': False, 'scope': 'build_link_and_startup_only'}
temporary = root / 'build-manifest.json.tmp'
temporary.write_text(json.dumps(record, indent=2) + '\n')
temporary.replace(root / 'build-manifest.json')
PY
printf 'Managed QE built and startup-checked; real AiiDA scientific verification is still required\n'
