"""Maintainer-only acquisition of versioned official data, never run at app startup.

No archive paths are extracted. Only bounded, inspected UPF files and matching
JSON metadata enter the distribution; upstream programs are not executed.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'src/matwork/resources/library'
CACHE = ROOT / '.cache/library-downloads'
TABLES = [('nc-sr-05_pbe_standard', 'PBE', '0.5'),
          ('nc-sr-04_pbesol_standard', 'PBESOL', '0.4'),
          ('nc-sr-04_pw_standard', 'PW', '0.4')]


def download(client, url):
    target = CACHE / hashlib.sha256(url.encode()).hexdigest()
    if not target.exists():
        print('Downloading', url, flush=True)
        for attempt in range(3):
            content = bytearray()
            try:
                with client.stream('GET', url) as response:
                    response.raise_for_status()
                    for chunk in response.iter_bytes():
                        content.extend(chunk)
                        if len(content) > 150 * 1024**2:
                            raise ValueError('Download exceeds release-data bound')
                break
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                time.sleep(2)
        target.write_bytes(content)
    return target.read_bytes()


def members(data, suffix):
    result = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as archive:
        for member in archive:
            basename = Path(member.name).name
            if not member.isfile() or not re.fullmatch(r'[A-Z][a-z]?\.' + suffix + r'(?:\.gz)?', basename):
                continue
            if member.size > 64 * 1024**2:
                raise ValueError('Oversized archive member')
            value = archive.extractfile(member).read()
            if basename.endswith('.gz'):
                with gzip.GzipFile(fileobj=io.BytesIO(value)) as stream:
                    value = stream.read(64 * 1024**2 + 1)
                if len(value) > 64 * 1024**2:
                    raise ValueError('Oversized compressed member')
            symbol = basename.split('.')[0]
            if symbol in result:
                raise ValueError('Duplicate element in archive')
            result[symbol] = value
    return result


def main():
    from matwork.science.assets import _upf
    DEST.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    records, archives, exclusions = [], [], []
    with httpx.Client(timeout=120, follow_redirects=True, limits=httpx.Limits(max_keepalive_connections=0)) as client:
        for table, xc, version in TABLES:
            base = f'https://www.pseudo-dojo.org/pseudos/{table}'
            upf_archive = download(client, base + '_upf.tgz')
            report_archive = download(client, base + '_djrepo.tgz')
            pseudos, reports = members(upf_archive, 'upf'), members(report_archive, 'djrepo')
            archives.append({'table': table, 'upf_url': base + '_upf.tgz',
                             'upf_sha256': hashlib.sha256(upf_archive).hexdigest(),
                             'report_url': base + '_djrepo.tgz',
                             'report_sha256': hashlib.sha256(report_archive).hexdigest()})
            print(table, len(pseudos), 'UPF files', flush=True)
            folder = DEST / table
            folder.mkdir(exist_ok=True)
            for symbol, content in sorted(pseudos.items()):
                report = json.loads(reports.get(symbol, b'{}'))
                expected = report.get('md5_upf')
                if not expected or hashlib.md5(content).hexdigest() != expected:
                    exclusions.append({'table': table, 'element': symbol, 'reason': 'UPF does not match available report MD5'})
                    continue
                inspected = _upf(content.decode('utf-8'), symbol)
                functional = inspected.get('functional', '').upper().replace(' ', '')
                aliases = {'PBE': {'PBE', 'SLAPWPBXPBC'}, 'PBESOL': {'PBESOL', 'SLAPWPSXPSC'},
                           'PW': {'PW', 'SLAPWNOGXNOGC'}}
                if functional not in aliases[xc] or inspected.get('pseudo_type') != 'NC':
                    exclusions.append({'table': table, 'element': symbol, 'reason': 'Functional/type mismatch'})
                    continue
                hints = {quality: float(info['ecut']) * 2 for quality, info in report.get('hints', {}).items()
                         if isinstance(info, dict) and isinstance(info.get('ecut'), (int, float)) and 0 < info['ecut'] < 1000}
                relative = f'{table}/{symbol}.upf'
                (DEST / relative).write_bytes(content)
                records.append({'id': f'{table}-{symbol}', 'element': symbol, 'kind': 'pseudopotential',
                    'name': f'{symbol} · PseudoDojo {version} {xc} NC', 'functional': xc,
                    'family': table, 'version': version, 'accuracy': 'standard', 'relativistic': 'scalar',
                    'path': relative, 'sha256': hashlib.sha256(content).hexdigest(), 'size_bytes': len(content),
                    'upstream_md5': expected, 'z_valence': inspected.get('z_valence'),
                    'cutoff_hints_ry': hints, 'cutoff_source_unit': 'Ha', 'cutoff_conversion': 'Ry = 2 * Ha',
                    'density_cutoff_policy': '4 * wavefunction cutoff is an NC starting estimate, not a Dojo density convergence result',
                    'source_url': base + '/' + symbol + '.upf.gz', 'report_url': base + '/' + symbol + '.html',
                    'report_data_url': base + '/' + symbol + '.djrepo.gz',
                    'report_sha256': hashlib.sha256(reports[symbol]).hexdigest(),
                    'license': 'CC-BY-4.0', 'license_url': 'https://creativecommons.org/licenses/by/4.0/',
                    'attribution': 'PseudoDojo contributors; M. J. van Setten et al., Computer Physics Communications 226 (2018) 39–54',
                    'citation_url': 'https://doi.org/10.1016/j.cpc.2018.01.012', 'modified': False})
        license_url = 'https://creativecommons.org/licenses/by/4.0/legalcode.txt'
        (DEST / 'CC-BY-4.0.txt').write_bytes(download(client, license_url))
        source_url = 'https://raw.githubusercontent.com/lammps/lammps/stable_29Aug2024_update1/potentials/Si.sw'
        content = download(client, source_url)
        from matwork.science.assets import _sw
        _sw(content.decode(), 'Si')
        (DEST / 'Si.sw').write_bytes(content)
        (DEST / 'LAMMPS-COPYING.txt').write_bytes(download(client,
            'https://raw.githubusercontent.com/lammps/lammps/stable_29Aug2024_update1/LICENSE'))
        records.append({'id': 'lammps-si-sw-1985', 'element': 'Si', 'kind': 'potential',
                        'name': 'Si · Stillinger–Weber 1985', 'family': 'Si SW', 'functional': None,
                        'version': 'LAMMPS stable_29Aug2024_update1', 'path': 'Si.sw',
                        'sha256': hashlib.sha256(content).hexdigest(), 'size_bytes': len(content),
                        'source_url': source_url, 'license': 'GPL-2.0-or-later',
                        'license_url': 'https://github.com/lammps/lammps/blob/stable_29Aug2024_update1/LICENSE',
                        'citation_url': 'https://doi.org/10.1103/PhysRevB.31.5262',
                        'attribution': 'F. H. Stillinger and T. A. Weber; LAMMPS contributors', 'modified': False})
    manifest = {'schema_version': 1, 'acquired_at': datetime.now(timezone.utc).isoformat(),
                'source_license_statement': 'https://github.com/abinit/pseudo_dojo',
                'scope': 'Original upstream assets; numerical transferability still requires target-specific convergence tests',
                'archives': archives, 'excluded': exclusions, 'items': records}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Packaged', len(records), 'assets; excluded', len(exclusions), flush=True)


if __name__ == '__main__':
    main()
