"""Extend the offline library with MD5-verified official SSSP 1.3.0 assets."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from fetch_builtin_library import CACHE, DEST, download

BASE = 'https://archive.materialscloud.org/api/records/rcyfm-68h65/files/'
RECORD = 'https://archive.materialscloud.org/records/rcyfm-68h65'
EXPECTED = {
    'SSSP_1.3.0_PBE_efficiency.json': '3153c4b20fc90a44fba0236627525644',
    'SSSP_1.3.0_PBE_efficiency.tar.gz': 'a58f1b3373f330179fd0832c48bb9a52',
    'SSSP_1.3.0_PBEsol_efficiency.json': '84fbbbd8f67b551abaec2f8a9df86801',
    'SSSP_1.3.0_PBEsol_efficiency.tar.gz': 'b6cad0d97c86d3b43ae416d6e5d8b771',
}


def acquire(name):
    with httpx.Client(timeout=120, follow_redirects=True, limits=httpx.Limits(max_keepalive_connections=0)) as client:
        url = BASE + name + '/content'
        # Debian redistributes this exact upstream archive (both MD5 and SHA256
        # agree with its signed source descriptor). Avoid slow object storage.
        if name == 'SSSP_1.3.0_PBE_efficiency.tar.gz':
            url = 'https://deb.debian.org/debian/pool/main/q/quantum-espresso-data-sssp/quantum-espresso-data-sssp_1.3.0.orig.tar.gz'
        data = download(client, url)
    if hashlib.md5(data).hexdigest() != EXPECTED[name]:
        raise ValueError('Upstream archive/metadata checksum mismatch: ' + name)
    return name, data


def license_for(family):
    if family.startswith(('100', '031')):
        return 'GPL-2.0-or-later', 'https://www.gnu.org/licenses/old-licenses/gpl-2.0.html'
    if family in {'GBRV-1.2', 'GBRV-1.4', 'GBRV-1.5', 'Wentzcovitch'} or family.startswith('GBRV'):
        return 'GPL-3.0-only', 'https://www.gnu.org/licenses/gpl-3.0.html'
    if family.startswith('SG15'):
        return 'CC-BY-SA-4.0', 'https://creativecommons.org/licenses/by-sa/4.0/'
    if family == 'Goedecker':
        return 'CC-BY-3.0', 'https://creativecommons.org/licenses/by/3.0/'
    if family in {'Dojo', 'PseudoDojo', 'MalteSachs', 'THEOS'}:
        return 'CC-BY-4.0', 'https://creativecommons.org/licenses/by/4.0/'
    raise ValueError('Unreviewed upstream family license: ' + family)


def family_references(family, symbol):
    if family.startswith('100'):
        return ['https://doi.org/10.1016/j.commatsci.2014.07.043']
    if family.startswith('031'):
        return ['https://arxiv.org/abs/1404.3015']
    if family.startswith('GBRV'):
        return ['https://doi.org/10.1016/j.commatsci.2013.08.053']
    if family.startswith('SG15'):
        return ['https://doi.org/10.1016/j.cpc.2015.05.011']
    if family == 'Wentzcovitch':
        return ['https://doi.org/10.1016/j.commatsci.2014.07.030']
    if family == 'MalteSachs':
        return ['https://doi.org/10.13140/RG.2.2.28627.25121'] + (['https://doi.org/10.1021/acs.inorgchem.1c02578'] if symbol in {'U', 'Np'} else [])
    if family == 'Goedecker':
        return ['https://doi.org/10.1063/1.4793260']
    if family == 'THEOS':
        return []
    return ['https://doi.org/10.1016/j.cpc.2018.01.012']


def main():
    from ase.data import atomic_numbers

    from matwork.science.assets import _upf
    from matwork.science.library import canonical_functional
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-pbesol', action='store_true')
    args = parser.parse_args()
    functionals = ('PBE', 'PBEsol') if args.include_pbesol else ('PBE',)
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DEST / 'manifest.json').read_text(encoding='utf-8'))
    manifest['items'] = [item for item in manifest['items'] if not item['id'].startswith('sssp-')]
    manifest['archives'] = [item for item in manifest['archives'] if not item['table'].startswith('sssp-')]
    manifest['excluded'] = [item for item in manifest['excluded'] if not item['table'].startswith('sssp-')]
    with ThreadPoolExecutor(max_workers=2) as pool:
        blobs = dict(pool.map(acquire, [name for name in EXPECTED if args.include_pbesol or '_PBE_' in name]))
    pool_dir = DEST / 'sssp-files'
    pool_dir.mkdir(exist_ok=True)
    for xc in functionals:
        table = f'sssp-1.3.0-{xc.lower()}-efficiency'
        name = f'SSSP_1.3.0_{xc}_efficiency'
        metadata = json.loads(blobs[name + '.json'])
        members = {}
        with tarfile.open(fileobj=io.BytesIO(blobs[name + '.tar.gz']), mode='r:gz') as archive:
            for member in archive:
                if member.isfile() and member.name.lower().endswith('.upf') and member.size <= 64 * 1024**2:
                    basename = Path(member.name).name
                    if basename in members:
                        raise ValueError('Duplicate UPF basename')
                    members[basename] = archive.extractfile(member).read()
        manifest['archives'].append({'table': table, 'upf_url': BASE + name + '.tar.gz/content',
            'upf_sha256': hashlib.sha256(blobs[name + '.tar.gz']).hexdigest(),
            'upf_md5': EXPECTED[name + '.tar.gz'], 'report_url': BASE + name + '.json/content',
            'report_sha256': hashlib.sha256(blobs[name + '.json']).hexdigest()})
        (DEST / (name + '.json')).write_bytes(blobs[name + '.json'])
        for symbol, info in metadata.items():
            content = members[info['filename']]
            if hashlib.md5(content).hexdigest() != info['md5']:
                raise ValueError('UPF checksum mismatch: ' + info['filename'])
            inspected = _upf(content.decode('utf-8'), symbol)
            actual_xc = canonical_functional(inspected.get('functional'))
            if actual_xc != xc.upper():
                manifest['excluded'].append({'table': table, 'element': symbol,
                    'reason': f'UPF functional {inspected.get("functional")} does not match table {xc}; not silently overridden'})
                continue
            license_id, license_url = license_for(info['pseudopotential'])
            checksum = hashlib.sha256(content).hexdigest()
            relative = f'sssp-files/{checksum}.upf'
            (DEST / relative).write_bytes(content)
            cautions = []
            if 57 <= atomic_numbers[symbol] <= 71 or 89 <= atomic_numbers[symbol] <= 103:
                cautions.append('f电子体系须独立核对磁态、价态及DFT+U需求；当前表单未开放DFT+U。')
            if atomic_numbers[symbol] >= 49:
                cautions.append('当前执行表单未开放SOC；重元素性质需核对相对论处理的适用性。')
            manifest['items'].append({'id': table + '-' + symbol, 'element': symbol, 'kind': 'pseudopotential',
                'name': f'{symbol} · SSSP 1.3.0 {xc} {inspected.get("pseudo_type", "")}',
                'functional': xc.upper(), 'family': table, 'upstream_family': info['pseudopotential'],
                'version': '1.3.0', 'accuracy': 'efficiency', 'relativistic': inspected.get('relativistic', 'unknown'),
                'pseudo_type': inspected.get('pseudo_type'), 'path': relative, 'sha256': checksum,
                'upstream_filename': info['filename'], 'upstream_md5': info['md5'], 'size_bytes': len(content),
                'z_valence': inspected.get('z_valence'), 'cutoff_hints_ry': {'normal': info['cutoff_wfc']},
                'rho_cutoff_ry': info['cutoff_rho'], 'cutoff_source_unit': 'Ry', 'cutoff_conversion': 'none',
                'cutoff_source_label': 'SSSP 1.3.0 efficiency official table (Ry)',
                'source_url': BASE + name + '.tar.gz/content', 'report_url': 'https://sssp.materialscloud.org/',
                'report_data_url': BASE + name + '.json/content', 'license': license_id, 'license_url': license_url,
                'license_basis': 'SSSP LICENSE.txt family exceptions; its general CC-BY-4.0 grant applies to unlisted families',
                'attribution': f'G. Prandini et al.; SSSP contributors; original family {info["pseudopotential"]}; see SSSP-LICENSE.txt and original UPF header',
                'citation_url': 'https://doi.org/10.1038/s41524-018-0127-2', 'modified': False, 'cautions': cautions})
            manifest['items'][-1]['family_citation_urls'] = family_references(info['pseudopotential'], symbol)
        print(table, len(metadata), 'upstream elements inspected', flush=True)
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for remote, local in [('LICENSE.txt', 'SSSP-LICENSE.txt'), ('README.md', 'SSSP-README.md'), ('CHANGELOG.txt', 'SSSP-CHANGELOG.txt')]:
            (DEST / local).write_bytes(download(client, BASE + remote + '/content'))
        for url, name in [('https://www.gnu.org/licenses/gpl-3.0.txt', 'GPL-3.0.txt'),
                          ('https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt', 'CC-BY-SA-4.0.txt')]:
            (DEST / name).write_bytes(download(client, url))
    manifest['coverage_source'] = RECORD
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    elements = {item['element'] for item in manifest['items']}
    print('Assets', len(manifest['items']), 'elements', len(elements), 'exclusions', manifest['excluded'], flush=True)


if __name__ == '__main__':
    main()
