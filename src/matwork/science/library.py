"""Versioned, offline simulation data with immutable upstream identities."""
from __future__ import annotations

import copy
import hashlib
import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path


def library_root():
    return Path(str(files('matwork').joinpath('resources/library')))


@lru_cache(maxsize=1)
def _manifest():
    path = library_root() / 'manifest.json'
    if not path.exists():
        return {'items': [], 'excluded': [], 'schema_version': 1}
    return json.loads(path.read_text(encoding='utf-8'))


def catalog():
    from ase.data import chemical_symbols
    result = copy.deepcopy(_manifest())
    result['coverage'] = [{'atomic_number': number, 'element': symbol,
        'functional_options': sorted({item['functional'] for item in result['items']
                                      if item['element'] == symbol and item.get('functional')}),
        'file_count': sum(item['element'] == symbol and item['kind'] == 'pseudopotential' for item in result['items'])}
        for number, symbol in enumerate(chemical_symbols[1:], 1)]
    result['md_scope'] = 'Current executable MD template: elemental Si, Stillinger–Weber only'
    return result


def canonical_functional(value):
    compact = ''.join(str(value).upper().split())
    return {'PBE': 'PBE', 'SLAPWPBXPBC': 'PBE', 'SLAPWPBEPBE': 'PBE', 'PBESOL': 'PBESOL', 'SLAPWPSXPSC': 'PBESOL',
            'PW': 'PW', 'LDA-PW': 'PW', 'SLAPWNOGXNOGC': 'PW',
            'PZ': 'PZ', 'SLAPZNOGXNOGC': 'PZ'}.get(compact)


@lru_cache(maxsize=1)
def _by_hash():
    return {item['sha256']: item for item in _manifest()['items']}


def cutoff_metadata(checksum):
    record = _by_hash().get(checksum)
    if not record or record['kind'] != 'pseudopotential':
        return {}
    value = record.get('cutoff_hints_ry', {}).get('normal')
    data = {'builtin_library_id': record['id'], 'library_source_url': record['report_url'],
            'cutoff_source': record.get('cutoff_source_label', 'PseudoDojo validation report; wavefunction Ha converted to Ry'),
            'rho_cutoff_source': ('SSSP official density cutoff (Ry); requires target-specific convergence tests'
                                 if 'rho_cutoff_ry' in record else
                                 'NC 4×wavefunction engineering starting estimate; requires convergence tests'),
            'library_cautions': record.get('cautions', [])}
    if value:
        data.update(wfc_cutoff_ry=value, rho_cutoff_ry=record.get('rho_cutoff_ry', 4 * value))
    return data


def verified_item(identity):
    record = next((item for item in _manifest()['items'] if item['id'] == identity), None)
    if record is None:
        raise ValueError('内置资料编号不存在')
    root = library_root().resolve()
    path = (root / record['path']).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != record['size_bytes']:
        raise ValueError('内置资料文件缺失或大小不符，请修复安装')
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != record['sha256']:
            raise ValueError('内置资料校验失败，请修复安装')
    return copy.deepcopy(record), path


def matched_ids(structure, functional, *, selected_ids=None, family=None):
    xc = canonical_functional(functional)
    if xc is None:
        raise ValueError('内置赝势自动匹配支持PBE、PBEsol、LDA-PW；其他方法需另行核对配套赝势')
    items = [item for item in _manifest()['items'] if (selected_ids is None or item['id'] in selected_ids)
             and (not family or (item['id'].startswith('sssp-') if family == 'sssp' else item['id'].startswith('nc-sr-')))]
    labels = {site.species_label or site.symbol: site.symbol for site in structure.sites}
    passivation = structure.metadata.get('passivation')
    special = passivation.get('label') if isinstance(passivation, dict) else None
    result, missing = {}, []
    for label, symbol in labels.items():
        if (symbol == 'H' and label != symbol) or label == special:
            missing.append(label + '（特殊钝化物种需专用赝势）')
            continue
        candidates = [item for item in items if item['element'] == symbol and item.get('functional') == xc]
        if selected_ids is not None and len(candidates) > 1:
            raise ValueError(f'{symbol}选中了多个赝势，请保留一个后再回填')
        record = candidates[0] if candidates else None
        if record:
            result[label] = record['id']
        else:
            missing.append(label)
    return result, missing
