"""Asset FORMAT fixtures only. Tiny UPF sections are not computational models."""
import pytest

from matwork.science.assets import inspect_model_asset


def _file(tmp_path, text, name="asset.dat"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _upf(element="Si"):
    return f'''<UPF version="2.0.1"><PP_HEADER element="{element} " pseudo_type="NC" functional="PBE" z_valence="4.0" wfc_cutoff="40" rho_cutoff="160"/>
<PP_MESH/><PP_LOCAL/><PP_RHOATOM/></UPF>'''


def test_upf_content_element_checks_are_independent_of_filename(tmp_path):
    report = inspect_model_asset(_file(tmp_path, _upf(), "not_upf.bin"), "pseudopotential", "Si")
    assert report["element"] == "Si" and report["functional"] == "PBE"
    assert report["wfc_cutoff_ry"] == 40
    assert report["engine_numerical_validation_required"] is True
    with pytest.raises(ValueError, match="不能映射"):
        inspect_model_asset(_file(tmp_path, _upf("C")), "pseudopotential", "Si")
    with pytest.raises(ValueError, match="PP_HEADER"):
        inspect_model_asset(_file(tmp_path, "this is not a potential", "Si.UPF"), "pseudopotential", "Si")
    with pytest.raises(ValueError, match="PP_LOCAL"):
        inspect_model_asset(_file(tmp_path, _upf().replace("<PP_LOCAL/>", "")), "pseudopotential", "Si")


def test_legacy_upf_header_and_unknown_element(tmp_path):
    legacy = "<PP_HEADER>\n0 Version Number\nSi Element\n</PP_HEADER>\n<PP_MESH/><PP_LOCAL/><PP_RHOATOM/>"
    assert inspect_model_asset(_file(tmp_path, legacy), "pseudopotential", "Si")["legacy_header"]
    with pytest.raises(ValueError, match="化学元素"):
        inspect_model_asset(_file(tmp_path, legacy.replace("Si Element", "XX Element")), "pseudopotential", "Si")


def test_legacy_upf_preserves_component_functional_and_valence(tmp_path):
    text = ('<PP_HEADER>\n0 Version Number\nB Element\nUS Ultrasoft pseudopotential\n'
            'SLA PW PBX PBC PBE Exchange-Correlation functional\n3.0 Z valence\n'
            '40.0 320.0 Suggested cutoff for wfc and rho\n</PP_HEADER>\n'
            '<PP_MESH/><PP_LOCAL/><PP_RHOATOM/>')
    value = inspect_model_asset(_file(tmp_path, text), 'pseudopotential', 'B')
    assert value['functional'] == 'SLA PW PBX PBC'
    assert value['pseudo_type'] == 'US' and value['z_valence'] == 3
    assert value['rho_cutoff_ry'] == 320


# Parameter syntax follows LAMMPS's public Si.sw example. This fixture is only
# exercised by the format checker and is never submitted to an engine.
_SW = "# UNITS: metal\nSi Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0\n"


def test_sw_requires_content_units_and_correct_element_triple(tmp_path):
    report = inspect_model_asset(_file(tmp_path, _SW), "potential", "Si")
    assert report["units"] == "metal" and report["elements"] == ["Si"]
    assert report["engine_numerical_validation_required"]
    for bad in (_SW.replace("metal", "real"), _SW.replace("# UNITS: metal", "# unknown units")):
        with pytest.raises(ValueError, match="单位|UNITS"):
            inspect_model_asset(_file(tmp_path, bad), "potential", "Si")
    with pytest.raises(ValueError, match="参数记录"):
        inspect_model_asset(_file(tmp_path, _SW.replace("Si Si Si", "C C C")), "potential", "Si")
    with pytest.raises(ValueError, match="完整记录"):
        inspect_model_asset(_file(tmp_path, _SW + "Si Si"), "potential", "Si")
    with pytest.raises(ValueError, match="重复"):
        inspect_model_asset(_file(tmp_path, _SW + _SW), "potential", "Si")
    with pytest.raises(ValueError, match="非有限|格式"):
        inspect_model_asset(_file(tmp_path, _SW.replace("2.1683", "1e309")), "potential", "Si")


def test_missing_empty_and_binary_assets_are_not_valid_models(tmp_path):
    with pytest.raises(ValueError, match="不存在"):
        inspect_model_asset(tmp_path / "missing.UPF", "pseudopotential", "Si")
    with pytest.raises(ValueError, match="非空"):
        inspect_model_asset(_file(tmp_path, ""), "potential", "Si")
    path = tmp_path / "binary.UPF"
    path.write_bytes(b"Si\0Si")
    with pytest.raises(ValueError, match="NUL"):
        inspect_model_asset(path, "pseudopotential", "Si")
