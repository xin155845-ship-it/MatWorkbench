"""Cross-component provenance contracts; these do not execute a DFT calculation."""
import re
from pathlib import Path

from matwork import aiida_worker

ROOT = Path(__file__).resolve().parents[1]


def shell_literal(source, name):
    match = re.search(rf'(?m)^{name}=([\'"])(.*?)\1\s*$', source)
    assert match, f"Missing fixed shell setting {name}"
    return match.group(2)


def test_installer_and_worker_accept_the_identical_official_source_bytes():
    source = (ROOT / "scripts/setup_qe.sh").read_text(encoding="utf-8")
    commit = shell_literal(source, "source_commit")
    url = shell_literal(source, "source_url").replace("${source_commit}", commit).replace("$source_commit", commit)
    assert commit == aiida_worker._QE_SOURCE_COMMIT
    assert url == aiida_worker._QE_SOURCE_URL
    assert shell_literal(source, "source_sha256") == aiida_worker._QE_SOURCE_SHA256
    version = shell_literal(source, "version")
    prefix = shell_literal(source, "prefix").replace("${version}", version).replace("$version", version)
    assert prefix == aiida_worker._QE_INSTALL_ROOT.as_posix()


def test_source_builder_is_in_the_distributed_runtime_resource_set():
    spec = (ROOT / "scripts/MatWorkbench.spec").read_text(encoding="utf-8")
    assert re.search(r'"scripts"\s*/\s*"setup_qe\.sh"', spec)
