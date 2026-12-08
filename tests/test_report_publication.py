"""Exercise temporary/persistent publish failures without rerunning a solver."""
import pytest

from matwork.science import research_report


def test_transient_directory_lock_is_retried_with_original_payload(tmp_path, monkeypatch):
    source, destination = tmp_path / 'staging', tmp_path / 'report'
    source.mkdir()
    (source / 'evidence.json').write_text('exact original payload')
    original = research_report.os.replace
    calls, waits = [], []

    def briefly_locked(first, second):
        calls.append((first, second))
        if len(calls) == 1:
            raise PermissionError('simulated temporary Windows directory lock')
        return original(first, second)

    monkeypatch.setattr(research_report.os, 'replace', briefly_locked)
    monkeypatch.setattr(research_report.time, 'sleep', waits.append)
    research_report._publish_directory(source, destination)
    assert (destination / 'evidence.json').read_text() == 'exact original payload'
    assert len(calls) == 2 and waits == [.05] and not source.exists()


def test_persistent_failure_is_bounded_and_does_not_erase_source(tmp_path, monkeypatch):
    source, destination = tmp_path / 'staging', tmp_path / 'report'
    source.mkdir()
    (source / 'evidence.json').write_text('retained')
    calls, waits = [], []

    def locked(*args):
        calls.append(args)
        raise PermissionError('simulated permanent permissions failure')

    monkeypatch.setattr(research_report.os, 'replace', locked)
    monkeypatch.setattr(research_report.time, 'sleep', waits.append)
    with pytest.raises(PermissionError):
        research_report._publish_directory(source, destination)
    assert len(calls) == 6 and len(waits) == 5 and sum(waits) == pytest.approx(1.55)
    assert (source / 'evidence.json').read_text() == 'retained' and not destination.exists()


def test_existing_report_is_never_replaced(tmp_path):
    source, destination = tmp_path / 'staging', tmp_path / 'report'
    source.mkdir()
    destination.mkdir()
    (destination / 'evidence.json').write_text('original report')
    with pytest.raises(FileExistsError):
        research_report._publish_directory(source, destination)
    assert (destination / 'evidence.json').read_text() == 'original report' and source.exists()
