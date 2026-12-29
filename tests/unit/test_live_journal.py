"""The next action can proceed while status and telemetry wait on disk."""
import json
import threading

import pytest

from v4 import live_journal


def test_delayed_status_preserves_order_snapshot_and_terminal_drain(tmp_path, monkeypatch):
    write = live_journal._write
    started = threading.Event()
    release = threading.Event()
    names = []

    def blocked(path, text, replace):
        assert threading.current_thread() != threading.main_thread()
        names.append(path.name)
        if len(names) == 1:
            started.set()
            assert release.wait(5)
        elapsed = write(path, text, replace)
        return 554000 if len(names) == 1 else elapsed

    monkeypatch.setattr(live_journal, "_write", blocked)
    status = tmp_path / "status.json"
    status.write_text("{}")
    waves = tmp_path / "waves.jsonl"
    r = dict(outcome="training", values=[2])
    with live_journal.LiveJournal(capacity=5) as journal:
        try:
            journal.status(status, r)
            assert started.wait(2)
            journal.append(waves, r)
            r["values"].append(3)
            r["outcome"] = "victory"
            journal.status(status, r)
            journal.replace(tmp_path / "overlay.txt", "done")
            journal.append(waves, r)
            assert json.loads(status.read_text()) == {}
            assert not waves.exists()
        finally:
            release.set()
    assert names == ["status.json", "waves.jsonl", "status.json", "overlay.txt", "waves.jsonl"]
    assert json.loads(status.read_text()) == r
    assert [json.loads(l) for l in waves.read_text().splitlines()] == [
        dict(outcome="training", values=[2]), r]
    assert (tmp_path / "overlay.txt").read_text() == "done"
    assert not list(tmp_path.glob("*.tmp"))
    assert journal.metrics["peak_pending"] == journal.metrics["writes"] == 5
    assert journal.metrics["capacity_waits"] == 0
    assert journal.metrics["slow_writes"] >= 1


def test_capacity_keeps_every_record(tmp_path):
    path = tmp_path / "damage.jsonl"
    with live_journal.LiveJournal(capacity=2) as journal:
        for k in range(240):
            journal.append(path, k)
    assert journal.metrics["peak_pending"] <= 2
    assert journal.metrics["writes"] == 240
    assert list(map(int, path.read_text().splitlines())) == list(range(240))


def test_final_write_failure_surfaces_even_without_another_submit(tmp_path):
    with pytest.raises(FileNotFoundError):
        with live_journal.LiveJournal() as journal:
            journal.status(tmp_path / "missing" / "status.json", {})
    with pytest.raises(ValueError):
        live_journal.LiveJournal(0)
