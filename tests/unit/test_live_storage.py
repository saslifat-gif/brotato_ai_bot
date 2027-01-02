import gzip
import json

import pytest

pytest.importorskip('fcntl', reason='POSIX archive locks and owner checks')
from tools.launch import storage
from v4 import live_storage as logs


def write_game(runs, number, state="death"):
    session = runs / f"20261229-1000{number:02d}-test0001"
    match = session / "match-001"
    match.mkdir(parents=True)
    (session / "session.json").write_text(json.dumps({"state": state}))
    (session / "verified-game.json").write_text(json.dumps(
        {"session": session.name, "result": state}))
    (session / "integrity.json").write_text('{"reload":true}')
    (match / "status.json").write_text(json.dumps({"outcome": state}))
    path = match / "decisions.jsonl"
    path.write_bytes(('{"text":"玩家","wave_number":2}\n' * 200).encode())
    return path


@pytest.fixture()
def runs(tmp_path):
    for marker, number in (("current", 9), ("verified", 8)):
        game = write_game(tmp_path, number)
        (tmp_path / marker).write_text(game.parent.parent.name)
    return tmp_path


def test_plan_protects_pointers_unverified_interrupted_and_external_paths(runs):
    older = write_game(runs, 1, "victory")
    recent = write_game(runs, 2)
    write_game(runs, 3, "stop")
    write_game(runs, 4, "error")
    write_game(runs, 5).with_name("status.json").write_text('{"outcome":"training"}')
    (write_game(runs, 6).parent.parent / "verified-game.json").unlink()
    link = write_game(runs, 7)
    link.unlink()
    link.symlink_to(older)
    size = older.stat().st_size
    assert storage.plan(runs, size) == (2*size, [older])
    assert storage.plan(runs, 0)[1] == [older, recent]
    (runs / "current").write_text("")
    assert storage.plan(runs, 0) == (0, [])


def test_archive_round_trip_readers_and_no_overwrite(runs):
    path = write_game(runs, 1)
    data = path.read_bytes()
    archive = logs.archive_path(path)
    with logs.open_log(path) as reader:
        assert storage.compress(path, runs) == len(data) - archive.stat().st_size
        assert reader.read() == data
    assert logs.has_log(path) and not path.exists()
    assert storage.plan(runs, 0) == (0, [])
    with logs.open_log(path, "rt") as reader:
        assert reader.read() == data.decode()
    with logs.open_log(path) as reader:
        reader.seek(17)
        assert reader.read() == data[17:]
    path.write_bytes(b"new data")
    with pytest.raises(FileExistsError):
        storage.compress(path, runs)
    with logs.open_log(path) as reader:
        assert reader.read() == b"new data"
    assert gzip.decompress(archive.read_bytes()) == data


def test_verification_failure_preserves_source(runs, monkeypatch):
    path = write_game(runs, 1)
    data = path.read_bytes()
    monkeypatch.setattr(storage.hashlib, "file_digest", lambda *a: storage.hashlib.sha256(b"bad"))
    with pytest.raises(ValueError, match="verification failed"):
        storage.compress(path, runs)
    assert path.read_bytes() == data
    assert not logs.archive_path(path).exists()
    assert not list(path.parent.glob(".decisions-*"))


def test_unresolved_archive_does_not_block_other_games(runs):
    first = write_game(runs, 1)
    second = write_game(runs, 2)
    logs.archive_path(first).write_bytes(b"conflicting data")
    assert storage.plan(runs, 0)[1] == [second]
    assert first.exists()


def test_budget_applies_to_project_outputs_only(tmp_path, monkeypatch):
    models = tmp_path / "models"
    monkeypatch.setattr(logs, "MODELS", models)
    assert logs.usage(models)[0] == 0
    monkeypatch.setattr(logs, "usage", lambda _: (logs.MODEL_BUDGET, 20 * logs.GiB))
    logs.require_arena_space(tmp_path / "private-analysis")
    with pytest.raises(RuntimeError, match="Storage limit"):
        logs.require_arena_space(models / "arena/streamer/next")


def test_concurrent_change_preserves_source(runs, monkeypatch):
    path = write_game(runs, 1)
    data = path.read_bytes()
    monkeypatch.setattr(storage, "sync_directory", lambda _: path.write_bytes(data + b"late"))
    with pytest.raises(ValueError, match="changed"):
        storage.compress(path, runs)
    assert path.read_bytes() == data + b"late"


def test_admission_reserves_room_for_next_job(runs, monkeypatch):
    boundary = logs.MODEL_BUDGET - logs.GiB, logs.FREE_RESERVE + logs.GiB
    monkeypatch.setattr(logs, "usage", lambda _: boundary)
    logs.require_space(runs.parent)
    for stats in ((boundary[0]+1, boundary[1]), (boundary[0], boundary[1]-1)):
        monkeypatch.setattr(logs, "usage", lambda _: stats)
        with pytest.raises(RuntimeError, match="Storage limit"):
            logs.require_space(runs.parent)
