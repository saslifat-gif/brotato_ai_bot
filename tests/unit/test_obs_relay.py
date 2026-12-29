import json

import pytest

from tools.launch import obs_relay


def test_local_scene_keeps_ingest_and_output_separate(tmp_path):
    base = tmp_path / "local"
    obs_relay.prepare_local(base, "/test")
    config = base / "obs-studio/basic"
    source, scene = json.loads((config / "scenes/Brotato.json").read_text())["sources"]
    assert source["settings"]["input"] == "http://127.0.0.1:18497/test"
    assert scene["settings"]["items"][0]["source_uuid"] == source["uuid"]
    output = json.loads((config / "profiles/Brotato/service.json").read_text())
    assert output["settings"]["server"] == "rtmp://127.0.0.1:18498/obs"
    assert output["settings"]["use_auth"] is False


def test_reject_unrelated_sender(monkeypatch):
    monkeypatch.setattr(obs_relay.sp, "check_output", lambda *args, **kw: "127.0.0.1:18498 pid=123,")
    obs_relay.verify_sender(123)
    with pytest.raises(RuntimeError):
        obs_relay.verify_sender(12)
