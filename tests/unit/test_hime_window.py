import pytest

from tools.launch import hime_window as hime


WINDOW = '0x12007 "哔哩哔哩直播姬": ("livehime.exe" "livehime.exe")  1644x941+0+0  +138+69'


def test_window_controls_never_target_obs_or_dialogs():
    other = '0x42 "OBS": ("obs" "obs")  1644x941+0+0\n'
    assert hime.main_window(other + WINDOW) == 0x12007
    for tree in (other, WINDOW.replace("1644x941", "502x468"), WINDOW + "\n" + WINDOW):
        with pytest.raises(RuntimeError):
            hime.main_window(tree)


def test_status_uses_service_memory_including_caches_and_preserves_swap(tmp_path):
    for name, value in {"current": 5.25*1024**3, "high": 12*1024**3, "max": 14*1024**3,
                        "swap.current": 8*1024**2}.items():
        (tmp_path/("memory."+name)).write_text(str(int(value)))
    (tmp_path/"memory.events").write_text("low 0\nhigh 4\nmax 0\noom_kill 0\n")
    line = hime.memory_line(tmp_path)
    assert "5.25 GiB" in line and "6.75 GiB below 12 GiB" in line
    assert "swap 8 MiB" in line and "high events 4, OOM kills 0" in line
    (tmp_path/"memory.high").write_text("max\n")
    assert "soft limit" not in hime.memory_line(tmp_path)


def test_missing_publisher_does_not_measure_system_ram(monkeypatch):
    monkeypatch.setattr(hime.sp, "check_output", lambda *a, **kw: "/\n")
    monkeypatch.setattr(hime, "memory_line", lambda *_: pytest.fail("Unrelated process group"))
    assert hime.memory_status() is None


def test_verification_dialog_stays_visible(monkeypatch):
    tree = WINDOW + '\n0xa (has no name): ("livehime.exe" "livehime.exe")  502x468+709+305'
    monkeypatch.setattr(hime.sp, "run", lambda *a, **kw: None)
    monkeypatch.setattr(hime.sp, "check_output", lambda *a, **kw: tree)
    monkeypatch.setattr(hime, "display_env", lambda: {})
    monkeypatch.setattr(hime.ctypes, "CDLL", lambda *args: pytest.fail("Tried to change a window"))
    with pytest.raises(RuntimeError, match="verification dialog"):
        hime.change_window(True)
