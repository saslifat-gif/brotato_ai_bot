import socket
import stat

import numpy as np
import pytest

from tools.launch import decision_chat as chat


unix_socket = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="Unix datagram socket")


@pytest.fixture
def receiver(tmp_path, monkeypatch):
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix datagram socket")
    # English-only test systems may lack the laptop's CJK font.
    if not chat.FONT.is_file():
        monkeypatch.setattr(chat, "FONT", chat.BOLD)
    path = tmp_path / "chat"
    server = chat.DecisionChat(path)
    try:
        yield server
    finally:
        server.close()
    assert not path.exists()


def test_decision_position_and_expiry(receiver):
    frame = np.zeros((1080, 1920, 4), np.uint8)
    assert stat.S_IMODE(receiver.path.stat().st_mode) == 0o600
    chat.send("SMG for early waves", receiver.path)
    receiver.draw(frame, 10)
    receiver.draw(frame, 11)
    assert frame[854:1050, 30:636].any()
    assert not frame[:854].any()
    assert not frame[:, 636:].any()
    assert not frame[:, :, 3].any()
    frame.fill(0)
    receiver.draw(frame, 10 + chat.DURATION)
    assert not frame.any()


def test_queue_duplicate_and_clear(receiver):
    buf = bytearray(1920 * 1080 * 4)
    for message in ["A", "A", "B", "C"]:
        chat.send(message, receiver.path)
    receiver.draw(buf, 1)
    assert receiver.active[0] == "A"
    assert list(receiver.waiting) == ["B", "C"]
    receiver.draw(buf, 1 + chat.DURATION)
    assert receiver.active[0] == "B"
    chat.send(None, receiver.path)
    receiver.draw(buf, 10)
    assert receiver.active is None and not receiver.waiting


def test_cjk_sentences(receiver):
    if chat.FONT == chat.BOLD:
        pytest.skip("Needs CJK font")
    _, rows = chat.layout("我选全能者，开局拿冲锋枪。用高射速清掉靠近的小怪。")
    assert rows == ["我选全能者，开局拿冲锋枪。", "用高射速清掉靠近的小怪。"]


def test_reject_invalid_data(receiver):
    for text in [" ", "A"*65, "text\x00", "abc\u202e", "W"*64]:
        with pytest.raises(ValueError):
            chat.send(text, receiver.path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
        client.sendto(b"\xff", str(receiver.path))
    receiver.draw(bytearray(1920 * 1080 * 4), 1)
    assert receiver.active is None


@unix_socket
def test_missing_reader(tmp_path):
    with pytest.raises(FileNotFoundError):
        chat.send(None, tmp_path / "missing")


@unix_socket
def test_viewer_reply_waits_for_a_new_reader_and_sends_once(tmp_path, monkeypatch):
    path = tmp_path / "handoff"
    if not chat.FONT.is_file():
        monkeypatch.setattr(chat, "FONT", chat.BOLD)
    # Start with a stale socket like the one left by an interrupted match.
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as old:
        old.bind(str(path))
    opened = []
    monkeypatch.setattr(chat.time, "sleep", lambda delay: opened.append(chat.DecisionChat(path)))
    text = chat.REPLY + "hello"
    try:
        chat.send(text, path, wait_for_feed=True)
        assert len(opened) == 1
        assert opened[0].sock.recv(300) == text.encode()
        with pytest.raises(BlockingIOError):
            opened[0].sock.recv(300)
    finally:
        for reader in opened:
            reader.close()


@unix_socket
def test_only_explicit_replies_can_wait_and_they_expire(tmp_path, monkeypatch):
    path = tmp_path / "offline"
    if not chat.FONT.is_file():
        monkeypatch.setattr(chat, "FONT", chat.BOLD)
    for text in (None, "wave"):
        with pytest.raises(ValueError, match="viewer reply"):
            chat.send(text, path, wait_for_feed=True)
    clock = [0.]
    monkeypatch.setattr(chat.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(chat.time, "sleep", lambda dt: clock.__setitem__(0, clock[0]+dt))
    with pytest.raises(FileNotFoundError):
        chat.send(chat.REPLY + "hi", path)
    assert clock[0] == 0
    with pytest.raises(FileNotFoundError):
        chat.send(chat.REPLY + "hi", path, wait_for_feed=True)
    assert clock[0] == chat.REPLY_WAIT and not path.exists()


def test_replies_keep_order_and_precede_waiting_training(receiver):
    buf = bytearray(1920*1080*4)
    chat.send("wave", receiver.path)
    receiver.draw(buf, 1)
    for msg in ["本局已更新3次", chat.REPLY + "一", chat.REPLY + "二", "wave 2"]:
        chat.send(msg, receiver.path)
    receiver.draw(buf, 2)
    assert receiver.active[0] == "wave"
    assert list(receiver.waiting) == [chat.REPLY + "一", chat.REPLY + "二", "本局已更新3次"]
    receiver.draw(buf, 1 + chat.DURATION)
    assert chat.heading(receiver.active[0]) == "回复弹幕"
    assert chat.heading("本局训练更新5次") == "训练进度"
    assert chat.heading("第3波") == "关键决策"


def test_panel_detects_incoming_line_but_ignores_floating_join_toast():
    from tools.launch.viewer_panel import panel_signature, WIDTH, HEIGHT
    panel = bytearray(WIDTH * HEIGHT * 4)
    before = panel_signature(panel)
    panel[25 * WIDTH * 4 + 500] = 255
    assert panel_signature(panel) == before
    panel[210 * WIDTH * 4 + 136] = 255
    assert panel_signature(panel) != before


def test_viewer_panel_follows_only_the_dedicated_window():
    from tools.launch.viewer_panel import location
    line = '0x73 "哔哩哔哩直播姬": ("livehime.exe" "livehime.exe")  1644x941+0+0  +138+69'
    assert location(line) == (1507, 639)
    with pytest.raises(RuntimeError):
        location(line + "\n" + line)
    with pytest.raises(RuntimeError):
        location(line.replace("1644x941","1600x900"))
