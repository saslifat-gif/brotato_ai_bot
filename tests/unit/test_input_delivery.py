"""Run the bridge's early input reader against a simulated stream, offline."""
from pathlib import Path
import shutil
import subprocess

import pytest

from brotato_ai.bridge.protocol import action_message, encode_message, reset_message

BRIDGE = Path(__file__).resolve().parents[2] / "v4/mod/Lifat-BrotatoRLBridge/bridge.gd"


def test_physics_poll_takes_one_complete_action_only(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock")
    code = BRIDGE.read_text(encoding="utf8")
    reader = code[code.index("func _read_messages("):code.index("func _handle_message(")]
    reader = (reader.expandtabs(4).replace("OS.get_ticks_msec", "Time.get_ticks_msec")
              .replace(".empty()", ".is_empty()")
              .replace("var parsed := JSON.parse(line)", "var parsed := decode(line)"))
    action = encode_message(action_message(6, 18)).decode()
    reset = encode_message(reset_message(19)).decode()
    other = encode_message(action_message(0, 20)).decode()
    script = tmp_path / "delivery.gd"
    script.write_text("""extends SceneTree
const PROTOCOL_VERSION = 1
class FakeStream:
    var input := ""
    func get_available_bytes() -> int:
        return input.length()
    func get_partial_data(n: int) -> Array:
        var chunk := input.left(n)
        input = input.substr(n)
        return [OK, chunk.to_utf8_buffer()]
var _stream := FakeStream.new()
var _receive_buffer := ""
var _connected := true
var _last_sequence := 17
var _latest_action := 1
var _soldier_taps := true
var _stop_exit := 0
var _released_at := -1
var _training_paused := false
var _last_action_ms := 0
var _last_action_physics_frame := -1
var _first_movement_ms := 23
var _first_movement_frame := 2
var _accepted_at_movement := false
var deferred := []
func decode(line: String) -> Dictionary:
    var parser := JSON.new()
    var error := parser.parse(line)
    return {"error": error, "result": parser.data}
func _resume_game():
    deferred.append("resume")
func _handle_message(line):
    deferred.append(line)
""" + reader + """
func _initialize():
    var action := """ + repr(action) + """
    var reset := """ + repr(reset) + """
    var other := """ + repr(other) + """
    _stream.input = action.left(9)
    _read_messages(true)
    var ok := _latest_action == 1 and _receive_buffer == action.left(9)
    _stream.input = action.substr(9) + reset + other
    _read_messages(true)
    ok = ok and _latest_action == 6 and _last_sequence == 18 and _accepted_at_movement
    ok = ok and _last_action_physics_frame == Engine.get_physics_frames()-1
    ok = ok and _first_movement_ms == -1 and _first_movement_frame == -1
    ok = ok and deferred.is_empty() and _receive_buffer == reset + other
    _read_messages(false)
    ok = ok and _receive_buffer.is_empty() and deferred == [reset.strip_edges(), other.strip_edges()]
    _stream.input = reset + other
    _read_messages(true)
    ok = ok and _last_sequence == 18 and _receive_buffer == reset + other
    _read_messages(false)
    ok = ok and deferred.size() == 4
    for invalid in [action, action.replace('"protocol":1', '"protocol":3'),
                    other.replace('"action":0', '"action":9')]:
        _stream.input = invalid
        _read_messages(true)
        ok = ok and _last_sequence == 18 and _receive_buffer == invalid
        _read_messages(false)
    _stream.input = other
    _read_messages(true)
    ok = ok and _last_sequence == 20 and _latest_action == 0 and _receive_buffer.is_empty()
    _accept_action({"action": 8, "sequence": 21}, false)
    ok = ok and not _accepted_at_movement and _last_action_physics_frame == Engine.get_physics_frames()
    ok = ok and deferred.back() == "resume"
    _accept_action({"action": 0, "sequence": 22, "stop_exit": 5}, false)
    var base := _last_action_physics_frame
    ok = ok and _movement_at(base+1) == 0 and _movement_at(base+2) == 0
    ok = ok and _released_at == -1 and _movement_at(base+3) == 5
    ok = ok and _movement_at(base+4) == 5 and _released_at == base+3
    ok = ok and _latest_action == 0 and _last_sequence == 22
    _accept_action({"action": 0, "sequence": 23, "stop_exit": 8}, true)
    ok = ok and _released_at == -1 and _movement_at(_last_action_physics_frame+1) == 0
    _accept_action({"action": 6, "sequence": 24, "stop_exit": 5}, true)
    ok = ok and _movement_at(base+6) == 6 and _stop_exit == 0 and _released_at == -1
    _soldier_taps = false
    _accept_action({"action": 0, "sequence": 25, "stop_exit": 5}, true)
    ok = ok and _movement_at(base+9) == 0 and _stop_exit == 0
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout
