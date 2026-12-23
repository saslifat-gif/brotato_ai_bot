"""Replay the game UI hierarchy and rotating elite schedule in headless Godot."""
from pathlib import Path
import shutil
import subprocess

import pytest


BRIDGE = Path(__file__).resolve().parents[2] / "v4/mod/Lifat-BrotatoRLBridge/bridge.gd"
SCENE = """extends SceneTree
var _property_name_cache = {}
class Crate:
    extends PanelContainer
    var _item_data = {"my_id": "item_hourglass", "name": "ITEM_HOURGLASS"}
func _can_afford_offer(price): return price <= 500
func _effect_policy_data(e): return {}
func _initialize():
    var box = Crate.new()
    root.add_child(box)
    var parent = box
    for part in ["ItemsContainer","Item","Buttons"]:
        var child = Node.new()
        child.name = part
        parent.add_child(child)
        parent = child
    var ok = true
    for key in ["TakeButton", "DiscardButton"]:
        var button = Button.new()
        button.name = key
        parent.add_child(button)
        var role = _ui_role(button, "item_found", "")
        var data = _ui_choice_data(button, "item_found", role)
        ok = ok and role == ("take_item" if key=="TakeButton" else "recycle_item")
        ok = ok and data.get("id", "") == "item_hourglass"
    var run_data = {"elites_spawn": [[11,0,4278046514],[14,1,5381],[18,0,541479549]]}
    ok = ok and _is_horde_wave(run_data,14) and not _is_horde_wave(run_data,11)
    ok = ok and not _is_horde_wave({},14) and not _is_horde_wave(null,14)
    ok = ok and not _is_horde_wave({"elites_spawn":[null,[],[14,0,5381]]},14)
    quit(0 if ok else 1)
"""


@pytest.mark.skipif(not shutil.which("godot"), reason="Godot required for bridge scene")
def test_crate_and_horde_schedule(tmp_path):
    source = BRIDGE.read_text(encoding="utf8")
    parts = []
    for name in ("_ui_choice_data","_ui_role","_item_policy_data","_property",
                 "_property_names","_first_property","_is_horde_wave"):
        i = source.index("func " + name + "(")
        parts.append(source[i:source.index("\nfunc ",i)])
    script = tmp_path/"crate.gd"
    script.write_text(SCENE + "\n" + "\n".join(parts).replace(".empty()", ".is_empty()").expandtabs(4),encoding="utf8")
    result = subprocess.run(["godot","--headless","--script",str(script)], timeout=15,
                            capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout
    assert '"is_horde": _is_horde_wave(run_data, wave_number)' in source
