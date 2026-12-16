"""Exercise the actual GDScript merge independently of Steam and the game."""
from pathlib import Path
import shutil
import subprocess
import pytest

BRIDGE = Path(__file__).resolve().parents[2] / "v4/mod/Lifat-BrotatoRLBridge/bridge.gd"


def test_both_exporters_use_full_roster():
    code = BRIDGE.read_text(encoding="utf8")
    assert "var spawned = _enemy_roster(spawner, raw_boss_ids)" in code
    assert "spawned_enemies = _enemy_roster(spawner, roster_boss_ids)" in code
    assert 'enemy_info["boss_roster"] = true' in code
    assert 'enemy_info["is_boss"] = true' in code


def test_roster_in_godot(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _enemy_roster("):code.index("func _build_raw_state(")]
    script = tmp_path / "enemy_roster.gd"
    script.write_text("extends SceneTree\nclass Unit:\n\textends RefCounted\n\tvar is_elite = false\n\tvar is_boss = false\n\nfunc _property(o, key, fallback):\n\treturn o.get(key, fallback)\n\nfunc _entity_static_data(u):\n\treturn {\"is_boss\":u.is_boss, \"is_elite\":u.is_elite}\n\n" + helper + "func _initialize():\n\tvar boss = Unit.new()\n\tvar elite = Unit.new()\n\telite.is_elite = true\n\tvar units = []\n\tfor i in range(85):\n\t\tunits.append(Unit.new())\n\tvar bad = Node.new()\n\tbad.free()\n\tunits.append_array([bad, null, elite, boss, elite])\n\tvar ids = {}\n\tvar roster = _enemy_roster({\"bosses\":[null,boss,boss], \"enemies\":units}, ids)\n\tvar passed = roster.size() == 87 and roster[0] == boss and roster[1] == elite and roster[2] == units[0] and ids.size() == 1 and ids.has(boss.get_instance_id())\n\tpassed = passed and _enemy_roster({\"enemies\":units},{}).size() == 87 and _enemy_roster({},{}).size() == 0\n\tprint(\"roster tests passed: \", passed)\n\tquit(0 if passed else 1)\n", encoding="utf8")
    result = subprocess.run(
        [godot, "--headless", "--script", str(script)], cwd=tmp_path,
        capture_output=True, text=True, timeout=20, check=True,
    )
    assert "roster tests passed: true" in result.stdout
