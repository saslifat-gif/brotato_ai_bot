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


def test_evaluation_bridge_disables_practice_commands():
    code = BRIDGE.read_text(encoding="utf8")
    assert 'OS.get_environment("BROTATO_EVAL_NO_RETRY") == "1"' in code
    assert 'if phase == "shop" and not _evaluation_only:' in code
    assert code.index('"wave_retry_disabled"') < code.index('_restart_saved_wave(sequence, target)')
    assert code.index('"training_pause_disabled"') < code.index('get_tree().set_pause(true)')
    assert '"evaluation_no_retry_v1" if _evaluation_only else "training_pause_v1"' in code


def test_projectile_fallback_excludes_the_shotgun_and_attack_nodes(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _looks_like_projectile("):code.index("func _append_projectiles(")]
    script = tmp_path/"projectiles.gd"
    script.write_text("extends SceneTree\n" + helper.expandtabs(4) + """
func _initialize():
    var ok = not _looks_like_projectile("doublebarrelshotgun res://weapons/ranged/double_barrel_shotgun/double_barrel_shotgun.tscn res://weapons/ranged/ranged_weapon.gd")
    ok = ok and not _looks_like_projectile("chargingshootprojectilesbehavior res://entities/units/enemies/attack_behaviors/shooting_attack_behavior.gd")
    ok = ok and not _looks_like_projectile("enemyprojectiles")
    ok = ok and _looks_like_projectile("res://projectiles/bullet_enemy/enemy_projectile.tscn")
    ok = ok and _looks_like_projectile("enemyshot")
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_per_player_numbers_match_shop_stat_ids(tmp_path):
    from v4.d5_menu import effect_id
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _run_stat("):code.index("func _build_state_for_policy(")]
    script = tmp_path/"stat_probe.gd"
    script.write_text("""extends SceneTree
var _evaluation_only := true
func _property(o, k, fallback):
    return o.get(k, fallback)
""" + helper.expandtabs(4).replace("TYPE_REAL", "TYPE_FLOAT") + f"""
func _initialize():
    var data = {{"effects": {{{effect_id("stat_armor")}: 6, "{effect_id("stat_speed")}": 13.5}}}}
    var ok = _run_stat(null, data, "stat_armor") == 6
    ok = ok and _run_stat(null, data, "stat_speed") == 13.5
    ok = ok and _run_stat(null, data, "stat_attack_speed") == 0
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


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


def test_hp_shop_uses_player_health_instead_of_materials(tmp_path):
    from v4.d5_menu import effect_id
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _can_afford_offer("):code.index("func _build_state_for_policy(")]
    script = tmp_path/"shop_currency.gd"
    script.write_text("""extends SceneTree
var _evaluation_only := true
var _observed_player = null
var RunData := {}
func _property(o, k, fallback):
    return o.get(k, fallback)
func _run_player_data(o, _player):
    return o
func _first_property(o, keys, fallback):
    return o.get(keys[0], fallback)
""" + helper.expandtabs(4).replace("TYPE_REAL", "TYPE_FLOAT") + f"""
func _initialize():
    RunData = {{"gold": 0, "effects": {{{effect_id("stat_max_hp")}: 9, {effect_id("hp_shop")}: 1}}}}
    var ok = _can_afford_offer(3) and not _can_afford_offer(9)
    RunData["gold"] = 500
    ok = ok and not _can_afford_offer(10)
    RunData["effects"].clear()
    ok = ok and _can_afford_offer(500) and not _can_afford_offer(501)
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_detail_roster_prefers_nearby_enemies(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _detail_roster("):code.index("func _enemy_roster(")]
    script = tmp_path/"nearby.gd"
    script.write_text("""extends SceneTree
class Unit:
    extends RefCounted
    var position = Vector2.ZERO
    var is_elite = false
func _property(o, k, fallback):
    return o.get(k)
func _entity_static_data(u):
    return {"is_elite":u.is_elite,"is_boss":false}
""" + helper.expandtabs(4) + """
func _initialize():
    var roster = []
    for i in range(101):
        var enemy = Unit.new()
        enemy.position = Vector2(i, 0)
        roster.append(enemy)
    roster[1].is_elite = true
    var bosses = {roster[0].get_instance_id(): true}
    var visible = _detail_roster(roster, bosses, Vector2(100, 0), 64)
    var ok = visible.size() == 64 and roster.size() == 101
    ok = ok and visible[0] == roster[0] and visible[1] == roster[1]
    ok = ok and visible[2] == roster[100] and visible[63] == roster[39]
    ok = ok and _detail_roster(roster, bosses, Vector2.ZERO, 101) == roster
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout
    assert "in _detail_roster(spawned_enemies, roster_boss_ids, focus, MAX_ENEMIES)" in code
    assert "in _detail_roster(spawned, raw_boss_ids, focus, MAX_ENEMIES)" in code
