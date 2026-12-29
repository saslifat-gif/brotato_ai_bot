"""Exercise the actual GDScript merge independently of Steam and the game."""
from pathlib import Path
import shutil
import subprocess
import pytest

BRIDGE = Path(__file__).resolve().parents[2] / "v4/mod/Lifat-BrotatoRLBridge/bridge.gd"


def test_fresh_wave_speed_uses_effective_stat_until_first_measurement(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    assert code.index("_seed_wave_speed(combat_state)") < code.index("var projectile_path_state :=")
    helper = code[code.index("func _seed_wave_speed("):code.index("func _player_move_speed(")]
    script = tmp_path / "speed.gd"
    script.write_text("""extends SceneTree
var _fresh_training := true
var _native_stat_api := true
""" + helper.expandtabs(4) + """
func _initialize():
    var ok := true
    for p in [[0,450],[-6,423],[5,472],[19,535],[38,621]]:
        var combat = {"move_speed_source":"stat_fallback","move_speed":300.0,"hud_stats":{"speed":p[0]}}
        _seed_wave_speed(combat)
        ok = ok and combat.move_speed_source == "wave_speed_prior" and combat.move_speed == p[1]
        combat.move_speed = 522.0
        combat.move_speed_source = "measured_velocity"
        _seed_wave_speed(combat)
        ok = ok and combat.move_speed == 522.0 and combat.move_speed_source == "measured_velocity"
    var state = {"move_speed_source":"stat_fallback", "move_speed":300.0}
    for stats in [{},{"speed":400},{"speed":-85},{"speed":"5"}]:
        state.hud_stats = stats
        _seed_wave_speed(state)
        ok = ok and state.move_speed == 300.0
    state.hud_stats = {"speed":10}
    _native_stat_api = false
    _seed_wave_speed(state)
    ok = ok and state.move_speed == 300.0
    _native_stat_api = true
    _fresh_training = false
    _seed_wave_speed(state)
    quit(0 if ok and state.move_speed == 300.0 else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_projectile_fallback_rechecks_identity_and_bounds_cache(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    def section(start, end):
        return code[code.index("func "+start+"("):code.index("func "+end+"(")]
    token = code.split("func _script_token(", 1)[1].split("\nfunc ", 1)[0]
    helpers = (section("_fallback_projectile", "_append_projectiles") +
               section("_property_names", "_vector_json") + "func _script_token(" + token)
    helpers = helpers.expandtabs(4).replace(".empty()", ".is_empty()")
    script = tmp_path / "fallback.gd"
    script.write_text("""extends SceneTree
class Entity:
    extends Node
    var my_id = "stem"
var _fresh_training := true
var _projectile_labels := {}
var _property_name_cache := {}
""" + helpers + """
func _initialize():
    var n := Node2D.new()
    n.name = "ordinary"
    var ok := not _fallback_projectile(n) and _projectile_labels.size() == 1
    n.name = "enemyshot"
    ok = ok and _fallback_projectile(n) and _fallback_projectile(n)
    n.name = "ordinary"
    ok = ok and not _fallback_projectile(n)
    n.scene_file_path = "res://projectiles/bullet_enemy/enemy_projectile.tscn"
    ok = ok and _fallback_projectile(n)
    n.scene_file_path = "res://weapons/ranged/shotgun.tscn"
    ok = ok and not _fallback_projectile(n)
    n.free()
    var entity := Entity.new()
    ok = ok and not _fallback_projectile(entity)
    entity.my_id = "enemy_bullet"
    ok = ok and _fallback_projectile(entity)
    entity.free()
    for i in range(2060):
        var leaf := Node2D.new()
        leaf.name = "rocket" if i%2 else "fence"
        ok = ok and _fallback_projectile(leaf) == _looks_like_projectile(_script_token(leaf))
        leaf.free()
    ok = ok and _projectile_labels.size() <= 2048
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_crossbow_piercing_uses_the_equipped_effect(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _crit_piercing("):code.index("func _find_named_timer(")]
    script = tmp_path / "crossbow.gd"
    script.write_text("""extends SceneTree
func _property(o, k, fallback):
    return o.get(k, fallback) if o != null else fallback
""" + helper.expandtabs(4) + """
func _initialize():
    var data = {"effects": [{"key": "unrelated", "value": 45}, {"key": "pierce_on_crit", "value": 3}]}
    var ok = _crit_piercing(data) == 3 and _crit_piercing(null) == 1 and _crit_piercing({}) == 1
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_combat_item_cache_and_owned_aura_pets_only(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _movement_items("):code.index("func _visible_trees(")]
    helper = (helper.expandtabs(4).replace("node.filename", 'node.get_meta("path", "")')
              .replace("is_a_parent_of", "is_ancestor_of"))
    script = tmp_path / "aura.gd"
    script.write_text("""extends SceneTree
var _item_wave := -1
var _item_player := -1
var _tactic_items := {}
var _aura_pets := {}
func _property(o, k, fallback):
    return o.get(k, fallback) if o != null else fallback
func _vector_json(p):
    return p
""" + helper + """
func _initialize():
    call_deferred("check")
func spawn(parent, file):
    var n = Node2D.new()
    n.set_meta("path", "res://pets/" + file + ".tscn")
    parent.add_child(n)
    return n
func check():
    var scene = Node2D.new()
    root.add_child(scene)
    node_added.connect(_notice_aura_pet)
    var doc = spawn(scene, "doc_moth")
    spawn(scene, "catling_gun")
    spawn(scene, "doc_moth_bullet")
    spawn(scene, "pet_doc_moth").hide()
    spawn(root, "doc_moth")
    var items = {"items": [{"my_id":"character_beast_master", "tags":["pet"]},
                           {"my_id": "item_extra_stomach"}, {"my_id": "item_doc_moth", "tags":["pet"]}]}
    var ok = _visible_aura_pets(scene).is_empty()
    var expected = {"item_extra_stomach":1,"item_doc_moth":1,"pets":1}
    ok = ok and _movement_items(items, 7, 123) == expected
    ok = ok and _movement_items({}, 7, 123) == expected
    var pets = _visible_aura_pets(scene)
    ok = ok and pets.size() == 1 and pets[0]["id"] == "doc_moth"
    doc.free()
    ok = ok and _visible_aura_pets(scene).is_empty() and _aura_pets.size() == 3
    ok = ok and _movement_items({}, 8, 123).is_empty()
    ok = ok and _movement_items(items, 8, 124) == expected
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_visible_trees_and_turrets_share_only_a_stationary_unit_scan(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _visible_trees("):code.index("func _publish_state(")]
    helper = (helper.expandtabs(4).replace("OS.get_ticks_msec", "Time.get_ticks_msec")
              .replace("entity.filename", "entity.scene_file_path").replace("entity.name.begins_with", "String(entity.name).begins_with"))
    script = tmp_path / "stationary.gd"
    script.write_text("""extends SceneTree
var _fresh_training := true
var _tree_positions := []
var _turret_positions := []
var _trees_checked_ms := -1000
func _property(o, k, fallback):
    return o.get_meta(k, fallback)
func _vector_json(p):
    return p
""" + helper + """
func spawn(parent, label, x):
    var unit := Node2D.new()
    parent.add_child(unit)
    unit.name = label
    unit.position = Vector2(x, 0)
    return unit
func _initialize():
    call_deferred("check")
func check():
    var entities = spawn(root, "Entities", 1)
    var structures = spawn(root, "Structures", 2)
    spawn(entities, "Tree", 200)
    spawn(entities, "Enemy", 400)
    spawn(entities, "TurretLaser", 222)
    spawn(entities, "TurretHidden", 227).hide()
    spawn(entities, "TurretDead", 229).set_meta("dead", true)
    spawn(structures, "Turret", 644)
    var ok = _visible_trees(root) == [Vector2(201, 0)]
    ok = ok and _turret_positions == [Vector2(223, 0), Vector2(646, 0)]
    _fresh_training = false
    ok = ok and _visible_trees(root).is_empty() and _turret_positions.is_empty()
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_player_contact_observer_bounds_history_and_retains_no_actors(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _observe_contacts("):code.index("func _observe_enemy_death(")]
    helper = (helper.expandtabs(4).replace("OS.get_ticks_msec()", "_now").replace(".empty()", ".is_empty()")
              .replace('self, "_record_contact"', 'Callable(self, "_record_contact")'))
    script = tmp_path / "contact.gd"
    script.write_text("""extends SceneTree
var _now := 210
var _fresh_training := true
var _hurtbox_player := -1
var _recent_contacts := []
func _first_property(_p, _k, fallback):
    return fallback
func _semantic_id(actor, _fallback):
    return String(actor.name)
func _vector_json(p):
    return {"x": p.x, "y": p.y}
""" + helper + """
func _initialize():
    call_deferred("check")
func check():
    var player := Node2D.new()
    root.add_child(player)
    var hurtbox := Area2D.new()
    player.add_child(hurtbox)
    hurtbox.name = "Hurtbox"
    var bullet := Node2D.new()
    root.add_child(bullet)
    bullet.name = "Bullet"
    var hitbox := Area2D.new()
    bullet.add_child(hitbox)
    hitbox.position = Vector2(17, 0)
    var ok = _observe_contacts(player).is_empty()
    for i in range(10):
        bullet.position = Vector2(i * 10, 100)
        hurtbox.area_entered.emit(hitbox)
    var record = _observe_contacts(player)
    bullet.free()
    ok = ok and record.size() == 8 and record[0].position.x == 20
    ok = ok and record.back().id == "Bullet" and record.back().area_position.x == 107
    _now += 181
    ok = ok and _observe_contacts(player).is_empty() and record.size() == 8
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_both_exporters_use_full_roster():
    code = BRIDGE.read_text(encoding="utf8")
    assert "var spawned = _enemy_roster(spawner, raw_boss_ids)" in code
    assert "spawned_enemies = _enemy_roster(spawner, roster_boss_ids, present_ids)" in code
    assert '"roster_count": present_ids.size()' in code
    assert 'enemy_info["boss_roster"] = true' in code
    assert 'enemy_info["is_boss"] = true' in code


def test_evaluation_bridge_disables_practice_commands():
    code = BRIDGE.read_text(encoding="utf8")
    assert 'OS.get_environment("BROTATO_EVAL_NO_RETRY") == "1"' in code
    assert 'if phase == "shop" and not _evaluation_only:' in code
    assert code.index('"wave_retry_disabled"') < code.index('_restart_saved_wave(sequence, target)')
    assert code.index('"training_pause_disabled"') < code.index('get_tree().set_pause(true)')
    assert '"evaluation_no_retry_v1" if _evaluation_only else "training_pause_v1"' in code


def test_wave_menu_search_keeps_visible_buttons_and_falls_back_at_transitions(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _phase_scan_root("):code.index("func _phase_for_scene(")]
    helper = helper.expandtabs(4).replace("child_phase.empty()", "child_phase.is_empty()")
    script = tmp_path / "combat_menu.gd"
    script.write_text("""extends SceneTree
func _property(node, key, _fallback):
    return node.get(key)
""" + helper + """
func _initialize():
    call_deferred("check")
func check():
    var main := Node.new()
    main.name = "Main"
    root.add_child(main)
    var ok = _phase_scan_root(main, main, true) == main
    var ui := CanvasLayer.new()
    ui.name = "UI"
    main.add_child(ui)
    var upgrades := Control.new()
    upgrades.name = "UpgradesUI"
    ui.add_child(upgrades)
    var slot := Control.new()
    slot.name = "UpgradeUI2"
    upgrades.add_child(slot)
    var choose := Button.new()
    choose.name = "ChooseButton"
    slot.add_child(choose)
    var fast = _phase_scan_root(main, main, true)
    ok = ok and fast == ui and _detect_visible_ui_phase(fast) == "upgrade"
    choose.name = "TakeButton"
    ok = ok and _detect_visible_ui_phase(fast) == "item_found"
    upgrades.hide()
    ok = ok and _detect_visible_ui_phase(fast) == ""
    var retry := Control.new()
    retry.name = "RetryWave"
    main.add_child(retry)
    ok = ok and _detect_visible_ui_phase(_phase_scan_root(main, main, false)) == "game_over"
    ok = ok and _phase_scan_root(retry, main, true) == retry
    ok = ok and _phase_scan_root(null, null, true) == null
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_closest_hostile_shots_and_materials_survive_overflow(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _nearest_details("):code.index("func _collect_projectiles(")]
    script = tmp_path/"priority.gd"
    script.write_text("""extends SceneTree
func _property(o, key, fallback):
    return o.get(key, fallback)
func _is_hostile_projectile(o):
    return o.hostile
""" + helper.expandtabs(4) + """
func _initialize():
    var nodes = []
    for i in range(90):
        nodes.append({"position": Vector2(500+i, 0), "hostile": true})
    nodes.append({"position": Vector2(1, 0), "hostile": false})
    nodes.append({"position": Vector2(10, 0), "hostile": true})
    var shots = _nearest_details(nodes, Vector2.ZERO, 64, true)
    var coins = _nearest_details(nodes, Vector2.ZERO, 32)
    var ok = shots.size() == 64 and shots[0] == nodes[91] and nodes[90] not in shots
    ok = ok and coins.size() == 32 and coins[0] == nodes[90] and coins[1] == nodes[91]
    ok = ok and nodes.size() == 92 and nodes[0].position == Vector2(500, 0)
    ok = ok and _nearest_details(nodes, Vector2.ZERO, 0).size() == 0
    ok = ok and _nearest_details(nodes, null, 64)[63] == nodes[63]
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_visible_nested_bullets_survive_regular_fire_without_duplicates(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helpers = code[code.index("func _notice_enemy_bullet("):code.index("func _collect_projectiles_recursive(")]
    helpers += code[code.index("func _append_projectile("):code.index("func _write_projectile(")]
    helpers = helpers.expandtabs(4).replace("node.filename", 'node.get_meta("path", "")')
    helpers = helpers.replace("is_a_parent_of", "is_ancestor_of")
    script = tmp_path / "mixed_shots.gd"
    script.write_text("""extends SceneTree
var _spawned_bullets := {}
func _timed_window(_node):
    return false
""" + helpers + """
func _initialize():
    call_deferred("check")
func spawn(parent, enemy):
    var shot := Node2D.new()
    if enemy:
        shot.set_meta("path", "res://projectiles/bullet_enemy/enemy_projectile.tscn")
    parent.add_child(shot)
    return shot
func check():
    var main := Node2D.new()
    root.add_child(main)
    node_added.connect(_notice_enemy_bullet)
    var ordinary = spawn(main, true)
    var nested = spawn(spawn(main, false), true)
    var hidden = spawn(main, true)
    hidden.hide()
    var elsewhere = spawn(root, true)
    var expired = spawn(main, true)
    expired.free()
    var known = {}
    var all_nodes = []
    _append_projectile(ordinary, known, all_nodes)
    var ok = _merge_enemy_bullets(main, known, all_nodes) == 1
    ok = ok and all_nodes == [ordinary, nested] and _spawned_bullets.size() == 4
    ok = ok and _merge_enemy_bullets(main, known, all_nodes) == 0
    nested.free()
    ok = ok and _merge_enemy_bullets(main, {}, []) == 1 and _spawned_bullets.size() == 3
    hidden.show()
    ok = ok and _merge_enemy_bullets(main, {}, []) == 2
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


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
    helper = code[code.index("func _shown_stat("):code.index("func _build_state_for_policy(")]
    script = tmp_path/"stat_probe.gd"
    script.write_text("""extends SceneTree
var _evaluation_only := true
var _fresh_training := false
var _hud_only := false
var _native_stat_api := false
func get_stat(key, player):
    return 9.0 if key == "stat_armor".hash() and player == 0 else 0.0
func _property(o, k, fallback):
    return o.get(k, fallback)
""" + helper.expandtabs(4).replace("TYPE_REAL", "TYPE_FLOAT") + f"""
func _initialize():
    var data = {{"effects": {{{effect_id("stat_armor")}: 6, "{effect_id("stat_speed")}": 13.5}}}}
    var ok = _run_stat(null, data, "stat_armor") == 6
    ok = ok and _run_stat(null, data, "stat_speed") == 13.5
    ok = ok and _run_stat(null, data, "stat_attack_speed") == 0
    _evaluation_only = false
    _hud_only = true
    ok = ok and _run_stat(null, data, "stat_armor") == 6
    ok = ok and _run_stat(null, data, "stat_speed") == 13.5
    data["current_character"] = "character_test"
    ok = ok and _shown_stat(self, data, "stat_armor") == 6
    _native_stat_api = true
    ok = ok and _shown_stat(self, data, "stat_armor") == 9
    ok = ok and _shown_stat(self, data, "stat_speed") == 0
    ok = ok and _shown_stat(null, data, "stat_armor") == 6
    ok = ok and _run_stat(self, data, "stat_armor") == 6
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout


def test_full_roster_counts_arrivals_even_when_detail_is_capped(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.read_text(encoding="utf8")
    helper = code[code.index("func _enemy_roster("):code.index("func _build_raw_state(")]
    helper += code[code.index("func _observe_roster("):code.index("func _build_state(")]
    helper += code[code.index("func _on_enemy_died_observed("):code.index("func record_player_death(")]
    script = tmp_path / "arrivals.gd"
    script.write_text("""extends SceneTree
var _last_roster := {}
var _observed_arrivals := 0
var _peak_roster := 0
var _reported_dead := {}
var _split_deaths := []
var _peak_unreported := 0
var _fresh_training := true
func record_enemy_death():
    pass
func _property(o, key, fallback):
    return o.get(key, fallback)
func _entity_static_data(_unit):
    return {"is_boss":false, "is_elite":false, "id":"spawner" if _unit is Node2D else ""}
""" + helper.expandtabs(4) + """
func _initialize():
    var units = []
    for i in range(101):
        units.append(RefCounted.new())
    var ids = {}
    _enemy_roster({"bosses":[units[1]], "enemies":units}, {}, ids)
    var next = ids.duplicate()
    next.erase(units[0].get_instance_id())
    _observe_roster(next, true)
    _on_enemy_died_observed(units[1], null)
    _observe_roster(ids, false)
    var ok = _observed_arrivals == 101 and _peak_roster == 101
    ok = ok and _peak_unreported == 100 and _reported_dead.size() == 1
    _on_enemy_died_observed(units[0], null)
    _observe_roster(next, false)
    ok = ok and _reported_dead.size() == 1
    _observe_roster(next, false)
    ok = ok and _observed_arrivals == 101 and _peak_roster == 101
    _observe_roster(ids, false)
    ok = ok and _observed_arrivals == 102 and _last_roster.size() == 101
    var target = Node2D.new()
    target.position = Vector2(150.0, 30.0)
    _on_enemy_died_observed(target, null)
    ok = ok and _split_deaths == [[str(target.get_instance_id()), "spawner", 150, 30]]
    target.free()
    _observe_roster({12:true}, true)
    ok = ok and _split_deaths.size() == 0
    ok = ok and _peak_unreported == 1 and _reported_dead.size() == 0
    ok = ok and _observed_arrivals == 1 and _peak_roster == 1 and _last_roster.size() == 1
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
var _fresh_training := false
var _hud_only := false
var _observed_player = null
var _native_stat_api := true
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


def test_combat_hud_uses_player_zero_and_preserves_base_fallback(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("Godot 4 is required for the standalone mock scene")
    code = BRIDGE.with_name("marathon_hud.gd").read_text(encoding="utf8")
    helper = code[code.index("func _combat_reader("):code.index("func sync(")]
    script = tmp_path / "hud_probe.gd"
    script.write_text("""extends SceneTree
var reported = {}
class Solo:
    func get_stat(arg0: int, arg1: int) -> float:
        if arg1 == 0 and arg0 == "stat_percent_damage".hash():
            return 42 + floor(2111.0 / 25)
        return 9.0
class Legacy:
    func get_stat(_key: String, _player_index: int) -> float:
        return -1
class Extra:
    func get_stat(_key: int, _player_index: int, _required: int) -> float:
        return -1
""" + helper.expandtabs(4).replace("TYPE_REAL", "TYPE_FLOAT") + """
func _initialize():
    var solo = _combat_reader(Solo.new())
    var ok = solo != null and _combat_value(solo, "stat_percent_damage", 42) == 126
    var fields = []
    for i in range(12):
        fields.append(["", "stat_" + str(i), ""])
    var bull = _hero_fields("character_bull", fields)
    ok = ok and bull.size() == 12 and bull[1][1] == "melee_damage" and bull[2][1] == "ranged_damage"
    ok = ok and bull[4][1] == "elemental_damage" and bull[5][1] == "explosion_damage"
    ok = ok and bull[11][1] == "hp_regeneration" and fields[2][1] == "stat_2"
    var hybrid = _hero_fields("character_generalist", fields)
    ok = ok and hybrid.size() == 12 and hybrid[1][1] == "ranged_damage" and hybrid[4][1] == "melee_damage"
    ok = ok and fields[4][1] == "stat_4"
    var tech = _hero_fields("character_technomage", fields)
    ok = ok and tech.size() == 12 and tech[1][1] == "engineering" and tech[5][1] == "elemental_damage"
    ok = ok and fields[5][1] == "stat_5" and tech[11][1] == "stat_11"
    var mixed = _hero_fields("character_vagabond", fields)
    ok = ok and mixed.size() == 12 and mixed[1][1] == "elemental_damage"
    ok = ok and mixed[9][1] == "melee_damage" and mixed[10][1] == "ranged_damage"
    ok = ok and mixed[3][1] == "stat_3" and fields[9][1] == "stat_9" and fields[10][1] == "stat_10"
    var dealer = _hero_fields("character_arms_dealer", fields)
    ok = ok and dealer.size() == 12 and dealer[1][1] == "ranged_damage" and dealer[4][1] == "melee_damage"
    ok = ok and dealer[5][1] == "elemental_damage" and dealer[9][1] == "engineering"
    ok = ok and dealer[10][1] == "stat_10" and fields[4][1] == "stat_4"
    ok = ok and _hero_fields("character_king", fields) == fields
    ok = ok and _combat_value(solo, "stat_armor", 9) == 9
    ok = ok and _combat_value(null, "stat_percent_damage", 42) == 42
    ok = ok and _combat_reader(null) == null and _combat_reader(Legacy.new()) == null
    ok = ok and _combat_reader(Extra.new()) == null
    quit(0 if ok else 1)
""", encoding="utf8")
    result = subprocess.run([godot, "--headless", "--script", str(script)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr + result.stdout
