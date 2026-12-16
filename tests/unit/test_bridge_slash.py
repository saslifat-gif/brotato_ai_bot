"""Exercise the bridge's real timing and transform code without a game install."""
from pathlib import Path
import shutil
import subprocess

import pytest


BRIDGE = Path(__file__).resolve().parents[2] / "v4/mod/Lifat-BrotatoRLBridge/bridge.gd"
STUBS = """extends SceneTree
class Pillar:
	extends Node2D
	func enable_hitbox(): pass
	func disable_hitbox(): pass
const MAX_ATTACK_INDICATORS=32
var _window_cache={}
var _timed_warnings=[]
func _is_hostile_projectile(p): return true
func _first_property(p, fields, fallback): return fallback
func _property(p, k, fallback): return fallback
func _semantic_id(p, a): return "pillar"
func _vector_json(v): return {"x":v.x,"y":v.y}
"""
SCENE = """func _initialize():
	call_deferred("run")
func run():
	var p = Pillar.new()
	root.add_child(p)
	var h = Area2D.new()
	h.name = "Hitbox"
	p.add_child(h)
	var c = CollisionShape2D.new()
	c.name = "Collision"
	h.add_child(c)
	c.shape = CircleShape2D.new()
	c.shape.radius = 23.0
	var anim = AnimationPlayer.new()
	anim.name = "AnimationPlayer"
	p.add_child(anim)
	var clip = Animation.new()
	clip.length = 1.04
	var tr = clip.add_track(Animation.TYPE_METHOD)
	clip.track_set_path(tr, NodePath("."))
	clip.track_insert_key(tr, .54, {"method":"enable_hitbox","args":[]})
	clip.track_insert_key(tr, .68, {"method":"disable_hitbox","args":[]})
	var lib = AnimationLibrary.new()
	lib.add_animation("shoot",clip)
	anim.add_animation_library("",lib)
	var ok = not _timed_window(p)
	anim.play("shoot")
	anim.seek(.14)
	ok = ok and _timed_window(p) and _timed_warnings.size()==1
	ok = ok and abs(_timed_warnings[0]["time_to_activate"]-.40)<.001
	anim.seek(.60)
	ok = ok and _timed_window(p) and _timed_warnings[1]["active"]
	anim.seek(.80)
	ok = ok and _timed_window(p) and _timed_warnings.size()==2
	_timed_warnings.clear()
	c.shape = RectangleShape2D.new()
	anim.seek(.14)
	ok = ok and not _timed_window(p)
	p.rotation = PI/4.0
	p.scale = Vector2(2,2)
	h.position = Vector2(165,-15)
	var pos = clip.add_track(Animation.TYPE_VALUE)
	clip.track_set_path(pos, NodePath("Hitbox/Collision:position"))
	var ext = clip.add_track(Animation.TYPE_VALUE)
	clip.track_set_path(ext, NodePath("Hitbox/Collision:shape:extents"))
	for data in [[.54, -122, 30], [.61,-6.5,136.5], [.68,105,44],[.71,143,20]]:
		clip.track_insert_key(pos,data[0],Vector2(data[1],18))
		clip.track_insert_key(ext,data[0],Vector2(data[2],14))
	anim.speed_scale = 2
	anim.seek(.14)
	ok = ok and _timed_window(p) and _timed_warnings.size()==1
	if ok:
		var slash = _timed_warnings[0]
		var frames = slash["slash_frames"]
		var expected = h.to_global(Vector2(-6.5,18))
		ok = frames.size() == 3 and abs(slash["rotation"]-PI/4.0)<.001
		ok = ok and abs(slash["time_to_activate"]-.20)<.001 and abs(slash["duration"]-.07)<.001
		ok = ok and abs(frames[1][3]-273)<.001 and abs(frames[1][4]-28)<.001
		ok = ok and Vector2(frames[1][1],frames[1][2]).distance_to(expected)<.001
		anim.seek(.62)
		ok = ok and _timed_window(p) and _timed_warnings[1]["active"]
		ok = ok and _timed_warnings[1]["slash_frames"][0][0]<0
		anim.seek(.8)
		ok = ok and _timed_window(p) and _timed_warnings.size()==2
	print("Timed circles and rotated animated rectangles PASS ",ok)
	quit(0 if ok else 1)
"""


def test_timed_warnings_in_godot(tmp_path):
    godot = shutil.which("godot4") or shutil.which("godot")
    if not godot or not subprocess.check_output([godot, "--version"]).startswith(b"4."):
        pytest.skip("The standalone animation fixture requires Godot 4")
    bridge = BRIDGE.read_text(encoding="utf8")
    helper = bridge[bridge.index("func _timed_window("):bridge.index("func _append_attack_indicator(")]
    # Only the game uses Godot 3, which names Dictionary.is_empty() differently.
    helper = helper.replace("geometry.empty()", "geometry.is_empty()")
    script = tmp_path / "timing.gd"
    script.write_text(STUBS + helper + SCENE, encoding="utf8")
    result = subprocess.run(
        [godot, "--headless", "--script", str(script)], cwd=tmp_path,
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0 and "PASS true" in result.stdout, result.stdout + result.stderr
