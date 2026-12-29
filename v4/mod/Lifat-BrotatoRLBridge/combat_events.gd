extends Reference

# Passive observers only. Capture values synchronously since the game pools
# units, hitboxes, damage arguments and gold. Never retain their references.
var bridge
var output = File.new()
var wave = 0
var active = false
var seq = 0
var pending = []
var deaths = []
var last_write = 0
var player_id = 0
var main_ref = null
var birth_frame = -1
var born = {}
var tail = null


# Godot 3 can order signal handlers by target instance ID. Two methods on
# this recorder can both run before Main, regardless of connection order.
# Create a separate receiver *after* the live Main for the closing callback.
class DeathEnd:
	extends Reference
	var stack

	func close_scope(unit, _args):
		if not stack.empty() and is_instance_valid(unit) and stack.back()[0] == unit.get_instance_id():
			stack.pop_back()
		else:
			stack.clear()


func start(owner, path):
	if output.open(path, File.WRITE) != OK:
		return false
	bridge = owner
	owner.get_tree().connect("node_added", self, "_added")
	var run = owner.get_tree().root.get_node_or_null("RunData")
	_watch(run, "gold_changed", "_balance")
	return true


func _watch(node, sig, handler):
	if is_instance_valid(node) and node.has_signal(sig) and not node.is_connected(sig, self, handler):
		node.connect(sig, self, handler)


func _added(node):
	if node.has_signal("took_damage"):
		_watch(node, "took_damage", "_damage")
		_watch(node, "died", "_dying")
	elif node.has_signal("picked_up") and node is Node2D and node.filename.ends_with("/gold.tscn"):
		_watch(node, "picked_up", "_pickup")
		if active and not deaths.empty() and deaths.back()[2] == Engine.get_physics_frames():
			# A pooled object may re-enter in the middle of the list.
			# Read its position only once the spawn callback fires.
			deaths.back().append(weakref(node))
	elif active and node is Node2D and node.filename.begins_with("res://projectiles/") and node.has_signal("hit_something"):
		# Launch settings can be populated after tree entry. Never infer an
		# intended target from distance, a later victim or a future frame.
		call_deferred("_projectile", weakref(node), wave, Engine.get_physics_frames())


func _projectile(ref, number, frame):
	var shot = ref.get_ref()
	if not active or wave != number or not is_instance_valid(shot) or not shot.is_inside_tree():
		return
	var box = bridge._property(shot, "_hitbox", null)
	var source = bridge._property(box, "from", null)
	var target = bridge._first_property(source, ["_current_target", "current_target"], null)
	_emit("projectile", [_id(shot), _name(shot), _id(source), _name(source),
		bridge._property(box, "player_attack_id", -1), _id(target), _name(target), frame])


func _birth(unit):
	if not active or not is_instance_valid(unit):
		return
	# Newly created units can emit both spawn and respawn on the same frame.
	var frame = Engine.get_physics_frames()
	if frame != birth_frame:
		birth_frame = frame
		born.clear()
	var key = _id(unit)
	if born.has(key):
		return
	born[key] = true
	_emit("spawn", [key, _name(unit)])
	_watch(unit, "took_damage", "_damage")
	_watch(unit, "died", "_dying")
	# Also allow the game to finish installing its spawn-time handlers.
	call_deferred("_finish_birth", weakref(unit))


func _finish_birth(ref):
	var unit = ref.get_ref()
	if is_instance_valid(unit):
		_watch_end(unit)


func _watch_end(unit):
	if tail != null and unit.has_signal("died") and not unit.is_connected("died", tail, "close_scope"):
		unit.connect("died", tail, "close_scope")


func _spawn(unit):
	if not is_instance_valid(unit):
		return
	_watch(unit, "took_damage", "_damage")
	_watch(unit, "died", "_dying")
	_watch_end(unit)


func sync(main, player, roster, number, combat):
	if number != wave or active != combat:
		deaths.clear()
		flush_events()
	wave = number
	active = combat
	if active and is_instance_valid(main) and is_instance_valid(player):
		if player_id != player.get_instance_id():
			player_id = player.get_instance_id()
			main_ref = weakref(main)
			tail = DeathEnd.new()
			tail.stack = deaths
			_watch(main, "gold_spawned", "_gold")
			var spawner = main.get_node_or_null("EntitySpawner")
			for sig in ["enemy_spawned", "enemy_respawned", "neutral_spawned", "neutral_respawned"]:
				_watch(spawner, sig, "_birth")
			_spawn(player)
			if typeof(roster) == TYPE_ARRAY:
				for enemy in roster:
					_spawn(enemy)
			_emit("player", [player_id])
	if OS.get_ticks_msec() - last_write >= 500 or pending.size() >= 32:
		flush_events()


func flush_events():
	if pending.size() > 0:
		output.store_line(JSON.print(pending))
		output.flush()
		pending.clear()
	last_write = OS.get_ticks_msec()


func _emit(kind, fields):
	if not active:
		return
	seq += 1
	pending.append([seq, wave, Engine.get_physics_frames(), OS.get_ticks_msec(), kind] + fields)


func _id(obj):
	return obj.get_instance_id() if typeof(obj) == TYPE_OBJECT and is_instance_valid(obj) else 0


func _name(obj):
	if not _id(obj):
		return ""
	if _id(obj) == player_id:
		return "player"
	return bridge._semantic_id(obj, null)


func _damage(unit, value, _kb, crit, dodge, blocked, _armor, args, _type, _one):
	if not active or not is_instance_valid(unit):
		return
	var source = bridge._property(args, "from", null)
	var box = bridge._property(args, "hitbox", null)
	var origin = bridge._property(box, "from", null)
	var carrier = box.get_parent() if _id(box) and box is Node else null
	var stats = bridge._property(unit, "current_stats", null)
	_emit("hit", [_id(unit), _name(unit), value, crit, dodge, blocked,
		bridge._property(args, "from_player_index", -1), _id(source), _name(source),
		_id(origin), _name(origin), _id(carrier), _name(carrier),
		bridge._property(box, "player_attack_id", -1), bridge._property(stats, "health", null),
		bridge._property(args, "is_burning", false)])


func _dying(unit, args):
	if not active or not is_instance_valid(unit):
		return
	var source = bridge._property(args, "from", null)
	var pos = unit.global_position
	_emit("death", [_id(unit), _name(unit), bridge._property(args, "cleaning_up", false),
		bridge._property(args, "enemy_killed_by_player", false),
		bridge._property(args, "killed_by_player_index", -1),
		bridge._property(args, "killing_blow_dmg_value", null), _id(source), _name(source),
		int(round(pos.x)), int(round(pos.y))])
	if tail != null and unit.is_connected("died", tail, "close_scope"):
		deaths.append([_id(unit), seq, Engine.get_physics_frames()])


func _gold():
	if not active or main_ref == null:
		return
	var main = main_ref.get_ref()
	if not is_instance_valid(main):
		return
	var container = main.get_node_or_null("Materials")
	var gold = null
	if container != null and container.get_child_count() > 0:
		gold = container.get_child(container.get_child_count() - 1)
	var active_golds = bridge._property(main, "_active_golds", null)
	if typeof(active_golds) == TYPE_ARRAY and not active_golds.empty() and _id(active_golds.back()):
		gold = active_golds.back()
	var cause = 0
	if not deaths.empty() and deaths.back()[2] == Engine.get_physics_frames():
		cause = deaths.back()[1]
		if deaths.back().size() > 3:
			var entering = deaths.back().pop_back().get_ref()
			if _id(entering):
				gold = entering
	if gold is Node2D:
		_watch(gold, "picked_up", "_pickup")
		_emit("drop", [_id(gold), bridge._property(gold, "value", null),
			int(round(gold.global_position.x)), int(round(gold.global_position.y)), cause])
	else:
		_emit("drop", [0, null, null, null, cause])


func _pickup(item, index):
	if active and is_instance_valid(item):
		_emit("pickup", [_id(item), bridge._property(item, "value", null), index])


func _balance(value, index):
	_emit("wallet", [value, index])
