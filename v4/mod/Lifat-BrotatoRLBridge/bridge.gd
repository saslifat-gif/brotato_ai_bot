extends Node

const PROTOCOL_VERSION := 1
const MOD_VERSION := "0.3.40"
const LOSS_CONFIRM := "/root/Main/UI/RetryWave/Menu/OkButton"
const HOST := "127.0.0.1"
const PORT := 4242
const RAW_RECORD_PORT := 4243
const RAW_RECORD_HZ := 60.0
const RECONNECT_MS := 1000
const ACTION_STALE_MS := 1500
const DEFAULT_STATE_HZ := 24.0
# 24 Hz remains the production default.  The upper bound is deliberately
# wider so the same bridge can run the controlled 24/30/40/60 Hz sensitivity
# experiment without changing any policy code.
const MAX_STATE_HZ := 60.0
# The rich policy consumes at most 20 enemies, 20 projectiles and 8 pickups.
# Keep generous headroom without reflecting and serializing hundreds of nodes
# on Godot's main thread every frame in dense late waves.
const MAX_ENEMIES := 64
const MAX_PROJECTILES := 64
const MAX_PICKUPS := 32
const MAX_ATTACK_INDICATORS := 32
const MAX_COMBAT_WEAPONS := 6
# Baby can earn extra equipment slots. The policy encoder still uses
# its original six inputs. The movement controller can see all weapons.
const MAX_ROSTER_WEAPONS := 24
const MAX_INDICATOR_SCAN_NODES := 500
const MAX_UI_ACTIONS := 64
const MAX_BUILD_ITEMS := 128
const FULL_ARENA_GRID_COLUMNS := 10
const FULL_ARENA_GRID_ROWS := 6
const BULLET_GRID_COLUMNS := 20
const BULLET_GRID_ROWS := 12
const BULLET_GRID_CHANNELS := 10
const BULLET_GRID_WIDTH := 1600.0
const BULLET_GRID_HEIGHT := 900.0
const BULLET_PATH_HORIZONS := [0.0, 0.25, 0.5, 0.75, 1.0]
# Path risk is deliberately refreshed less often than the control state.  Use
# wall time rather than control ticks so the rate experiment changes only the
# decision schedule, not the freshness of the policy input.
const PROJECTILE_PATH_REFRESH_MS := 167
# Keep a short per-projectile history so the forecast can react to homing,
# curved and accelerating attacks instead of assuming the latest velocity is
# valid for the whole one-second horizon.
const PROJECTILE_HISTORY_SAMPLES := 6
const PROJECTILE_HISTORY_MAX_AGE_MS := 1000
const PROJECTILE_MAX_ACCELERATION := 6000.0
const ARENA_GRID_REFRESH_MS := 83
const BULLET_ACTION_VECTORS := [
	Vector2.ZERO,
	Vector2(0, -1),
	Vector2(0, 1),
	Vector2(-1, 0),
	Vector2(1, 0),
	Vector2(-0.70710678, -0.70710678),
	Vector2(0.70710678, -0.70710678),
	Vector2(-0.70710678, 0.70710678),
	Vector2(0.70710678, 0.70710678)
]
const BUILD_STAT_KEYS := [
	"stat_max_hp",
	"stat_armor",
	"stat_crit_chance",
	"stat_luck",
	"stat_attack_speed",
	"stat_elemental_damage",
	"stat_hp_regeneration",
	"stat_lifesteal",
	"stat_melee_damage",
	"stat_percent_damage",
	"stat_dodge",
	"stat_engineering",
	"stat_range",
	"stat_ranged_damage",
	"stat_speed",
	"stat_harvesting"
]

var _stream: StreamPeerTCP = StreamPeerTCP.new()
var _raw_server: TCP_Server = TCP_Server.new()
var _raw_stream: StreamPeerTCP = null
var _raw_state_elapsed := 0.0
var _raw_record_connected := false
var _receive_buffer := ""
var _last_status: int = 0
var _next_connect_ms := 0
var _connected := false
var _state_elapsed := 0.0
var _tick := 0
var _speed_player_id := 0
var _measured_move_speed := 0.0
var _measured_speed_stat := 0.0
var _latest_action := 0
var _soldier_taps := OS.get_environment("BROTATO_SOLDIER_TAPS") == "1"
var _stop_exit := 0
var _released_at := -1
var _last_action_ms := 0
var _last_action_physics_frame := -1
var _first_movement_ms := -1
var _first_movement_frame := -1
var _poll_at_movement := OS.get_environment("BROTATO_POLL_AT_MOVEMENT") == "1"
var _last_movement_poll := -1
var _accepted_at_movement := false
var _read_in_physics := false
var _last_sequence := -1
var _session_id := "%d-%d" % [OS.get_unix_time(), OS.get_ticks_msec()]
var _kills_this_wave := 0
var _last_roster := {}
var _observed_arrivals := 0
var _peak_roster := 0
var _reported_dead := {}
var _split_deaths := []
var _peak_unreported := 0
var _last_wave_number := -1
var _reset_kills_on_combat := false
var _observed_player = null
var _logged_player_probe := false
var _entity_static_cache := {}
var _projectile_static_cache := {}
var _pickup_static_cache := {}
var _tree_positions := []
var _turret_positions := []
var _item_wave := -1
var _item_player := -1
var _tactic_items := {}
var _aura_pets := {}
var _hurtbox_player := -1
var _recent_contacts := []
var _trees_checked_ms := -1000
var _latest_human_action := 0
var _last_human_input_ms := 0
var _latest_human_input := {}
var _last_attack_indicators := []
var _timed_warnings := []
var _window_cache := {}
var _indicator_scan_nodes := 0
var _indicator_scan_seen := {}
var _projectile_scan_nodes := 0
var _projectile_labels := {}
var _spawned_bullets := {}
var _additional_shots := 0
var _logged_semantic_probes := {}
var _last_indicator_scan_tick := -999999
var _last_indicator_scan_ms := -999999
var _last_projectile_path_tick := -999999
var _last_projectile_path_refresh_ms := -999999
var _last_projectile_paths := {}
var _projectile_motion_history := {}
var _last_arena_grid_tick := -999999
var _last_arena_grid_refresh_ms := -999999
var _last_arena_enemy_grid := []
var _last_state_profile_tick := -999999
var _requested_state_hz := 24.0
var _property_name_cache := {}
var _training_paused := false
# Opt-in for fresh-game evaluations. Leave the trainer's reset logic intact
# for ordinary practice sessions launched without this environment flag.
var _fresh_training := OS.get_environment("BROTATO_FRESH_TRAINING") == "1"
var _meter_mix := OS.get_environment("BROTATO_GAME_MIX") == "1"
var _next_meter_ms := 0
var _native_stat_api := false
var _training_inventory := OS.get_environment("BROTATO_TRAINING_INVENTORY") == "1"
var _shop_numbers := {}
var _evaluation_only := OS.get_environment("BROTATO_EVAL_NO_RETRY") == "1"
var _borderless_evaluation := OS.get_environment("BROTATO_EVAL_BORDERLESS") == "1"
var _wave_restart_state = null
var _wave_restart_number := -1

const BRIDGE_RESTART_WAVE_ACTION := "bridge://restart_wave"
const MANUAL_MARK_KEY := KEY_F9
const MANUAL_MARK_KEY_NAME := "F9"
const MAX_MANUAL_MARKS := 256

var _manual_mark_sequence := 0
var _manual_marks := []
var _last_rich_manual_mark_sequence := 0
var _last_raw_manual_mark_sequence := 0


var _marathon_hud = null
var _combat_events = null
var _hud_only := OS.get_environment("BROTATO_HUD_ONLY") == "1"
var _hud_next_ms := 0


func _ready() -> void:
	var trace_path := OS.get_environment("BROTATO_COMBAT_EVENTS")
	if _fresh_training and not _hud_only and not trace_path.empty():
		var trace_script = load(get_script().resource_path.get_base_dir().plus_file("combat_events.gd"))
		if trace_script != null and trace_script.can_instance():
			var recorder = trace_script.new()
			if recorder.start(self, trace_path):
				_combat_events = recorder
	if (_fresh_training or _hud_only) and OS.get_environment("BROTATO_HUD_FONT") != "":
		var hud_script = load(get_script().resource_path.get_base_dir().plus_file("marathon_hud.gd"))
		if hud_script != null and hud_script.can_instance():
			var hud_layer = CanvasLayer.new()
			hud_layer.layer = 90
			add_child(hud_layer)
			_marathon_hud = hud_script.new()
			hud_layer.add_child(_marathon_hud)
	if _hud_only:
		OS.vsync_enabled = false
		Engine.target_fps = 60
		call_deferred("_fit_borderless_window")
		set_process_input(false)
		return
	if _fresh_training:
		# Some rotating shots live under their attack instead of a known
		# projectile container. Keep weak handles to visible scene bullets.
		get_tree().connect("node_added", self, "_notice_enemy_bullet")
		get_tree().connect("node_added", self, "_notice_aura_pet")
		# A virtual X display may block GL swap completion without a viewer.
		OS.vsync_enabled = false
		Engine.target_fps = 60
		OS.set_window_title("Brotato AI Training")
		call_deferred("_fit_borderless_window")
		# The newer solo game gets effective stats by integer ID and player.
		# Older builds with the string getter must stay on the fallback.
		if RunData != null:
			for method in RunData.get_method_list():
				if method.name == "get_stat":
					var args = method.get("args", [])
					_native_stat_api = (args.size() == 2 and args[0].type == TYPE_INT
						and args[1].type == TYPE_INT and method.get("return", {}).get("type") == TYPE_REAL)
					print("[BrotatoRLBridge] per-player stats ", _native_stat_api)
					break
	set_pause_mode(PAUSE_MODE_PROCESS)
	set_process_input(true)
	if _evaluation_only and _borderless_evaluation:
		call_deferred("_fit_borderless_window")
	_next_connect_ms = 0
	var raw_error := _raw_server.listen(RAW_RECORD_PORT, HOST)
	if raw_error == OK:
		print("[BrotatoRLBridge] raw recorder listening on %s:%d" % [HOST, RAW_RECORD_PORT])
	else:
		print("[BrotatoRLBridge] raw recorder disabled; listen error=%d" % raw_error)
	print("[BrotatoRLBridge] ready; waiting for trainer at %s:%d" % [HOST, PORT])


func _fit_borderless_window() -> void:
	# The setting only applies to a dedicated local evaluation process.
	var screen := OS.current_screen
	var origin := OS.get_screen_position(screen)
	var size := OS.get_screen_size(screen)
	if size.x <= 0 or size.y <= 0:
		return
	OS.window_fullscreen = false
	OS.window_maximized = false
	OS.window_borderless = true
	OS.window_position = origin
	OS.window_size = size
	OS.window_position = origin


func _display_state() -> Dictionary:
	var size := OS.window_size
	var position := OS.window_position
	var screen_size := OS.get_screen_size()
	var origin := OS.get_screen_position()
	return {
		"fullscreen": OS.window_fullscreen, "borderless": OS.window_borderless,
		"window": [size.x, size.y], "screen": [screen_size.x, screen_size.y],
		"position": [position.x, position.y], "origin": [origin.x, origin.y]
	}


func _input(event) -> void:
	# F9 is an observation-only bookmark. It never changes the requested
	# movement, pauses the game, or consumes the event, so the production
	# controller and the human's actual input path remain unchanged.
	if not (event is InputEventKey):
		return
	if not event.pressed or event.echo or event.scancode != MANUAL_MARK_KEY:
		return
	_record_manual_mark()


# Preview a human-controlled game without the trainer or recorder sockets.
func _sync_preview_hud() -> void:
	var now := OS.get_ticks_msec()
	if _marathon_hud == null or now < _hud_next_ms:
		return
	_hud_next_ms = now + 250
	var root := get_tree().get_root()
	var main = root.get_node_or_null("Main")
	var run = root.get_node_or_null("RunData")
	if main == null or run == null:
		_marathon_hud.hide()
		return
	var player = _find_player(root, main)
	if not is_instance_valid(player):
		_marathon_hud.hide()
		return
	var dead := bool(_property(main, "_is_run_lost", false)) or bool(_property(player, "dead", false))
	var won := bool(_property(main, "_is_run_won", false))
	var phase := _phase_for_scene("Main", player, main, dead, won, _detect_visible_ui_phase(main))
	_marathon_hud.sync(self, phase, run, _run_player_data(run, player))


func _process(delta: float) -> void:
	if _hud_only:
		_sync_preview_hud()
		return
	_poll_raw_recorder()
	_raw_state_elapsed += delta
	if _raw_state_elapsed >= 1.0 / RAW_RECORD_HZ:
		_raw_state_elapsed = fmod(_raw_state_elapsed, 1.0 / RAW_RECORD_HZ)
		_publish_raw_state()
	_poll_connection()
	if not _connected:
		return
	_read_messages()
	if _training_paused:
		return
	_state_elapsed += delta
	var interval := _state_interval_sec()
	if _state_elapsed >= interval and Engine.get_physics_frames() > _last_action_physics_frame:
		# Keep the cadence independent of policy latency; do not build a burst
		# of overdue states after a slow frame.
		_state_elapsed = fmod(_state_elapsed, interval)
		_publish_state()

func _state_interval_sec() -> float:
	# Respect the trainer's requested control rate at every wave. The previous
	# adaptive cap silently reduced late-wave control to 12 Hz exactly when boss
	# projectiles require the fastest reaction loop.
	return 1.0 / clamp(_requested_state_hz, 4.0, MAX_STATE_HZ)


func _poll_connection() -> void:
	var status := _stream.get_status()
	if status != _last_status:
		_last_status = status
		if status == _stream.STATUS_CONNECTED:
			_connected = true
			_requested_state_hz = 24.0
			_receive_buffer = ""
			_send_hello()
			print("[BrotatoRLBridge] trainer connected")
		elif status == _stream.STATUS_ERROR or status == _stream.STATUS_NONE:
			if _connected:
				print("[BrotatoRLBridge] trainer disconnected; human control restored")
			_connected = false
			_stop_exit = 0
			_training_paused = false
			_resume_game()

	if _connected or status == _stream.STATUS_CONNECTING:
		return
	var now := OS.get_ticks_msec()
	if now < _next_connect_ms:
		return
	_stream = StreamPeerTCP.new()
	_last_status = _stream.STATUS_NONE
	_next_connect_ms = now + RECONNECT_MS
	var error := _stream.connect_to_host(HOST, PORT)
	if error != OK:
		_connected = false


func _poll_raw_recorder() -> void:
	if _raw_server.is_connection_available():
		if _raw_record_connected and _raw_stream != null:
			_raw_stream.disconnect_from_host()
		_raw_stream = _raw_server.take_connection()
		_raw_record_connected = _raw_stream != null
		if _raw_record_connected:
			print("[BrotatoRLBridge] raw recorder connected")
	if not _raw_record_connected or _raw_stream == null:
		return
	if _raw_stream.get_status() != _raw_stream.STATUS_CONNECTED:
		_raw_record_connected = false
		_raw_stream = null
		print("[BrotatoRLBridge] raw recorder disconnected")


func _read_messages(movement_only := false) -> void:
	var available := _stream.get_available_bytes()
	if available > 0:
		var result := _stream.get_partial_data(available)
		if result[0] != OK:
			_connected = false
			if not movement_only:
				_resume_game()
			return
		_receive_buffer += result[1].get_string_from_utf8()
	elif _receive_buffer.empty() or movement_only:
		return
	while true:
		var newline := _receive_buffer.find("\n")
		if newline < 0:
			break
		var line := _receive_buffer.substr(0, newline).strip_edges()
		# Never run menu, reset, pause or error handlers inside physics.
		# Keep other packets in order for _process, even if no more arrive.
		if movement_only and not _take_pending_action(line):
			return
		_receive_buffer = _receive_buffer.substr(newline + 1)
		if movement_only:
			return
		if not line.empty():
			_handle_message(line)


func _take_pending_action(line: String) -> bool:
	var parsed := JSON.parse(line)
	if parsed.error != OK or typeof(parsed.result) != TYPE_DICTIONARY:
		return false
	var message: Dictionary = parsed.result
	if int(message.get("protocol", -1)) != PROTOCOL_VERSION or message.get("type") != "action":
		return false
	var action := int(message.get("action", -1))
	if action < 0 or action > 8 or int(message.get("sequence", -1)) <= _last_sequence:
		return false
	_accept_action(message, true)
	return true


func _accept_action(message: Dictionary, in_step: bool) -> void:
	_latest_action = int(message.get("action", 0))
	_stop_exit = 0
	_released_at = -1
	if _soldier_taps and _latest_action == 0:
		var next := int(message.get("stop_exit", 0))
		if next >= 1 and next <= 8:
			_stop_exit = next
	_training_paused = false
	_last_sequence = int(message.get("sequence", -1))
	_last_action_ms = OS.get_ticks_msec()
	# Count completed steps on the old input. During a movement read the
	# current step is still in progress and will consume this new input.
	_last_action_physics_frame = Engine.get_physics_frames() - int(in_step)
	_accepted_at_movement = in_step
	_first_movement_ms = -1
	_first_movement_frame = -1
	if not in_step:
		_resume_game()


func _movement_at(frame: int) -> int:
	# One precomputed, two-step firing pause. A newer packet always wins.
	# Only movement consumes this plan. Rendering and raw observers cannot
	# trigger an early release or move the sequence acknowledgement.
	if _stop_exit > 0 and frame > _last_action_physics_frame + 2:
		if _released_at < 0:
			_released_at = frame
		return _stop_exit
	return _latest_action


func _handle_message(line: String) -> void:
	var parsed := JSON.parse(line)
	if parsed.error != OK or typeof(parsed.result) != TYPE_DICTIONARY:
		_send_error("invalid_json")
		return
	var message: Dictionary = parsed.result
	if int(message.get("protocol", -1)) != PROTOCOL_VERSION:
		_send_error("protocol_mismatch")
		return
	var message_type := str(message.get("type", ""))
	if message_type == "action":
		var action := int(message.get("action", 0))
		if action < 0 or action > 8:
			_send_error("invalid_action")
			return
		_accept_action(message, false)
	elif message_type == "reset":
		_latest_action = 0
		_stop_exit = 0
		_last_action_ms = 0
		_resume_game()
		# Scene-specific automatic reset is intentionally deferred until the
		# installed game version's menu hooks have been verified. The Python
		# environment waits safely while the user starts the next wave/run.
		_send({
			"type": "event",
			"event": "manual_reset_required",
			"sequence": int(message.get("sequence", -1))
		})
	elif message_type == "ui_action":
		_stop_exit = 0
		_last_sequence = int(message.get("sequence", -1))
		_activate_ui_action(str(message.get("target", "")), _last_sequence)
	elif message_type == "configure":
		_requested_state_hz = clamp(float(message.get("state_hz", DEFAULT_STATE_HZ)), 4.0, MAX_STATE_HZ)
		_send({
			"type": "event",
			"event": "configured",
			"state_hz": _requested_state_hz
		})
	elif message_type == "training_pause":
		if _evaluation_only:
			_send_error("training_pause_disabled")
			return
		_training_paused = bool(message.get("paused", false))
		_stop_exit = 0
		if _training_paused:
			get_tree().set_pause(true)
		else:
			# Give the next inference step a full stale-action window. An action
			# message also clears this pause as a fail-safe.
			_last_action_ms = OS.get_ticks_msec()
			_resume_game()
		_send({
			"type": "event",
			"event": "training_pause",
			"paused": _training_paused
		})
	else:
		_send_error("unknown_message_type")


func should_control() -> bool:
	return _connected and OS.get_ticks_msec() - _last_action_ms <= ACTION_STALE_MS


func get_movement() -> Vector2:
	if (_fresh_training and _poll_at_movement and _connected and not _training_paused
			and Engine.is_in_physics_frame() and _last_movement_poll != Engine.get_physics_frames()):
		_last_movement_poll = Engine.get_physics_frames()
		_read_messages(true)
	# A read by the movement behavior precedes the resulting position update.
	if _fresh_training and _first_movement_ms < 0:
		_first_movement_ms = OS.get_ticks_msec()
		_first_movement_frame = Engine.get_physics_frames()
		_read_in_physics = Engine.is_in_physics_frame()
	var movement := _movement_at(Engine.get_physics_frames()) if _stop_exit > 0 and Engine.is_in_physics_frame() else _latest_action
	match movement:
		1:
			return Vector2(0, -1)
		2:
			return Vector2(0, 1)
		3:
			return Vector2(-1, 0)
		4:
			return Vector2(1, 0)
		5:
			return Vector2(-1, -1).normalized()
		6:
			return Vector2(1, -1).normalized()
		7:
			return Vector2(-1, 1).normalized()
		8:
			return Vector2(1, 1).normalized()
		_:
			return Vector2.ZERO


func observe_movement_behavior(behavior, human_movement = Vector2.ZERO) -> void:
	# This hook runs from the movement behavior owned by the live player. It is
	# more reliable than version-specific Main/TempStats fields, especially in
	# newer co-op-capable builds.
	if behavior == null:
		return
	_latest_human_action = _movement_to_action(human_movement)
	_last_human_input_ms = OS.get_ticks_msec()
	_latest_human_input = _capture_human_input(human_movement)
	var candidate = _property(behavior, "player", null)
	if candidate == null:
		candidate = behavior.get_parent()
	while candidate != null:
		if _property(candidate, "current_stats", null) != null:
			_observed_player = candidate
			return
		candidate = candidate.get_parent()


func record_enemy_death() -> void:
	_kills_this_wave += 1


func _observe_contacts(player) -> Array:
	# Contact is evidence of an overlap. Dodge, immunity and shields still
	# belong to the game. Never retain an area or its parent between frames.
	if not _fresh_training or player == null:
		_recent_contacts = []
		return []
	if player.get_instance_id() != _hurtbox_player:
		_hurtbox_player = player.get_instance_id()
		_recent_contacts = []
		var area = _first_property(player, ["_hurtbox", "hurtbox"], null)
		if area == null:
			area = player.get_node_or_null("Hurtbox")
		if area is Area2D and not area.is_connected("area_entered", self, "_record_contact"):
			area.connect("area_entered", self, "_record_contact")
	var now := OS.get_ticks_msec()
	while not _recent_contacts.empty() and now - _recent_contacts[0]["time"] > 180:
		_recent_contacts.pop_front()
	return _recent_contacts.duplicate()


func _record_contact(area) -> void:
	if not is_instance_valid(area) or not (area is Area2D):
		return
	var actor = area.get_parent()
	if not (actor is Node2D):
		return
	if _recent_contacts.size() >= 8:
		_recent_contacts.pop_front()
	_recent_contacts.append({
		"time": OS.get_ticks_msec(), "runtime_id": str(actor.get_instance_id()),
		"id": _semantic_id(actor, null), "position": _vector_json(actor.global_position),
		"area_position": _vector_json(area.global_position)
	})


func _observe_enemy_death(enemy) -> void:
	if enemy == null or not enemy.has_signal("died"):
		return
	if not enemy.is_connected("died", self, "_on_enemy_died_observed"):
		enemy.connect("died", self, "_on_enemy_died_observed")
		if _combat_events != null:
			_combat_events._spawn(enemy)


func _on_enemy_died_observed(enemy, _death_data) -> void:
	if _fresh_training and typeof(enemy) == TYPE_OBJECT and is_instance_valid(enemy):
		_reported_dead[enemy.get_instance_id()] = true
		# Keep only the signal, never a reference to a destroyed enemy.
		# A unit disappearing from the nearest-64 list is not a kill.
		var kind = _entity_static_data(enemy).get("id", "")
		if (kind == "spawner" or kind == "junkie") and enemy is Node2D and _split_deaths.size() < 48:
			var point = enemy.global_position
			_split_deaths.append([str(enemy.get_instance_id()), kind, int(point.x), int(point.y)])
	record_enemy_death()


func record_player_death() -> void:
	_reset_kills_on_combat = true


func _loss_confirmation(target: String) -> bool:
	# The no-retry defeat dialog lives under RetryWave too. Only its
	# single native OK control can advance to a completed run's results.
	if target != LOSS_CONFIRM:
		return false
	var scene = get_tree().current_scene
	if scene == null or str(scene.name) != "Main":
		return false
	var controls := []
	_collect_opening_controls(scene, controls)
	if controls.size() != 1:
		return false
	var control = controls[0]
	return control.get("path", "") == LOSS_CONFIRM and control.get("text", "") == "OK_BUTTON" and bool(control.get("enabled", false))


func _activate_ui_action(target: String, sequence: int) -> void:
	if (_evaluation_only or _fresh_training) and (target == BRIDGE_RESTART_WAVE_ACTION or ("retry" in target.to_lower() and not _loss_confirmation(target))):
		_send_ui_result(sequence, target, false, "wave_retry_disabled")
		return
	if target == BRIDGE_RESTART_WAVE_ACTION:
		_restart_saved_wave(sequence, target)
		return
	var root := get_tree().get_root()
	var scene = get_tree().current_scene
	var node = root.get_node_or_null(NodePath(target))
	if node == null or not (node is BaseButton):
		_send_ui_result(sequence, target, false, "target_not_button")
		return
	if scene == null or (node != scene and not scene.is_a_parent_of(node)):
		_send_ui_result(sequence, target, false, "target_outside_scene")
		return
	if bool(_property(node, "disabled", false)) or not node.is_visible_in_tree():
		_send_ui_result(sequence, target, false, "target_unavailable")
		return
	# A signal alone does not change a toggle button's state. Apply the
	# native toggle first so the normal lock handler sees the new value.
	if str(node.name) == "LockButton" and node.toggle_mode:
		node.pressed = not node.pressed
	if (_fresh_training and target.begins_with("/root/Shop/Content/") and "/WeaponsContainer/" in target
			and "/Elements/" in target and node.focus_mode != Control.FOCUS_NONE):
		# Match keyboard selection of the equipped cell before the native
		# dialog requests focus. No purchase or inventory edits happen here.
		node.grab_focus()
	node.emit_signal("pressed")
	_send_ui_result(sequence, target, true, "")
	_state_elapsed = _state_interval_sec()


func _restart_saved_wave(sequence: int, target: String) -> void:
	if _wave_restart_state == null or _wave_restart_number <= 1:
		_send_ui_result(sequence, target, false, "restart_state_unavailable")
		return
	var restored_state = _wave_restart_state.duplicate(true)
	ProgressData.current_run_state = restored_state
	RunData.resume_from_state(restored_state)
	_resume_game()
	var error = get_tree().change_scene(MenuData.shop_scene)
	if error != OK:
		_send_ui_result(sequence, target, false, "change_scene_%d" % error)
		return
	_latest_action = 0
	_last_action_ms = 0
	_reset_kills_on_combat = true
	_send_ui_result(sequence, target, true, "")
	_state_elapsed = _state_interval_sec()
	print("[BrotatoRLBridge] restored shop before wave %d" % _wave_restart_number)


func _send_ui_result(sequence: int, target: String, ok: bool, error: String) -> void:
	_send({
		"type": "event",
		"event": "ui_action_result",
		"sequence": sequence,
		"target": target,
		"ok": ok,
		"error": error
	})


func _movement_items(run_player_data, wave_number: int, player_id: int) -> Dictionary:
	# A new shop loadout can change what a full-health fruit is worth.
	# Read only the few passive effects that change movement, once per wave.
	if _item_wave == wave_number and _item_player == player_id:
		return _tactic_items
	_item_wave = wave_number
	_item_player = player_id
	_tactic_items = {}
	var items = _property(run_player_data, "items", [])
	if typeof(items) != TYPE_ARRAY:
		return _tactic_items
	for item in items:
		var key := str(_property(item, "my_id", ""))
		if key in ["item_extra_stomach", "item_spicy_sauce", "item_torture", "item_blood_donation", "item_bloody_hand", "item_blood_bag", "item_doc_moth", "item_catling_gun", "item_lootworm"]:
			_tactic_items[key] = int(_tactic_items.get(key, 0)) + 1
		var tags = _property(item, "tags", [])
		# Beast Master is an inventory entry tagged "pet", too. Only
		# actual pet items count for the movement threshold.
		if key.begins_with("item_") and typeof(tags) == TYPE_ARRAY and "pet" in tags:
			_tactic_items["pets"] = int(_tactic_items.get("pets", 0)) + 1
	return _tactic_items


func _notice_aura_pet(node) -> void:
	if not (node is Node2D) or node.filename == "" or _aura_pets.size() >= 64:
		return
	var file := String(node.filename).get_file().get_basename()
	if file in ["doc_moth", "catling_gun", "pet_doc_moth", "pet_catling_gun"]:
		var kind := "doc_moth" if file.ends_with("doc_moth") else "catling_gun"
		_aura_pets[node.get_instance_id()] = [kind, weakref(node)]


func _visible_aura_pets(main) -> Array:
	var result := []
	for key in _aura_pets.keys():
		var kind = _aura_pets[key][0]
		var pet = _aura_pets[key][1].get_ref()
		if pet == null or not pet.is_inside_tree() or pet.is_queued_for_deletion():
			_aura_pets.erase(key)
			continue
		if main != null and _tactic_items.has("item_" + kind) and pet.is_visible_in_tree() and main.is_a_parent_of(pet):
			result.append({"id": kind, "position": _vector_json(pet.global_position)})
	return result


func _visible_trees(main) -> Array:
	# Trees and turrets share a scan of stationary, visible units. Keep
	# both out of the enemy and material budgets.
	if not _fresh_training or main == null:
		_tree_positions = []
		_turret_positions = []
		_trees_checked_ms = -1000
		return []
	var now := OS.get_ticks_msec()
	if now - _trees_checked_ms >= 225:
		_trees_checked_ms = now
		_tree_positions = []
		_turret_positions = []
		for group_path in ["Entities", "Structures"]:
			var entities = main.get_node_or_null(group_path)
			if entities == null:
				continue
			for entity in entities.get_children():
				if not (entity is Node2D) or not entity.is_visible_in_tree():
					continue
				var tree := bool(entity.filename.ends_with("/tree.tscn") or entity.name.begins_with("Tree@") or entity.name.begins_with("@Tree@") or entity.name == "Tree")
				if not tree and not ("turret" in entity.filename or "turret" in String(entity.name).to_lower()):
					continue
				if entity.is_queued_for_deletion() or bool(_property(entity, "dead", false)):
					continue
				if tree and _tree_positions.size() < 32:
					_tree_positions.append(_vector_json(entity.global_position))
				elif not tree and _turret_positions.size() < 32:
					_turret_positions.append(_vector_json(entity.global_position))
	return _tree_positions


func _publish_state() -> void:
	var eligible_ms := OS.get_ticks_msec()
	var started_ms := eligible_ms
	_tick += 1
	var state := _build_state()
	if _combat_events != null:
		state["combat_event_seq"] = _combat_events.seq
	state["physics_frame"] = Engine.get_physics_frames()
	state["physics_hz"] = Engine.iterations_per_second
	state["time_scale"] = Engine.time_scale
	if _soldier_taps and _fresh_training and _poll_at_movement and state.get("phase") == "combat":
		state["stop_steps"] = 2
		if _stop_exit > 0:
			state["stop_exit"] = _stop_exit
			state["released_at"] = _released_at
	if _fresh_training and _first_movement_ms >= 0 and _last_action_ms > 0:
		state["action_timing"] = [
			_latest_action, _last_action_physics_frame, _last_action_ms,
			_first_movement_frame, _first_movement_ms, _accepted_at_movement, _read_in_physics
		]
	if _meter_mix and eligible_ms >= _next_meter_ms:
		_next_meter_ms = eligible_ms + 5000
		var levels = {}
		for i in range(AudioServer.get_bus_count()):
			levels[AudioServer.get_bus_name(i)] = [
				AudioServer.is_bus_mute(i), AudioServer.get_bus_volume_db(i),
				max(AudioServer.get_bus_peak_volume_left_db(i, 0), AudioServer.get_bus_peak_volume_right_db(i, 0))
			]
		print("[BrotatoRLBridge] audio meters ", levels)
	state["bridge_eligible_at_ms"] = eligible_ms
	state["bridge_dispatch_at_ms"] = OS.get_ticks_msec()
	_send(state)
	var elapsed_ms := OS.get_ticks_msec() - started_ms
	if elapsed_ms >= 30 and _tick - _last_state_profile_tick >= 24:
		_last_state_profile_tick = _tick
		print(
			"[BrotatoRLBridge] slow_state_ms=%d enemies=%d projectiles=%d indicators=%d stages=%s" % [
				elapsed_ms,
				state.get("enemies", []).size(),
				state.get("projectiles", []).size(),
				state.get("attack_indicators", []).size(),
				str(state.get("bridge_profile_ms", {}))
			]
		)


func _publish_raw_state() -> void:
	if not _raw_record_connected or _raw_stream == null:
		return
	var payload := _build_raw_state()
	payload["protocol"] = PROTOCOL_VERSION
	var data := (to_json(payload) + "\n").to_utf8()
	if _raw_stream.put_data(data) != OK:
		_raw_record_connected = false
		_raw_stream = null


# Keep the full roster for the grid and path predictions. Only the serialized
# enemy arrays are capped. A boss may also occur in the regular list.
func _detail_roster(roster: Array, bosses: Dictionary, origin: Vector2, limit: int) -> Array:
	# The density grid and swept path scorer still use the complete roster.
	# Sort only the overflow case. Retain bosses, then nearest enemies,
	# breaking distance ties by roster order without mutating the source.
	if roster.size() <= limit:
		return roster
	var order := []
	for i in range(roster.size()):
		var unit = roster[i]
		var data = _entity_static_data(unit)
		var priority = bosses.has(unit.get_instance_id()) or data["is_boss"] or data["is_elite"]
		var pos = _property(unit, "position", Vector2.ZERO)
		var distance = origin.distance_squared_to(pos) if typeof(pos) == TYPE_VECTOR2 else INF
		order.append(Vector2(-1.0 if priority else distance, i))
	order.sort()
	var result := []
	for i in range(limit):
		result.append(roster[int(order[i].y)])
	return result


func _enemy_roster(spawner, boss_ids: Dictionary, present = null) -> Array:
	var priority := []
	var ordinary := []
	var seen: Dictionary = {} if present == null else present
	for source in ["bosses", "enemies"]:
		var entries = _property(spawner, source, [])
		if typeof(entries) != TYPE_ARRAY:
			continue
		for unit in entries:
			if typeof(unit) != TYPE_OBJECT or not is_instance_valid(unit):
				continue
			var uid = unit.get_instance_id()
			if seen.has(uid):
				continue
			seen[uid] = true
			var info = _entity_static_data(unit)
			if source == "bosses":
				boss_ids[uid] = true
			if source == "bosses" or info["is_boss"] or info["is_elite"]:
				priority.append(unit)
			else:
				ordinary.append(unit)
	priority.append_array(ordinary)
	return priority


func _build_raw_state() -> Dictionary:
	var root := get_tree().get_root()
	var main = root.get_node_or_null("Main")
	var player = _find_player(root, main)
	var enemies := []
	var projectiles := []
	var projectile_nodes := []
	var spawner = main.get_node_or_null("EntitySpawner") if main != null else null
	var raw_boss_ids := {}
	var spawned = _enemy_roster(spawner, raw_boss_ids)
	if typeof(spawned) == TYPE_ARRAY:
		var focus = _property(player, "position", Vector2.ZERO)
		for enemy in _detail_roster(spawned, raw_boss_ids, focus, MAX_ENEMIES):
			if enemies.size() >= MAX_ENEMIES or not is_instance_valid(enemy):
				break
			enemies.append({
				"runtime_id": str(enemy.get_instance_id()),
				"position": _vector_json(_first_property(enemy, ["global_position", "position"], Vector2.ZERO)),
				"velocity": _vector_json(_property(enemy, "linear_velocity", Vector2.ZERO)),
				"boss": raw_boss_ids.has(enemy.get_instance_id()) or _entity_static_data(enemy)["is_boss"],
				"elite": _entity_static_data(enemy)["is_elite"],
				"id": _entity_static_data(enemy)["id"]
			})
	if main != null:
		# Keep the 60 Hz recorder useful for trajectory training without running
		# the more expensive path-risk and telegraph scans on every raw tick.
		_collect_projectiles(main, projectiles, MAX_PROJECTILES, projectile_nodes)
	var player_state := _player_state(player)
	var wave_number := int(_first_property(root.get_node_or_null("RunData"), ["current_wave", "wave"], 0))
	return {
		"type": "raw_state",
		"session": _session_id,
		"tick": _tick,
		"published_at_ms": OS.get_ticks_msec(),
		"action": _latest_action,
		"action_sequence": _last_sequence,
		"physics_frame": Engine.get_physics_frames(),
		"action_physics_frame": _last_action_physics_frame,
		"human_action": _latest_human_action,
		"human_input": _latest_human_input.duplicate(true),
		"human_input_age_ms": max(0, OS.get_ticks_msec() - _last_human_input_ms),
		"phase": str(get_tree().current_scene.name) if get_tree().current_scene != null else "",
		"wave": wave_number,
		"player": player_state,
		"enemies": enemies,
		"projectiles": projectiles,
		"manual_marks": _manual_mark_payload("raw")
	}


func _resume_game() -> void:
	get_tree().set_pause(false)


func _exit_tree() -> void:
	if _combat_events != null:
		_combat_events.flush_events()
	if not _hud_only:
		_resume_game()


func _is_horde_wave(run_data, wave_number: int) -> bool:
	# entries are [wave, encounter type, enemy ID]. Type 1 denotes a horde.
	var schedule = _property(run_data, "elites_spawn", [])
	if typeof(schedule) == TYPE_ARRAY:
		for entry in schedule:
			if typeof(entry) == TYPE_ARRAY and entry.size() >= 2:
				if entry[0] == wave_number and entry[1] == 1:
					return true
	return false


func _observe_roster(present: Dictionary, reset: bool) -> void:
	# One frame of IDs only. A new arrival may reuse an ID which had
	# left the roster. Units born and removed between ticks are unseen.
	if reset:
		_last_roster = {}
		_observed_arrivals = 0
		_peak_roster = 0
		_reported_dead.clear()
		_split_deaths = []
		_peak_unreported = 0
	# Death signals can arrive before removal from the spawner.
	# Only count IDs that still overlap the current roster.
	for old_id in _reported_dead.keys():
		if not present.has(old_id):
			_reported_dead.erase(old_id)
	for uid in present:
		if not _last_roster.has(uid):
			_observed_arrivals += 1
	_last_roster = present
	_peak_roster = max(_peak_roster, present.size())
	_peak_unreported = max(_peak_unreported, present.size() - _reported_dead.size())


func _build_state(include_manual_marks: bool = true) -> Dictionary:
	var profile_ms := {}
	var stage_started := OS.get_ticks_msec()
	var root := get_tree().get_root()
	var main = root.get_node_or_null("Main")
	var scene_name := ""
	if get_tree().current_scene != null:
		scene_name = str(get_tree().current_scene.name)
	var player = _find_player(root, main)
	if player != null and not is_instance_valid(player):
		player = null
	if player == null and scene_name.to_lower() == "main" and not _logged_player_probe:
		_logged_player_probe = true
		_log_player_probe(root, main)
	var player_state := _player_state(player)
	var enemies := []
	var projectiles := []
	var projectile_nodes := []
	var pickups := []
	var attack_indicators := []
	var ui_actions := []
	var spawned_enemies := []
	var present_ids := {}
	var roster_boss_ids := {}
	var zone_service = root.get_node_or_null("ZoneService")
	var arena_size = _property(zone_service, "current_zone_max_position", Vector2(1920, 1080))
	if typeof(arena_size) != TYPE_VECTOR2:
		arena_size = Vector2(1920, 1080)

	profile_ms["player_lookup"] = OS.get_ticks_msec() - stage_started
	stage_started = OS.get_ticks_msec()
	if main != null:
		var spawner = main.get_node_or_null("EntitySpawner")
		spawned_enemies = _enemy_roster(spawner, roster_boss_ids, present_ids)
		if typeof(spawned_enemies) == TYPE_ARRAY:
			for unit in spawned_enemies:
				_observe_enemy_death(unit)
			var focus := _json_vector(player_state.get("position", {}))
			for enemy in _detail_roster(spawned_enemies, roster_boss_ids, focus, MAX_ENEMIES):
				if enemies.size() >= MAX_ENEMIES:
					break
				if is_instance_valid(enemy):
					var enemy_info := _entity_state(enemy)
					if roster_boss_ids.has(enemy.get_instance_id()):
						enemy_info["boss_roster"] = true
						if not enemy_info["is_elite"]:
							enemy_info["is_boss"] = true
					enemies.append(enemy_info)
		profile_ms["enemy_export"] = OS.get_ticks_msec() - stage_started
		stage_started = OS.get_ticks_msec()
		var origin := _json_vector(player_state.get("position", {}))
		_collect_projectiles(main, projectiles, MAX_PROJECTILES, projectile_nodes, origin)
		profile_ms["projectile_export"] = OS.get_ticks_msec() - stage_started
		stage_started = OS.get_ticks_msec()
		# Leave room for nearby fruit when a crowd has dropped more than
		# the entire pickup budget in materials. Keep the same payload cap.
		if _fresh_training:
			_append_pickups(main.get_node_or_null("Consumables"), pickups, "consumable", 6, origin)
		_append_pickups(main.get_node_or_null("Items"), pickups, "item", MAX_PICKUPS, origin)
		_append_pickups(main.get_node_or_null("Materials"), pickups, "material", MAX_PICKUPS, origin)
		if not _fresh_training:
			_append_pickups(main.get_node_or_null("Consumables"), pickups, "consumable", MAX_PICKUPS, origin)

	profile_ms["pickup_export"] = OS.get_ticks_msec() - stage_started
	stage_started = OS.get_ticks_msec()
	var timer = _property(main, "_wave_timer", null)
	var run_data = root.get_node_or_null("RunData")
	var run_player_data = _run_player_data(run_data, player)
	var build_state := {}
	var combat_state := {}
	var wave_number := int(_first_property(run_data, ["current_wave", "wave"], 0))
	var health := float(player_state.get("health", 0.0))
	var run_lost := bool(_property(main, "_is_run_lost", false))
	var run_won := bool(_property(main, "_is_run_won", false)) or bool(
		_property(run_data, "run_won", false)
	)
	var dead: bool = run_lost or (player != null and (
		bool(_property(player, "dead", false)) or health <= 0.0
	))
	# Upgrade and retry overlays live inside Main in current Brotato builds.  A
	# cached player reference can therefore remain valid while one of those
	# overlays is waiting for input.  Detect an actionable visible overlay
	# before using the player reference to call the state combat.
	var active_wave := bool(_fresh_training and player != null and not dead and not run_won
		and not get_tree().paused and float(_property(timer, "time_left", 0.0)) > 0.25
		and not bool(_property(main, "_cleaning_up", false)))
	var phase_root = _phase_scan_root(get_tree().current_scene, main, active_wave)
	var visible_ui_phase := _detect_visible_ui_phase(phase_root)
	var phase := _phase_for_scene(
		scene_name,
		player,
		main,
		dead,
		run_won,
		visible_ui_phase
	)
	if _marathon_hud != null:
		_marathon_hud.sync(self, phase, run_data, run_player_data)
	if _combat_events != null:
		_combat_events.sync(main, player, spawned_enemies, wave_number, phase == "combat")
	var opening_controls := []
	var inventory_controls := []
	_shop_numbers = {}
	# The roster runner may return to the title only after an audited run.
	# Keep the visible result controls separate from ordinary shop actions.
	if (_evaluation_only or _fresh_training) and phase in ["menu", "game_over", "victory"]:
		_collect_opening_controls(get_tree().current_scene, opening_controls)
	profile_ms["phase_detection"] = OS.get_ticks_msec() - stage_started
	stage_started = OS.get_ticks_msec()
	if phase == "shop" and not _evaluation_only:
		if not _fresh_training:
			_capture_wave_restart_state(wave_number)
	if phase != "combat" and phase != "wave_end":
		build_state = _build_state_for_policy(run_data, run_player_data)
		if _fresh_training and _training_inventory and scene_name == "Shop" and build_state.get("character_id", "") == "character_multitasker":
			for weapon in build_state.get("weapons", []):
				var held_id = weapon.get("id", "")
				if not held_id.begins_with("weapon_stick_") and held_id.ends_with("_1"):
					phase = "shop"
					_collect_opening_controls(get_tree().current_scene, inventory_controls)
					break
		elif (_evaluation_only or _fresh_training) and scene_name == "Shop" and build_state.get("character_id", "") == "character_ranger":
			# An inventory popup can contain a Recycle button, but this is
			# still a shop. Do not present it as a crate reward.
			for weapon in build_state.get("weapons", []):
				if weapon.get("id", "") == "weapon_pistol_1":
					phase = "shop"
					_collect_opening_controls(get_tree().current_scene, inventory_controls)
					break
		elif _fresh_training and scene_name == "Shop" and (build_state.get("weapons", []).size() in [5, 6] or build_state.get("character_id", "") == "character_king"):
			# Scan the popup on its own so it cannot be hidden by the
			# number of inventory cells. It can outlive the sixth weapon
			# briefly when the shop redraws after a combination.
			var dialog = get_tree().current_scene.get_node_or_null("Content/ItemPopup")
			if dialog != null:
				_collect_opening_controls(dialog, inventory_controls)
				if not inventory_controls.empty():
					phase = "shop"
			var seen := {}
			for gear in build_state["weapons"]:
				var key = gear.get("id", "")
				var king_pair = build_state.get("character_id", "") == "character_king" and key == "weapon_pistol_1"
				if seen.has(key) and not key.ends_with("_4") and (build_state["weapons"].size() == 6 or king_pair):
					var buttons := []
					_collect_opening_controls(get_tree().current_scene, buttons)
					for button in buttons:
						var path = button["path"]
						if "/WeaponsContainer/" in path and path.find("/ItemPopup/") < 0:
							inventory_controls.append(button)
					break
				seen[key] = true
		if phase == "game_over" and _wave_restart_state != null and _wave_restart_number > 1:
			ui_actions.append({
				"id": BRIDGE_RESTART_WAVE_ACTION,
				"name": "BridgeRestartWave",
				"text": "Restart wave",
				"role": "restart",
				"enabled": true,
				"pressed": false
			})
		_collect_ui_actions(get_tree().current_scene, ui_actions, phase)
	elif phase == "combat":
		combat_state = _combat_summary(player, run_data, run_player_data)
		if _fresh_training and player != null:
			combat_state["tactic_items"] = _movement_items(run_player_data, wave_number, player.get_instance_id())
			if not _aura_pets.empty():
				combat_state["aura_pets"] = _visible_aura_pets(main)
		if _marathon_hud != null and _marathon_hud.visible:
			combat_state["hud_stats"] = _marathon_hud.displayed
			_seed_wave_speed(combat_state)
		# Track hostile projectiles at the control-state cadence.  The richer
		# forecast is refreshed less often, but its motion model stays current.
		_update_projectile_motion_history(projectile_nodes)
		# Sample animated warnings every control tick. Refresh the fallback
		# scene search at most every other 24 Hz control tick.
		var now_ms := OS.get_ticks_msec()
		if now_ms - _last_indicator_scan_ms >= 75:
			_last_indicator_scan_tick = _tick
			_last_indicator_scan_ms = now_ms
			_last_attack_indicators = _collect_attack_indicators(main)
		attack_indicators = _timed_warnings.duplicate(true)
		for cached in _last_attack_indicators:
			if attack_indicators.size() >= MAX_ATTACK_INDICATORS:
				break
			var warning = cached.duplicate(true)
			warning["time_to_activate"] = max(0.0, float(cached["time_to_activate"]) - (now_ms - _last_indicator_scan_ms) / 1000.0)
			attack_indicators.append(warning)
	else:
		_last_attack_indicators = []
		_last_indicator_scan_tick = -999999
		_last_indicator_scan_ms = -999999
		_last_projectile_paths = {}
		_last_projectile_path_tick = -999999
		_last_projectile_path_refresh_ms = -999999
		_projectile_motion_history.clear()
		_last_arena_enemy_grid = []
		_last_arena_grid_tick = -999999
		_last_arena_grid_refresh_ms = -999999
	profile_ms["combat_and_ui"] = OS.get_ticks_msec() - stage_started
	stage_started = OS.get_ticks_msec()
	if phase == "combat" and _fresh_training:
		_observe_roster(present_ids, wave_number != _last_wave_number or _reset_kills_on_combat)
	else:
		_observe_roster({}, true)
	if wave_number != _last_wave_number:
		_last_wave_number = wave_number
		_kills_this_wave = 0
	if _reset_kills_on_combat and phase == "combat":
		_kills_this_wave = 0
		_reset_kills_on_combat = false
	var arena_enemy_grid := _cached_arena_enemy_grid(
		spawned_enemies,
		arena_size,
		player_state
	)
	var arena_grid_payload := {}
	if _tick == _last_arena_grid_tick:
		arena_grid_payload = {"enemy": arena_enemy_grid}
	profile_ms["arena_grid"] = OS.get_ticks_msec() - stage_started
	stage_started = OS.get_ticks_msec()
	var projectile_path_state := _cached_projectile_path_state(
		projectile_nodes,
		spawned_enemies,
		player_state,
		combat_state,
		arena_size
	)
	var projectile_path_payload := {}
	if _tick == _last_projectile_path_tick:
		projectile_path_payload = projectile_path_state
	profile_ms["path_risks"] = OS.get_ticks_msec() - stage_started
	var manual_marks := _manual_mark_payload("rich") if include_manual_marks else []
	var trees := _visible_trees(main)
	var contacts := _observe_contacts(player)
	var split_deaths := _split_deaths
	_split_deaths = []
	return {
		"type": "state",
		"bridge_profile_ms": profile_ms,
		"session": _session_id,
		"tick": _tick,
		"published_at_ms": OS.get_ticks_msec(),
		"sequence": _last_sequence,
		"phase": phase,
		"scene": scene_name,
		"player": player_state,
		"arena": {"width": arena_size.x, "height": arena_size.y},
		"wave": {
			"number": wave_number,
			"is_horde": _is_horde_wave(run_data, wave_number),
			"time_left": float(_property(timer, "time_left", 0.0)),
			"duration": float(_property(timer, "wait_time", 60.0))
		},
		"counters": {
			"materials": int(_first_property(
				run_player_data,
				["gold", "materials"],
				_first_property(run_data, ["gold", "materials"], 0)
			)),
			"kills": _kills_this_wave,
			"roster_count": present_ids.size(),
			"peak_roster": _peak_roster,
			"pending_removal": _reported_dead.size(),
			"peak_before_death_signal": _peak_unreported,
			"observed_arrivals": _observed_arrivals
		},
		"enemies": enemies,
		"arena_grid": arena_grid_payload,
		"projectiles": projectiles,
		"additional_shots": _additional_shots if main != null else 0,
		"projectile_paths": projectile_path_payload,
		"pickups": pickups,
		"trees": trees,
		"turrets": _turret_positions,
		"contacts": contacts,
		"split_deaths": split_deaths,
		"attack_indicators": attack_indicators,
		"combat": combat_state,
		"human_action": _latest_human_action,
		"human_input_age_ms": max(0, OS.get_ticks_msec() - _last_human_input_ms),
		"human_input": _latest_human_input.duplicate(true),
		"build": build_state,
		"ui": {"actions": ui_actions, "opening": opening_controls, "inventory": inventory_controls,
			"weapon_values": _shop_numbers},
		"dead": dead,
		"victory": run_won,
		"manual_marks": manual_marks
}


func _record_manual_mark() -> void:
	# Capture the state at the key event, rather than waiting for the next rich
	# state tick. The snapshot is bounded by explicit user marks and is kept in
	# both recorder streams so a mark is not lost to stream scheduling.
	var marked_at_ms := OS.get_ticks_msec()
	var snapshot := _build_state(false)
	_manual_mark_sequence += 1
	var wave_value = snapshot.get("wave", {})
	var wave_number := int(wave_value.get("number", 0)) if typeof(wave_value) == TYPE_DICTIONARY else 0
	var phase := str(snapshot.get("phase", ""))
	var is_death := bool(snapshot.get("dead", false)) or phase == "game_over"
	var marker := {
		"marker_id": "%s:manual:%d" % [_session_id, _manual_mark_sequence],
		"sequence": _manual_mark_sequence,
		"marked_at_ms": marked_at_ms,
		"key": MANUAL_MARK_KEY_NAME,
		"reason": "manual_death_bookmark" if is_death else "manual_bookmark",
		"phase": phase,
		"wave": wave_number,
		"tick": int(snapshot.get("tick", _tick)),
		"state": snapshot
	}
	_manual_marks.append(marker)
	while _manual_marks.size() > MAX_MANUAL_MARKS:
		_manual_marks.pop_front()
	print(
		"[BrotatoRLBridge] manual mark id=%s reason=%s wave=%d phase=%s" % [
			marker["marker_id"], marker["reason"], wave_number, phase
		]
	)


func _manual_mark_payload(stream: String) -> Array:
	var last_sequence := _last_rich_manual_mark_sequence
	if stream == "raw":
		last_sequence = _last_raw_manual_mark_sequence
	var output := []
	for marker in _manual_marks:
		if int(marker.get("sequence", 0)) > last_sequence:
			output.append(marker.duplicate(true))
	if output.empty():
		return output
	var latest_sequence := int(output[output.size() - 1].get("sequence", last_sequence))
	if stream == "raw":
		_last_raw_manual_mark_sequence = latest_sequence
	else:
		_last_rich_manual_mark_sequence = latest_sequence
	_prune_manual_marks()
	return output


func _prune_manual_marks() -> void:
	var acknowledged_through := min(_last_rich_manual_mark_sequence, _last_raw_manual_mark_sequence)
	while not _manual_marks.empty() and int(_manual_marks[0].get("sequence", 0)) <= acknowledged_through:
		_manual_marks.pop_front()


func _capture_human_input(human_movement: Vector2) -> Dictionary:
	# Keep the analog signal before quantization.  The movement hook supplies
	# the game's processed vector; joystick axes provide the raw source when a
	# controller is connected.  Keyboard sessions remain explicitly marked as
	# processed-only instead of pretending that WASD has analog precision.
	var device_id := -1
	var raw := human_movement
	var raw_available := false
	var joypads = Input.get_connected_joypads()
	if typeof(joypads) == TYPE_ARRAY and not joypads.empty():
		device_id = int(joypads[0])
		raw = Vector2(Input.get_joy_axis(device_id, 0), Input.get_joy_axis(device_id, 1))
		raw_available = true
	var buttons := {}
	# Preserve the raw keyboard signal as well as the game's processed vector.
	# This is observation-only telemetry; it does not synthesize or send input.
	# It makes keyboard playthroughs auditable instead of labeling their source
	# as an opaque processed-only signal.
	buttons["key_w"] = Input.is_key_pressed(KEY_W)
	buttons["key_a"] = Input.is_key_pressed(KEY_A)
	buttons["key_s"] = Input.is_key_pressed(KEY_S)
	buttons["key_d"] = Input.is_key_pressed(KEY_D)
	if device_id >= 0:
		for button_id in range(16):
			buttons["joy_%d" % button_id] = bool(Input.is_joy_button_pressed(device_id, button_id))
	return {
		"capture_timestamp_ms": OS.get_ticks_msec(),
		"device_id": device_id,
		"source": "joystick" if raw_available else "keyboard_or_gamepad_processed",
		"raw_available": raw_available,
		"raw_stick": {"x": clamp(raw.x, -1.0, 1.0), "y": clamp(raw.y, -1.0, 1.0)},
		"processed_stick": {"x": clamp(human_movement.x, -1.0, 1.0), "y": clamp(human_movement.y, -1.0, 1.0)},
		"magnitude": human_movement.length(),
		"buttons": buttons,
		"triggers": {
			"left": Input.get_joy_axis(device_id, 2) if device_id >= 0 else 0.0,
			"right": Input.get_joy_axis(device_id, 5) if device_id >= 0 else 0.0
		}
	}


func _capture_wave_restart_state(wave_number: int) -> void:
	# Brotato stores the build entering the next wave in current_run_state while
	# the shop is open. Keep an in-memory deep copy because vanilla game-over
	# clears ProgressData before the trainer can press a retry button.
	var next_wave := wave_number + 1
	if next_wave <= 1:
		return
	if _wave_restart_number == next_wave and _wave_restart_state != null:
		return
	# Current Brotato keeps the authoritative shop-boundary state on disk and
	# may leave the singleton's current_run_state empty until explicitly loaded.
	# Loading it here changes only ProgressData; the live shop remains in RunData.
	ProgressData.load_game_file()
	var current_state = ProgressData.current_run_state
	if current_state == null:
		print("[BrotatoRLBridge] no saved run state before wave %d" % next_wave)
		return
	_wave_restart_state = current_state.duplicate(true)
	_wave_restart_number = next_wave
	print("[BrotatoRLBridge] captured shop before wave %d" % _wave_restart_number)


func _full_arena_enemy_grid(spawned_enemies, arena_size: Vector2, player_state: Dictionary) -> Array:
	# Unlike the detailed entity list, this inexpensive aggregate includes every
	# live enemy. It gives the policy whole-arena density and motion without
	# serializing hundreds of reflected objects in late waves.
	var output := []
	for _index in range(FULL_ARENA_GRID_COLUMNS * FULL_ARENA_GRID_ROWS * 4):
		output.append(0.0)
	if typeof(spawned_enemies) != TYPE_ARRAY:
		return output
	var width := max(1.0, arena_size.x)
	var height := max(1.0, arena_size.y)
	var max_health := max(1.0, float(player_state.get("max_health", 1.0)))
	for enemy in spawned_enemies:
		if enemy == null or not is_instance_valid(enemy):
			continue
		var position = _property(enemy, "position", Vector2.ZERO)
		if typeof(position) != TYPE_VECTOR2:
			continue
		var column := int(clamp(
			floor(position.x / width * FULL_ARENA_GRID_COLUMNS),
			0,
			FULL_ARENA_GRID_COLUMNS - 1
		))
		var row := int(clamp(
			floor(position.y / height * FULL_ARENA_GRID_ROWS),
			0,
			FULL_ARENA_GRID_ROWS - 1
		))
		var offset := (row * FULL_ARENA_GRID_COLUMNS + column) * 4
		var current_stats = _property(enemy, "current_stats", null)
		var static_data := _entity_static_data(enemy)
		var radius := max(1.0, float(static_data.get("radius", 40.0)))
		var damage := max(0.0, float(_first_property(
			current_stats,
			["damage", "contact_damage", "touch_damage"],
			_first_property(enemy, ["damage", "contact_damage", "touch_damage"], 0.0)
		)))
		var velocity = _property(enemy, "linear_velocity", Vector2.ZERO)
		if typeof(velocity) != TYPE_VECTOR2:
			velocity = Vector2.ZERO
		output[offset] += 1.0 / 16.0
		output[offset + 1] += min(1.0, radius / 300.0 + damage / max_health) / 8.0
		output[offset + 2] += clamp(velocity.x / 1000.0, -1.0, 1.0) / 8.0
		output[offset + 3] += clamp(velocity.y / 1000.0, -1.0, 1.0) / 8.0
	for index in range(output.size()):
		output[index] = clamp(float(output[index]), -1.0, 1.0)
	return output


func _cached_arena_enemy_grid(spawned_enemies, arena_size: Vector2, player_state: Dictionary) -> Array:
	var now_ms := OS.get_ticks_msec()
	if _last_arena_grid_refresh_ms < 0 or now_ms - _last_arena_grid_refresh_ms >= ARENA_GRID_REFRESH_MS:
		_last_arena_enemy_grid = _full_arena_enemy_grid(
			spawned_enemies,
			arena_size,
			player_state
		)
		_last_arena_grid_tick = _tick
		_last_arena_grid_refresh_ms = now_ms
	return _last_arena_enemy_grid


func _collect_opening_controls(node, output: Array) -> void:
	# Setup grids can use focusable Control cells rather than buttons.
	# Keep them out of the normal shop/training action list.
	if node == null or output.size() >= 128:
		return
	if node is CanvasItem and not node.is_visible_in_tree():
		return
	if node is BaseButton:
		var entry = {"path": str(node.get_path()), "button": node is BaseButton,
			"text": str(_property(node, "text", "")), "enabled": not bool(node.disabled)}
		var cell = node
		for depth in range(5):
			if cell == null:
				break
			var data = _first_property(cell, [
				"item", "_item", "item_data", "_item_data", "character_data", "_character_data",
				"weapon_data", "_weapon_data", "difficulty_data", "_difficulty_data", "data", "_data"
			], null)
			var key := str(_property(data, "my_id", ""))
			if not key.empty():
				entry["item"] = key
				break
			var level = _first_property(cell, ["danger", "difficulty", "_difficulty", "difficulty_index"], null)
			if typeof(level) == TYPE_INT:
				entry["difficulty"] = int(level)
				break
			cell = cell.get_parent()
		output.append(entry)
	for child in node.get_children():
		_collect_opening_controls(child, output)


func _collect_ui_actions(node, output: Array, phase: String) -> void:
	if node == null or output.size() >= MAX_UI_ACTIONS:
		return
	if node is BaseButton and node.is_visible_in_tree():
		var path := str(node.get_path())
		var text := str(_property(node, "text", "")).strip_edges()
		var role := _ui_role(node, phase, text)
		var action = {
			"id": path,
			"name": str(node.name),
			"text": text,
			"role": role,
			"enabled": not bool(_property(node, "disabled", false)),
			"pressed": bool(_property(node, "pressed", false))
		}
		var choice = _ui_choice_data(node, phase, role)
		if not choice.empty():
			action["choice"] = choice
			if role == "buy" and choice.has("affordable"):
				action["enabled"] = bool(action["enabled"]) and bool(choice["affordable"])
		# Inventory and category controls can exceed the export cap in late
		# shops, hiding GoButton even though it is visible. Only advertise roles
		# the automation protocol understands.
		if role != "other":
			output.append(action)
	for child in node.get_children():
		if output.size() >= MAX_UI_ACTIONS:
			break
		_collect_ui_actions(child, output, phase)


func _ui_role(node, phase: String, text: String) -> String:
	if phase == "menu" and (str(node.name).to_lower().find("continue") >= 0 or str(node.name).to_lower().find("resume") >= 0 or text.to_lower() in ["continue", "resume", "\u7ee7\u7eed"]):
		return "resume"
	var token := text.to_lower()
	var cursor = node
	var depth := 0
	while cursor != null and depth < 6:
		token += " " + str(cursor.name).to_lower()
		var script = cursor.get_script()
		if script != null:
			token += " " + str(script.resource_path).to_lower()
		cursor = cursor.get_parent()
		depth += 1
	if phase == "item_found":
		if str(node.name).to_lower() == "discardbutton" or token.find("recycle") >= 0 or token.find("回收") >= 0:
			return "recycle_item"
		if token.find("take") >= 0 or token.find("keep") >= 0 or token.find("拿取") >= 0:
			return "take_item"
	if token.find("reroll") >= 0 or token.find("刷新") >= 0:
		return "reroll"
	if (
		token.find("merge") >= 0
		or token.find("combine") >= 0
		or token.find("fuse") >= 0
		or token.find("合并") >= 0
		or token.find("融合") >= 0
	):
		return "merge"
	if token.find("next_wave") >= 0 or token.find("next wave") >= 0 or token.find("下一波") >= 0:
		return "next_wave"
	if phase == "shop" and str(node.name).to_lower() == "gobutton":
		return "next_wave"
	if token.find("restart") >= 0 or token.find("retry") >= 0 or token.find("重新开始") >= 0:
		return "restart"
	if token.find("lock") >= 0 or token.find("锁") >= 0:
		return "lock"
	if phase == "upgrade" and str(node.name).to_lower() == "choosebutton" and (
		token.find("upgradeui") >= 0 or token.find("upgrade_ui") >= 0
	):
		return "upgrade_choice"
	if phase == "shop" and token.find("shop_item") >= 0 and token.find("lock") < 0:
		return "buy"
	if token.find("start") >= 0 or token.find("开始") >= 0:
		return "start"
	return "other"


func _ui_choice_data(node, phase: String, role: String) -> Dictionary:
	var property_name := ""
	if role == "buy":
		property_name = "item_data"
	elif role == "upgrade_choice":
		property_name = "upgrade_data"
	elif role == "take_item" or role == "recycle_item":
		property_name = "item_data"
	else:
		return {}

	var cursor = node
	var depth := 0
	while cursor != null and depth < 12:
		var data = _property(cursor, property_name, null)
		if phase == "item_found" and data == null:
			# Both buttons share the item stored on UpgradesUIPlayerContainer.
			data = _property(cursor, "_item_data", null)
			if data == null:
				var description = _property(cursor, "_item_description", null)
				data = _first_property(description, ["item", "item_data"], null)
		if data != null:
			var price := int(_property(cursor, "value", _property(data, "value", 0)))
			var result := _item_policy_data(data, price)
			if role == "buy":
				result["affordable"] = _can_afford_offer(price)
				result["locked"] = bool(_property(cursor, "locked", false))
			return result
		cursor = cursor.get_parent()
		depth += 1
	return {}


func _read_weapon_numbers(gear, include_next: bool) -> void:
	# Only numbers for the current loadout, visible offers, and their
	# immediate upgrades. Do not instantiate weapons or apply any effects.
	var key := str(_property(gear, "my_id", ""))
	var stats = _property(gear, "stats", null)
	if stats == null or key.empty():
		return
	if not _shop_numbers.has(key):
		var row := {"sets": [], "effects": [], "type": _property(gear, "type", -1)}
		for field in ["damage", "cooldown", "crit_chance", "crit_damage", "max_range", "lifesteal",
				"nb_projectiles", "scaling_stats", "bounce", "piercing", "additional_cooldown_every_x_shots",
				"additional_cooldown_multiplier", "attack_speed_mod"]:
			var number = _property(stats, field, null)
			if number != null:
				row[field] = number
		for effect in _property(gear, "effects", []):
			row["effects"].append(_effect_policy_data(effect))
		for group in _property(gear, "sets", []):
			var set_id := str(_property(group, "my_id", ""))
			row["sets"].append(set_id)
			if not _shop_numbers.has(set_id):
				var levels := []
				for tier in _property(group, "set_bonuses", []):
					var effects := {}
					for fx in tier:
						effects[str(_property(fx, "key", ""))] = _property(fx, "value", 0)
					levels.append(effects)
				_shop_numbers[set_id] = levels
		_shop_numbers[key] = row
	if include_next:
		var promoted = _property(gear, "upgrades_into", null)
		if promoted != null:
			_read_weapon_numbers(promoted, false)


func _item_policy_data(data, price: int = -1) -> Dictionary:
	if data == null:
		return {}
	var item_id := str(_property(data, "my_id", ""))
	var weapon_id := str(_property(data, "weapon_id", ""))
	var upgrade_id := str(_property(data, "upgrade_id", ""))
	var name_key := str(_property(data, "name", ""))
	var category := "item"
	if not weapon_id.empty():
		category = "weapon"
		if _fresh_training:
			_read_weapon_numbers(data, true)
	elif not upgrade_id.empty():
		category = "upgrade"
	var effects := []
	var raw_effects = _property(data, "effects", [])
	if typeof(raw_effects) == TYPE_ARRAY:
		for effect in raw_effects:
			if effects.size() >= 32:
				break
			if effect != null:
				effects.append(_effect_policy_data(effect))
	var tags := []
	var raw_tags = _property(data, "tags", [])
	if typeof(raw_tags) == TYPE_ARRAY:
		for tag in raw_tags:
			tags.append(str(tag))
	var sets := []
	var raw_sets = _property(data, "sets", [])
	if typeof(raw_sets) == TYPE_ARRAY:
		for set_data in raw_sets:
			sets.append(str(_first_property(set_data, ["my_id", "set_id", "name"], "")))
	return {
		"id": item_id,
		"base_id": weapon_id if not weapon_id.empty() else upgrade_id,
		"name_key": name_key,
		"display_name": tr(name_key) if not name_key.empty() else item_id,
		"category": category,
		"tier": int(_property(data, "tier", 0)),
		"base_value": int(_property(data, "value", 0)),
		"price": price,
		"weapon_type": int(_property(data, "type", -1)) if category == "weapon" else -1,
		"tags": tags,
		"sets": sets,
		"effects": effects
	}


func _effect_policy_data(effect) -> Dictionary:
	var result := {}
	for property_name in [
		"key",
		"custom_key",
		"text_key",
		"value",
		"stat_scaled",
		"nb_stat_scaled",
		"to_stat",
		"to_value",
		"stat_name",
		"stat",
		"stat_nb",
		"weapon_stacked_id",
		"weapon_id"
	]:
		var value = _property(effect, property_name, null)
		if value != null and typeof(value) in [TYPE_BOOL, TYPE_INT, TYPE_REAL, TYPE_STRING]:
			result[property_name] = value
	return result


func _can_afford_offer(price: int) -> bool:
	var observed_player = null
	if _observed_player != null and is_instance_valid(_observed_player):
		observed_player = _observed_player
	var run_player_data = _run_player_data(RunData, observed_player)
	if (_evaluation_only or _fresh_training) and _run_stat(RunData, run_player_data, "hp_shop") > 0:
		# The game already quotes these prices in HP. Keep at least one.
		return price < _run_stat(RunData, run_player_data, "stat_max_hp")
	return price <= int(_first_property(
		run_player_data,
		["gold", "materials"],
		_first_property(RunData, ["gold", "materials"], 0)
	))


func _shown_stat(run_data, run_player_data, key: String) -> float:
	# Single-player fresh runs always use player zero. Read the game's own
	# modifiers for the shop and HUD without changing any player effects.
	if _native_stat_api and run_data != null and run_player_data != null:
		if _property(run_player_data, "current_character", null) != null:
			var value = run_data.call("get_stat", key.hash(), 0)
			if typeof(value) == TYPE_INT or typeof(value) == TYPE_REAL:
				return float(value)
	return _run_stat(run_data, run_player_data, key)


func _run_stat(run_data, run_player_data, key: String) -> float:
	# Current releases use integer keys per player. Calling get_stat with
	# strings can return the last weapon's range for every single stat.
	if _evaluation_only or _fresh_training or _hud_only:
		var effects = _property(run_player_data, "effects", {})
		if typeof(effects) == TYPE_DICTIONARY:
			var key_id := key.hash()
			var value = effects.get(key_id, effects.get(str(key_id), effects.get(key, 0)))
			if typeof(value) == TYPE_INT or typeof(value) == TYPE_REAL:
				return float(value)
		return 0.0
	return float(run_data.call("get_stat", key))


func _build_state_for_policy(run_data, run_player_data) -> Dictionary:
	var weapons := []
	var raw_weapons = _first_property(
		run_player_data,
		["weapons"],
		_property(run_data, "weapons", [])
	)
	if typeof(raw_weapons) == TYPE_ARRAY:
		for weapon in raw_weapons:
			if weapons.size() >= MAX_BUILD_ITEMS:
				break
			weapons.append(_item_policy_data(weapon))
	var items := []
	var raw_items = _first_property(
		run_player_data,
		["items"],
		_property(run_data, "items", [])
	)
	if typeof(raw_items) == TYPE_ARRAY:
		for item in raw_items:
			if items.size() >= MAX_BUILD_ITEMS:
				break
			items.append(_item_policy_data(item))
	var stats := {}
	if run_data != null and run_data.has_method("get_stat"):
		for stat_key in BUILD_STAT_KEYS:
			stats[stat_key] = _shown_stat(run_data, run_player_data, stat_key)
	var character = _property(run_player_data, "current_character", _property(run_data, "current_character", null))
	return {
		"character_id": str(_property(character, "my_id", "")),
		"weapons": weapons,
		"items": items,
		"stats": stats,
		"hp_cap": _run_stat(run_data, run_player_data, "hp_cap") if _fresh_training else 0,
		"weapon_slots": _run_stat(run_data, run_player_data, "weapon_slot") if _fresh_training else 0,
		"native_stats": _native_stat_api and character != null
	}


func _combat_summary(player, run_data, run_player_data) -> Dictionary:
	if player == null:
		return {}
	var current_stats = _property(player, "current_stats", null)
	var weapons = _property(player, "current_weapons", [])
	var weapon_count := 0
	var melee_count := 0
	var ranged_count := 0
	var weapon_range := 170.0
	var range_seen := false
	var weapon_states := []
	if typeof(weapons) == TYPE_ARRAY:
		for weapon in weapons:
			if weapon == null:
				continue
			if typeof(weapon) == TYPE_OBJECT and not is_instance_valid(weapon):
				continue
			weapon_count += 1
			var weapon_stats = _property(weapon, "current_stats", null)
			var current_range := float(_first_property(
				weapon_stats,
				["max_range", "range"],
				170.0
			))
			if not range_seen or current_range < weapon_range:
				weapon_range = current_range
				range_seen = true
			var weapon_token := _script_token(weapon) + " " + _script_token(weapon_stats)
			if weapon_token.find("ranged") >= 0 or weapon_token.find("projectile") >= 0:
				ranged_count += 1
			else:
				melee_count += 1
			if weapon_states.size() < (MAX_ROSTER_WEAPONS if _fresh_training else MAX_COMBAT_WEAPONS):
				weapon_states.append(_combat_weapon_state(weapon, weapon_stats))
	var armor := 0.0
	var attack_speed := 0.0
	var speed_stat := 0.0
	if run_data != null and run_data.has_method("get_stat"):
		armor = _run_stat(run_data, run_player_data, "stat_armor")
		attack_speed = _run_stat(run_data, run_player_data, "stat_attack_speed")
		speed_stat = _run_stat(run_data, run_player_data, "stat_speed")
	var move_speed := _player_move_speed(player, speed_stat)
	var character = _property(run_player_data, "current_character", _property(run_data, "current_character", null))
	return {
		"character_id": str(_property(character, "my_id", "")),
		"weapon_count": weapon_count,
		"melee_count": melee_count,
		"ranged_count": ranged_count,
		"weapon_range": weapon_range,
		"move_speed": move_speed,
		"move_speed_source": "measured_velocity" if _measured_move_speed > 0.0 else "stat_fallback",
		"armor": armor,
		"attack_speed": attack_speed,
		"dodge": float(_first_property(current_stats, ["dodge"], 0.0)),
		"weapons": weapon_states
	}


func _seed_wave_speed(combat: Dictionary) -> void:
	# The first aligned observation can take three commands. Seed both
	# trajectory consumers before any path is projected. Do not feed this
	# prior to the velocity smoother or retain it on a new player.
	if not _fresh_training or not _native_stat_api or combat.get("move_speed_source") != "stat_fallback":
		return
	var percent = combat.get("hud_stats", {}).get("speed", null)
	if typeof(percent) != TYPE_INT or percent < -66 or percent > 200:
		return
	# Native movement truncates fractional speed. The old string getter
	# sometimes returned the weapon range (e.g. 400) for every stat.
	combat["move_speed"] = floor(450.0 + 4.5 * percent)
	combat["move_speed_source"] = "wave_speed_prior"


func _player_move_speed(player, speed_stat: float) -> float:
	# current_speed is not displacement/second in Brotato 1.1.15: it reports
	# 1500 while linear_velocity and measured displacement are about 472.
	# Use aligned movement samples, retain them while idle, and reset on a
	# new player instance so a previous run cannot supply the next run's speed.
	var player_id: int = player.get_instance_id()
	if player_id != _speed_player_id:
		_speed_player_id = player_id
		_measured_move_speed = 0.0
		_measured_speed_stat = speed_stat
	var stat_multiplier: float = max(0.1, 1.0 + speed_stat / 100.0)
	if _measured_move_speed > 0.0 and speed_stat != _measured_speed_stat:
		_measured_move_speed *= stat_multiplier / max(0.1, 1.0 + _measured_speed_stat / 100.0)
	_measured_speed_stat = speed_stat
	var velocity = _property(player, "linear_velocity", Vector2.ZERO)
	var direction: Vector2 = BULLET_ACTION_VECTORS[int(clamp(_latest_action, 0, 8))]
	if should_control() and direction.length_squared() > 0.0 and typeof(velocity) == TYPE_VECTOR2:
		var observed_speed: float = velocity.length()
		# Ignore stationary frames and sideways/opposite motion (wall slides,
		# stale velocity on direction changes, or knockback).
		if observed_speed > 20.0 and velocity.normalized().dot(direction.normalized()) > 0.98:
			if _measured_move_speed <= 0.0:
				_measured_move_speed = observed_speed
			else:
				_measured_move_speed = lerp(_measured_move_speed, observed_speed, 0.25)
	if _measured_move_speed > 0.0:
		return _measured_move_speed
	return 300.0 * stat_multiplier


func _combat_weapon_state(weapon, weapon_stats) -> Dictionary:
	var weapon_data = _first_property(
		weapon,
		["_weapon_data", "weapon_data", "_item_data", "item_data", "_data", "data"],
		null
	)
	_log_semantic_probe("weapon", weapon, weapon_data)
	var token := _script_token(weapon) + " " + _script_token(weapon_data)
	var cooldown_timer = _first_property(
		weapon,
		["_cooldown_timer", "cooldown_timer", "_attack_timer", "attack_timer"],
		null
	)
	var reload_timer = _first_property(
		weapon,
		["_reload_timer", "reload_timer"],
		null
	)
	if cooldown_timer == null:
		cooldown_timer = _find_named_timer(weapon, ["cooldown", "attack"])
	if reload_timer == null:
		reload_timer = _find_named_timer(weapon, ["reload"])
	var cooldown_remaining := float(_first_property(
		cooldown_timer,
		["time_left"],
		_first_property(
			weapon,
			["_current_cooldown", "cooldown_remaining", "attack_cooldown", "_cooldown"],
			0.0
		)
	))
	var cooldown_duration := float(_first_property(
		cooldown_timer,
		["wait_time"],
		_first_property(weapon_stats, ["cooldown", "attack_cooldown", "cooldown_duration"], 0.0)
	))
	var reload_remaining := float(_first_property(reload_timer, ["time_left"], 0.0))
	var ammo := int(_first_property(
		weapon,
		["current_ammo", "ammo", "ammo_count", "shots_remaining"],
		_first_property(weapon_stats, ["current_ammo", "ammo", "ammo_count"], -1)
	))
	var ammo_capacity := int(_first_property(
		weapon,
		["max_ammo", "ammo_capacity", "magazine_size"],
		_first_property(weapon_stats, ["max_ammo", "ammo_capacity", "magazine_size"], -1)
	))
	var reloading := reload_remaining > 0.001 or bool(_first_property(
		weapon,
		["is_reloading", "reloading", "_is_reloading"],
		false
	))
	var weapon_key := _semantic_id(weapon, weapon_data)
	var crit_piercing := 0
	if _fresh_training and "crossbow" in weapon_key:
		crit_piercing = _crit_piercing(weapon_data)
	return {
		"id": weapon_key,
		"attack_type": token,
		"damage": float(_property(weapon_stats, "damage", 0.0)),
		"crit_chance": float(_property(weapon_stats, "crit_chance", 0.0)),
		"crit_damage": float(_property(weapon_stats, "crit_damage", 1.0)),
		"projectiles": int(_property(weapon_stats, "nb_projectiles", 1)),
		"piercing": int(_property(weapon_stats, "piercing", 0)),
		"crit_piercing": crit_piercing,
		"cooldown_frames": float(_property(weapon_stats, "cooldown", 0.0)),
		"range": float(_first_property(weapon_stats, ["max_range", "range"], 170.0)),
		"cooldown_remaining": max(0.0, cooldown_remaining),
		# A Godot Timer uses seconds. Native _current_cooldown uses
		# nominal physics frames (e.g. 50 for Hunter's first crossbow).
		"cooldown_seconds": max(0.0, cooldown_remaining) / (1.0 if cooldown_timer != null else 60.0),
		"cooldown_duration": max(0.0, cooldown_duration),
		"reload_remaining": max(0.0, reload_remaining),
		"ammo": ammo,
		"ammo_capacity": ammo_capacity,
		"is_reloading": reloading,
		"is_attacking": bool(_first_property(
			weapon,
			["_is_shooting", "is_shooting", "is_attacking", "attacking", "_is_attacking"],
			false
		)),
		"ready": cooldown_remaining <= 0.001 and not reloading and ammo != 0,
		"rotation": float(_property(weapon, "global_rotation", _property(weapon, "rotation", 0.0)))
	}


func _crit_piercing(weapon_data) -> int:
	# Without the item resource, assume only the first tier's single pass.
	var bonuses = _property(weapon_data, "effects", [])
	if typeof(bonuses) == TYPE_ARRAY:
		for bonus in bonuses:
			if _property(bonus, "key", "") == "pierce_on_crit":
				return int(_property(bonus, "value", 1))
	return 1


func _find_named_timer(node, terms: Array):
	if node == null:
		return null
	for child in node.get_children():
		if child is Timer:
			var token := str(child.name).to_lower()
			for term in terms:
				if token.find(str(term)) >= 0:
					return child
	return null


func _phase_scan_root(scene, main, active_wave: bool):
	# Only the menu search can use this shortcut. Keep enemy, projectile
	# and telegraph searches on the whole playfield. During live combat the
	# controls are under Main/UI. Check the full scene across transitions.
	if active_wave and main != null and scene == main:
		var ui = main.get_node_or_null("UI")
		if ui != null:
			return ui
	return scene


func _detect_visible_ui_phase(node) -> String:
	if node == null:
		return ""
	if node is CanvasItem and not node.is_visible_in_tree():
		return ""
	var token := str(node.name).to_lower() + " " + str(node.get_path()).to_lower()
	var script = node.get_script()
	if script != null:
		token += " " + str(script.resource_path).to_lower()
	if token.find("retrywave") >= 0 or token.find("end_run") >= 0:
		return "game_over"
	if node is BaseButton:
		var button_name := str(node.name).to_lower()
		var button_text := str(_property(node, "text", "")).strip_edges().to_lower()
		if (
			button_name.find("recycle") >= 0
			or (button_name == "discardbutton" and str(node.get_path()).to_lower().find("itemscontainer") >= 0)
			or button_text.find("recycle") >= 0
			or button_text.find("回收") >= 0
			or button_name.find("take") >= 0
			or button_text == "take"
			or button_text.find("拿取") >= 0
		):
			return "item_found"
		if button_name == "choosebutton" and (
			token.find("upgradeui") >= 0 or token.find("upgrade_ui") >= 0
		):
			return "upgrade"
		if button_name == "gobutton":
			return "shop"
	for child in node.get_children():
		var child_phase := _detect_visible_ui_phase(child)
		if not child_phase.empty():
			return child_phase
	return ""


func _phase_for_scene(
	scene_name: String,
	player,
	main,
	dead: bool,
	victory: bool,
	visible_ui_phase: String
) -> String:
	if victory:
		return "victory"
	if dead:
		return "game_over"
	if not visible_ui_phase.empty():
		return visible_ui_phase
	var lower := scene_name.to_lower()
	if player != null:
		if bool(_property(main, "_cleaning_up", false)):
			return "wave_end"
		return "combat"
	if lower == "main":
		# Main also remains active while a wave is being cleaned up. Without a
		# live TempStats.player, do not report a trainable combat observation.
		return "wave_end"
	if lower.find("shop") >= 0:
		return "shop"
	if lower.find("upgrade") >= 0:
		return "upgrade"
	if lower.find("end_run") >= 0 or lower.find("game_over") >= 0:
		return "game_over"
	return "menu"


func _find_player(root, main):
	if _observed_player != null and is_instance_valid(_observed_player):
		return _observed_player
	# Brotato 1.1.x exposes the live player through the TempStats singleton.
	# TempStats is an AutoLoad singleton, not a child named "TempStats" under
	# the current scene root. Access it directly, as Brotato and Brotils do.
	var player = TempStats.player
	if player == null:
		var temp_players = _first_property(TempStats, ["players", "player_nodes"], [])
		if typeof(temp_players) == TYPE_ARRAY and not temp_players.empty():
			player = temp_players[0]
	# Keep the Main fallbacks for older game builds.
	if player == null:
		player = _first_property(main, ["_player", "player"], null)
	if player == null:
		var main_players = _first_property(main, ["_players", "players"], [])
		if typeof(main_players) == TYPE_ARRAY and not main_players.empty():
			player = main_players[0]
	if player == null and main != null:
		player = main.get_node_or_null("Player")
	if player == null:
		for group_name in ["player", "players"]:
			var grouped = get_tree().get_nodes_in_group(group_name)
			if not grouped.empty():
				player = grouped[0]
				break
	if player == null:
		player = _find_player_descendant(main)
	return player


func _find_player_descendant(node):
	if node == null:
		return null
	for child in node.get_children():
		var script_path := ""
		var script = child.get_script()
		if script != null:
			script_path = str(script.resource_path).to_lower()
		var looks_like_player := str(child.name).to_lower().find("player") >= 0
		looks_like_player = looks_like_player or script_path.find("/player/") >= 0
		looks_like_player = looks_like_player or script_path.ends_with("/player.gd")
		if looks_like_player and _property(child, "current_stats", null) != null:
			return child
		var nested = _find_player_descendant(child)
		if nested != null:
			return nested
	return null


func _log_player_probe(root, main) -> void:
	var root_names := []
	for child in root.get_children():
		root_names.append(str(child.name))
	print("[BrotatoRLBridge] player lookup pending; root_children=%s" % [root_names])
	print("[BrotatoRLBridge] TempStats player fields=%s" % [
		_matching_property_names(TempStats, "player")
	])
	print("[BrotatoRLBridge] Main player fields=%s" % [
		_matching_property_names(main, "player")
	])


func _matching_property_names(object, needle: String) -> Array:
	var matches := []
	if object == null:
		return matches
	for descriptor in object.get_property_list():
		var property_name := str(descriptor.get("name", ""))
		if property_name.to_lower().find(needle) >= 0:
			matches.append(property_name)
	return matches


func _player_state(player) -> Dictionary:
	if player == null:
		return {
			"position": _vector_json(Vector2.ZERO),
			"velocity": _vector_json(Vector2.ZERO),
			"health": 0.0,
			"max_health": 1.0,
			"radius": 28.0,
			"width": 56.0,
			"height": 56.0,
			"shape": "unknown",
			"size_known": false
		}
	var current_stats = _property(player, "current_stats", null)
	var max_stats = _property(player, "max_stats", null)
	var health = _first_property(current_stats, ["health", "current_health", "hp"], null)
	if health == null:
		health = _first_property(player, ["health", "current_health", "hp"], 0.0)
	var max_health = _first_property(max_stats, ["health", "max_health", "hp"], null)
	if max_health == null:
		max_health = _first_property(current_stats, ["max_health", "health_max"], null)
	if max_health == null:
		max_health = _first_property(player, ["max_health", "health_max", "max_hp"], 1.0)
	var shape_data := _collision_shape_data(player)
	return {
		"position": _vector_json(_first_property(
			player,
			["global_position", "position"],
			Vector2.ZERO
		)),
		"velocity": _vector_json(_property(player, "linear_velocity", Vector2.ZERO)),
		"health": float(health),
		"max_health": max(1.0, float(max_health)),
		"radius": shape_data["radius"],
		"width": shape_data["width"],
		"height": shape_data["height"],
		"shape": shape_data["shape"],
		"size_known": shape_data["known"]
	}


func _run_player_data(run_data, player):
	# Brotato 1.1.15 stores currency and other run values per player. Preserve
	# the old global fallback in _build_state for earlier single-player builds.
	var players_data = _property(run_data, "players_data", [])
	if typeof(players_data) != TYPE_ARRAY or players_data.empty():
		return null
	var player_index := int(_first_property(
		player,
		["player_index", "player_id", "index"],
		0
	))
	player_index = int(clamp(player_index, 0, players_data.size() - 1))
	return players_data[player_index]


func _entity_state(entity) -> Dictionary:
	var current_stats = _property(entity, "current_stats", null)
	var max_stats = _property(entity, "max_stats", null)
	var static_data := _entity_static_data(entity)
	var attack_behavior = _first_property(
		entity,
		["_current_attack_behavior", "current_attack_behavior", "_attack_behavior"],
		null
	)
	var attack_token := _script_token(attack_behavior)
	var movement_behavior = _first_property(
		entity,
		["_current_movement_behavior", "current_movement_behavior", "_movement_behavior"],
		null
	)
	var charge_direction = _first_property(
		attack_behavior,
		["_charge_direction", "charge_direction", "direction"],
		Vector2.ZERO
	)
	var target_position = _first_property(
		attack_behavior,
		["target_position", "_target_position", "attack_position", "_attack_position"],
		Vector2.ZERO
	)
	var cooldown_remaining := float(_first_property(
		attack_behavior,
		["cooldown_remaining", "time_left", "_cooldown", "attack_cooldown"],
		0.0
	))
	var attack_method := _infer_attack_method(attack_token)
	return {
		"id": static_data["id"],
		"runtime_id": str(entity.get_instance_id()),
		"type": static_data["type"],
		"position": _vector_json(_property(entity, "position", Vector2.ZERO)),
		"velocity": _vector_json(_property(entity, "linear_velocity", Vector2.ZERO)),
		"health": float(_property(current_stats, "health", 1.0)),
		"max_health": max(1.0, float(_property(max_stats, "health", 1.0))),
		"radius": static_data["radius"],
		"width": static_data["width"],
		"height": static_data["height"],
		"shape": static_data["shape"],
		"size_known": static_data["size_known"],
		"is_boss": static_data["is_boss"],
		"is_elite": static_data["is_elite"],
		"is_loot": static_data["is_loot"],
		"contact_damage": float(_first_property(
			current_stats,
			["damage", "contact_damage", "touch_damage"],
			_first_property(entity, ["damage", "contact_damage", "touch_damage"], 0.0)
		)),
		"is_charging": attack_token.find("charg") >= 0,
		"is_attacking": bool(_first_property(
			attack_behavior,
			["is_attacking", "attacking", "_is_attacking", "active"],
			false
		)),
		"charge_direction": _vector_json(charge_direction),
		"attack_target": _vector_json(target_position),
		"attack_cooldown_remaining": max(0.0, cooldown_remaining),
		"attack_type": attack_token,
		"attack_method": attack_method,
		"attack_method_confidence": 0.5 if attack_method != "unknown" else 0.0,
		"attack_method_source": "script_token_heuristic" if attack_method != "unknown" else "unknown",
		"movement_type": _script_token(movement_behavior)
	}


func _infer_attack_method(token: String) -> String:
	var value := token.to_lower()
	if value.find("charg") >= 0 or value.find("dash") >= 0:
		return "charge"
	if value.find("summon") >= 0 or value.find("spawn") >= 0:
		return "summon"
	if value.find("projectile") >= 0 or value.find("bullet") >= 0 or value.find("shoot") >= 0 or value.find("ranged") >= 0:
		return "projectile"
	if value.find("aoe") >= 0 or value.find("circle") >= 0 or value.find("slash") >= 0 or value.find("area") >= 0:
		return "area"
	if value.find("melee") >= 0 or value.find("contact") >= 0 or value.find("attack") >= 0:
		return "contact"
	return "unknown"


func _nearest_details(nodes: Array, origin, limit: int, shots := false) -> Array:
	# Creation order can hide new bullets behind distant projectiles and
	# leave nearby materials unseen. Keep the full list for the path grid.
	if limit <= 0:
		return []
	if nodes.size() <= limit:
		return nodes
	if typeof(origin) != TYPE_VECTOR2:
		var prefix := nodes.duplicate()
		prefix.resize(limit)
		return prefix
	var order := []
	for i in range(nodes.size()):
		var node = nodes[i]
		var pos = node.global_position if node is Node2D else _property(node, "position", null)
		var distance = origin.distance_squared_to(pos) if typeof(pos) == TYPE_VECTOR2 else INF
		if shots and not _is_hostile_projectile(node):
			distance = INF
		order.append(Vector2(distance, i))
	order.sort()
	var result := []
	for i in range(limit):
		result.append(nodes[int(order[i].y)])
	return result


func _collect_projectiles(main, output: Array, maximum: int, all_nodes: Array, origin = null) -> void:
	_timed_warnings = []
	var seen := {}
	for path in [
		"Projectiles",
		"EnemyProjectiles",
		"Bullets",
		"Shots",
		"EntitySpawner/Projectiles",
		"EntitySpawner/EnemyProjectiles"
	]:
		_append_projectiles(main.get_node_or_null(path), seen, all_nodes)
	for group_name in ["projectiles", "enemy_projectiles", "bullets", "shots"]:
		for projectile in get_tree().get_nodes_in_group(group_name):
			_append_projectile(projectile, seen, all_nodes)
	# Some boss attacks are spawned beneath a generic entity container and are
	# neither in a projectile group nor under one of the conventional paths.
	# Discover those nodes by stable script/resource tokens as a bounded fallback.
	if all_nodes.empty():
		_projectile_scan_nodes = 0
		_collect_projectiles_recursive(main, maximum, seen, all_nodes, 0)
	_additional_shots = 0
	if _fresh_training:
		_additional_shots = _merge_enemy_bullets(main, seen, all_nodes)
	for projectile in _nearest_details(all_nodes, origin, maximum, true):
		_write_projectile(projectile, output)


func _notice_enemy_bullet(node) -> void:
	if not (node is Node2D) or node.filename != "res://projectiles/bullet_enemy/enemy_projectile.tscn":
		return
	if _spawned_bullets.size() < 512:
		_spawned_bullets[node.get_instance_id()] = weakref(node)


func _merge_enemy_bullets(main, seen: Dictionary, all_nodes: Array) -> int:
	# The fallback scan runs only on an empty list. Its bullets can drop
	# out for the rest of an attack as soon as a regular shot is spawned.
	# Merge by exact instance ID before ranking nearest threats.
	var before := all_nodes.size()
	for key in _spawned_bullets.keys():
		if seen.has(key):
			continue
		var bullet = _spawned_bullets[key].get_ref()
		if bullet == null or not bullet.is_inside_tree() or bullet.is_queued_for_deletion():
			_spawned_bullets.erase(key)
			continue
		if bullet.is_visible_in_tree() and main.is_a_parent_of(bullet):
			_append_projectile(bullet, seen, all_nodes)
	return all_nodes.size() - before


func _collect_projectiles_recursive(
	node,
	maximum: int,
	seen: Dictionary,
	all_nodes: Array,
	depth: int
) -> void:
	if node == null or all_nodes.size() >= maximum or depth > 12 or _projectile_scan_nodes >= 800:
		return
	_projectile_scan_nodes += 1
	if _fallback_projectile(node):
		_append_projectile(node, seen, all_nodes)
	if all_nodes.size() >= maximum:
		return
	for child in node.get_children():
		if all_nodes.size() >= maximum or _projectile_scan_nodes >= 800:
			break
		_collect_projectiles_recursive(child, maximum, seen, all_nodes, depth + 1)


func _fallback_projectile(node) -> bool:
	# Keep visiting every node up to the same bound. Reuse only the string
	# classification, never the roster, position, motion, or visibility.
	var props := _property_names(node)
	if (not _fresh_training or props.has("my_id") or props.has("id")
			or props.has("resource_path") or not props.has("name")):
		return _looks_like_projectile(_script_token(node))
	var key := int(node.get_instance_id())
	var label = node.name
	var scene = node.get("filename") if props.has("filename") else null
	if scene == null and props.has("scene_file_path"):
		scene = node.get("scene_file_path")
	var script = node.get_script()
	var source = script.resource_path if script != null else ""
	var cached = _projectile_labels.get(key)
	if cached != null and cached[0] == label and cached[1] == scene and cached[2] == source:
		return cached[3]
	var found := _looks_like_projectile(_script_token(node))
	if _projectile_labels.size() >= 2048:
		_projectile_labels.clear()
	_projectile_labels[key] = [label, scene, source, found]
	return found


func _looks_like_projectile(token: String) -> bool:
	# Fallback discovery sees the entire scene. A shotgun, slingshot or
	# shooting behavior is the source of a shot, never the flying object.
	if token.find("res://weapons/") >= 0 or token.find("/attack_behaviors/") >= 0:
		return false
	if token.strip_edges().to_lower() in ["playerprojectiles", "enemyprojectiles", "projectiles"]:
		return false
	for term in [
		"projectile", "enemy_bullet", "enemybullet", "bullet", "missile",
		"shot", "orb", "fireball", "rocket", "laser"
	]:
		if token.find(term) >= 0:
			return true
	return false


func _append_projectiles(
	container,
	seen: Dictionary,
	all_nodes: Array
) -> void:
	if container == null:
		return
	for child in container.get_children():
		_append_projectile(child, seen, all_nodes)


func _append_projectile(
	projectile,
	seen: Dictionary,
	all_nodes: Array
) -> void:
	if projectile == null or not is_instance_valid(projectile):
		return
	var instance_id := int(projectile.get_instance_id())
	if seen.has(instance_id):
		return
	seen[instance_id] = true
	if _timed_window(projectile):
		return
	all_nodes.append(projectile)


func _write_projectile(projectile, output: Array) -> void:
	var static_data := _projectile_static_data(projectile)
	var shape_data := _collision_shape_data(projectile)
	var velocity = _first_property(
		projectile,
		["linear_velocity", "velocity", "current_velocity"],
		Vector2.ZERO
	)
	if typeof(velocity) != TYPE_VECTOR2:
		velocity = Vector2.ZERO
	var direction = _first_property(projectile, ["direction", "_direction"], Vector2.ZERO)
	if velocity.length_squared() < 0.01 and typeof(direction) == TYPE_VECTOR2:
		velocity = direction * float(_first_property(projectile, ["speed", "current_speed"], 0.0))
	var source = _first_property(
		projectile,
		["source", "owner_unit", "shooter", "attacker"],
		null
	)
	# Pooled projectile nodes can be reused. Leave the controller input
	# alone and collect a separate uncached reading for contact reviews.
	var hostile := _is_hostile_projectile(projectile)
	var observed_damage = null
	if _fresh_training and hostile:
		var observed = _first_property(projectile, ["current_damage", "damage"], null)
		if typeof(observed) in [TYPE_INT, TYPE_REAL] and observed > 0:
			observed_damage = observed
	output.append({
		"id": static_data["id"],
		"runtime_id": str(projectile.get_instance_id()),
		"owner_id": _semantic_id(source, null) if source != null else "",
		"owner_runtime_id": str(source.get_instance_id()) if typeof(source) == TYPE_OBJECT and is_instance_valid(source) else "",
		"hostile": hostile,
		"observed_damage": observed_damage,
		"position": _vector_json(_first_property(
			projectile, ["global_position", "position"], Vector2.ZERO
		)),
		"velocity": _vector_json(velocity),
		"rotation": float(_property(projectile, "global_rotation", _property(projectile, "rotation", 0.0))),
		"radius": static_data["radius"],
		"width": shape_data["width"],
		"height": shape_data["height"],
		"shape": shape_data["shape"],
		"size_known": shape_data["known"],
		"damage": static_data["damage"],
		"attack_type": static_data["attack_type"],
		"time_to_live": float(_first_property(
			projectile,
			["time_to_live", "lifetime_remaining", "duration_remaining"],
			-1.0
		)),
		"kind": "projectile"
	})


func _cached_projectile_path_state(
	projectile_nodes: Array,
	spawned_enemies,
	player_state: Dictionary,
	combat_state: Dictionary,
	arena_size: Vector2
) -> Dictionary:
	var now_ms := OS.get_ticks_msec()
	if _last_projectile_path_refresh_ms < 0 or now_ms - _last_projectile_path_refresh_ms >= PROJECTILE_PATH_REFRESH_MS:
		_last_projectile_paths = _projectile_path_state(
			projectile_nodes,
			spawned_enemies,
			player_state,
			combat_state,
			arena_size
		)
		_last_projectile_path_tick = _tick
		_last_projectile_path_refresh_ms = now_ms
	return _last_projectile_paths


func _projectile_motion_sample(projectile) -> Dictionary:
	var position = _first_property(
		projectile,
		["global_position", "position"],
		Vector2.ZERO
	)
	if typeof(position) != TYPE_VECTOR2:
		return {}
	var velocity = _first_property(
		projectile,
		["linear_velocity", "velocity", "current_velocity"],
		Vector2.ZERO
	)
	if typeof(velocity) != TYPE_VECTOR2:
		velocity = Vector2.ZERO
	var direction = _first_property(projectile, ["direction", "_direction"], Vector2.ZERO)
	if velocity.length_squared() < 0.01 and typeof(direction) == TYPE_VECTOR2:
		velocity = direction * float(_first_property(
			projectile,
			["speed", "current_speed"],
			0.0
		))
	return {
		"position": position,
		"velocity": velocity,
		"acceleration": Vector2.ZERO,
		"time_ms": OS.get_ticks_msec()
	}


func _update_projectile_motion_history(projectile_nodes: Array) -> void:
	var now_ms := OS.get_ticks_msec()
	for projectile in projectile_nodes:
		if projectile == null or not is_instance_valid(projectile):
			continue
		if not _is_hostile_projectile(projectile):
			continue
		var sample := _projectile_motion_sample(projectile)
		if sample.empty():
			continue
		var runtime_id := str(projectile.get_instance_id())
		var samples := []
		var previous_track = _projectile_motion_history.get(runtime_id, null)
		if typeof(previous_track) == TYPE_DICTIONARY:
			var previous_samples = previous_track.get("samples", [])
			if typeof(previous_samples) == TYPE_ARRAY:
				samples = previous_samples.duplicate()
		var acceleration := Vector2.ZERO
		if samples.size() > 0:
			var previous = samples[samples.size() - 1]
			if typeof(previous) == TYPE_DICTIONARY:
				var previous_position = previous.get("position", sample["position"])
				var previous_time := int(previous.get("time_ms", now_ms))
				var dt := max(0.001, float(now_ms - previous_time) / 1000.0)
				if typeof(previous_position) == TYPE_VECTOR2:
					var measured_velocity: Vector2 = (sample["position"] - previous_position) / dt
					var reported_velocity: Vector2 = sample["velocity"]
					# Some projectiles expose a stale velocity while their position
					# is updated by a steering script. Blend both observations.
					if reported_velocity.length_squared() < 1.0:
						sample["velocity"] = measured_velocity
					else:
						sample["velocity"] = reported_velocity * 0.65 + measured_velocity * 0.35
					var previous_velocity = previous.get("velocity", Vector2.ZERO)
					if typeof(previous_velocity) != TYPE_VECTOR2:
						previous_velocity = Vector2.ZERO
					acceleration = (sample["velocity"] - previous_velocity) / dt
					if acceleration.length() > PROJECTILE_MAX_ACCELERATION:
						acceleration = acceleration.normalized() * PROJECTILE_MAX_ACCELERATION
		sample["acceleration"] = acceleration
		sample["time_ms"] = now_ms
		samples.append(sample)
		while samples.size() > PROJECTILE_HISTORY_SAMPLES:
			samples.remove(0)
		_projectile_motion_history[runtime_id] = {
			"samples": samples,
			"last_seen_ms": now_ms
		}
	var stale_ids := []
	for runtime_id in _projectile_motion_history.keys():
		var track = _projectile_motion_history[runtime_id]
		if typeof(track) == TYPE_DICTIONARY and now_ms - int(track.get("last_seen_ms", 0)) > PROJECTILE_HISTORY_MAX_AGE_MS:
			stale_ids.append(runtime_id)
	for runtime_id in stale_ids:
		_projectile_motion_history.erase(runtime_id)


func _projectile_motion_estimate(runtime_id: String) -> Dictionary:
	var track = _projectile_motion_history.get(runtime_id, null)
	if typeof(track) != TYPE_DICTIONARY:
		return {}
	var samples = track.get("samples", [])
	if typeof(samples) != TYPE_ARRAY or samples.size() == 0:
		return {}
	var latest = samples[samples.size() - 1]
	return latest if typeof(latest) == TYPE_DICTIONARY else {}


func _projectile_path_state(
	projectile_nodes: Array,
	spawned_enemies,
	player_state: Dictionary,
	combat_state: Dictionary,
	arena_size: Vector2
) -> Dictionary:
	var grid := []
	for _index in range(BULLET_GRID_COLUMNS * BULLET_GRID_ROWS * BULLET_GRID_CHANNELS):
		grid.append(0.0)
	var action_risk := []
	var enemy_action_risk := []
	var boundary_action_risk := []
	for _index in range(BULLET_ACTION_VECTORS.size()):
		action_risk.append(0.0)
		enemy_action_risk.append(0.0)
		boundary_action_risk.append(0.0)
	var player_position := _json_vector(player_state.get("position", {}))
	var max_health := max(1.0, float(player_state.get("max_health", 1.0)))
	var player_speed := max(150.0, float(combat_state.get("move_speed", 300.0)))
	var hostile_count := 0
	var temporal_count := 0
	var acceleration_count := 0
	for projectile in projectile_nodes:
		if projectile == null or not is_instance_valid(projectile):
			continue
		if not _is_hostile_projectile(projectile):
			continue
		hostile_count += 1
		var position = _first_property(
			projectile,
			["global_position", "position"],
			Vector2.ZERO
		)
		if typeof(position) != TYPE_VECTOR2:
			continue
		var velocity = _first_property(
			projectile,
			["linear_velocity", "velocity", "current_velocity"],
			Vector2.ZERO
		)
		if typeof(velocity) != TYPE_VECTOR2:
			velocity = Vector2.ZERO
		var direction = _first_property(projectile, ["direction", "_direction"], Vector2.ZERO)
		if velocity.length_squared() < 0.01 and typeof(direction) == TYPE_VECTOR2:
			velocity = direction * float(_first_property(
				projectile,
				["speed", "current_speed"],
				0.0
			))
		var acceleration := Vector2.ZERO
		var motion_estimate := _projectile_motion_estimate(str(projectile.get_instance_id()))
		if not motion_estimate.empty():
			temporal_count += 1
			var estimated_velocity = motion_estimate.get("velocity", velocity)
			if typeof(estimated_velocity) == TYPE_VECTOR2:
				velocity = estimated_velocity
			var estimated_acceleration = motion_estimate.get("acceleration", Vector2.ZERO)
			if typeof(estimated_acceleration) == TYPE_VECTOR2:
				acceleration = estimated_acceleration
				if acceleration.length_squared() > 1.0:
					acceleration_count += 1
		var static_data := _projectile_static_data(projectile)
		var radius := max(4.0, float(static_data.get("radius", 12.0))) + 36.0
		var damage := max(0.0, float(static_data.get("damage", 0.0)))
		var relative: Vector2 = position - player_position
		for horizon_index in range(BULLET_PATH_HORIZONS.size()):
			var horizon := float(BULLET_PATH_HORIZONS[horizon_index])
			var predicted_relative: Vector2 = (
				relative
				+ velocity * horizon
				+ acceleration * 0.5 * horizon * horizon
			)
			var predicted_velocity: Vector2 = velocity + acceleration * horizon
			_splat_projectile_path(
				grid,
				predicted_relative,
				radius,
				horizon_index,
				predicted_velocity,
				damage / max_health
			)
			if horizon_index > 0:
				var previous_horizon := float(BULLET_PATH_HORIZONS[horizon_index - 1])
				var midpoint := (previous_horizon + horizon) * 0.5
				_splat_projectile_path(
					grid,
					relative + velocity * midpoint + acceleration * 0.5 * midpoint * midpoint,
					radius,
					horizon_index,
					velocity + acceleration * midpoint,
					damage / max_health
				)
		for action_index in range(BULLET_ACTION_VECTORS.size()):
			var player_velocity: Vector2 = BULLET_ACTION_VECTORS[action_index] * player_speed
			action_risk[action_index] += _swept_projectile_action_risk(
				relative,
				velocity,
				acceleration,
				player_velocity,
				radius,
				damage / max_health
			)
	for index in range(grid.size()):
		grid[index] = clamp(float(grid[index]), 0.0, 1.0)
	for index in range(action_risk.size()):
		action_risk[index] = clamp(float(action_risk[index]) / 4.0, 0.0, 1.0)
	var enemy_count := 0
	if typeof(spawned_enemies) == TYPE_ARRAY:
		for enemy in spawned_enemies:
			if enemy == null or not is_instance_valid(enemy):
				continue
			enemy_count += 1
			var enemy_position = _first_property(
				enemy,
				["global_position", "position"],
				Vector2.ZERO
			)
			if typeof(enemy_position) != TYPE_VECTOR2:
				continue
			var enemy_velocity = _first_property(
				enemy,
				["linear_velocity", "velocity", "current_velocity"],
				Vector2.ZERO
			)
			if typeof(enemy_velocity) != TYPE_VECTOR2:
				enemy_velocity = Vector2.ZERO
			var enemy_static := _entity_static_data(enemy)
			var contact_radius := max(
				20.0,
				float(enemy_static.get("radius", 40.0)) + 36.0
			)
			var current_stats = _property(enemy, "current_stats", null)
			var contact_damage := max(0.0, float(_first_property(
				current_stats,
				["damage", "contact_damage", "touch_damage"],
				_first_property(enemy, ["damage", "contact_damage", "touch_damage"], 0.0)
			)))
			var enemy_relative: Vector2 = enemy_position - player_position
			# Several Brotato movement behaviours update position directly and leave
			# linear_velocity at zero.  Treat a nearby mobile enemy as approaching
			# the player in that case, so IDLE is not incorrectly advertised as safe.
			if enemy_velocity.length_squared() < 1.0 and enemy_relative.length_squared() > 1.0:
				var estimated_enemy_speed := max(60.0, float(_first_property(
					enemy,
					["current_speed", "movement_speed", "move_speed", "speed"],
					120.0
				)))
				enemy_velocity = -enemy_relative.normalized() * estimated_enemy_speed
			for action_index in range(BULLET_ACTION_VECTORS.size()):
				var player_velocity: Vector2 = BULLET_ACTION_VECTORS[action_index] * player_speed
				var relative_velocity: Vector2 = enemy_velocity - player_velocity
				var speed_squared := relative_velocity.length_squared()
				var closest_time := 0.0
				if speed_squared > 1.0:
					closest_time = clamp(
						-enemy_relative.dot(relative_velocity) / speed_squared,
						0.0,
						0.8
					)
				var miss_distance := (
					enemy_relative + relative_velocity * closest_time
				).length()
				if miss_distance < contact_radius:
					enemy_action_risk[action_index] += (
						(contact_radius - miss_distance) / contact_radius
						* (1.0 + min(2.0, contact_damage / max_health))
					)
	for index in range(enemy_action_risk.size()):
		enemy_action_risk[index] = clamp(
			float(enemy_action_risk[index]) / 4.0,
			0.0,
			1.0
		)
	# Predict half a second ahead. This exposes actions that keep pressing into
	# an arena wall, a frequent precursor to an avoidable contact death.
	var boundary_margin := 80.0
	for action_index in range(BULLET_ACTION_VECTORS.size()):
		var future_position: Vector2 = (
			player_position
			+ BULLET_ACTION_VECTORS[action_index] * player_speed * 0.5
		)
		var edge_clearance := min(
			min(future_position.x, future_position.y),
			min(arena_size.x - future_position.x, arena_size.y - future_position.y)
		)
		boundary_action_risk[action_index] = clamp(
			(boundary_margin - edge_clearance) / boundary_margin,
			0.0,
			1.0
		)
	return {
		"columns": BULLET_GRID_COLUMNS,
		"rows": BULLET_GRID_ROWS,
		"channels": BULLET_GRID_CHANNELS,
		"horizons": BULLET_PATH_HORIZONS,
		"grid": grid,
		"action_risk": action_risk,
		"enemy_action_risk": enemy_action_risk,
		"boundary_action_risk": boundary_action_risk,
		"count": hostile_count,
		"enemy_count": enemy_count,
		"temporal_count": temporal_count,
		"acceleration_count": acceleration_count,
		"prediction_horizon_sec": float(BULLET_PATH_HORIZONS[BULLET_PATH_HORIZONS.size() - 1]),
		"motion_model": "temporal_constant_acceleration"
	}


func _swept_projectile_action_risk(
	relative: Vector2,
	velocity: Vector2,
	acceleration: Vector2,
	player_velocity: Vector2,
	radius: float,
	damage_fraction: float
) -> float:
	var risk := 0.0
	var previous_relative := relative
	var damage_weight := 1.0 + min(2.0, damage_fraction)
	if previous_relative.length() < radius:
		risk = damage_weight
	for horizon_index in range(1, BULLET_PATH_HORIZONS.size()):
		var horizon := float(BULLET_PATH_HORIZONS[horizon_index])
		var relative_velocity := velocity - player_velocity
		var current_relative: Vector2 = (
			relative
			+ relative_velocity * horizon
			+ acceleration * 0.5 * horizon * horizon
		)
		var miss_distance := _distance_to_segment(
			Vector2.ZERO,
			previous_relative,
			current_relative
		)
		if miss_distance < radius:
			var overlap := (radius - miss_distance) / radius
			var urgency := 1.0 - horizon / max(
				0.001,
				float(BULLET_PATH_HORIZONS[BULLET_PATH_HORIZONS.size() - 1])
			)
			risk = max(risk, overlap * (0.45 + 0.55 * urgency) * damage_weight)
		previous_relative = current_relative
	return risk


func _distance_to_segment(point: Vector2, start: Vector2, end: Vector2) -> float:
	var segment := end - start
	var length_squared := segment.length_squared()
	if length_squared < 0.0001:
		return point.distance_to(start)
	var projection := clamp((point - start).dot(segment) / length_squared, 0.0, 1.0)
	return point.distance_to(start + segment * projection)


func _splat_projectile_path(
	grid: Array,
	relative: Vector2,
	radius: float,
	horizon_channel: int,
	velocity: Vector2,
	damage_fraction: float
) -> void:
	var half_width := BULLET_GRID_WIDTH * 0.5
	var half_height := BULLET_GRID_HEIGHT * 0.5
	if (
		relative.x + radius < -half_width
		or relative.x - radius > half_width
		or relative.y + radius < -half_height
		or relative.y - radius > half_height
	):
		return
	var cell_width := BULLET_GRID_WIDTH / BULLET_GRID_COLUMNS
	var cell_height := BULLET_GRID_HEIGHT / BULLET_GRID_ROWS
	var min_column := int(clamp(
		floor((relative.x - radius + half_width) / cell_width),
		0,
		BULLET_GRID_COLUMNS - 1
	))
	var max_column := int(clamp(
		floor((relative.x + radius + half_width) / cell_width),
		0,
		BULLET_GRID_COLUMNS - 1
	))
	var min_row := int(clamp(
		floor((relative.y - radius + half_height) / cell_height),
		0,
		BULLET_GRID_ROWS - 1
	))
	var max_row := int(clamp(
		floor((relative.y + radius + half_height) / cell_height),
		0,
		BULLET_GRID_ROWS - 1
	))
	var direction_channel := 5
	if abs(velocity.x) >= abs(velocity.y):
		direction_channel = 5 if velocity.x >= 0.0 else 6
	else:
		direction_channel = 7 if velocity.y >= 0.0 else 8
	for row in range(min_row, max_row + 1):
		for column in range(min_column, max_column + 1):
			var offset := (
				(row * BULLET_GRID_COLUMNS + column) * BULLET_GRID_CHANNELS
			)
			grid[offset + horizon_channel] += 0.25
			grid[offset + direction_channel] += 0.125
			grid[offset + 9] += max(0.05, min(1.0, damage_fraction)) * 0.25


func _is_hostile_projectile(projectile) -> bool:
	if bool(_first_property(
		projectile,
		["is_player_projectile", "from_player", "player_projectile"],
		false
	)):
		return false
	var source = _first_property(
		projectile,
		["source", "owner_unit", "shooter", "attacker"],
		null
	)
	if source != null and source == TempStats.player:
		return false
	var token := _script_token(projectile)
	if token.find("player_projectile") >= 0 or token.find("player_bullet") >= 0:
		return false
	return true


func _append_pickups(container, output: Array, kind: String, maximum: int, origin: Vector2) -> void:
	if container == null:
		return
	for child in _nearest_details(container.get_children(), origin, maximum - output.size()):
		var static_data := _pickup_static_data(child, kind)
		output.append({
			"id": static_data["id"],
			"type": static_data["type"],
			"category": static_data["category"],
			"position": _vector_json(_property(child, "position", Vector2.ZERO)),
			"velocity": _vector_json(_property(child, "linear_velocity", Vector2.ZERO)),
			"radius": static_data["radius"],
			"width": static_data["width"],
			"height": static_data["height"],
			"shape": static_data["shape"],
			"size_known": static_data["size_known"],
			"healing": static_data["healing"],
			"material_value": static_data["material_value"],
			"crate_value": static_data["crate_value"],
			"kind": kind
		})


func _entity_static_data(entity) -> Dictionary:
	if _entity_static_cache.size() > 4096:
		_entity_static_cache.clear()
	var cache_key := int(entity.get_instance_id())
	if _entity_static_cache.has(cache_key):
		return _entity_static_cache[cache_key]
	var entity_data = _first_property(
		entity,
		["_enemy_data", "enemy_data", "_unit_data", "unit_data", "_data", "data"],
		null
	)
	_log_semantic_probe("enemy", entity, entity_data)
	var entity_token := _script_token(entity) + " " + _script_token(entity_data)
	var shape_data := _collision_shape_data(entity)
	var result := {
		"id": _semantic_id(entity, entity_data),
		"type": entity_token,
		"radius": shape_data["radius"],
		"width": shape_data["width"],
		"height": shape_data["height"],
		"shape": shape_data["shape"],
		"size_known": shape_data["known"],
		"is_boss": bool(_property(entity, "is_boss", false)) or entity_token.find("boss") >= 0,
		"is_elite": bool(_first_property(entity, ["is_elite", "elite"], false)) or entity_token.find("elite") >= 0,
		"is_loot": bool(_property(entity, "is_loot", false))
	}
	_entity_static_cache[cache_key] = result
	return result


func _pickup_static_data(pickup, kind: String) -> Dictionary:
	if _pickup_static_cache.size() > 4096:
		_pickup_static_cache.clear()
	var cache_key := int(pickup.get_instance_id())
	if _pickup_static_cache.has(cache_key):
		return _pickup_static_cache[cache_key]
	var data = _first_property(
		pickup,
		[
			"_consumable_data", "consumable_data", "_pickup_data", "pickup_data",
			"_item_data", "item_data", "_data", "data"
		],
		null
	)
	_log_semantic_probe("pickup", pickup, data)
	var token := _script_token(pickup) + " " + _script_token(data)
	var category := kind
	if token.find("fruit") >= 0 or token.find("heal") >= 0 or token.find("food") >= 0:
		category = "healing"
	elif token.find("crate") >= 0 or token.find("box") >= 0 or token.find("loot") >= 0:
		category = "crate"
	elif token.find("material") >= 0 or token.find("currency") >= 0 or token.find("gold") >= 0:
		category = "material"
	elif kind == "consumable":
		category = "consumable"
	var shape_data := _collision_shape_data(pickup)
	var result := {
		"id": _semantic_id(pickup, data),
		"type": token,
		"category": category,
		"radius": shape_data["radius"],
		"width": shape_data["width"],
		"height": shape_data["height"],
		"shape": shape_data["shape"],
		"size_known": shape_data["known"],
		"healing": float(_first_property(
			pickup,
			["healing", "heal_amount", "hp_restored", "health_restored"],
			_first_property(data, ["healing", "heal_amount", "hp_restored", "health_restored"], 0.0)
		)),
		"material_value": float(_first_property(
			pickup,
			["material_value", "materials", "currency_value", "value"],
			_first_property(data, ["material_value", "materials", "currency_value"], 0.0)
		)),
		"crate_value": 1.0 if category == "crate" else 0.0
	}
	_pickup_static_cache[cache_key] = result
	return result


func _projectile_static_data(projectile) -> Dictionary:
	if _projectile_static_cache.size() > 4096:
		_projectile_static_cache.clear()
	var cache_key := int(projectile.get_instance_id())
	if _projectile_static_cache.has(cache_key):
		return _projectile_static_cache[cache_key]
	var shape_data := _collision_shape_data(projectile)
	var result := {
		"id": _semantic_id(projectile, null),
		"radius": shape_data["radius"],
		"damage": float(_first_property(projectile, ["damage", "current_damage"], 0.0)),
		"attack_type": _script_token(projectile)
	}
	_projectile_static_cache[cache_key] = result
	return result


func _collect_attack_indicators(main) -> Array:
	var output := []
	_indicator_scan_nodes = 0
	_indicator_scan_seen = {}
	for group_name in [
		"attack_indicators",
		"attack_warnings",
		"warning_areas",
		"danger_zones",
		"telegraphs",
		"target_indicators"
	]:
		for node in get_tree().get_nodes_in_group(group_name):
			_append_attack_indicator(node, output)
	_collect_attack_indicators_recursive(main, output)
	return output


func _collect_attack_indicators_recursive(node, output: Array) -> void:
	if node == null or output.size() >= MAX_ATTACK_INDICATORS:
		return
	if _indicator_scan_nodes >= MAX_INDICATOR_SCAN_NODES:
		return
	_indicator_scan_nodes += 1
	var token := _script_token(node)
	# Walk through generic Control containers as well.  Brotato's boss
	# telegraphs are often Sprite2D/Polygon2D descendants of a plain Control
	# node, so pruning unnamed controls hides the red-circle warning entirely.
	if node is CanvasItem and not node.is_visible_in_tree():
		return
	if _looks_like_attack_indicator(token):
		_append_attack_indicator(node, output)
	for child in node.get_children():
		if output.size() >= MAX_ATTACK_INDICATORS:
			break
		_collect_attack_indicators_recursive(child, output)


func _looks_like_attack_indicator(token: String) -> bool:
	for term in [
		"attack_indicator",
		"attackindicator",
		"attack_warning",
		"attackwarning",
		"warning_area",
		"red_circle",
		"warning_circle",
		"warningarea",
		"hit_warning",
		"hitwarning",
		"danger_zone",
		"dangerzone",
		"telegraph",
		"target_indicator",
		"targetindicator",
		"aim_line",
		"aimline",
		"laser_warning",
		"aoe_warning",
		"area_warning",
		"spell_warning",
		"projectile_warning"
	]:
		if token.find(term) >= 0:
			return true
	return false


# Only animated hazards with a known shape and explicit damage window belong here.
# Ordinary moving bullets remain in the projectile and path channels.
func _timed_window(projectile) -> bool:
	var anim = projectile.get_node_or_null("AnimationPlayer")
	if not (anim is AnimationPlayer) or not anim.is_playing():
		return false
	var clip = anim.get_animation(anim.current_animation)
	if clip == null:
		return false
	var key = clip.get_instance_id()
	if not _window_cache.has(key):
		var start_at := -1.0
		var end_at := -1.0
		for track in range(clip.get_track_count()):
			if clip.track_get_type(track) != Animation.TYPE_METHOD:
				continue
			for idx in range(clip.track_get_key_count(track)):
				var event = clip.track_get_key_value(track, idx)
				var method = str(event.get("method", ""))
				if method == "enable_hitbox" and start_at < 0.0:
					start_at = clip.track_get_key_time(track, idx)
				elif method == "disable_hitbox" and start_at >= 0.0 and end_at < 0.0:
					end_at = clip.track_get_key_time(track, idx)
		_window_cache[key] = Vector2(start_at, end_at)
	var window: Vector2 = _window_cache[key]
	if window.x <= 0.0 or window.y <= window.x or not _is_hostile_projectile(projectile):
		return false
	var collision = projectile.get_node_or_null("Hitbox/Collision")
	if not (collision is CollisionShape2D):
		return false
	var rate = float(anim.get_playing_speed())
	if rate <= 0.0:
		return false
	var at = float(anim.current_animation_position)
	var geometry = {}
	if collision.shape is RectangleShape2D:
		geometry = _slash_geometry(clip, collision, window, at, rate)
		if geometry.empty():
			return false
	elif collision.shape is CircleShape2D:
		var radius = float(collision.shape.radius) * max(abs(collision.global_scale.x), abs(collision.global_scale.y))
		geometry = {
			"type": "circle_warning", "position": _vector_json(collision.global_position),
			"shape": "circle", "radius": radius, "width": 2.0 * radius, "height": 2.0 * radius
		}
	else:
		return false
	if at >= window.y:
		return true
	if _timed_warnings.size() >= MAX_ATTACK_INDICATORS:
		return false
	var motion = _first_property(projectile, ["linear_velocity", "velocity", "current_velocity"], Vector2.ZERO)
	if typeof(motion) != TYPE_VECTOR2:
		motion = Vector2.ZERO
	var source = _first_property(projectile, ["source", "owner_unit", "shooter", "attacker"], null)
	var warning = {
		"id": _semantic_id(projectile, null),
		"runtime_id": str(projectile.get_instance_id()),
		"owner_runtime_id": str(source.get_instance_id()) if typeof(source) == TYPE_OBJECT and is_instance_valid(source) else "",
		"velocity": _vector_json(motion),
		"time_to_activate": max(0.0, (window.x - at) / rate),
		"duration": (window.y - max(at, window.x)) / rate,
		"active": at >= window.x, "source": "hitbox_animation"
	}
	for field in geometry:
		warning[field] = geometry[field]
	_timed_warnings.append(warning)
	return true


# The preview shape is tiny. Export the actual animated sweep in the current
# world transform, retaining past keys so the controller can clip at "now".
func _slash_geometry(clip, collision, window, at, rate) -> Dictionary:
	var centers := -1
	var extents := -1
	for track in range(clip.get_track_count()):
		if clip.track_get_type(track) != Animation.TYPE_VALUE:
			continue
		var path = str(clip.track_get_path(track))
		if path == "Hitbox/Collision:position":
			centers = track
		elif path == "Hitbox/Collision:shape:extents":
			extents = track
	if centers < 0 or extents < 0 or clip.track_get_key_count(centers) != clip.track_get_key_count(extents):
		return {}
	var frames := []
	var widest = Vector2.ZERO
	var middle = Vector2.ZERO
	var scale_xy = collision.global_scale.abs()
	for idx in range(clip.track_get_key_count(centers)):
		var t = clip.track_get_key_time(centers, idx)
		if t < window.x - 0.0001 or t > window.y + 0.0001:
			continue
		if abs(clip.track_get_key_time(extents, idx) - t) > 0.0001:
			return {}
		var offset_xy = clip.track_get_key_value(centers, idx)
		var half_xy = clip.track_get_key_value(extents, idx)
		if typeof(offset_xy) != TYPE_VECTOR2 or typeof(half_xy) != TYPE_VECTOR2:
			return {}
		var center_xy = collision.get_parent().to_global(offset_xy)
		half_xy *= scale_xy
		if half_xy.x <= 0.0 or half_xy.y <= 0.0:
			return {}
		frames.append([(t - at) / rate, center_xy.x, center_xy.y, half_xy.x, half_xy.y])
		if half_xy.x > widest.x:
			widest = half_xy
			middle = center_xy
	if frames.size() < 2 or abs(frames[0][0] * rate + at - window.x) > 0.0001 or abs(frames[-1][0] * rate + at - window.y) > 0.0001:
		return {}
	return {
		"type": "slash_warning", "shape": "rectangle", "rotation": collision.global_rotation,
		"position": _vector_json(middle), "width": 2.0 * widest.x, "height": 2.0 * widest.y,
		"slash_frames": frames
	}


func _append_attack_indicator(node, output: Array) -> void:
	if node == null or output.size() >= MAX_ATTACK_INDICATORS:
		return
	if typeof(node) == TYPE_OBJECT and not is_instance_valid(node):
		return
	var instance_id := int(node.get_instance_id())
	if _indicator_scan_seen.has(instance_id):
		return
	_indicator_scan_seen[instance_id] = true
	var token := _script_token(node)
	var shape_data := _collision_shape_data(node)
	var timer = _first_property(
		node,
		["_activation_timer", "activation_timer", "_attack_timer", "attack_timer", "timer"],
		null
	)
	if timer == null:
		timer = _find_named_timer(node, ["activation", "warning", "attack"])
	var direction = _first_property(
		node,
		["direction", "attack_direction", "aim_direction", "_direction"],
		Vector2.ZERO
	)
	var owner_node = _first_property(node, ["source", "attacker", "owner_unit", "enemy"], null)
	output.append({
		"id": _semantic_id(node, null),
		"type": token,
		"owner_id": _semantic_id(owner_node, null) if owner_node != null else "",
		"owner_runtime_id": str(owner_node.get_instance_id()) if typeof(owner_node) == TYPE_OBJECT and is_instance_valid(owner_node) else "",
		"position": _vector_json(_first_property(
			node,
			["global_position", "position"],
			Vector2.ZERO
		)),
		"direction": _vector_json(direction),
		"rotation": float(_property(node, "global_rotation", _property(node, "rotation", 0.0))),
		"radius": shape_data["radius"],
		"width": shape_data["width"],
		"height": shape_data["height"],
		"shape": shape_data["shape"],
		"time_to_activate": max(0.0, float(_first_property(
			timer,
			["time_left"],
			_first_property(node, ["time_to_activate", "warning_time", "delay"], 0.0)
		))),
		"duration": max(0.0, float(_first_property(
			timer,
			["wait_time"],
			_first_property(node, ["duration", "active_duration"], 0.0)
		))),
		"damage": float(_first_property(node, ["damage", "current_damage"], 0.0)),
		"active": bool(_first_property(node, ["active", "is_active", "damaging"], false))
	})


func _script_token(object) -> String:
	if object == null:
		return ""
	var raw_name := str(_first_property(object, ["my_id", "id", "name"], "")).to_lower()
	# Generated names such as @Enemy@1622 identify one instance, not an enemy
	# class. Excluding them makes observations stable between spawns and runs.
	var token := "" if raw_name.begins_with("@") else raw_name
	var resource_path := str(_first_property(
		object,
		["resource_path", "filename", "scene_file_path"],
		""
	)).to_lower()
	if not resource_path.empty():
		token += " " + resource_path
	if object is Object:
		var script = object.get_script()
		if script != null:
			token += " " + str(script.resource_path).to_lower()
	return token.strip_edges()


func _semantic_id(object, data) -> String:
	for candidate in [data, object]:
		if candidate == null:
			continue
		var identity := str(_first_property(
			candidate,
			[
				"weapon_id", "item_id", "consumable_id", "enemy_id", "unit_id",
				"my_id", "id", "resource_path", "filename", "scene_file_path"
			],
			""
		)).strip_edges().to_lower()
		if not identity.empty() and not identity.begins_with("@"):
			return identity
	var token := (_script_token(data) + " " + _script_token(object)).strip_edges()
	return token if not token.empty() else "unknown"


func _log_semantic_probe(kind: String, object, data) -> void:
	if _logged_semantic_probes.has(kind) or object == null:
		return
	_logged_semantic_probes[kind] = true
	var properties := []
	for descriptor in object.get_property_list():
		properties.append(str(descriptor.get("name", "")))
	var children := []
	for child in object.get_children():
		if children.size() >= 24:
			break
		children.append(_script_token(child))
	print("[BrotatoRLBridge] semantic_probe kind=%s data=%s properties=%s children=%s" % [
		kind,
		_script_token(data),
		properties,
		children
	])


func _collision_radius(object) -> float:
	return float(_collision_shape_data(object)["radius"])


func _collision_shape_data(object) -> Dictionary:
	var hitbox = _first_property(object, ["_hitbox", "hitbox", "_hurtbox", "hurtbox"], null)
	var collision = _first_property(hitbox, ["_collision", "collision", "collision_shape"], null)
	if collision == null:
		collision = _first_property(object, ["_collision", "collision", "collision_shape"], null)
	if collision == null and object is Node:
		for child in object.get_children():
			if child is CollisionShape2D:
				collision = child
				break
	var shape = _property(collision, "shape", null)
	if shape == null:
		return {
			"radius": 40.0,
			"width": 80.0,
			"height": 80.0,
			"shape": "unknown",
			"known": false
		}
	var radius = _property(shape, "radius", null)
	if radius != null:
		var diameter := max(2.0, float(radius) * 2.0)
		return {
			"radius": diameter / 2.0,
			"width": diameter,
			"height": diameter,
			"shape": "circle",
			"known": true
		}
	var extents = _property(shape, "extents", null)
	if typeof(extents) == TYPE_VECTOR2:
		var width := max(2.0, float(extents.x) * 2.0)
		var height := max(2.0, float(extents.y) * 2.0)
		return {
			"radius": max(width, height) / 2.0,
			"width": width,
			"height": height,
			"shape": "rectangle",
			"known": true
		}
	return {
		"radius": 40.0,
		"width": 80.0,
		"height": 80.0,
		"shape": "unknown",
		"known": false
	}


func _property(object, property_name: String, fallback):
	if object == null:
		return fallback
	if typeof(object) == TYPE_DICTIONARY:
		var dictionary: Dictionary = object
		var dictionary_value = dictionary.get(property_name, fallback)
		return fallback if dictionary_value == null else dictionary_value
	if typeof(object) != TYPE_OBJECT or not is_instance_valid(object):
		return fallback
	var property_names: Dictionary = _property_names(object)
	if property_names.has(property_name):
		var value = object.get(property_name)
		return fallback if value == null else value
	return fallback


func _property_names(object) -> Dictionary:
	var schema_key := str(object.get_class())
	var script = object.get_script()
	if script != null and not str(script.resource_path).empty():
		schema_key += ":" + str(script.resource_path)
	if not _property_name_cache.has(schema_key):
		var names := {}
		for descriptor in object.get_property_list():
			if descriptor.has("name"):
				names[str(descriptor["name"])] = true
		_property_name_cache[schema_key] = names
	return _property_name_cache[schema_key]


func _first_property(object, names: Array, fallback):
	# Resolve the schema once per candidate list, rather than once per name.
	# Preserve ordered lookup and null-skipping semantics for every caller.
	if object == null:
		return fallback
	if typeof(object) == TYPE_DICTIONARY:
		for property_name in names:
			var value = object.get(str(property_name), null)
			if value != null:
				return value
		return fallback
	if typeof(object) != TYPE_OBJECT or not is_instance_valid(object):
		return fallback
	var property_names: Dictionary = _property_names(object)
	for property_name in names:
		var key := str(property_name)
		if property_names.has(key):
			var value = object.get(key)
			if value != null:
				return value
	return fallback


func _vector_json(value) -> Dictionary:
	if typeof(value) != TYPE_VECTOR2:
		value = Vector2.ZERO
	return {"x": float(value.x), "y": float(value.y)}


func _json_vector(value) -> Vector2:
	if typeof(value) != TYPE_DICTIONARY:
		return Vector2.ZERO
	return Vector2(float(value.get("x", 0.0)), float(value.get("y", 0.0)))


func _movement_to_action(value) -> int:
	if typeof(value) != TYPE_VECTOR2:
		return 0
	var horizontal := 0
	var vertical := 0
	if value.x < -0.25:
		horizontal = -1
	elif value.x > 0.25:
		horizontal = 1
	if value.y < -0.25:
		vertical = -1
	elif value.y > 0.25:
		vertical = 1
	if horizontal == 0 and vertical == -1:
		return 1
	if horizontal == 0 and vertical == 1:
		return 2
	if horizontal == -1 and vertical == 0:
		return 3
	if horizontal == 1 and vertical == 0:
		return 4
	if horizontal == -1 and vertical == -1:
		return 5
	if horizontal == 1 and vertical == -1:
		return 6
	if horizontal == -1 and vertical == 1:
		return 7
	if horizontal == 1 and vertical == 1:
		return 8
	return 0


func _send_hello() -> void:
	if _evaluation_only and _borderless_evaluation and not OS.window_borderless:
		_fit_borderless_window()
	_send({
		"type": "hello",
		"display": _display_state(),
		"session": _session_id,
		"mod_version": MOD_VERSION,
		"game_version": str(ProjectSettings.get_setting("application/config/version")),
		"capabilities": [
			"structured_state",
			"movement",
			"realtime_control",
			"ui_actions",
			"combat_build_summary",
			"threat_geometry",
			"semantic_entities_v2",
			"pickup_semantics",
			"weapon_readiness",
			"attack_indicators",
			"full_arena_grid_v1",
			"projectile_path_grid_v1",
			"evaluation_no_retry_v1" if _evaluation_only else "training_pause_v1",
			"configurable_state_rate",
			"human_input_observation",
			"manual_bookmarks_v1"
		],
		"manual_mark_key": MANUAL_MARK_KEY_NAME
	})


func _send_error(code: String) -> void:
	_send({"type": "error", "code": code})


func _send(payload: Dictionary) -> void:
	if not _connected:
		return
	payload["protocol"] = PROTOCOL_VERSION
	var data := (to_json(payload) + "\n").to_utf8()
	if _stream.put_data(data) != OK:
		_connected = false
		_resume_game()
