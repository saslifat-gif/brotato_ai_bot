extends Node2D

# CanvasLayer space, with the same clearances as the native 1080p HUD.
const INK = Color("101014")
const PAPER = Color("fffcf2")
const GOLD = Color("ffcf49")
const MINT = Color("67ebbd")
const CORAL = Color("ff8a7d")
const PALE = Color("d2d3d9")
const COLUMNS = 6
const FIELDS = [
	["伤害","percent_damage","%"], ["远程","ranged_damage",""], ["攻速","attack_speed","%"],
	["暴击","crit_chance","%"], ["吸血","lifesteal","%"], ["范围","range",""],
	["护甲","armor",""], ["闪避","dodge","%"], ["移速","speed","%"],
	["幸运","luck",""], ["收获","harvesting",""], ["再生","hp_regeneration",""]
]
var title_font
var small_font
var stat_font
var time_font
var icon
var hero = ""
var won = 0
var total = 0
var seconds = 0
var started = -1
var next_tick = 0
var current = []
var displayed = {}
var fields = []
var base_fields = []
var panel
var danger = 0
var combat_reader = null
var reported = {}


func _font(path, size, outline):
	var data = DynamicFontData.new()
	data.font_path = path
	var font = DynamicFont.new()
	font.font_data = data
	font.size = size
	font.use_filter = true
	font.outline_size = outline
	font.outline_color = INK
	return font

func _ready():
	hide()
	combat_reader = _combat_reader(get_node_or_null("/root/Utils"))
	print("[MarathonHUD] combat stats ", combat_reader != null)
	var zh = OS.get_environment("BROTATO_HUD_FONT")
	var digits = "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"
	title_font = _font(zh,32,2)
	small_font = _font(zh,23,1)
	stat_font = _font(digits,26,1)
	time_font = _font(digits,36,2)
	won = int(OS.get_environment("BROTATO_HUD_WON"))
	total = int(OS.get_environment("BROTATO_HUD_TOTAL"))
	fields = FIELDS.duplicate()
	var primary = OS.get_environment("BROTATO_HUD_STAT")
	var labels = {"melee_damage":"近战", "elemental_damage":"元素", "engineering":"工程", "hp_regeneration":"再生"}
	if labels.has(primary):
		fields[1] = [labels[primary], primary, ""]
	# Bull and Beast Master already show regeneration as the primary stat.
	if primary == "hp_regeneration":
		fields[fields.size()-1] = ["近战", "melee_damage", ""]
	base_fields = fields
	panel = StyleBoxFlat.new()
	panel.bg_color = Color(0.085,0.083,0.104,0.88)
	panel.border_color = Color(0.025,0.023,0.03,0.98)
	panel.set_border_width_all(4)
	panel.set_corner_radius_all(15)

# The shop's RunData stat can omit conditional effects. Use the game's
# combat getter only on the HUD, for solo player zero. Older releases
# with string keys or extra required arguments keep the shop fallback.
func _combat_reader(candidate):
	if candidate == null:
		return null
	for method in candidate.get_method_list():
		if method.name != "get_stat":
			continue
		var args = method.get("args", [])
		# Release exports name the inputs arg0 and arg1. Match the signature
		# observed in this game, using its types instead of editor labels.
		if args.size() == 2 and args[0].type == TYPE_INT and args[1].type == TYPE_INT:
			if method.get("return", {}).get("type") == TYPE_REAL:
				return candidate
		print("[MarathonHUD] unsupported combat getter")
	return null

func _combat_value(reader, key, base):
	if reader != null:
		var result = reader.call("get_stat", key.hash(), 0)
		if typeof(result) == TYPE_INT or typeof(result) == TYPE_REAL:
			if result != base and not reported.has(key):
				reported[key] = true
				print("[MarathonHUD] ", key, " base ", base, " combat ", result)
			return result
	return base

func _hero_fields(key, defaults):
	if key == "character_arms_dealer":
		# Weapons reset each shop. Carry all three flat damage stats and
		# Engineering alongside Harvesting without resizing the panel.
		var dealer = defaults.duplicate()
		dealer[1] = ["远程", "ranged_damage", ""]
		dealer[4] = ["近战", "melee_damage", ""]
		dealer[5] = ["元素", "elemental_damage", ""]
		dealer[9] = ["工程", "engineering", ""]
		return dealer
	if key == "character_vagabond":
		# Show the three flat damage stats together on mixed loadouts.
		# Leave attack speed, crit, lifesteal and defenses visible.
		var mixed = defaults.duplicate()
		mixed[1] = ["元素", "elemental_damage", ""]
		mixed[9] = ["近战", "melee_damage", ""]
		mixed[10] = ["远程", "ranged_damage", ""]
		return mixed
	if key == "character_technomage":
		# Shop elemental damage excludes the live structure bonus.
		# Request both combat stats without increasing the HUD size.
		var tech = defaults.duplicate()
		tech[1] = ["工程", "engineering", ""]
		tech[5] = ["元素", "elemental_damage", ""]
		return tech
	if key == "character_generalist":
		var hybrid = defaults.duplicate()
		hybrid[1] = ["远程", "ranged_damage", ""]
		hybrid[4] = ["近战", "melee_damage", ""]
		return hybrid
	if key != "character_bull":
		return defaults
	# Bull has no weapon. Show all three base damage sources and the
	# explosion bonus in the same twelve cells used by the combat reader.
	var active = defaults.duplicate()
	active[1] = ["近战", "melee_damage", ""]
	active[2] = ["远程", "ranged_damage", ""]
	active[4] = ["元素", "elemental_damage", ""]
	active[5] = ["爆炸", "explosion_damage", "%"]
	active[11] = ["再生", "hp_regeneration", ""]
	return active

func sync(bridge,phase,run,stats):
	if phase != "combat" or stats == null:
		hide()
		return
	var now = OS.get_ticks_msec()
	if visible and now < next_tick:
		return
	next_tick = now + 220
	if started < 0:
		started = now
	seconds = int((now-started)/1000.0)
	var unit = bridge._property(stats,"current_character",null)
	var key = str(bridge._property(unit,"my_id",""))
	hero = tr(key.to_upper())
	if key == "character_well_rounded":
		hero = "全能者"
	icon = bridge._property(unit,"icon",null)
	danger = int(bridge._property(run,"current_difficulty",0))
	fields = _hero_fields(key, base_fields)
	current.clear()
	displayed = {}
	for entry in fields:
		var amount = 0
		if entry[1] == "explosion_damage":
			# This is an item effect, not a primary stat.
			amount = int(round(bridge._run_stat(run,stats,entry[1])))
		else:
			var stat_key = "stat_" + entry[1]
			var base = bridge._shown_stat(run,stats,stat_key)
			amount = int(round(_combat_value(combat_reader,stat_key,base)))
		current.append(amount)
		displayed[entry[1]] = amount
	scale = get_viewport_rect().size / Vector2(1920,1080)
	show()
	update()

func _text(font,x,y,value,tint,span,align=0.0):
	var width = max(1.0,font.get_string_size(value).x)
	var sx = min(1.0,span/width)
	draw_set_transform(Vector2(x+(span-sx*width)*align,y),0,Vector2(sx,1))
	draw_string(font,Vector2.ZERO,value,tint)
	draw_set_transform(Vector2.ZERO,0,Vector2.ONE)

func _star(x,y):
	var points = PoolVector2Array()
	for n in range(10):
		var angle = -PI/2+n*PI/5
		points.append(Vector2(x,y)+Vector2(cos(angle),sin(angle))*(11.7 if n%2==0 else 6.2))
	draw_colored_polygon(points,GOLD)

func _draw():
	if current.size() != COLUMNS * 2:
		return
	draw_style_box(panel,Rect2(376,17,464,110))
	draw_style_box(panel,Rect2(1079,17,811,110))
	var left = 399
	if icon is Texture:
		draw_texture_rect(icon,Rect2(391,30,61,61),false)
		left = 459
	_text(title_font,left,64,hero,PAPER,576-left)
	if danger == 6:
		_text(title_font,590,64,"噩梦",CORAL,102,0.5)
	else:
		for k in range(clamp(danger,0,5)):
			_star(580+26*k,52)
	_text(small_font,400,105,"五星通关",PALE,96)
	_text(stat_font,504,105,"%02d" % won,MINT,41)
	_text(stat_font,548,105,"/ %d" % total,PAPER,74)
	draw_line(Vector2(614,96),Vector2(692,96),Color("515159"),8)
	if total>0 and won>0:
		draw_line(Vector2(614,96),Vector2(614+max(3.0,78.0*won/total),96),MINT,8)
	draw_line(Vector2(708,34),Vector2(708,110),Color("57575e"),2)
	_text(small_font,710,56,"本局用时",PALE,125,0.5)
	var clock = "%02d:%02d" % [int(seconds/60),seconds%60]
	_text(time_font,717,103,clock,GOLD,111,0.5)
	for i in range(fields.size()):
		var x = 1095+132*(i%COLUMNS)
		var y = 60 if i<COLUMNS else 105
		if i>0 and i<COLUMNS:
			draw_line(Vector2(x-6,33),Vector2(x-6,111),Color("55555d"),2)
		_text(small_font,x,y,fields[i][0],PALE,46)
		var val = current[i]
		var tint = CORAL if val<0 else (PAPER if val==0 else (GOLD if i<COLUMNS else MINT))
		_text(stat_font,x+50,y,str(val)+fields[i][2],tint,69,1.0)
