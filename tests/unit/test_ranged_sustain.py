from v4.ui_build_policy import RangedSustainTeacher


def choice(stat, value=1):
    return {'category': 'item', 'effects': [{'key':stat, 'value':value}]}


def test_preferred_stats_rank_in_requested_order_at_early_and_late_waves():
    teacher=RangedSustainTeacher()
    for wave in (1, 8, 15):
        scores=[teacher.score_choice(choice(s),wave) for s in
                ('stat_ranged_damage','stat_lifesteal','stat_percent_damage','stat_attack_speed')]
        assert scores == sorted(scores,reverse=True)
        assert teacher.score_choice(choice('stat_armor'),wave) < scores[2]


def test_negative_stat_does_not_receive_priority_bonus():
    teacher=RangedSustainTeacher()
    assert teacher.score_choice(choice('stat_ranged_damage',-1),1) < 0


def test_unaffordable_preferred_item_is_not_purchased():
    teacher=RangedSustainTeacher()
    action={'role':'buy','choice':dict(choice('stat_ranged_damage'),price=100,affordable=False)}
    assert teacher.select({'wave':{'number':3},'counters':{'materials':5}},[action]) is None


def test_winning_build_fills_six_smgs_from_wave_four():
    from v4.ui_build_policy import RangedSmgTeacher
    gun={'category':'weapon','id':'weapon_smg_1','tier':0,'price':25}
    state={'wave':{'number':4},'counters':{'materials':100},
           'build':{'weapons':[gun]*5}}
    teacher=RangedSustainTeacher()
    assert teacher.score_choice(gun,4,state) > RangedSmgTeacher().score_choice(gun,4,state)+100
    assert teacher.select(state,[{'role':'buy','choice':gun}]) is not None
    state['build']['weapons']=[gun]*6
    assert teacher.select(state,[{'role':'buy','choice':gun}]) is None


def test_collection_preference_stops_at_observed_stack_count():
    teacher=RangedSustainTeacher()
    gecko={'category':'item','id':'item_baby_gecko','effects':[]}
    empty={'build':{'items':[]}}
    one={'build':{'items':[gecko]}}
    two={'build':{'items':[gecko,gecko]}}
    assert teacher.score_choice(gecko,8,empty) == teacher.score_choice(gecko,8,one)
    assert teacher.score_choice(gecko,8,one) > teacher.score_choice(gecko,8,two)
    action={'role':'buy','choice':dict(gecko,price=50)}
    assert teacher.select({'wave':{'number':8},'counters':{'materials':10}},[action]) is None


def test_full_slots_prefer_enabled_matching_smg_over_filler():
    teacher = RangedSustainTeacher()
    gun = dict(id="weapon_smg_1", category="weapon", price=41, affordable=True)
    state = {"wave": {"number": 7}, "counters": {"materials": 348},
             "build": {"weapons": [gun] * 6}}
    action = dict(name="BuyButton", role="buy", enabled=True, choice=gun)
    filler = dict(role="buy", choice=dict(choice("stat_speed", 4), price=32))
    assert teacher.select(state, [filler, action]).action == action
    for blocked in (dict(action, enabled=False), dict(action, name="BanButton"),
                    dict(action, choice=dict(gun, affordable=False)),
                    dict(action, choice=dict(gun, price=349)),
                    dict(action, choice=dict(gun, id="weapon_smg_2"))):
        assert teacher.select(state, [blocked]) is None
    for key in ("weapon_smg_2", "weapon_smg_3", "weapon_smg_4", "weapon_shredder_1"):
        offer = dict(gun, id=key)
        state["build"]["weapons"] = [offer] * 6
        result = teacher.select(state, [dict(action, choice=offer)])
        assert (result is not None) == (key in ("weapon_smg_2", "weapon_smg_3"))


def test_well_rounded_glass_cannon_priorities_and_character_isolation():
    from v4.ui_automation import AutoUiController

    ui = AutoUiController(build_profile="ranged_sustain")
    def buff(stat, amount, tier):
        return {"role": "upgrade_choice", "id": "/" + stat, "enabled": True,
                "choice": dict(choice("stat_" + stat, amount), tier=tier,
                               id="upgrade_" + stat + "_1")}
    speed = buff("attack_speed", 5, 0)
    ranged = buff("ranged_damage", 4, 3)
    damage = buff("percent_damage", 20, 3)
    life = buff("lifesteal", 9, 3)
    state = {"phase": "upgrade", "wave": {"number": 1},
             "build": {"character_id": "", "items": [{"id": "character_well_rounded"}]},
             "ui": {}}
    for wave in (1, 8, 16):
        state["wave"]["number"] = wave
        for options, expected in (([life, damage, ranged, speed], speed),
                                  ([life, damage, ranged], ranged), ([life, damage], damage)):
            state["ui"]["actions"] = options
            assert ui.choose(state)["id"] == expected["id"]
    for character in ("character_knight", ""):
        state["build"] = {"character_id": character}
        assert ui.choose(state)["id"] == life["id"]
    state["combat"] = {"character_id": "character_well_rounded"}
    assert ui.choose(state)["id"] == damage["id"]


def test_well_rounded_only_buys_smgs_and_keeps_merging():
    from v4.ui_automation import AutoUiController

    ui = AutoUiController(build_profile="ranged_sustain")
    def offer(key, **kwargs):
        return {"role": "buy", "enabled": True, "name": "BuyButton", "id": "/" + key,
                "choice": dict(id=key, category="weapon", affordable=True, price=25, **kwargs)}
    gun = offer("weapon_smg_1")
    other = offer("weapon_shredder_1")
    coffee = dict(offer("item_coffee"), choice=dict(choice("stat_attack_speed", 10), price=20))
    state = {"phase": "shop", "wave": {"number": 1}, "counters": {"materials": 50},
             "build": {"character_id": "character_well_rounded", "weapons": [gun["choice"]]},
             "ui": {"actions": [other, coffee, gun]}}
    assert ui.choose(state)["id"] == gun["id"]
    state["build"]["weapons"] *= 6
    assert ui.choose(state)["_policy_source"] == "well_rounded_smg_merge_v1"
    state["ui"]["actions"] = [other, coffee, offer("weapon_smg_2")]
    assert ui.choose(state)["id"] == coffee["id"]
    state["ui"]["actions"] = [other]
    assert ui.choose(state) is None
    state["counters"]["materials"] = 5
    state["ui"]["actions"] = [gun]
    assert ui.choose(state) is None
