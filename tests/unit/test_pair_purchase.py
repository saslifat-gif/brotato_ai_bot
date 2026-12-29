"""Normal six-slot purchases and stale-control guards, using small numeric fixtures."""
from collections import Counter
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from brotato_ai.ui.loadout_math import (
    adjust_priority, bonuses, compare_pairs, effect_id, eligible, evaluate,
    coupon_savings, harvest_return, last_free_roll_value, marginal_stats, stat_gain,
)
from brotato_ai.ui.roster import RosterBuild
from v4.d5_menu import D5Menu
from v4.pair_purchase import DIALOG, best_bundle, king_promotion, plan_purchase


ROOT = "/root/Shop/Content/"
CELLS = ROOT+"GearContainer/WeaponsContainer/ScrollContainer/Elements/"
BUY = ROOT+"ShopItemsContainer/ShopItem/PanelContainer/BuyButton"
P1, P2, P3, P4 = [f"weapon_pruner_{i}" for i in range(1, 5)]
HELD = [P1, P1, P3, P3, P3, P2]
MERGED = [P3, P3, P3, P2, P2]


def gear(damage, cooldown, scale, crit, multiplier, group="support", ranged=False):
    key = "stat_ranged_damage" if ranged else "stat_melee_damage"
    return dict(damage=damage, cooldown=cooldown, crit_chance=crit, crit_damage=multiplier,
                type=int(ranged), sets=["set_"+group], scaling_stats=[[int(effect_id(key)), scale]])


def test_quarterstaff_uses_both_level_and_melee_damage():
    staff = gear(15, 40, .65, .03, 1.5)
    staff["scaling_stats"].insert(0, [1845758347, .85])
    held = ("weapon_fighting_stick_2",)
    numbers = {held[0]: staff}
    out = evaluate("character_vagabond", held, held,
                   Counter(level=14, melee_damage=10), numbers, recovery=0.)
    assert out.dps == pytest.approx((15 + 14*.85 + 10*.65)*1.015*60/40)


def scene(held=HELD, dialog=None, cash=446):
    table = {P1: gear(10, 35, .5, .03, 1.25), P2: gear(15, 30, .65, .06, 1.5),
             P3: gear(20, 25, .8, .09, 1.75), P4: gear(25, 20, 1, .12, 2.),
             "set_support": [dict(stat_harvesting=5*n) for n in range(1, 6)]}
    names = [dict(id=w) for w in held]
    buttons = [dict(path=CELLS+f"@InventoryElement@{i}", enabled=True, button=True, item=v)
               for i, v in enumerate(held)]
    if dialog:
        buttons.extend(dict(path=DIALOG+name, item=dialog, enabled=True, button=True)
                       for name in ("CancelButton", "CombineButton", "DiscardButton"))
    stats = dict(stat_melee_damage=12, stat_attack_speed=50, stat_crit_chance=-1, stat_percent_damage=13,
                 stat_max_hp=73, stat_harvesting=55, stat_armor=4, stat_lifesteal=4)
    actions = [dict(id=BUY, name="BuyButton", role="buy", enabled=cash>=254,
                    choice=dict(id=P4, price=254, affordable=cash>=254)),
               dict(id=ROOT+"GoButton", name="GoButton", role="next_wave", enabled=True)]
    return dict(phase="shop", wave=dict(number=12), counters=dict(materials=cash),
                build=dict(weapons=names, character_id="character_glutton", items=[], stats=stats, native_stats=True),
                ui=dict(actions=actions, inventory=buttons, weapon_values=table), tick=1)


def order(state):
    data = state["build"]
    stats = Counter({n[5:]:v for n,v in data["stats"].items()})
    build = RosterBuild.from_state(data["character_id"], 12, stats, Counter(), 73, data)
    return plan_purchase(state, build, [(0, state["ui"]["actions"][0])], set())


def pacifist_shop(tier=3, wave=14):
    held = tuple("weapon_hand_"+v for v in "132222")
    st = scene(held)
    st["wave"]["number"] = wave
    st["build"]["character_id"] = "character_pacifist"
    numbers = st["ui"]["weapon_values"]
    numbers["set_unarmed"] = [dict(stat_dodge=3*i) for i in range(1, 6)]
    for i, (cd, amount) in enumerate(((27, 3), (22, 6), (18, 12), (9, 25)), 1):
        hand = gear(1, cd, .5, .01, 1.5)
        hand["sets"].append("set_unarmed")
        hand["effects"] = [dict(key="stat_harvesting", value=amount)]
        numbers[f"weapon_hand_{i}"] = hand
    key = f"weapon_taser_{tier}"
    taser = gear(7, 45, .7, .03, 2., ranged=True)
    taser["sets"].append("set_elemental")
    taser.update(nb_projectiles=tier, effects=[dict(key="effect_slow_in_zone", value=1)])
    numbers[key] = taser
    act = st["ui"]["actions"][0]
    act["choice"].update(id=key, price=100)
    stats = Counter(max_hp=33, attack_speed=10, dodge=34, armor=2, harvesting=121, percent_damage=-100)
    build = RosterBuild.from_state("character_pacifist", wave, stats, Counter(), 33, st["build"])
    return st, build, act


def test_pacifist_combine_pair_before_a_late_taser_preserves_support_and_charges_lost_dodge():
    st, b, act = pacifist_shop()
    plan = plan_purchase(st, b, [(0, act)], set())
    cmp = plan.comparison
    assert cmp.pair == "weapon_hand_2"
    assert cmp.final[-1] == "weapon_taser_3"
    assert cmp.before.sets["harvesting"] == cmp.after.sets["harvesting"] == 25
    assert cmp.before.sets["dodge"] - cmp.after.sets["dodge"] == 3
    assert cmp.after.health / cmp.before.health == pytest.approx(66/69)
    assert 8 < cmp.control_floor < 9
    assert plan_purchase(st, b, [(0, act)], {plan.key}) is None
    act["enabled"] = False
    assert plan_purchase(st, b, [(0, act)], set()) is None


@pytest.mark.parametrize("tier,wave", [(4, 13), (2, 14), (1, 19)])
def test_pacifist_preserves_hands_early_or_if_control_gain_too_small(tier, wave):
    st, b, act = pacifist_shop(tier, wave)
    assert plan_purchase(st, b, [(0, act)], set()) is None


def test_pacifist_can_improve_hands_without_trading_harvesting_for_hit_damage():
    st, b, act = pacifist_shop(wave=8)
    act["choice"]["id"] = "weapon_hand_4"
    plan = plan_purchase(st, b, [(0, act)], set())
    assert plan.comparison.control_floor > 0
    assert plan.comparison.conservative_gain > plan.comparison.control_floor
    st["ui"]["weapon_values"]["weapon_hand_4"]["effects"] = []
    assert plan_purchase(st, b, [(0, act)], set()) is None


def pistol_shop(held=(2, 1, 1), dialog=None, cash=22):
    names = ["weapon_pistol_"+str(t) for t in held]
    s = scene(names, dialog=dialog, cash=cash)
    s["build"]["character_id"] = "character_king"
    s["wave"]["number"] = 3
    s["ui"]["weapon_values"] = {
        "set_gun": [dict(stat_range=10*i) for i in range(1, 6)],
        "weapon_pistol_1": gear(12, 60, 1., .1, 2, "gun", True),
        "weapon_pistol_2": gear(20, 55, 1., .15, 2, "gun", True),
    }
    stats = Counter(max_hp=15, percent_damage=-30, attack_speed=-30, range=20)
    b = RosterBuild.from_state("character_king", 3, stats, Counter(), 15, s["build"])
    return s, b


def test_king_removes_two_common_penalties_with_partial_slots_and_no_purchase():
    s, b = pistol_shop()
    p = king_promotion(s, b, set())
    assert p and p.promotion_only and p.comparison.price == 0
    assert p.comparison.final == ("weapon_pistol_2",)*2
    assert p.comparison.before.sets["range"] == p.comparison.after.sets["range"] + 10
    assert p.comparison.after.dps > 1.05*p.comparison.before.dps
    assert p.opening(s)["role"] == "open_pair"
    assert p.next_action(pistol_shop(dialog="weapon_pistol_1")[0])["id"] == DIALOG+"CombineButton"
    promoted = pistol_shop((2,2),dialog="weapon_pistol_2")[0]
    assert p.confirmed(promoted, "combine_pair")
    assert p.next_action(promoted)["role"] == "close_pair"
    end = pistol_shop((2,2))[0]
    assert p.confirmed(end, "close_pair")
    assert p.next_action(end) is None
    assert king_promotion(s, b, {p.key}) is None
    assert king_promotion(*pistol_shop((2,1)), set()) is None
    assert king_promotion(*pistol_shop((2,2,2,2)), set()) is None


@pytest.mark.parametrize("change", ["control", "wrong_pair", "money", "other_king", "other_wave", "set_loss"])
def test_king_gives_up_on_a_stale_pair_or_missing_set_data(change):
    s, b = pistol_shop()
    p = king_promotion(s, b, set())
    if change == "control":
        s["ui"]["inventory"].pop()
        assert king_promotion(s, b, set()) is None
        return
    if change == "set_loss":
        s["ui"]["weapon_values"]["set_gun"][1]["stat_range"] = 30
        assert king_promotion(s, b, set()) is None
        return
    opened = pistol_shop(dialog="weapon_pistol_2" if change == "wrong_pair" else "weapon_pistol_1")[0]
    if change == "money":
        opened["counters"]["materials"] = 12
    if change == "other_king":
        opened["build"]["character_id"] = "character_soldier"
    if change == "other_wave":
        opened["wave"]["number"] += 1
    assert p.next_action(opened)["role"] == "cancel_pair"


def test_glutton_red_offer_compares_both_pairs_and_preserves_support():
    s = scene()
    p = order(s)
    assert p.comparison.pair == P1
    assert p.comparison.before.sets == p.comparison.after.sets == Counter(harvesting=25)
    assert p.comparison.after.dps / p.comparison.before.dps == pytest.approx(1.29, abs=.02)
    assert p.opening(s)["id"] == CELLS+"@InventoryElement@0"
    assert p.next_action(scene(dialog=P1))["id"] == DIALOG+"CombineButton"
    assert p.next_action(scene(MERGED))["id"] == BUY
    assert p.confirmed(scene(MERGED), "combine_pair")
    final = scene(MERGED+[P4], cash=192)
    assert p.confirmed(final, "buy")
    assert not p.confirmed(scene(HELD, cash=192), "buy")
    assert not p.confirmed(scene(MERGED+[P4], cash=191), "buy")


def sold_scene(held=HELD, dialog=None):
    state = scene(held, dialog)
    buy = state["ui"]["actions"][0]
    buy.update(enabled=False)
    buy["choice"].update(tier=3, category="weapon", weapon_type=0)
    return state


def test_full_slot_merge_requires_live_offer_before_during_and_after():
    assert order(sold_scene()) is None
    s = scene()
    plan = order(s)
    assert plan.opening(s)["role"] == "open_pair"
    assert plan.next_action(sold_scene(dialog=P1))["role"] == "cancel_pair"
    assert plan.next_action(sold_scene(MERGED)) is None
    assert plan.next_action(scene(MERGED))["id"] == BUY
    changed = scene(dialog=P1)
    changed["build"]["character_id"] = "character_jack"
    assert plan.next_action(changed)["role"] == "cancel_pair"
    changed = scene(MERGED)
    changed["ui"]["actions"][0]["choice"]["price"] += 1
    assert plan.next_action(changed) is None


@pytest.mark.parametrize("bad", [dict(affordable=False), dict(price=0), dict(price=447)])
def test_enabled_offer_still_requires_an_affordable_quote(bad):
    s = scene()
    s["ui"]["actions"][0]["choice"].update(bad)
    assert order(s) is None


@pytest.mark.parametrize("char,weapon", [("jack", "icicle"), ("lich", "sharp_tooth"),
                                         ("vampire", "spiky_shield"), ("artificer", "fireball")])
def test_guide_supersedes_old_weapon_list_in_full_shop(char, weapon):
    key = f"weapon_{weapon}_"
    s = sold_scene([key+"1"]*4 + [key+"3"]*2)
    s["build"]["character_id"] = "character_"+char
    s["ui"]["actions"][0]["choice"].update(id=key+"2", price=69, tier=1)
    table = s["ui"]["weapon_values"]
    for tier in range(1, 5):
        table[key+str(tier)] = gear(10*tier, 45, .5, .03, 2.)
    # Lich wave 11 had four white teeth, two purple teeth, and the
    # just-purchased blue tooth still listed as affordable for 59.
    s["ui"]["actions"][0]["choice"]["price"] = 59
    assert order(s) is None
    s["ui"]["actions"][0]["enabled"] = True
    p = order(s)
    assert p and p.comparison.pair == key+"1"
    assert Counter(p.comparison.final) == Counter({key+str(i): 2 for i in range(1,4)})


def test_artificer_launcher_prices_explosion_damage_and_range_loss():
    a, b, n = "weapon_shredder_1", "weapon_shredder_2", "weapon_nuclear_launcher_3"
    data = {a: gear(5,60,.5,.03,2.,"gun",True), b: gear(10,55,.5,.03,2.,"gun",True),
            n: gear(60,110,1.,.03,2.,"heavy",True), "set_heavy": [{}]*5,
            "set_gun": [dict(stat_range=10*i) for i in range(1,6)],
            "set_explosive": [dict(explosion_size=5*i) for i in range(1,6)]}
    for w in (a,b,n):
        data[w]["sets"].append("set_explosive")
    ids = [a]*6
    stats = Counter(max_hp=40, ranged_damage=10, percent_damage=-100, explosion_damage=190, range=50)
    c = "character_artificer"
    build = RosterBuild.from_state(c, 12, stats, Counter(), 40, scene(ids)["build"])
    item = dict(id=n, price=150)
    cmp, = compare_pairs(build,item,data)
    assert cmp.before.dps == pytest.approx(6*10*1.90*1.03*60/62)
    assert cmp.before.sets - cmp.after.sets == Counter(range=10)
    assert eligible(build,item,cmp)
    data["set_gun"][-1]["stat_range"] += 10
    cmp, = compare_pairs(build,item,data)
    assert not eligible(build,item,cmp)


@pytest.mark.parametrize("hp,melee,damage,common,blue", [
    (12.5, 0, 0, 7, 15),
    (18.75, 3, 0, 11, 18),
    (23.75, 5, 0, 13, 20),
    (68.75, 16, -4, 28, 39),
    (87.5, 22, -6, 37, 49),
])
def test_chunky_chopper_rounds_after_combining_melee_and_hp(hp, melee, damage, common, blue):
    stats = Counter(max_hp=hp, melee_damage=melee, percent_damage=damage)
    for tier, base, scale, expected in ((1, 6, .15, common), (2, 12, .20, blue)):
        key = "weapon_chopper_"+str(tier)
        weapon = gear(base, 27, .5, 0, 2., "blade")
        weapon["scaling_stats"].append([int(effect_id("stat_max_hp")), scale])
        out = evaluate("character_chunky", [key], [key], stats, {key: weapon})
        assert out.dps == pytest.approx(expected * 60 / 39)
    assert stats["max_hp"] == hp and stats["percent_damage"] == damage


def test_chunky_padding_changes_chopper_scaling_at_wallet_threshold():
    key = "weapon_chopper_2"
    weapon = gear(12, 25, .5, 0, 2., "blade")
    weapon["scaling_stats"].append([int(effect_id("stat_max_hp")), .2])
    data = {key: weapon}
    stats = Counter(max_hp=146.25, melee_damage=55, percent_damage=24)
    char = "character_chunky"
    b = RosterBuild.from_state(char, 17, stats, Counter(item_padding=1), 146.25, scene([key])["build"])
    assert evaluate(char, [key], [key], stats, data).dps == pytest.approx(117 * 60 / 37)
    padded = Counter(stats, padding_hp=1.25)
    assert evaluate(char, [key], [key], padded, data).dps == pytest.approx(119 * 60 / 37)
    assert marginal_stats(b, {}, data, cash=122, price=42) == 0.
    assert marginal_stats(b, {}, data, cash=122, price=43) < -2.
    assert marginal_stats(b, {}, data, cash=122, price=42, padding=True) > 0.
    assert "padding_hp" not in b.stats
    b.stats["hp_cap"] = 146.25
    assert marginal_stats(b, {}, data, cash=122, price=43) == 0.


def test_vampire_prices_shields_at_full_and_missing_hp_without_changing_shop_stats():
    from brotato_ai.ui.loadout_math import vampire_stats
    raw = Counter(max_hp=60, armor=5, percent_damage=-60, hp_regeneration=-100)
    start = raw.copy()
    b = SimpleNamespace(character="character_vampire", weapons=["weapon_spiky_shield_1"] * 6,
                        stats=raw, wave=9, items=Counter())
    numbers = {b.weapons[0]: dict(damage=10, cooldown=36, crit_chance=0, crit_damage=2.,
                                  type=0, sets=[], scaling_stats=[[int(effect_id("stat_armor")), 1]])}
    at14 = vampire_stats(raw, 400/29)
    assert (at14["armor"], at14["percent_damage"], at14["lifesteal"]) == (7, -32, 4)
    at15 = vampire_stats(raw, 14.9)
    assert (at15["armor"], at15["percent_damage"], at15["lifesteal"]) == (8, -30, 5)
    with pytest.raises(ValueError):
        vampire_stats(raw, 100)
    for missing, hit in ((0, 6), (25, 18), (50, 35)):
        current = vampire_stats(raw, missing)
        out = evaluate(b.character, b.weapons, b.weapons, current, numbers)
        assert out.dps == pytest.approx(6 * hit * 60 / 48)
        assert out.healing == pytest.approx(6 * (missing // 3) * .01 * 60 / 48)
    assert marginal_stats(b, {"armor": 1}, numbers) > marginal_stats(b, {"lifesteal": 1}, numbers) > 0
    assert marginal_stats(b, {"melee_damage": 10}, numbers) == 0
    assert marginal_stats(b, {"hp_regeneration": 10}, numbers) == 0
    assert raw == start


def test_golem_shields_match_combat_rounding_and_native_generator_bonus():
    from brotato_ai.ui.loadout_math import shield_hit
    assert shield_hit(15+1.25*15.96, 19) == 40
    assert shield_hit(20+1.5*15.96, 19) == 51
    assert shield_hit(30+2*15.96, 19) == 73
    assert shield_hit(10+10.64, -2) == 20
    assert shield_hit(30+2*15.96, -110) == 1
    b, p, r = ["weapon_spiky_shield_"+str(i) for i in (2, 3, 4)]
    names = [b, b, p, b, r, b]
    raw = Counter(max_hp=110.39, armor=15.96, speed=11, percent_damage=8,
                  attack_speed=45, crit_chance=-11, lifesteal=30, dodge=29)
    scene_data = dict(weapons=[dict(id=w) for w in names], native_stats=True)
    build = RosterBuild.from_state("character_golem", 11, raw, Counter(item_power_generator=1),
                                   110, scene_data)
    numbers = {key:dict(damage=base, cooldown=cd, crit_chance=.03, crit_damage=2.,
                        sets=[], type=0, scaling_stats=[[int(effect_id("stat_armor")), scale]])
               for key, base, cd, scale in [(b,15,36,1.25),(p,20,36,1.5),(r,30,27,2)]}
    before = deepcopy(build)
    out = evaluate(build.character, names, names, build.stats, numbers)
    assert out.dps == pytest.approx((40*4+51)*60/36+73*60/30)
    assert out.healing == 0 and out.health == pytest.approx(110*30.96/(15*.71))
    assert marginal_stats(build, Counter(speed=5), numbers) > 0
    assert marginal_stats(build, Counter(speed=-3), numbers) < 0
    assert marginal_stats(build, Counter(hp_regeneration=8), numbers) == 0
    speed = dict(id="upgrade_speed", effects=[dict(key="stat_speed", value=5)])
    assert adjust_priority(build, speed, 10., None, numbers) > 10
    assert build == before and raw["percent_damage"] == 8 and "power_generators" not in raw


def test_masochist_flints_can_promote_without_losing_any_ax_or_set_level():
    f1, f2, f3, a1, a2, a3 = ["weapon_ghost_"+p for p in (
        "flint_1", "flint_2", "flint_3", "axe_1", "axe_2", "axe_3")]
    held = [f1, a1, a1, f1, a2, a2]
    s = scene(held, cash=284)
    s["build"]["character_id"] = "character_masochist"
    s["wave"]["number"] = 13
    nums = s["ui"]["weapon_values"]
    nums["set_ethereal"] = [dict(stat_dodge=6*i, stat_armor=-i) for i in range(1, 6)]
    for name, (damage, cd) in zip((f1, f2, f3, a1, a2, a3),
                                  [(6, 40), (9, 36), (12, 31), (12, 67), (18, 63), (24, 60)]):
        stat = "stat_attack_speed" if "flint" in name else "stat_percent_damage"
        proc = dict(key="effect_gain_stat_every_killed_enemies", stat=stat, stat_nb=1,
                    value=22-2*int(name[-1]))
        nums[name] = dict(gear(damage, cd, 1, .03, 2., "ethereal"), effects=[proc])
    live = Counter(max_hp=63, armor=10, dodge=30, melee_damage=18, percent_damage=-2,
                   crit_chance=-7, attack_speed=58, lifesteal=6)
    b = RosterBuild.from_state("character_masochist", 13, live, Counter(), 63, s["build"])
    offer = s["ui"]["actions"][0]
    offer["choice"].update(id=f3, price=132)
    saved = deepcopy((s, b))
    plan = plan_purchase(s, b, [(0, offer)], set())
    c = plan.comparison
    assert c.pair == f1 and Counter(c.final) == Counter([f2, f3, a1, a1, a2, a2])
    assert c.after.growth["percent_damage"] < c.before.growth["percent_damage"]
    assert c.after.growth["attack_speed"] > c.before.growth["attack_speed"]
    assert 8 < c.growth_floor < c.conservative_gain < 11
    assert c.after.sets == c.before.sets and plan.opening(s)["role"] == "open_pair"
    assert (s, b) == saved
    offer["choice"]["price"] = 180
    assert plan_purchase(s, b, [(0, offer)], set()) is None
    offer["choice"]["price"] = 132
    # A larger damage-share loss without any additional speed growth
    # reverses the comparison at future openings. Keep the rejection.
    for key in (f2, f3):
        nums[key]["effects"][0]["value"] = 1000
    assert plan_purchase(s, b, [(0, offer)], set()) is None


def test_ghost_loses_permanent_damage_and_does_not_buy_on_tier_alone():
    names = ["ghost_axe_1", "ghost_scepter_1", "ghost_axe_1", "ghost_flint_2", "ghost_flint_2", "ghost_axe_2"]
    ids = ["weapon_"+n for n in names]
    nums = dict(set_ethereal=[dict(stat_dodge=6*i, stat_armor=-i) for i in range(1, 6)])
    for part, damage, cd, stat, kills in [
        ("axe_1",12,67,"percent_damage",20), ("axe_2",18,63,"percent_damage",18),
        ("flint_2",9,36,"attack_speed",18), ("flint_3",12,31,"attack_speed",16),
        ("scepter_1",10,47,"max_hp",20), ("scepter_3",20,41,"max_hp",16),
    ]:
        row = gear(damage, cd, 1, .03, 2., "ethereal", part.startswith("scepter"))
        row["effects"] = [dict(key="effect_gain_stat_every_killed_enemies", stat="stat_"+stat, stat_nb=1, value=kills)]
        nums["weapon_ghost_"+part] = row
    stats = Counter(armor=-105, max_hp=62, melee_damage=17, ranged_damage=-3,
                    percent_damage=36, crit_chance=-2, attack_speed=40, dodge=68, lifesteal=2)
    build = RosterBuild.from_state("character_ghost", 10, stats, Counter(), 62, scene(ids)["build"])
    item = dict(id="weapon_ghost_scepter_3", price=125)
    options = list(compare_pairs(build, item, nums))
    assert len(options) == 2
    best = max(options, key=lambda c:c.after.dps)
    assert best.pair == ids[0]
    assert best.after.growth["percent_damage"] < best.before.growth["percent_damage"]
    assert best.after.sets == best.before.sets == Counter(armor=-5, dodge=30)
    assert not any(eligible(build, item, c) for c in options)
    assert bonuses(ids[:-1], nums, "character_ghost") == Counter(armor=-4, dodge=24)


@pytest.mark.parametrize("change", ["price", "offer", "disabled", "cash", "target", "duplicate", "missing"])
def test_lost_offer_or_wrong_popup_cancels_without_recycling(change):
    p = order(scene())
    s = scene(dialog=P2 if change=="target" else P1)
    action = s["ui"]["actions"][0]
    controls = s["ui"]["inventory"]
    if change=="price":
        action["choice"]["price"] += 1
    if change=="offer":
        action["choice"]["id"] = P3
    if change=="disabled":
        action["enabled"] = False
    if change=="cash":
        s["counters"]["materials"] -= 1
    if change=="duplicate":
        controls.append(deepcopy(controls[-2]))
    if change=="missing":
        del controls[-2]
    assert p.next_action(s)["id"] == DIALOG+"CancelButton"
    assert not p.confirmed(s, "combine_pair")


def test_require_affordable_visible_controls_and_complete_stats():
    assert order(scene(cash=253)) is None
    s = scene()
    s["ui"]["inventory"][1]["enabled"] = False
    assert order(s) is None
    s = scene()
    del s["ui"]["weapon_values"][P2]
    assert order(s) is None
    s = scene()
    s["ui"]["actions"][0]["name"] = "BanButton"
    assert order(s) is None


def test_native_item_penalties_scale_without_reapplying_existing_bonuses():
    assert stat_gain("character_cyborg", dict(engineering=5, ranged_damage=-2)) == dict(
        engineering=1.25, ranged_damage=-6)
    assert stat_gain("character_bull", dict(hp_regeneration=-1))["hp_regeneration"] == -1.5
    assert stat_gain("character_doctor", dict(hp_regeneration=-1))["hp_regeneration"] == -2
    assert stat_gain("character_knight", dict(harvesting=-5))["harvesting"] == -1
    assert stat_gain("character_mage", dict(ranged_damage=-1))["ranged_damage"] == 0


def test_lich_uses_half_damage_but_prioritizes_power_over_a_cooldown_plateau():
    smg = "weapon_smg_1"
    data = {smg: gear(3, 4, .5, .01, 1.5, "gun", True),
            "set_gun": [dict(stat_range=10*k) for k in range(1,6)]}
    stats = Counter(ranged_damage=2.5, armor=10, attack_speed=55, percent_damage=-3.5,
                    range=36, lifesteal=17, max_hp=69)
    b = RosterBuild.from_state("character_lich", 14, stats, Counter(), 69, scene([smg]*6)["build"])
    assert stat_gain(b.character, dict(ranged_damage=3, percent_damage=-5)) == dict(
        ranged_damage=1.5, percent_damage=-2.5)
    assert marginal_stats(b, dict(attack_speed=20), data) == pytest.approx(0.)
    assert marginal_stats(b, dict(ranged_damage=1), data) > 4.
    def priority(name, amount):
        c = dict(id="upgrade_"+name, effects=[dict(key="stat_"+name, value=amount)])
        return adjust_priority(b, c, b.score(c), None, data)
    assert priority("ranged_damage", 1) > priority("attack_speed", 20)
    assert stats["ranged_damage"] == 2.5 and stats["range"] == 36


def test_hunter_double_range_scaling_and_zero_harvesting_gain():
    bow = "weapon_crossbow_1"
    item = gear(10, 50, .5, .3, 1.5, "precise", True)
    item["scaling_stats"].append([int(effect_id("stat_range")), .1])
    data = {bow:item}
    char = "character_hunter"
    b = RosterBuild.from_state(char, 1, Counter(max_hp=6, range=100), Counter(), 6, scene([bow])["build"])
    output = evaluate(char, b.weapons, b.weapons, b.stats, data)
    assert output.dps == pytest.approx(22*1.15*60/52)
    assert marginal_stats(b, dict(range=30), data) > 16
    assert marginal_stats(b, dict(harvesting=20), data) == 0
    assert stat_gain(char, dict(max_hp=3, crit_chance=3)) == dict(max_hp=pytest.approx(2.01), crit_chance=3.75)


def test_hunter_075921_bows_price_range_and_the_ranged_damage_plateau():
    char = "character_hunter"
    blue, purple, red = ["weapon_crossbow_"+str(t) for t in (2, 3, 4)]
    held = [blue]*4 + [red, purple]
    data = {"set_precise": [dict(stat_crit_chance=3*i) for i in range(1, 6)],
            "set_medieval": [dict(stat_armor=(i+1)//2, stat_dodge=3*(i//2)) for i in range(1, 6)]}
    for name, base, crit, multiplier in ((blue, 12, .35, 1.75), (purple, 15, .40, 2.), (red, 18, .45, 2.25)):
        bow = gear(base, 50, .5, crit, multiplier, "precise", True)
        bow["sets"].append("set_medieval")
        bow["scaling_stats"].append([int(effect_id("stat_range")), .1])
        data[name] = bow
    raw = Counter(armor=11, crit_chance=47.5, range=246, ranged_damage=9, max_hp=56.95,
                  attack_speed=34, percent_damage=-5)
    def rate(**extra):
        return evaluate(char, held, held, dict(raw, **extra), data).dps
    expected = (4*49*(1+.825*.75)+52*(1+.875)+56*(1+.925*1.25))*60/39
    assert rate() == pytest.approx(expected)
    assert rate(ranged_damage=10) == pytest.approx(expected)
    assert rate(attack_speed=39) == pytest.approx(expected*39/37)
    assert rate(range=276) > rate(attack_speed=44) > rate(ranged_damage=11) > expected


def test_hunter_190433_saturated_bows_price_duplicated_and_negative_offers(tmp_path):
    char = "character_hunter"
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character=char, difficulty=5)
    white = "weapon_crossbow_1"
    bow = gear(10, 50, .5, .3, 1.5, "precise", True)
    bow["scaling_stats"].append([int(effect_id("stat_range")), .1])
    menu.weapon_values = {white:bow, "set_precise":[dict(stat_crit_chance=3*i) for i in range(1, 6)]}
    shop = scene([white]*6)["build"]
    shop.update(character_id=char, hp_cap=10.72)
    raw = Counter(crit_chance=72.5, range=530, max_hp=22, ranged_damage=37, armor=5)
    b = RosterBuild.from_state(char, 17, raw, Counter(item_handcuffs=1, item_tentacle=1), 22, shop)
    def card(name, **effects):
        return dict(id="item_"+name, price=111,
                    effects=[dict(key="stat_"+k, value=v) for k,v in effects.items()])
    tentacle = card("tentacle", crit_chance=3)
    tentacle["effects"].append(dict(key="heal_on_crit_kill", value=20))
    assert menu.rate_trade(b, card("lens", range=-5, ranged_damage=1), 236) == 0
    assert menu.rate_trade(b, card("insanity", crit_chance=6, percent_damage=-3), 236) == 0
    assert menu.rate_trade(b, tentacle, 236) == 0
    b.stats["crit_chance"] = 38.75
    assert menu.rate_trade(b, tentacle, 236) > 0
    b.stats["crit_chance"] = 72.5
    b.items["item_tentacle"] = 0
    assert menu.rate_trade(b, tentacle, 236) > 0


def test_hunter_190433_can_reserve_the_unaffordable_bow_after_coffee(tmp_path):
    white, blue, purple = ["weapon_crossbow_"+str(t) for t in (1, 2, 3)]
    state = scene([white]*6, cash=60)
    char = "character_hunter"
    state["wave"]["number"] = 4
    state["build"]["character_id"] = char
    table = state["ui"]["weapon_values"]
    table["set_precise"] = [dict(stat_crit_chance=3*i) for i in range(1, 6)]
    table["set_medieval"] = [dict(stat_armor=(i+1)//2, stat_dodge=3*(i//2)) for i in range(1, 6)]
    for name, dmg, crit, multiplier in ((white, 10, .3, 1.5), (blue, 12, .35, 1.75), (purple, 15, .4, 2.)):
        bow = gear(dmg, 50, .5, crit, multiplier, "precise", True)
        bow["sets"].append("set_medieval")
        bow["scaling_stats"].append([int(effect_id("stat_range")), .1])
        table[name] = bow
    menu = D5Menu(tmp_path/"missing", tmp_path, new_profile=True, character=char, difficulty=5)
    menu.stats = Counter(armor=3, attack_speed=30, crit_chance=18.75, dodge=6, max_hp=10.05,
                         percent_damage=-2, range=130)
    menu.hp = menu.stats["max_hp"]
    state["build"]["stats"] = {"stat_"+k: v for k, v in menu.stats.items()}
    action = state["ui"]["actions"][0]
    action["choice"].update(id=purple, price=90, locked=False)
    lock = dict(id=BUY.split("/PanelContainer/")[0]+"/TopButtonsContainer/LockButton",
                name="LockButton", role="lock", enabled=True, pressed=False)
    state["ui"]["actions"].append(lock)
    before = deepcopy(state)
    choice = menu.choose_trade(state)
    assert (choice["role"], choice["_target"]) == ("lock", purple)
    assert state == before and menu.pair_order is None
    lock["enabled"] = False
    assert menu.choose_trade(state)["role"] == "next_wave"
    lock["enabled"] = True
    action["choice"]["affordable"] = True  # Sold card, still disabled
    assert menu.choose_trade(state)["role"] == "next_wave"
    action["choice"]["affordable"] = False
    state["counters"]["materials"] = 44
    assert menu.choose_trade(state)["role"] == "next_wave"
    state["counters"]["materials"] = 120
    action["choice"].update(locked=True, affordable=True)
    lock["pressed"] = action["enabled"] = True
    state["wave"]["number"] = 5
    assert menu.choose_trade(state)["role"] == "open_pair"
    assert menu.pair_order.item == purple


def test_harvesting_uses_remaining_shops_and_compounds():
    assert harvest_return(19, 45, 20) == 0
    assert harvest_return(18, 45, 5) == 5
    assert harvest_return(17, 0, 10) == 21
    assert harvest_return(7, 0, 10, crown=True) > harvest_return(7, 0, 10)


def test_replacing_two_fast_guns_with_red_and_white_prices_in_target_switches():
    m1, m3, m4 = [f"weapon_medical_gun_{t}" for t in (1, 3, 4)]
    numbers = {m1:gear(10,35,1,.03,2,"medical",True), m3:gear(20,25,1,.03,2,"medical",True),
               m4:gear(30,17,1,.03,2,"medical",True), "set_medical":[dict(lifesteal=k) for k in range(1,6)]}
    ids = [m3]*4 + [m4]*2
    stats = Counter(ranged_damage=10, percent_damage=10, attack_speed=-60, max_hp=72, crit_chance=7)
    b = RosterBuild.from_state("character_doctor", 14, stats, Counter(), 72, scene(ids)["build"])
    c, = compare_pairs(b, dict(id=m1, price=45), numbers)
    assert .035 < c.after.dps / c.before.dps - 1 < .04
    assert 1 < c.conservative_gain < 2
    assert not c.priority(14)


def test_late_economy_checks_existing_discounts_and_shops_remaining(tmp_path):
    # Doctor spent a further 341 + 659 after the fourth coupon. Assuming
    # proportional prices, the saving is 1000 * 5 / 80 before rounding.
    assert coupon_savings(18, 341, -15, 5, {18:659}) == pytest.approx(62.5)
    assert coupon_savings(19, 341, -15, 5, {18:659}) < 51
    assert coupon_savings(18, 341, -15, 5, {}) is None
    assert last_free_roll_value(2, 0, 2, 562, 0) == 84
    assert last_free_roll_value(2, 1, 9, 900, 0) == 0
    assert last_free_roll_value(2, 0, 2, 0, 0) == 0
    menu = D5Menu(tmp_path/"missing", tmp_path, character="character_doctor", new_profile=True, difficulty=5)
    stats = Counter(max_hp=84, ranged_damage=13, armor=8, lifesteal=11)
    b = RosterBuild.from_state("character_doctor", 18, stats, Counter(item_coupon=3), 84, scene()["build"])
    coupon = dict(id="item_coupon", price=51, effects=[dict(key="items_price", value=-5)])
    menu.shop_wallets[18] = 659
    assert menu.rate_trade(b, coupon, 392) > 0
    b.wave = 19
    assert menu.rate_trade(b, coupon, 392) == 0
    assert menu.rate_trade(b, coupon, 1300) > 0
    menu.builds[19] = dict(paid=2, free=0)
    menu._shop_rerolls = 2
    assert menu.rate_trade(b, dict(id="item_dangerous_bunny", price=84), 646) == 0
    assert menu.rate_trade(b, dict(id="item_dangerous_bunny", price=21), 646) > 0
    assert menu.rate_trade(b, dict(id="item_recycling_machine", price=17), 250) == 0
    assert menu.rate_trade(b, dict(id="item_tardigrade", price=56), 250) > 0


def test_knapsack_compares_alternative_purchases():
    rows = [(value, dict(choice=dict(id=name,price=price)), None) for value, name, price in [
        (12, P4, 80), (9, "item_vest", 40), (8, "item_coffee", 41)]]
    assert best_bundle(rows, 90) == tuple(rows[1:])
    assert best_bundle(rows, 80) == (rows[0],)


@pytest.mark.parametrize("panel_persists", [False, True])
def test_exact_native_button_sequence_and_audit(tmp_path, monkeypatch, panel_persists):
    from v4 import d5_menu
    clock = iter(i * .25 for i in range(100))
    monkeypatch.setattr(d5_menu, "time", SimpleNamespace(monotonic=lambda:next(clock)))
    sent = []
    promoted = [scene(MERGED, dialog=P2)] if panel_persists else []
    views = iter([scene(dialog=P1), *promoted, scene(MERGED), scene(MERGED+[P4],cash=192), dict(phase="combat")])
    server = SimpleNamespace(send=lambda msg, **kw:sent.append(msg["target"]), wait_for_state=lambda **kw:next(views))
    menu = D5Menu(tmp_path/"missing", tmp_path, character="character_glutton", new_profile=True, difficulty=5)
    menu.advance(server, scene(), 0, 10)
    close = [DIALOG+"CancelButton"] if panel_persists else []
    assert sent == [CELLS+"@InventoryElement@0", DIALOG+"CombineButton", *close, BUY, ROOT+"GoButton"]
    for row in map(json.loads,(tmp_path/"shop.jsonl").read_text().splitlines()):
        assert row["selected_index"] >= 0
        action = row["actions"][row["selected_index"]]
        assert action["id"] == row["selected_id"] and action["enabled"]

