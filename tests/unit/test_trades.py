from copy import deepcopy

import numpy as np
import pytest

from brotato_ai.control.trajectory import Orbit, avoid_contact, recovery_lap
from brotato_ai.control.trades import (
    blast_estimate, hit_price, material_run, pack_limit, paid_contact, recovery_rate, stack_seconds, trade_limit,
)
from brotato_ai.domain.decisions import HazardRisk


def arena(character="masochist", hp=60):
    gear = ([dict(id="weapon_sharp_tooth" if character == "lich" else "weapon_scissors",
                  range=150, damage=3, cooldown_seconds=.1)]*6 if character != "bull" else [])
    return dict(phase="combat", wave=dict(number=8, time_left=44),
                combat=dict(character_id="character_"+character, weapon_range=150, weapons=gear,
                            hud_stats=dict(hp_regeneration=32, armor=10, lifesteal=14,
                                           percent_damage=-93), move_speed=450),
                player=dict(health=hp, max_health=60, position=dict(x=800, y=640), radius=21),
                enemies=[dict(id="helmet_alien", radius=21, contact_damage=9,
                              position=dict(x=922, y=640), velocity=dict(x=-170, y=0))])


def test_contact_economics_cover_regen_and_worst_case_armor_rounding():
    for value, rate in ((-2, 0), (0, 0), (1, .2), (10, 1.), (55, 5.)):
        assert recovery_rate({"hp_regeneration": value}) == pytest.approx(rate)
    assert hit_price({"contact_damage": 18}, 15) == 9
    assert hit_price({"contact_damage": 9}, 10) == 6
    assert hit_price({"contact_damage": 11}, -15) == 17
    assert hit_price({}, 20) == 0


@pytest.mark.usefixtures("reference_risk")
def test_stack_value_scales_with_remaining_time_and_current_output():
    assert stack_seconds(-75, 30.54) == pytest.approx(5.)
    assert stack_seconds(-70, 30.54, hits=3) == pytest.approx(10.)
    assert stack_seconds(5, 44.54) == pytest.approx(2.)
    assert stack_seconds(-100, .1) == 0
    s = arena()
    stats = s["combat"]["hud_stats"]
    stats.update(percent_damage=5, hp_regeneration=35)
    assert trade_limit(s, s["enemies"]) >= 6
    assert paid_contact(s, [HazardRisk()]*9, (), None, None, 0)[1] == "stack"
    s["player"]["health"] -= 1
    assert trade_limit(s, s["enemies"]) == 0
    s["player"]["health"] += 1
    stats.update(percent_damage=80)
    assert trade_limit(s, s["enemies"]) < 6
    stats.update(percent_damage=5)
    s["wave"]["time_left"] = 9
    assert paid_contact(s, [HazardRisk()]*9, (), None, None, 0) is None


@pytest.mark.usefixtures("reference_risk")
def test_masochist_extends_repayment_only_while_full_and_with_time_to_use_stack():
    s = arena()
    s["wave"].update(number=13, time_left=49.)
    s["player"].update(health=58, max_health=58)
    s["combat"]["hud_stats"].update(armor=13, hp_regeneration=23, percent_damage=-64)
    s["enemies"][0]["contact_damage"] = 18
    assert 10 <= trade_limit(s, s["enemies"]) <= .20*58
    s["player"]["health"] = 57
    assert trade_limit(s, s["enemies"]) < 10
    s["player"]["health"] = 58
    s["wave"]["time_left"] = 36.
    assert trade_limit(s, s["enemies"]) < 10


def test_axe_still_needs_recovery_before_a_damage_stack():
    s = arena()
    s["combat"]["weapons"] = [dict(id="weapon_ghost_axe", damage=1, range=175, ready=True)]
    s["wave"]["number"] = 1
    s["player"].update(health=20, max_health=20)
    s["combat"]["hud_stats"].update(percent_damage=-100, armor=8, hp_regeneration=20)
    s["enemies"][0].update(id="baby_alien", contact_damage=1)
    assert trade_limit(s, s["enemies"]) >= 1
    s["combat"]["hud_stats"]["hp_regeneration"] = 0
    assert trade_limit(s, s["enemies"]) == 0


@pytest.mark.usefixtures("reference_risk")
def test_masochist_reprices_the_next_stack_as_time_runs_out():
    s = arena()
    s["wave"].update(number=16, time_left=49.)
    s["player"].update(health=47, max_health=47)
    s["combat"]["hud_stats"].update(armor=11, hp_regeneration=37, percent_damage=-26)
    s["enemies"][0]["contact_damage"] = 14
    assert hit_price(s["enemies"][0], 11) == 9
    assert 9 <= trade_limit(s, s["enemies"]) <= 12
    s["player"]["health"] = 46
    assert trade_limit(s, s["enemies"]) < 9
    s["player"]["health"] = 47
    s["wave"]["time_left"] = 29.
    assert trade_limit(s, s["enemies"]) < 9
    s["wave"]["time_left"] = 6.
    assert trade_limit(s, s["enemies"]) < 2


def test_scissors_turn_out_of_a_lethal_closing_pack_even_at_full_hp():
    s = arena()
    s["wave"].update(number=16, time_left=8.)
    s["player"].update(health=47, max_health=47)
    s["combat"]["hud_stats"].update(armor=11, hp_regeneration=37, percent_damage=-11)
    s["enemies"] = [dict(s["enemies"][0], contact_damage=28,
                         position=dict(x=930+i, y=640)) for i in range(30)]
    assert recovery_lap(s)
    assert trade_limit(s, s["enemies"]) == 0
    s["wave"]["time_left"] = 15
    assert not recovery_lap(s)
    s["wave"]["time_left"] = 8
    for e in s["enemies"][2:]:
        e["position"]["x"] += 900
    assert not recovery_lap(s)
    for e in s["enemies"]:
        e.update(contact_damage=8, position=dict(x=950, y=720))
    assert not recovery_lap(s)


@pytest.mark.usefixtures("reference_risk")
def test_short_on_damage_masochist_can_pay_one_helmet_hit_then_recover():
    s = arena()
    s["player"].update(max_health=44, health=44)
    s["wave"]["number"] = 13
    s["combat"]["hud_stats"].update(percent_damage=-74, hp_regeneration=35)
    s["enemies"][0]["contact_damage"] = 18
    assert trade_limit(s, s["enemies"]) == 11
    s["player"].update(max_health=41, health=41)
    assert trade_limit(s, s["enemies"]) == 11
    s["player"]["max_health"] = 44
    s["player"]["health"] = 33
    assert trade_limit(s, s["enemies"]) == 0
    s["player"]["health"] = 44
    s["enemies"][0]["contact_damage"] = 30
    assert paid_contact(s, [HazardRisk()]*9, (), None, None, 0) is None


@pytest.mark.parametrize("character,reason", [("masochist", "stack"), ("bull", "detonate"), ("lich", "heal_trade")])
@pytest.mark.usefixtures("reference_risk")
def test_power_requires_a_contact_and_a_second_exit(character, reason):
    s = arena(character)
    # This walking charger is to our left. Its presence used to prevent a
    # trade with the helmet approaching from the right.
    s["enemies"].append(dict(id="charger", is_charging=True, contact_damage=16,
                             position=dict(x=480,y=640), velocity=dict(x=-160,y=0)))
    before = deepcopy(s)
    orbit = Orbit()
    assert avoid_contact(s, [HazardRisk()]*9, 3, orbit=orbit) == 4
    assert orbit.tactic == reason and before == s
    safe = [HazardRisk()]*9
    assert paid_contact(s, safe, {4,6,8}, None, None, 0) is None
    assert paid_contact(s, [HazardRisk(projectile=.1)]*9, (), None, None, 0) is None
    s["enemies"][1]["position"]["x"] = 915
    s["enemies"][1]["velocity"]["x"] = -290
    assert paid_contact(s, safe, (), None, None, 0) is None


@pytest.mark.parametrize("character", ["masochist", "bull", "lich"])
@pytest.mark.parametrize("cause", ["hp", "expensive", "elite", "regen", "blood", "warning",
                                    "no_escape", "late", "dash", "unknown"])
@pytest.mark.usefixtures("reference_risk")
def test_never_finance_a_trade_with_dodge_or_future_kills(character, cause):
    s = arena(character)
    s["combat"]["hud_stats"]["dodge"] = 60
    if cause == "hp": s["player"]["health"] = 30
    if cause == "expensive": s["enemies"][0]["contact_damage"] = 25
    if cause == "elite": s["enemies"][0]["is_elite"] = True
    if cause == "regen": s["combat"]["hud_stats"]["hp_regeneration"] = 0
    if cause == "blood": s["combat"]["tactic_items"] = dict(item_blood_donation=1)
    if cause == "warning": s["attack_indicators"] = [dict(radius=90)]
    if cause == "no_escape":
        s["enemies"].append(dict(id="bruiser", contact_damage=55, position=dict(x=900,y=720)))
    if cause == "late": s["wave"]["number"] = 20
    if cause == "dash": s["enemies"][0]["is_charging"] = True
    if cause == "unknown": del s["enemies"][0]["contact_damage"]
    assert paid_contact(s, [HazardRisk()]*9, (), None, None, 0) is None


@pytest.mark.parametrize("name", ["golem", "soldier", "pacifist", "artificer", "vampire"])
def test_missing_contact_benefit_has_no_trade_budget(name):
    s = arena(name)
    assert trade_limit(s, s["enemies"]) == 0.


@pytest.mark.parametrize("cause", ["none", "wounded", "critical", "late", "tough", "projectile", "no_exit"])
@pytest.mark.usefixtures("reference_risk")
def test_bull_can_check_a_second_approach_with_one_route_solve(monkeypatch, cause):
    s = arena("bull", 59 if cause == "wounded" else 20 if cause == "critical" else 60)
    s["combat"]["hud_stats"].update(percent_damage=0)
    s["enemies"][0].update(health=21)
    s["enemies"].append(dict(id="spitter", contact_damage=7, radius=21,
                             health=26 if cause == "tough" else 21, position=dict(x=600, y=640)))
    if cause == "late":
        s["wave"]["number"] = 11
    calls = []
    def check_routes(others, *args, **kwargs):
        calls.append([e["id"] for e in others["enemies"]])
        return np.full((9, 9), 1. if cause == "no_exit" else 0.)
    monkeypatch.setattr("brotato_ai.control.trajectory.route_matrix", check_routes)
    risks = [HazardRisk(projectile=.1 if cause == "projectile" else 0)] * 9
    result = paid_contact(s, risks, {4, 6, 8}, None, None, 0)
    # Support targets remain valuable after wave 10 and after a small hit.
    reachable = cause in ("none", "wounded", "late")
    assert result == ((3, "support_blast") if reachable else None)
    assert calls == ([["helmet_alien"]] if reachable or cause == "no_exit" else [])


@pytest.mark.parametrize("cause", ["none", "too_late", "unpaid", "wounded", "elite", "later_wave",
                                   "strong", "unknown", "distant", "projectile", "warning", "charge"])
def test_bull_final_pass_needs_a_paid_one_shot_with_time_to_spare(cause):
    s = arena("bull")
    s["player"].update(health=31 if cause == "wounded" else 32, max_health=32)
    s["combat"]["hud_stats"].update(percent_damage=0, hp_regeneration=26)
    s["wave"].update(number=11 if cause == "later_wave" else 2,
                     time_left=1.15 if cause == "too_late" else 1.5)
    e = s["enemies"][0]
    e.update(id="chaser", contact_damage=4 if cause == "unpaid" else 2,
             position=dict(x=1100 if cause == "distant" else 950, y=640),
             velocity=dict(x=0, y=0), health={"strong": 26, "unknown": None}.get(cause, 3),
             is_charging=cause == "charge")
    if cause == "elite":
        s["enemies"].append(dict(e, is_elite=True))
    if cause == "projectile":
        s["projectiles"] = [dict(hostile=True)]
    if cause == "warning":
        s["attack_indicators"] = [{}]
    result = paid_contact(s, [HazardRisk()]*9, (), None, None, 0)
    assert result == ((4, "detonate") if cause == "none" else None)


@pytest.mark.usefixtures("reference_risk")
def test_bull_can_price_a_spitter_without_ignoring_a_projectile():
    s = arena("bull")
    s["combat"]["hud_stats"].update(percent_damage=0)
    s["enemies"][0].update(id="spitter", health=21, contact_damage=7)
    assert paid_contact(s, [HazardRisk()]*9, (), None, None, 0) == (4, "support_blast")
    assert paid_contact(s, [HazardRisk(projectile=.1)]*9, (), None, None, 0) is None
    s["enemies"][0]["health"] = 31
    assert paid_contact(s, [HazardRisk()]*9, (), None, None, 0) is None


@pytest.mark.parametrize("cause", ["none", "health", "too_strong", "warning", "projectile",
                                   "close", "charging", "attacking", "no_reserve", "ordinary",
                                   "near_charge", "near_attack", "clear_projectile"])
@pytest.mark.usefixtures("reference_risk")
def test_bull_prices_targets_and_checks_the_escape_route_near_elites(cause):
    s = arena("bull")
    s["wave"].update(number=17)
    s["player"].update(health=74, max_health=74)
    s["combat"]["hud_stats"].update(armor=15, hp_regeneration=57, melee_damage=17,
                                    percent_damage=23, explosion_damage=45)
    s["enemies"][0].update(id="buffer", health=95, contact_damage=15)
    boss = dict(id="mom", is_elite=True, contact_damage=35, radius=56,
                position=dict(x=200, y=640), velocity=dict(x=250, y=0))
    s["enemies"].append(boss)
    if cause == "health": s["player"]["health"] -= 1
    if cause == "too_strong": s["enemies"][0]["health"] = 137
    if cause == "warning": s["attack_indicators"] = [dict(radius=80)]
    if cause in ("projectile", "clear_projectile"):
        s["projectiles"] = [dict(hostile=True, position=dict(x=100, y=20), velocity=dict(x=-100, y=0))]
    if cause in ("close", "near_charge", "near_attack"): boss["position"]["x"] = 500
    if cause in ("charging", "near_charge"): boss["is_charging"] = True
    if cause in ("attacking", "near_attack"): boss["is_attacking"] = True
    if cause == "no_reserve": boss["contact_damage"] = 48
    if cause == "ordinary": s["enemies"][0]["id"] = "helmet_alien"
    # A distant projectile cannot veto the whole map. A threatened lane must.
    risks = [HazardRisk(projectile=.2 if cause == "projectile" else 0.)]*9
    result = paid_contact(s, risks, (), None, None, 0)
    if cause == "ordinary":
        assert result == (4, "elite_blast")
    elif cause in ("none", "clear_projectile", "charging", "attacking"):
        assert result == (4, "support_blast")
    else:
        assert result is None


@pytest.mark.usefixtures("reference_risk")
def test_lich_reclaims_one_small_hit_and_stops_when_healing_is_already_active():
    s = arena("lich")
    s["combat"]["hud_stats"].update(hp_regeneration=10, armor=0)
    s["enemies"][0].update(id="baby_alien", contact_damage=8)
    def consider():
        return paid_contact(s, [HazardRisk()]*9, (), None, None, 0)
    assert trade_limit(s, s["enemies"]) == pytest.approx(9.6)
    assert consider() == (4, "heal_trade")
    s["player"]["health"] = 59
    assert consider() is None
    s["player"]["health"] = 60
    s["wave"]["time_left"] = 9
    assert consider() is None
    s["wave"]["time_left"] = 25
    s["enemies"][0]["contact_damage"] = 10
    assert consider() is None


def test_bull_clears_a_group_with_one_blast_and_skips_enemies_with_too_much_health():
    s = arena("bull")
    stats = s["combat"]["hud_stats"]
    stats.update(percent_damage=0)
    assert blast_estimate(stats) == 30
    assert blast_estimate(dict(stats, melee_damage=2, elemental_damage=1,
                               ranged_damage=3, percent_damage=25)) == 60
    assert blast_estimate(dict(stats, melee_damage=12, elemental_damage=4, ranged_damage=-4,
                               percent_damage=7, explosion_damage=30)) == pytest.approx(90.42)
    s["enemies"] = [dict(id="chaser", health=7, contact_damage=2,
                         position=dict(x=900, y=y), velocity=dict(x=-260,y=0))
                    for y in range(620, 661, 10)]
    safe = [HazardRisk()]*9
    result = paid_contact(s, safe, (), None, None, 0)
    assert result and result[1] == "pack_blast"
    for e in s["enemies"]:
        e["health"] = 300
    assert paid_contact(s, safe, (), None, None, 0) is None
    for e in s["enemies"]:
        e.update(health=7, is_attacking=True)
    assert paid_contact(s, safe, (), None, None, 0) is None


@pytest.mark.parametrize("char,reason", [("bull", "pack_blast"), ("masochist", "pack_stack")])
@pytest.mark.usefixtures("reference_risk")
def test_pack_allows_a_second_blast_or_swing_only_when_able_to_pay_for_three_hits(char, reason):
    s = arena(char)
    s["combat"]["hud_stats"].update(percent_damage=0 if char == "bull" else -80)
    s["enemies"] = [dict(id="chaser", health=46, contact_damage=6,
                         position=dict(x=900, y=y), velocity=dict(x=-260, y=0))
                    for y in range(620, 661, 10)]
    safe = [HazardRisk()]*9
    assert pack_limit(s, s["enemies"], 10.) >= 4.
    result = paid_contact(s, safe, (), None, None, 0)
    assert result and result[1] == reason
    s["player"]["health"] = 49
    assert pack_limit(s, s["enemies"], 10.) < 4.
    assert paid_contact(s, safe, (), None, None, 0) is None
    s["player"]["health"] = 60
    s["enemies"][2].update(is_charging=True, id="charger")
    assert paid_contact(s, safe, (), None, None, 0) is None


@pytest.mark.usefixtures("reference_risk")
def test_low_damage_scissors_can_afford_a_pack_only_with_time_and_full_hp():
    s = arena()
    s["combat"]["hud_stats"].update(hp_regeneration=25, armor=11, percent_damage=-70)
    s["player"].update(health=43, max_health=43)
    s["enemies"][0].update(id="chaser", contact_damage=8)
    def limit():
        return pack_limit(s, s["enemies"], trade_limit(s, s["enemies"]))
    assert 5 <= limit() < 6
    s["player"]["health"] = 42
    assert limit() < 5
    s["player"]["health"] = 43
    s["wave"]["time_left"] = 12
    assert limit() < 5
    s["wave"]["time_left"] = 44
    s["combat"]["hud_stats"]["percent_damage"] = -40
    assert limit() < 5
    s["combat"]["hud_stats"]["percent_damage"] = -80
    s["wave"]["number"] = 11
    assert limit() == 0.


@pytest.mark.usefixtures("reference_risk")
def test_pair_of_four_point_hits_requires_scissors_recovery_and_two_hit_buffer():
    s = arena()
    s["player"].update(health=26, max_health=26)
    s["combat"]["hud_stats"].update(hp_regeneration=30)
    s["wave"]["number"] = 6
    s["enemies"] = [dict(id="baby_alien", health=16, contact_damage=6,
                         position=dict(x=908, y=y), velocity=dict(x=-240, y=0))
                    for y in (630,650)]
    safe = [HazardRisk()]*9
    result = paid_contact(s, safe, (), None, None, 0)
    assert result and result[1] == "double_stack"
    # The same tactic would consume the reserve at 21 HP, and the
    # other body still blocks the ordinary single-contact route.
    s["player"]["health"] = 21
    assert paid_contact(s, safe, (), None, None, 0) is None
    s["player"]["health"] = 26
    s["combat"]["hud_stats"]["percent_damage"] = -10
    assert paid_contact(s, safe, (), None, None, 0) is None
    s["combat"]["hud_stats"].update(hp_regeneration=13, percent_damage=-95)
    assert paid_contact(s, safe, (), None, None, 0) is None
    s["combat"]["hud_stats"].update(hp_regeneration=30)
    s["enemies"][1].update(id="pursuer")
    assert paid_contact(s, safe, (), None, None, 0) is None


def pile(name="generalist"):
    s = arena(name)
    s["pickups"] = [dict(category="material", material_value=2, position=dict(x=932,y=y))
                    for y in (633,640,647)]
    s["enemies"] = [dict(id="helmet_alien", position=dict(x=1008, y=640), radius=21)]
    return s


def test_income_can_pay_a_small_route_cost_but_never_give_up_a_volley():
    s = pile()
    costs = np.zeros(9)
    costs[[4,6,8]] = .28
    safe = [HazardRisk()]*9
    assert material_run(s, safe, 1, costs, None, None, 0., ()) == (4, "farm_strike")
    # Same route costs more than Golem can pay because it cannot heal.
    assert material_run(pile("golem"), safe, 1, costs, None, None, 0., ()) is None
    costs.fill(0)
    assert material_run(pile("golem"), safe, 1, costs, None, None, 0., ()) == (4, "farm_strike")
    s["enemies"][0]["position"] = dict(x=796, y=429)
    assert material_run(s, safe, 1, costs, None, None, 0., ()) is None
    # When the guns can't fire, earnings become a good use of downtime.
    for w in s["combat"]["weapons"]:
        w["is_reloading"] = True
    assert material_run(s, safe, 1, costs, None, None, 0., ()) == (4, "farm")


@pytest.mark.parametrize("hazard", ["projectile", "warning", "charge", "health", "boss", "exit", "wave"])
def test_income_never_cancels_escape(hazard):
    s = pile()
    risks = [HazardRisk()]*9
    routes = np.zeros((9,9))
    blocked = set()
    if hazard == "projectile":
        risks = [HazardRisk(projectile_path=.18)]*9
    if hazard == "warning": s["attack_indicators"] = [dict(radius=50)]
    if hazard == "charge": blocked.update({4,6,8})
    if hazard == "health": s["player"]["health"] = 30
    if hazard == "boss": s["enemies"][0]["is_elite"] = True
    if hazard == "exit": routes[:, 2:] = 5.
    if hazard == "wave": s["wave"]["number"] = 20
    assert material_run(s, risks, 1, np.zeros(9), routes, None, 0., blocked) is None


@pytest.mark.parametrize("character", ["bull", "lich", "masochist"])
def test_live_risk_keeps_vetoes_and_cannot_spend_last_hp(character):
    from brotato_ai.control import trades

    assert trades.RISK_APPETITE == 3.
    s = arena(character)
    risk = [HazardRisk()] * 9
    assert 0 < trade_limit(s, s["enemies"]) < s["player"]["health"]
    assert paid_contact(s, risk, (), None, None, 0) is not None
    assert paid_contact(s, [HazardRisk(projectile=1.)]*9, (), None, None, 0) is None
    s["attack_indicators"] = [dict(radius=100)]
    assert trade_limit(s, s["enemies"]) == 0
    s["attack_indicators"] = []
    s["player"]["health"] = 1
    assert trade_limit(s, s["enemies"]) == 0


def test_live_multiplier_prices_bull_against_a_distant_elite():
    s = arena("bull")
    s["combat"]["hud_stats"].update(armor=15, hp_regeneration=200, percent_damage=0)
    s["enemies"].append(dict(is_elite=True, radius=50, position=dict(x=150, y=640), contact_damage=8))
    assert trade_limit(s, s["enemies"]) == pytest.approx(.15 * 60 * 3)
    s["enemies"][-1]["position"]["x"] = 730
    assert trade_limit(s, s["enemies"]) == 0
