"""Regression cases from two observed hits and controller safety invariants."""
from dataclasses import replace

import numpy as np
import pytest

from brotato_ai.control import CrowdRecoveryGuard, FinalActionArbiter, UnifiedHazardScorer
from brotato_ai.control.trajectory import (
    BulletMotion, Orbit, avoid_contact, corner_pressure, firing_lane, input_lead, maintain_range,
    melee_loadout, objects, pillar_charge, rhino_threat, route_costs, route_matrix, safe_stop,
)
from brotato_ai.domain.decisions import HazardRisk, SafetyDecision


def actor(x, y, vx, vy, **attrs):
    return dict(position=dict(x=x, y=y), velocity=dict(x=vx, y=vy), **attrs)


def scene():
    return dict(phase="combat", wave=dict(number=4), arena=dict(width=2048, height=1536),
                player=actor(1806, 1343, 0, 0, health=20, max_health=20, radius=21),
                combat=dict(move_speed=513),
                enemies=[], projectiles=[actor(1755, 1257, 505, 324, radius=17, hostile=True)])


def test_do_not_wait_for_shot_in_corner():
    s = scene()
    costs = route_costs(s)
    a = avoid_contact(s, UnifiedHazardScorer().all_risks(s), 0, 0)
    assert costs[0] > 4
    assert a != 0 and costs[a] < .6


def test_streamer_turns_early_instead_of_banking_in_rhino_path():
    # Wave 12 before the first dash, the prior observation chose to stop.
    rhino = actor(378, 1238, 0, 0, id="rhino", is_charging=True, is_elite=True, radius=40)
    s = scene()
    s.update(wave=dict(number=12, time_left=44.7),
             player=actor(526, 1384, 0, 0, radius=21, health=32, max_health=32),
             combat=dict(character_id="character_streamer", move_speed=328),
             enemies=[rhino], projectiles=[])
    risks = [HazardRisk()] * 9
    orbit = Orbit()
    assert not safe_stop(s, risks, None)
    assert avoid_contact(s, risks, 6, 0, orbit) == 6
    assert orbit.tactic == "rhino_step"
    assert avoid_contact(s, risks, 1, 0, orbit, blocked={6}) != 6
    # Once underway let the ordinary swept path checks handle the dash.
    rhino["velocity"] = dict(x=792, y=834)
    assert not safe_stop(s, risks, None)
    avoid_contact(s, risks, 6, 0, orbit)
    assert orbit.tactic not in {"rhino_step", "bank"}
    rhino["position"]["x"] = 1500
    assert safe_stop(s, risks, None)


def test_rhino_turn_horizon_depends_on_lateral_speed_and_character():
    rhino = actor(1450, 1343, 0, 0, id="rhino", is_charging=True, is_elite=True, radius=40)
    s = scene()
    s.update(combat=dict(character_id="character_streamer", move_speed=328), enemies=[rhino])
    assert rhino_threat(s)
    s["combat"]["move_speed"] = 550
    assert rhino_threat(s) is None
    s["combat"].update(character_id="character_soldier", move_speed=328)
    assert rhino_threat(s) is None
    s["combat"].update(character_id="character_streamer")
    rhino["is_charging"] = False
    assert rhino_threat(s) is None


def test_bruiser_stops_at_bottom_but_a_projectile_can_leave():
    # The bruiser kept its horizontal velocity when the dash met the
    # bottom wall. Running down-right crossed its path on Nightmare 16.
    state = scene()
    charging = actor(203, 1480, 108, 1090, radius=27, id="bruiser", is_charging=True)
    state.update(player=actor(148, 1423, 397, 397, radius=21), combat=dict(move_speed=562),
                 enemies=[charging], projectiles=[])
    danger = route_matrix(state, previous=2, interval_ms=84)
    assert danger[8].min() > 12
    assert danger[3].min() < 1
    state.update(enemies=[], projectiles=[dict(charging, id="enemy_projectile")])
    assert route_matrix(state, previous=2, interval_ms=84)[8].min() < 1


def test_wall_motion_stops_one_axis_and_preserves_outliers():
    from brotato_ai.control.trajectory import wall_times
    bounded = np.array([True, True, True, True, False])
    inset = np.full(5, 20.)
    pos = np.array([9., 100., 40., 2008., 40.])
    times = wall_times(pos, np.array([-210., 0., -400., 200., -400.]), 2048, inset, bounded, .03)
    assert np.allclose(times, [0., np.inf, .05, .1, np.inf])
    assert wall_times(pos, np.zeros(5), 2048, inset, bounded, .03) is None


def test_bull_needs_a_safe_explosion_target_and_health_buffer():
    from brotato_ai.control.trajectory import bull_contact

    s = scene()
    s["combat"]["character_id"] = "character_bull"
    s["projectiles"] = []
    s["enemies"] = [actor(1550, 1343, 0, 0, id="baby_alien")]
    safe = [HazardRisk()] * 9
    assert bull_contact(s, safe) == 3
    assert bull_contact(s, [HazardRisk(indicator=1.)] * 9) is None
    assert bull_contact(s, [HazardRisk(projectile_path=1.)] * 9) is None
    s["player"]["health"] = 7
    assert bull_contact(s, safe) is None
    s["player"]["health"] = 20
    s["enemies"].append(actor(1570, 1343, 0, 0, is_boss=True))
    assert bull_contact(s, safe) is None
    s["enemies"].pop()
    s["combat"]["character_id"] = "character_beast_master"
    assert bull_contact(s, safe) is None


def test_masochist_only_approaches_weak_early_targets_when_health_and_damage_allow():
    from brotato_ai.control.trajectory import masochist_contact

    s = scene()
    s["combat"].update(character_id="character_masochist", hud_stats={"percent_damage": -100})
    s["wave"]["time_left"] = 20.
    s["projectiles"] = []
    s["enemies"] = [actor(1550, 1343, 0, 0, id="baby_alien")]
    safe = [HazardRisk()] * 9
    assert avoid_contact(s, safe, 6) == 3
    for risk in (HazardRisk(indicator=1.), HazardRisk(projectile_path=.01), HazardRisk(boundary=.5)):
        assert masochist_contact(s, [risk] * 9) is None
    for danger in (dict(id="pursuer"), dict(id="chaser", is_charging=True), dict(is_boss=True)):
        s["enemies"].append(actor(1750, 1400, 0, 0, **danger))
        assert masochist_contact(s, safe) is None
        s["enemies"].pop()
    s["player"]["health"] = 16
    assert masochist_contact(s, safe) is None
    s["player"]["health"] = 20
    s["wave"]["number"] = 9
    assert masochist_contact(s, safe) is None
    s["wave"]["number"] = 3
    s["combat"]["hud_stats"]["percent_damage"] = -30
    assert masochist_contact(s, safe) is None
    s["combat"]["hud_stats"] = {}
    assert masochist_contact(s, safe) is None


def test_direction_in_flight_takes_precedence_over_stale_reported_velocity():
    s = scene()
    s["player"]["velocity"] = dict(x=-513, y=0)
    assert input_lead(s, None) == (.016, -513, 0)
    assert input_lead(s, 4) == (.026, 513, 0)
    assert input_lead(s, 0) == (.026, 0, 0)
    s.update(projectiles=[actor(1890, 1343, -100, 0, radius=12, hostile=True)])
    assert route_matrix(s, previous=4)[0, 0] > route_matrix(s, previous=3)[0, 0]


def test_slow_observations_allow_extra_travel_before_the_next_turn():
    s = scene()
    assert input_lead(s, 4, 43) == (.026, 513, 0)
    assert input_lead(s, 4, 51) == (.026, 513, 0)
    assert input_lead(s, 4, 66)[0] == pytest.approx(.035)
    assert input_lead(s, 4, 110) == (.046, 513, 0)
    assert input_lead(s, 4, 300)[0] == .026
    assert input_lead(s, None, 83)[0] == .016
    s.update(projectiles=[actor(1890, 1343, -100, 0, radius=12, hostile=True)])
    normal = route_matrix(s, previous=4)
    delayed = route_matrix(s, previous=4, interval_ms=83)
    assert delayed[0, 0] > normal[0, 0]
    assert np.array_equal(normal, route_matrix(s, previous=4, interval_ms=42))


def test_egg_route_breaks_off_in_range_or_when_blocked():
    from brotato_ai.control.trajectory import approach_egg
    s = scene()
    s.update(player=actor(850, 680, 0, 0, health=36, max_health=40), projectiles=[],
             enemies=[actor(1420, 680, 0, 0, id="slasher_egg")], wave=dict(number=7))
    s["combat"].update(weapon_range=330, character_id="character_ranger", ranged_count=6)
    safe = [HazardRisk()]*9
    assert avoid_contact(s, safe, 3, 3, Orbit()) == 4
    assert approach_egg(s, safe, np.ones(9)) is None
    assert approach_egg(s, [HazardRisk(projectile_path=.3)]*9, None) is None
    s["player"]["health"] = 12
    assert approach_egg(s, safe, None) is None
    s["player"]["health"] = 38
    s["combat"]["character_id"] = "character_pacifist"
    assert approach_egg(s, safe, None) is None
    s["combat"]["character_id"] = "character_ranger"
    s["enemies"][0]["position"]["x"] = 1000
    assert approach_egg(s, safe, None) is None


def test_safe_healing_approach_preserves_escapes_and_full_health_fruit():
    from brotato_ai.control.trajectory import approach_fruit
    s = scene()
    fruit = dict(id="consumable_fruit", category="healing", position=dict(x=1050, y=700))
    s.update(player=actor(850, 700, 0, 0, health=21, max_health=40), projectiles=[], pickups=[fruit])
    safe = [HazardRisk()]*9
    assert avoid_contact(s, safe, 3, 3, Orbit()) == 4
    assert approach_fruit(s, safe, np.ones(9)) is None
    assert approach_fruit(s, [HazardRisk(projectile_path=.4)]*9, None) is None
    s["combat"]["character_id"] = "character_golem"
    assert approach_fruit(s, safe, None) is None
    s["combat"]["character_id"] = "character_mage"
    s["player"]["health"] = 40
    assert approach_fruit(s, safe, None) is None
    for c in ("character_glutton", "character_farmer"):
        s["combat"]["character_id"] = c
        assert approach_fruit(s, safe, None) == 4
    fruit["id"] = "consumable_poisoned_fruit"
    assert approach_fruit(s, safe, None) is None
    fruit["id"] = "consumable_fruit"
    s["enemies"].append(actor(1360, 1200, 0, 0, is_elite=True))
    assert approach_fruit(s, safe, None) is None


def test_crowd_leaves_room_even_midway_along_a_wall():
    s = scene()
    s.update(player=actor(118, 768, 0, 0, health=30, max_health=40),
             projectiles=[], enemies=[actor(140, 1000, 0, 0)])
    sparse = route_matrix(s)
    s["enemies"] += [actor(1400+i*10, 740, 0, 0) for i in range(14)]
    extra = route_matrix(s) - sparse
    # Outward, tangent, then inward. Even a planned inward second step
    # should not mask the lost space after an outward first step.
    assert extra[3, 4] > extra[1, 4] > extra[4, 4]
    assert np.max(extra) < 1.5


def test_crowd_anticipates_corner_before_being_pinned():
    # Two observed approaches before contact on waves 5 and 7.
    lower = corner_pressure(256, 1096, 2048, 1536, 450)
    assert lower[7] > lower[1] + 1
    upper = corner_pressure(528, 191, 2048, 1536, 477)
    assert upper[3] > upper[4] + .85
    assert np.allclose(corner_pressure(1024, 300, 2048, 1536, 500), 0)
    assert np.allclose(corner_pressure(2048-256, 1096, 2048, 1536, 450)[8], lower[7])


def pacifist_corner():
    return dict(session="first", wave=dict(number=9), published_at_ms=1000,
                player=actor(38, 1510, 0, 0, health=33, max_health=33, radius=21),
                arena=dict(width=2048, height=1536),
                combat=dict(character_id="character_pacifist", move_speed=589),
                enemies=[actor(x, y, 210, 110, id="chaser", radius=16)
                         for x, y in [(23, 1476), (15, 1431), (91, 1464), (68, 1524), (102, 1510)]])


def test_pacifist_exits_pinned_corner_briefly_after_hit():
    s, orbit = pacifist_corner(), Orbit()
    risks = {a: HazardRisk() for a in range(9)}
    costs = np.full(9, 90.)
    assert orbit.wall_exit(s, risks, costs) is None
    s["published_at_ms"] += 57
    assert orbit.wall_exit(s, risks, costs) is None
    s["published_at_ms"] += 67
    s["player"]["health"] -= 10
    assert orbit.wall_exit(s, risks, costs) == 6
    for advance in (60, 75, 60):
        s["published_at_ms"] += advance
        assert orbit.wall_exit(s, risks, costs) == 6
    s["published_at_ms"] += 65
    assert orbit.wall_exit(s, risks, costs) is None


@pytest.mark.parametrize("change", ["wave", "gap", "open", "boss", "bullet", "warning",
                                    "actor", "sparse", "space", "small_hit", "session"])
def test_pacifist_only_commits_to_a_real_corner_escape(change):
    s, orbit = pacifist_corner(), Orbit()
    risks = {a: HazardRisk() for a in range(9)}
    costs = np.full(9, 90.)
    assert orbit.wall_exit(s, risks, costs) is None
    s["published_at_ms"] += 50
    s["player"]["health"] -= 10
    if change == "wave": s["wave"]["number"] += 1
    if change == "gap": s["published_at_ms"] += 210
    if change == "open": costs[4] = .2
    if change == "boss": s["enemies"][0]["is_elite"] = True
    if change == "bullet": risks[6] = HazardRisk(projectile_path=.2)
    if change == "warning": s["attack_indicators"] = [dict(shape="circle")]
    if change == "actor": s["combat"]["character_id"] = "character_sick"
    if change == "sparse": s["enemies"] = s["enemies"][:2]
    if change == "space": s["player"]["position"] = dict(x=666, y=768)
    if change == "small_hit": s["player"]["health"] = 32
    if change == "session": s["session"] = "second"
    assert orbit.wall_exit(s, risks, costs) is None


@pytest.mark.parametrize("character, maximum, lost, commit", [
    ("entrepreneur", 12, 3, True), ("mutant", 60, 9, True),
    ("mutant", 60, 8, False), ("apprentice", 10, 2, False),
    ("sick", 12, 3, False), ("bull", 80, 20, False), ("vampire", 30, 10, False),
])
def test_wall_escape_after_large_contact_only(character, maximum, lost, commit):
    s, orbit = pacifist_corner(), Orbit()
    s["combat"]["character_id"] = "character_" + character
    s["player"].update(health=maximum, max_health=maximum)
    risks, costs = {a: HazardRisk() for a in range(9)}, np.full(9, 90.)
    assert orbit.wall_exit(s, risks, costs) is None
    s["published_at_ms"] += 47
    s["player"]["health"] -= lost
    assert orbit.wall_exit(s, risks, costs) == (6 if commit else None)
    s["published_at_ms"] += 50
    costs[3] = .3
    assert orbit.wall_exit(s, risks, costs) is None
    assert orbit.exit_turn is None


def test_different_maximum_health_is_not_a_contact():
    s, orbit = pacifist_corner(), Orbit()
    s["combat"]["character_id"] = "character_apprentice"
    risks, costs = {a: HazardRisk() for a in range(9)}, np.full(9, 90.)
    assert orbit.wall_exit(s, risks, costs) is None
    s["published_at_ms"] += 40
    s["player"].update(health=23, max_health=23)
    assert orbit.wall_exit(s, risks, costs) is None


def test_pacifist_escapes_break_off_when_projectile_arrives():
    s, orbit = pacifist_corner(), Orbit()
    risks = {a: HazardRisk() for a in range(9)}
    costs = np.full(9, 90.)
    assert orbit.wall_exit(s, risks, costs) is None
    s["player"]["health"] -= 10
    s["published_at_ms"] += 70
    assert orbit.wall_exit(s, risks, costs) == 6
    s["published_at_ms"] += 60
    risks[6] = HazardRisk(projectile=.4)
    assert orbit.wall_exit(s, risks, costs) is None
    assert orbit.exit_turn is None


def test_grazing_projectile_gets_extra_room_in_a_swarm():
    s = scene()
    s.update(player=actor(1024, 800, 0, 0, radius=21),
             projectiles=[actor(1124, 856, -500, 0, radius=17, hostile=True)])
    sparse = route_matrix(s)
    s["enemies"] = [actor(1800, 50+i, 0, 0) for i in range(35)]
    dense = route_matrix(s)
    assert dense[0, 0] > sparse[0, 0] + .5
    assert dense[1, 1] == pytest.approx(sparse[1, 1])


def test_moving_rotating_shot_with_missing_velocity():
    motion = BulletMotion()
    s = scene()
    s["player"] = actor(1120, 900, 0, 0)
    for i, x in enumerate([1280, 1259, 1240]):
        s["published_at_ms"] = 1000 + 40*i
        s["projectiles"] = [actor(x, 900, 0, 0, runtime_id="42", radius=17, hostile=True)]
        estimated = motion.measure(s)
        if i == 0:
            assert estimated == {}
    assert estimated["42"] == pytest.approx((-500, 0))
    assert route_costs(s, estimated)[0] > route_costs(s)[0] + 10
    assert s["projectiles"][0]["velocity"]["x"] == 0


@pytest.mark.parametrize("change", ["wave", "session", "gap", "despawn", "reported", "friendly", "jump"])
def test_motion_tracks_do_not_leak(change):
    s = scene()
    s.update(published_at_ms=100, session="A", projectiles=[actor(100, 200, 0, 0, runtime_id="5")])
    motion = BulletMotion()
    assert motion.measure(s) == {}
    if change == "despawn":
        motion.measure(dict(s, published_at_ms=120, projectiles=[]))
    if change == "wave":
        s["wave"]["number"] += 1
    if change == "session":
        s["session"] = "B"
    s["published_at_ms"] = 900 if change == "gap" else 140
    s["projectiles"] = [actor(1110 if change == "jump" else 120, 200, 70 if change == "reported" else 0,
                              0, runtime_id="5", hostile=change != "friendly")]
    assert motion.measure(s) == {}


def test_charger_can_steer_after_the_first_input():
    s = scene()
    s.update(player=actor(1740, 478, 344, 344, radius=21), combat=dict(move_speed=486),
             enemies=[actor(1665, 526, 336, -263, radius=25, id="charger")], projectiles=[])
    costs = route_costs(s)
    assert costs[8] > costs[4] + .4
    assert avoid_contact(s, UnifiedHazardScorer().all_risks(s), 8, 8) != 8


def test_walking_charger_tracks_during_input_delay_before_first_step():
    # Demon was heading north when a charger approached from the upper
    # left. Its initial velocity looks safe if held for the full 106 ms.
    s = scene()
    charger = actor(707, 952, 246, 362, radius=25, id="charger",
                    is_charging=True, is_attacking=False)
    s.update(player=actor(769, 991, 0, -517, radius=21),
             combat=dict(move_speed=517), enemies=[charger], projectiles=[])
    walking = route_matrix(s, previous=1).min(axis=1)
    assert walking[1] > walking[2] > walking[4]
    charger["is_attacking"] = True
    dash = route_matrix(s, previous=1).min(axis=1)
    assert dash[2] > dash[1] > dash[4]


@pytest.mark.parametrize("enemy,fast,committed,tracks", [
    ("pursuer", 627, False, True), ("fin_alien", 590, False, True),
    ("charger", 590, False, False), ("charger", 470, True, False),
    ("horned_charger", 587, False, True), ("horned_charger", 638, False, True),
    ("horned_charger", 1087, False, False), ("horned_charger", 605, True, False),
    ("charger", 360, False, True),
    ("pursuer", 627, True, False), ("fin_alien", -590, False, False)])
def test_boosted_pursuit_is_distinct_from_a_committed_dash(enemy, fast, committed, tracks):
    s = dict(enemies=[actor(900, 768, fast, 0, id=enemy, is_charging=committed or enemy == "charger",
                             is_attacking=committed)])
    row, = objects(s, 1024, 768, 21, 526)
    assert row[6] == tracks


def test_horned_charger_can_restart_pursuit_after_dash():
    motion = BulletMotion()
    enemy = actor(313, 581, -1078, 138, id="horned_charger", is_charging=True, runtime_id="460333")
    state = dict(wave=dict(number=18), published_at_ms=1000,
                 player=actor(259, 655, -553, 0, radius=21), combat=dict(move_speed=553),
                 enemies=[enemy])
    assert not motion.measure(state)
    enemy["velocity"] = dict(x=0, y=0)
    state["published_at_ms"] += 52
    measured = motion.measure(state)
    row, = objects(state, 259, 655, 21, 553, measured)
    assert row[2:4] == (0., 0.) and 586 < row[5] < 588 and row[6]
    costs = route_matrix(state, measured, previous=3).min(axis=1)
    assert costs[5] > costs[7] + 5
    # No permanent chase, no modification of the native observation.
    state["published_at_ms"] += 40
    assert not motion.measure(state)
    assert enemy["velocity"] == dict(x=0, y=0)


@pytest.mark.parametrize("delay,wave", [(130, 18), (43, 19)])
def test_do_not_resume_charger_from_stale_dash(delay, wave):
    motion = BulletMotion()
    enemy = actor(313, 581, -1078, 138, id="horned_charger", is_charging=True, runtime_id="1")
    state = dict(wave=dict(number=18), published_at_ms=1000, enemies=[enemy])
    motion.measure(state)
    enemy["velocity"] = dict(x=0, y=0)
    state.update(published_at_ms=1000+delay, wave=dict(number=wave))
    assert not motion.measure(state)


def test_distant_friendly_dead_and_empty_containers_ignored():
    s = scene()
    s["enemies"] = [actor(1807, 1344, 1, 3, dead=True), actor(200, 500, 70, 80)]
    s["projectiles"] = [actor(1800, 1311, 400, 350, hostile=False),
                        actor(1805, 1342, 0, 0, id="enemyprojectiles")]
    assert route_costs(s) is None
    assert avoid_contact(s, {}, 6) == 6


def test_guard_cannot_trade_a_bullet_for_a_telegraphed_attack():
    s = scene()
    warnings = {k: HazardRisk(indicator=20.) for k in range(9)}
    warnings[0] = replace(warnings[0], indicator=0.)
    assert avoid_contact(s, warnings, 0) == 0


def test_king_turns_across_croc_charge_inside_delayed_pillars():
    s = scene()
    s.update(player=actor(248, 909, 504, 0, health=16, max_health=16, radius=21),
             combat=dict(move_speed=504, character_id="character_king", ranged_count=6),
             enemies=[actor(234, 1214, -25, -1350, id="croc", radius=40, is_charging=True,
                            is_elite=True, is_attacking=False, contact_damage=17),
                      actor(511, 976, -377, -87, id="pursuer", radius=26)],
             projectiles=[], wave=dict(number=11, time_left=49))
    s["attack_indicators"] = [
        actor(231+250*np.cos(t), 914+250*np.sin(t), 0, 0, shape="circle", radius=23,
              id="pillar_projectile", time_to_activate=.486, duration=.14)
        for t in np.arange(10)*np.pi/5]
    risks = UnifiedHazardScorer().all_risks(s)
    orbit = Orbit()
    # The rightward input was originally excluded by assuming it would
    # continue all the way into the right pillar, even after the dash.
    assert risks[4].indicator > risks[5].indicator
    assert avoid_contact(s, risks, 5, 1, orbit) == 4
    assert orbit.tactic == "pillar_turn"
    assert avoid_contact(s, risks, 5, 1, orbit, blocked=(4,)) != 4
    w = s["attack_indicators"][0]
    for key, value in (("active", True), ("time_to_activate", .09),
                       ("velocity", dict(x=48, y=0)), ("shape", "rectangle")):
        original = w.get(key)
        w[key] = value
        assert not pillar_charge(s)
        w[key] = original
    s["enemies"][0]["velocity"]["y"] = 1350
    assert not pillar_charge(s)
    s["enemies"][0]["velocity"]["y"] = -321
    assert not pillar_charge(s)


def test_brake_inside_pillar_ring_before_it_activates():
    s = scene()
    s.update(wave=dict(number=20), player=actor(1024, 768, 0, 0, health=80, max_health=80, radius=21),
             enemies=[actor(1480, 300, 0, 0, is_boss=True)],
             projectiles=[actor(1120, 768, -490, 0, radius=17, hostile=True)])
    s["attack_indicators"] = [
        actor(1024+300*np.cos(t), 768+300*np.sin(t), 0, 0, shape="circle", radius=23,
              id="pillar_projectile", time_to_activate=.45, duration=.14)
        for t in np.arange(24)*np.pi/12]
    r = UnifiedHazardScorer().all_risks(s)
    assert r[0].indicator == 0 and min(r[a].indicator for a in range(1, 9)) > 14
    step = avoid_contact(s, r, 0, 0, Orbit())
    assert step in (1, 2, 5, 7)
    assert route_matrix(s)[step, 0] < .75
    # Fail closed if the forecast also includes a moving or active attack.
    s["attack_indicators"][0]["active"] = True
    assert avoid_contact(s, r, 0, 0, Orbit()) == 0
    s["attack_indicators"][0].update(active=False, velocity={"x": 0, "y": 150})
    assert avoid_contact(s, r, 0, 0, Orbit()) == 0


def test_mirror_symmetry_and_fast_crossing():
    s = scene()
    s["projectiles"] = [actor(1606, 1343, 3400, 0, radius=15)]
    costs = route_costs(s)
    assert costs[0] > 8
    for obj in [s["player"], *s["projectiles"]]:
        obj["position"]["x"] = 2048 - obj["position"]["x"]
        obj["velocity"]["x"] *= -1
    assert np.isfinite(costs).all()
    assert route_costs(s) == pytest.approx(costs[[0, 1, 2, 4, 3, 6, 5, 8, 7]])


def test_optional_targets_keep_escape_and_tree_protections():
    from brotato_ai.control.trajectory import approach_loot
    s = scene()
    s.update(player=actor(900, 700, 0, 0, health=35, max_health=35), projectiles=[],
             enemies=[actor(1290, 720, 0, -80, is_loot=True)], trees=[dict(x=630, y=700)])
    s["wave"]["time_left"] = 20
    s["combat"].update(character_id="character_wildling", weapon_range=145, melee_count=6)
    risks = [HazardRisk()]*9
    assert approach_loot(s, risks, None) == 4
    assert approach_loot(s, risks, np.ones(9)) is None
    assert approach_loot(s, [HazardRisk(projectile=.4)]*9, None) is None
    s["enemies"].append(actor(1350, 700, 0, 0, is_elite=True))
    assert approach_loot(s, risks, None) is None
    s["enemies"] = []
    assert approach_loot(s, risks, None) == 3
    for name in ("character_cryptid", "character_explorer"):
        s["combat"]["character_id"] = name
        assert approach_loot(s, risks, None) is None


def test_speedy_prefers_moving_but_keeps_the_warning_veto():
    s = scene()
    s.update(player=actor(900, 700, 0, 0, health=35, max_health=35), projectiles=[])
    s["combat"]["character_id"] = "character_speedy"
    assert avoid_contact(s, [HazardRisk()]*9, 0, 4) == 4
    assert avoid_contact(s, [HazardRisk()] + [HazardRisk(indicator=1.)]*8, 0, 4) == 0


def test_closing_pass_uses_open_lanes_before_shop_only():
    from brotato_ai.control.trajectory import closing_pass
    s = scene()
    s.update(player=actor(900, 700, 0, 0, health=60, max_health=65), projectiles=[],
             pickups=[actor(x, 700, 0, 0, category="material") for x in (982, 1040, 1073, 1115)])
    s["wave"].update(number=8, time_left=6)
    costs, risks = np.zeros(9), [HazardRisk()]*9
    assert closing_pass(s, costs, risks) is None
    s["wave"]["time_left"] = 3
    assert closing_pass(s, costs, risks)[4] < -1
    assert avoid_contact(s, risks, 3) == 4
    costs[4] = 3.
    assert avoid_contact(s, [HazardRisk(indicator=int(i==4)) for i in range(9)], 3) != 4
    penalty = closing_pass(s, costs, risks)
    assert penalty is None or penalty[4] == 0
    costs[4] = 0
    s["player"]["health"] = 30
    assert closing_pass(s, costs, risks) is None
    s["player"]["health"] = 60
    s["enemies"] = [actor(1350, 700, 0, 0, is_boss=True)]
    assert closing_pass(s, costs, risks) is None
    s["enemies"] = []
    s["wave"]["number"] = 20
    assert closing_pass(s, costs, risks) is None


def test_early_material_pass_prices_hp_and_requires_two_safe_lanes():
    from brotato_ai.control.trajectory import closing_pass
    s = scene()
    s.update(player=actor(900, 700, 0, 0, health=14, max_health=14), projectiles=[],
             pickups=[actor(x, 700, 0, 0, category="material", material_value=2)
                      for x in (1110, 1140, 1190, 1210)])
    s["enemies"] = [actor(510, 810, 0, 0, contact_damage=8)]
    s["combat"]["character_id"] = "character_artificer"
    s["wave"].update(number=5, time_left=8)
    costs, risks = np.zeros(9), [HazardRisk(ranged_spacing=.45)]*9
    assert closing_pass(s, costs, risks)[4] < -1
    s["enemies"][0]["contact_damage"] = 14
    assert closing_pass(s, costs, risks) is None
    s["enemies"][0]["contact_damage"] = 8
    s["enemies"][0]["position"]["x"] = 840
    assert closing_pass(s, costs, risks) is None
    s["enemies"] = []
    risks[4] = HazardRisk(projectile=.03)
    bonus = closing_pass(s, costs, risks)
    assert bonus is None or bonus[4] == 0
    costs[1:] = 2.
    costs[4] = 0.
    assert closing_pass(s, costs, [HazardRisk()]*9) is None
    s["combat"]["character_id"] = "character_soldier"
    assert closing_pass(s, np.zeros(9), [HazardRisk()]*9) is None


def test_closing_samples_ignore_shop_payouts():
    from v4.live_linux import closing_sample
    s = scene()
    s.update(counters=dict(materials=123, kills=80),
             pickups=[actor(1710, 1343, 0, 0, category="material"),
                      actor(980, 630, 0, 0, category="material"),
                      actor(1710, 1346, 0, 0, category="healing")],
             enemies=[actor(1710, 1340, 0, 0), actor(1024, 960, 0, 0),
                      actor(1700, 1341, 0, 0, dead=True)])
    assert closing_sample(s) is None
    s["wave"]["time_left"] = 4
    assert closing_sample(s) == dict(wave=4, seconds_left=4, hp=20, materials=123,
                                     close_enemies=1, close_drops=1, combat_kills=80,
                                     visible_enemies=2, visible_drops=2)
    s["phase"] = "shop"
    assert closing_sample(s) is None


def test_melee_packs_reward_a_clear_swing_and_keep_hazard_vetoes():
    from brotato_ai.control.trajectory import pack_pass
    s = scene()
    s.update(player=actor(900, 700, 0, 0, health=60, max_health=65), projectiles=[],
             enemies=[actor(1120, y, 0, 0) for y in range(660, 741, 20)])
    s["combat"].update(weapon_range=175, weapons=[dict(ready=True)])
    costs, warning, risks = np.zeros(9), np.zeros(9), [HazardRisk()]*9
    assert pack_pass(s, costs, warning, risks)[4] > 1
    assert pack_pass(s, costs, warning, risks)[3] == 0
    costs[4] = 3.
    assert pack_pass(s, costs, warning, risks)[4] == 0
    costs[4] = 0
    warning[4] = 1.
    assert pack_pass(s, costs, warning, risks)[4] == 0
    warning[4] = 0
    risks[4] = HazardRisk(projectile=.5)
    assert pack_pass(s, costs, warning, risks)[4] == 0
    s["player"]["health"] = 20
    assert pack_pass(s, costs, warning, risks) == 0


@pytest.mark.parametrize("x,y,blocked", [(800, 36, 1), (800, 1524, 2), (24, 690, 3), (2024, 690, 4)])
def test_holding_into_a_wall_cannot_open_a_gap(x, y, blocked):
    s = scene()
    s["player"] = actor(x, y, 0, 0, radius=21)
    s["projectiles"] = [actor(x + (49 if x < 1024 else -49),
                              y + (35 if y < 768 else -35), 0, 0, radius=17, hostile=True)]
    routes = route_matrix(s, previous=blocked)
    assert routes[blocked, 0] == pytest.approx(routes[0, 0])
    assert routes[0, 0] == pytest.approx(route_matrix(s, previous=0)[0, 0])


@pytest.mark.parametrize("enabled,opt_in,evade", [(True, True, True), (True, False, False), (False, True, False)])
def test_final_trace_records_actual_action(enabled, opt_in, evade):
    scorer = UnifiedHazardScorer(enabled=enabled)
    recovery = CrowdRecoveryGuard(shield=scorer)
    recovery.apply = lambda state, action, **kw: SafetyDecision(action, 0, 0, .4)
    arbiter = FinalActionArbiter(safety_shield=scorer, crowd_recovery_guard=recovery, trajectory_guard=opt_in)
    t = arbiter.apply(scene(), 0)
    assert (t.source == "trajectory_escape") == evade
    assert (t.decision.applied_action != 0) == evade
    assert t.applied_risk == t.all_risks[t.decision.applied_action]


def test_horde_keeps_moving_before_corner_closes():
    s = scene()
    s.update(wave=dict(number=11, is_horde=True), player=actor(301, 238, 0, 0, radius=21),
             enemies=[actor(700+i*20, 440, -220, -110, radius=16,
                            id="baby_alien") for i in range(17)], projectiles=[])
    risks = {a: HazardRisk() for a in range(9)}
    orbit = Orbit()
    choice = avoid_contact(s, risks, 0, 3, orbit)
    assert orbit.active and choice in (2, 4, 8)
    s["enemies"] = s["enemies"][:5]
    assert orbit.bias(s, choice) is not None
    s["wave"] = dict(number=12, is_horde=False)
    assert orbit.bias(s, choice) is None
    assert avoid_contact(s, risks, 4, 4, orbit) == 4


def test_weak_target_ahead_does_not_send_six_smgs_back_into_pack():
    s = scene()
    baby = actor(1673, 599, 163, 239, id="baby_alien", health=32, radius=16)
    pursuer = actor(1856, 588, -133, 200, id="pursuer", health=291, radius=26)
    pack = [actor(1550+(i%10)*30, 910+25*(i//10), 0, -240, id="fin_alien")
            for i in range(40)]
    s.update(player=actor(1756, 714, 0, -531, radius=21), projectiles=[],
             combat=dict(move_speed=531, ranged_count=6), enemies=[baby, pursuer, *pack])
    ahead = route_costs(s)
    # Direct collision with the baby still carries a substantial cost.
    assert ahead[5] > 10
    assert Orbit().bias(s, 1)[1] < Orbit().bias(s, 1)[2] - 3
    s["combat"]["ranged_count"] = 5
    full = route_costs(s)
    assert ahead[1] < full[1]
    s["combat"]["ranged_count"] = 6
    baby["health"] = 90
    assert route_costs(s) == pytest.approx(full)
    baby["health"] = 32
    baby["is_elite"] = True
    guarded = route_costs(s)
    s["combat"]["ranged_count"] = 5
    assert route_costs(s) == pytest.approx(guarded)


def test_orbit_can_yield_to_incoming_projectile_and_warning():
    s = scene()
    s.update(wave=dict(number=20), enemies=[actor(1150, 600, 0, 0, is_boss=True)])
    orbit = Orbit()
    risks = {a: HazardRisk(indicator=20 if a not in (0, 7) else 0) for a in range(9)}
    assert avoid_contact(s, risks, 0, 4, orbit) == 7
    assert orbit.active
    assert avoid_contact(s, risks, 0, 4, orbit) == 7


def test_boss_firing_lane_closes_distance_but_respects_dashes():
    s = scene()
    s["combat"]["weapon_range"] = 440
    target = actor(800, 600, 0, 0, is_boss=True)
    approach = firing_lane(s, [target], (1400, 600), 1)
    retreat = firing_lane(s, [target], (970, 600), 1)
    tangent = firing_lane(s, [target], (1108, 600), -1)
    assert approach[0] < -.6 and retreat[0] > .6
    assert tangent == pytest.approx((0., -1.))
    target["velocity"]["x"] = 1000
    assert firing_lane(s, [target], (1400, 600), 1) is None


@pytest.mark.parametrize("character", ["old", "engineer", "streamer", "bull", "pacifist", "beast_master"])
def test_indirect_attacks_do_not_chase_a_boss(character):
    s = scene()
    s.update(player=actor(1100, 780, 0, 500, health=50, max_health=60), projectiles=[],
             combat=dict(character_id="character_"+character, move_speed=500, weapon_range=170,
                         melee_count=0 if character in ("bull", "beast_master") else 6),
             enemies=[actor(665, 780, 0, 0, is_elite=True)])
    free = np.zeros(9)
    assert not melee_loadout(s)
    assert firing_lane(s, s["enemies"], (1100, 780), 1) is None
    assert maintain_range(s, 2, free, free) == 2
    s["combat"].update(character_id="character_old", ranged_count=6, melee_count=0)
    assert firing_lane(s, s["enemies"], (1100, 780), 1) is not None
    s["player"]["health"] = 20
    assert firing_lane(s, s["enemies"], (1100, 780), 1) is None


def test_maintain_range_requires_health_and_a_safe_turn():
    s = scene()
    s.update(player=actor(1100, 780, 0, 500, health=50, max_health=60), projectiles=[],
             combat=dict(move_speed=500, weapon_range=415),
             enemies=[actor(665, 780, 0, 0, is_elite=True)])
    free = np.zeros(9)
    assert maintain_range(s, 2, free, free) in (3, 7)
    contact = np.full(9, .5)
    contact[2] = 0
    assert maintain_range(s, 2, contact, free) == 2
    assert maintain_range(s, 2, free, contact) == 2
    s["player"]["health"] = 32
    assert maintain_range(s, 2, free, free) == 2
    s["player"]["health"] = 56
    s["enemies"][0]["velocity"]["x"] = 1030
    assert maintain_range(s, 2, free, free) == 2
    s["enemies"][0]["velocity"]["x"] = 0
    s["enemies"].extend(actor(1900, i*20, 0, 0) for i in range(39))
    assert maintain_range(s, 2, free, free) == 2
