"""Regression cases from two observed hits and controller safety invariants."""
from dataclasses import replace

import numpy as np
import pytest

from brotato_ai.control import CrowdRecoveryGuard, FinalActionArbiter, UnifiedHazardScorer
from brotato_ai.control.trajectory import (
    BulletMotion, Orbit, avoid_contact, corner_pressure, firing_lane, input_lead, maintain_range,
    objects, route_costs, route_matrix,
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


def test_direction_in_flight_takes_precedence_over_stale_reported_velocity():
    s = scene()
    s["player"]["velocity"] = dict(x=-513, y=0)
    assert input_lead(s, None) == (.016, -513, 0)
    assert input_lead(s, 4) == (.026, 513, 0)
    assert input_lead(s, 0) == (.026, 0, 0)
    s.update(projectiles=[actor(1890, 1343, -100, 0, radius=12, hostile=True)])
    assert route_matrix(s, previous=4)[0, 0] > route_matrix(s, previous=3)[0, 0]


def test_crowd_anticipates_corner_before_being_pinned():
    # Two observed approaches before contact on waves 5 and 7.
    lower = corner_pressure(256, 1096, 2048, 1536, 450)
    assert lower[7] > lower[1] + 1
    upper = corner_pressure(528, 191, 2048, 1536, 477)
    assert upper[3] > upper[4] + .85
    assert np.allclose(corner_pressure(1024, 300, 2048, 1536, 500), 0)
    assert np.allclose(corner_pressure(2048-256, 1096, 2048, 1536, 450)[8], lower[7])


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


@pytest.mark.parametrize("enemy,fast,committed,tracks", [
    ("pursuer", 627, False, True), ("fin_alien", 590, False, True),
    ("charger", 590, False, False), ("charger", 470, True, False),
    ("charger", 360, False, True),
    ("pursuer", 627, True, False), ("fin_alien", -590, False, False)])
def test_boosted_pursuit_is_distinct_from_a_committed_dash(enemy, fast, committed, tracks):
    s = dict(enemies=[actor(900, 768, fast, 0, id=enemy, is_charging=committed or enemy == "charger",
                             is_attacking=committed)])
    row, = objects(s, 1024, 768, 21, 526)
    assert row[6] == tracks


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
