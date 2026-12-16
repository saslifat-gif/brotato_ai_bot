"""Predicted Mantis slash windows and last-stage elite movement."""

import math

import numpy as np
import pytest

from brotato_ai.control.arbiter import FinalActionArbiter
from brotato_ai.control.hazards import UnifiedHazardScorer
from brotato_ai.control.recovery import CrowdRecoveryGuard
from brotato_ai.domain.actions import ACTION_VECTORS, MoveAction
from brotato_ai.domain.decisions import HazardRisk, SafetyDecision
from v4.combat_policy import _boss_escape_risk


def slash(**overrides):
    # Seconds relative to this observation, world center, half extents.
    return dict(
        dict(
            type="slash_warning",
            shape="rectangle",
            rotation=math.pi / 4,
            position=dict(x=600, y=500),
            width=300,
            height=20,
            time_to_activate=0.40,
            duration=0.12,
            active=False,
            slash_frames=[[0.40, 600, 500, 150, 10], [0.52, 600, 500, 150, 10]],
        ),
        **overrides,
    )


def frame(x=600, y=500, attacks=(), boss=(1300, 700)):
    return dict(
        phase="combat",
        wave=dict(number=11),
        arena=dict(width=2048, height=1536),
        player=dict(position=dict(x=x, y=y), health=23, max_health=25, radius=20),
        combat=dict(move_speed=300),
        attack_indicators=list(attacks),
        enemies=[dict(id="mantis", is_elite=True, position=dict(x=boss[0], y=boss[1]))],
    )


def test_diagonal_is_dangerous_along_axis_and_clear_across_it():
    state = frame(attacks=[slash()])
    shield = UnifiedHazardScorer()
    risks = shield.all_risks(state)
    for action, risk in risks.items():
        assert risk.indicator == pytest.approx(shield.risk_breakdown(state, action).indicator)
    macro, boss, _ = _boss_escape_risk(state, np.zeros(9))
    assert boss
    for action in (MoveAction.IDLE, MoveAction.UP_LEFT, MoveAction.DOWN_RIGHT):
        assert risks[action].indicator >= 12 and macro[action] == 1
    for action in (MoveAction.DOWN_LEFT, MoveAction.UP_RIGHT):
        assert risks[action].indicator == 0 and macro[action] == 0


def test_moving_sweep_between_keyframes_and_expiration():
    def risk(**kw):
        w = slash(rotation=0, **kw)
        return UnifiedHazardScorer().all_risks(frame(attacks=[w]))[0].indicator

    # Idle is only struck between two narrow, distant keyframes.
    assert risk(slash_frames=[[0.40, 485, 500, 7, 8], [0.52, 701, 500, 8, 8]]) >= 12
    assert risk(velocity={"x": 0, "y": 600}) == 0
    assert (
        risk(
            active=True,
            time_to_activate=0,
            duration=0,
            slash_frames=[[-0.14, 600, 500, 20, 8], [-0.02, 600, 500, 20, 8]],
        )
        == 0
    )
    assert (
        risk(
            active=True,
            time_to_activate=0,
            duration=0.02,
            slash_frames=[[-0.10, 600, 500, 20, 8], [0.02, 832, 500, 20, 8]],
        )
        == 0
    )


def test_active_slash_prefers_short_exit():
    warning = slash(
        rotation=0,
        active=True,
        time_to_activate=0,
        slash_frames=[[0, 600, 500, 150, 10], [0.12, 600, 500, 150, 10]],
    )
    risks = UnifiedHazardScorer().all_risks(frame(attacks=[warning]))
    assert risks[MoveAction.UP].indicator < risks[MoveAction.IDLE].indicator
    assert risks[MoveAction.UP].indicator < risks[MoveAction.LEFT].indicator


def force_recovery(action, risks=None, enabled=True):
    shield = UnifiedHazardScorer(enabled=enabled)
    guard = CrowdRecoveryGuard(shield=shield)
    if risks is not None:
        shield.all_risks = lambda s: risks
    guard.apply = lambda s, a, **kwargs: SafetyDecision(a, action, 0, 0)
    return FinalActionArbiter(safety_shield=shield, crowd_recovery_guard=guard)


def test_crowd_recovery_cannot_walk_back_onto_a_warned_slash():
    trace = force_recovery(MoveAction.DOWN_RIGHT).apply(
        frame(attacks=[slash()]), MoveAction.UP_RIGHT
    )
    assert trace.applied_risk.indicator == 0
    assert trace.source == "elite_escape"


@pytest.mark.parametrize("action", [MoveAction.UP_LEFT, MoveAction.IDLE])
def test_early_turn_out_of_corner_without_rushing_the_elite(action):
    # Equal current risks isolate the preference for preserving escape routes.
    risks = {i: HazardRisk() for i in range(9)}
    state = frame(174, 163, boss=(410, 180))
    trace = force_recovery(action, risks).apply(state, action)
    dx, dy = ACTION_VECTORS[trace.decision.applied_action]
    assert dy > 0 and dx == 0
    assert trace.source == "elite_escape"
    state["enemies"] = []
    assert force_recovery(action, risks).apply(state, action).decision.applied_action == action


def test_close_elite_prefers_lateral_or_outward_route():
    risks = {i: HazardRisk() for i in range(9)}
    state = frame(boss=(810, 505))
    trace = force_recovery(MoveAction.RIGHT, risks).apply(state, MoveAction.RIGHT)
    assert ACTION_VECTORS[trace.decision.applied_action][0] <= 0


def test_corner_has_no_safe_exit_or_shield_is_off():
    state = frame(74, 70, boss=(320, 77))
    risks = {i: HazardRisk(projectile=2 if i else 0) for i in range(9)}
    assert force_recovery(0, risks).apply(state, 0).decision.applied_action == 0
    assert force_recovery(0, enabled=False).apply(state, 0).decision.applied_action == 0


def test_preserving_room_alone_must_not_stop_a_moving_bot():
    # Other openings contain bullets. Idle looks spacious only because it
    # ignores the approaching elite and gives up our current momentum.
    risks = {a: HazardRisk(projectile=3) for a in range(9)}
    risks[MoveAction.IDLE] = risks[MoveAction.UP] = HazardRisk()
    state = frame(190, 250, boss=(500, 600))
    trace = force_recovery(MoveAction.UP, risks).apply(state, MoveAction.UP)
    assert trace.decision.applied_action == MoveAction.UP


def test_exit_must_not_trade_an_open_lane_for_a_direct_approach():
    risks = {a: HazardRisk() for a in range(9)}
    state = frame(600, 500, boss=(910, 500))
    trace = force_recovery(MoveAction.RIGHT, risks).apply(state, MoveAction.RIGHT)
    assert ACTION_VECTORS[trace.decision.applied_action][0] <= 0


def test_do_not_flee_a_wall_into_an_incoming_elite():
    # Right risks meeting the elite, lower-left risks hitting two walls.
    # Up-left permits sliding along a single edge and out of this corner.
    state = frame(105, 1380, boss=(358, 1340))
    state["enemies"][0]["velocity"] = dict(x=-250, y=0)
    state["combat"]["move_speed"] = 518
    risks = {a: HazardRisk(projectile=3) for a in range(9)}
    risks[MoveAction.RIGHT] = HazardRisk(enemy=3.1)
    risks[MoveAction.UP_LEFT] = HazardRisk(enemy=1.0, boundary=3.3)
    risks[MoveAction.DOWN_LEFT] = HazardRisk(boundary=3.1)
    trace = force_recovery(MoveAction.RIGHT, risks).apply(state, MoveAction.RIGHT)
    assert trace.decision.applied_action == MoveAction.UP_LEFT


@pytest.mark.parametrize("risk", [HazardRisk(projectile=0.4), HazardRisk(indicator=0.5)])
def test_do_not_slide_along_wall_through_warning_or_bullet(risk):
    state = frame(105, 1380, boss=(358, 1340))
    state["enemies"][0]["velocity"] = dict(x=-250, y=0)
    state["combat"]["move_speed"] = 518
    risks = {a: HazardRisk(projectile=3) for a in range(9)}
    risks[MoveAction.RIGHT] = HazardRisk(enemy=3.1)
    risks[MoveAction.UP_LEFT] = risk
    assert force_recovery(4, risks).apply(state, 4).decision.applied_action == 4
