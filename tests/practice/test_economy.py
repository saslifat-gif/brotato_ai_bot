import math

from v4.combat_policy import (
    ACTION_VECTORS,
    OBJECTIVE_EVADE,
    OBJECTIVE_HEAL,
    OBJECTIVE_LOOT,
    HierarchicalCombatVectorizer,
    MoveAction,
)
from v4.practice.economy import EconomyReward, EconomyVectorizer


def test_economy_targets_and_rewards():
    vec = EconomyVectorizer()

    def coin(x):
        return dict(kind="material", position=dict(x=500 + x, y=500), material_value=1)

    def scenario(h=100, w=2):
        return dict(
            phase="combat",
            player=dict(position=dict(x=500, y=500), health=h, max_health=100),
            counters=dict(materials=0),
            wave=dict(number=w),
            pickups=[coin(-90), coin(130), coin(150), coin(170)],
            projectile_paths={
                k: [0.0] * 9 for k in ("action_risk", "enemy_action_risk", "boundary_action_risk")
            },
        )

    s = scenario()
    assert HierarchicalCombatVectorizer()._macro(s)[-3] < 0 < vec._macro(s)[-3]
    assert not vec._macro(scenario(39))[OBJECTIVE_LOOT]
    s["projectile_paths"] = {}
    assert not vec._macro(s)[OBJECTIVE_LOOT]
    s = scenario(30)
    s["pickups"].append(dict(healing=5, position=dict(x=400, y=400)))
    assert vec._macro(s)[OBJECTIVE_HEAL]
    right = next(
        int(a) for a in MoveAction if ACTION_VECTORS[a][0] == 1 and ACTION_VECTORS[a][1] == 0
    )
    for health, wave, risk, expect in [
        (100, 1, 0.18, True),
        (70, 1, 0.18, False),
        (100, 20, 0.18, False),
        (100, 1, 0.9, False),
    ]:
        s = scenario(health, wave)
        s["pickups"] = s["pickups"][1:]
        s["projectile_paths"]["action_risk"][right] = risk
        assert bool(vec._macro(s)[OBJECTIVE_LOOT]) == expect, (health, wave, risk, vec._macro(s))
    s = scenario()
    s["enemies"] = [dict(is_boss=True, type="boss", position=dict(x=620, y=500), radius=70)]
    assert vec._macro(s)[OBJECTIVE_EVADE], vec._macro(s)
    s = scenario()
    s["enemies"] = [dict(position=dict(x=610, y=500), radius=40)]
    assert vec._macro(s)[-3] < 0
    for health, wave, factor in [
        (100, 2, 2),
        (60, 2, 1.5),
        (20, 1, 1),
        (100, 11, 1.5),
        (100, 16, 1),
    ]:
        s = scenario(health, wave)
        reward = EconomyReward()
        reward.reset(s)
        total = reward.step(dict(s, counters=dict(materials=4)))
        assert math.isclose(reward.last_components["materials"], 0.18 * factor)
        assert math.isclose(sum(reward.last_components.values()), total)
