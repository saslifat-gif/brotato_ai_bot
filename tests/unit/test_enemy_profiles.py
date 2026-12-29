import pytest
from brotato_ai.control.enemy_profiles import EnemyForecast
from brotato_ai.domain.state import StateSnapshot
from brotato_ai.domain.decisions import HazardRisk


def scene(t, dx, name="charger", uid="A", speed=0):
    return StateSnapshot.from_payload(dict(phase="combat", timestamp_ms=t, wave={"number":5},
        player=dict(position=dict(x=900,y=500),health=20,max_health=20),
        enemies=[dict(id=name,runtime_id=uid,charge_direction=dict(x=dx,y=0),
            position=dict(x=600,y=500),velocity=dict(x=speed,y=0))]))


@pytest.mark.parametrize("name", ["charger","bruiser"])
def test_only_fresh_warning(name):
    f = EnemyForecast()
    risks = {a: HazardRisk() for a in range(9)}
    assert f.apply(scene(0,0,name),risks)==risks
    r = f.apply(scene(40,1,name), risks)
    assert r[0].enemy>1 and r[1].enemy<r[0].enemy and f.active
    assert 0 in f.blocked and 1 not in f.blocked
    for i in range(80,721,40):
        r = f.apply(scene(i,1,name),risks)
    assert r==risks and not f.active and not f.blocked


def test_no_stale_or_unknown():
    f = EnemyForecast()
    risks = {a: HazardRisk() for a in range(9)}
    for s in [scene(0,1),scene(40,2,uid="B"),scene(80,1,"unknown"),scene(120,0),
              scene(500,1),scene(540,2,speed=900),scene(580,2)]:
        assert f.apply(s,risks)==risks and not f.active
