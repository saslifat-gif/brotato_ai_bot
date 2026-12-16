import pytest
from brotato_ai.control.circle_risk import circle_risk
from brotato_ai.control.hazards import UnifiedHazardScorer


def warning(**kw):
    return dict(dict(shape='circle',type='circle_warning',radius=23,
                     position={'x':650,'y':500},duration=.14,time_to_activate=.5), **kw)


def test_activation_and_motion():
    def run(w): return circle_risk(w,500,500,20,300,(1,0))
    assert run(warning()) >= 14
    assert run(warning(time_to_activate=.94)) == 0
    assert run(warning(velocity={'x':300,'y':0})) == 0
    assert run(warning(time_to_activate=.10,duration=.55)) >= 14
    assert run(warning(position={'x':690,'y':545},duration=.01)) < 4


def test_escape():
    w = warning(position={'x':500,'y':500},active=True)
    assert circle_risk(w,500,500,20,300,(1,0)) < circle_risk(w,500,500,20,300,(0,0))


def test_shield_agreement():
    s = dict(player=dict(position=dict(x=500,y=500),radius=20),combat=dict(move_speed=300),
             attack_indicators=[warning()],phase='combat')
    shield = UnifiedHazardScorer()
    risks = shield.all_risks(s)
    for action,r in risks.items():
        assert r.indicator == pytest.approx(shield.risk_breakdown(s,action).indicator)
    assert max(r.indicator for r in risks.values())>=14
    s['attack_indicators']=[warning(type='incoming_projectile')]
    assert not any(r.indicator for r in shield.all_risks(s).values())
