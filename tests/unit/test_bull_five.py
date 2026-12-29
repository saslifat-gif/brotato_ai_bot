import json
from pathlib import Path

import pytest

from tools.launch import bull_five as window
from tools.launch.arena_card import latest
from tools.launch.bull_reward_sweep import exhibition


def test_dashboard_reports_the_observed_generation(tmp_path):
    out=tmp_path/'models'
    (out/'control').mkdir(parents=True)
    marker=tmp_path/'arena-progress.json'
    record=dict(starts=6000,generation=1,horizon=5,utility=1.12,hp=31.,wallet=28.,
                kills=29.,survival=.99,reward=[1.,.35,.75])
    (out/'control/progress.jsonl').write_text(json.dumps(record)+'\n')
    status=window.progress(out,6.5)
    assert status['phase']=='fit' and status['index']==1 and status['episodes']==6000
    assert status['generation']==1 and status['horizon']==5
    for key in ('utility','survival','wallet','kills','hp'):
        assert status[key]==record[key]
    marker.write_text(json.dumps(status))
    assert len(latest(tmp_path))==1920*1080*4
    marker.write_text('invalid')
    assert latest(tmp_path) is None


def test_dashboard_comparison_uses_fixed_selection_metric(tmp_path):
    for k in window.NAMES:
        (tmp_path/k).mkdir()
        (tmp_path/k/'training.json').write_text('{}')
    metric=dict(utility=1.,survival=.99,wallet=21.,hp=51.,kills=30.)
    higher=dict(metric,utility=1.04,kills=32.)
    stats={'incumbent':dict(selection=metric),'control':dict(selection=higher)}
    (tmp_path/'progress.json').write_text(json.dumps(stats))
    screen=window.progress(tmp_path,250)
    assert screen['tested']==2 and screen['completed']==9
    assert screen['kills']==32 and screen['relative']==pytest.approx(.04)
    assert screen['phase']=='test' and screen['progress']<1.


def test_frozen_selection_is_a_fresh_candidate_with_survival_constraint():
    def result(score,survival):
        metrics=dict(utility=score,survival=survival)
        return dict(selection=metrics,confirmation=metrics,combined=metrics)
    results={'incumbent':result(1.,.99),'control':result(.99,.99),
             'swap1':result(1.2,.9),'swap2':result(.995,.99)}
    assert exhibition(results,['control','swap1','swap2'])=='swap2'


def test_frozen_player_reports_zero_effective_rate(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from v4 import live_linux
    monkeypatch.setattr(live_linux,'RUNS',tmp_path)
    monkeypatch.setattr(live_linux.coach,'tune',lambda *args:pytest.fail('unexpected tuning'))
    class Game:
        last_state=dict(phase='combat',wave=dict(number=1),player=dict(health=10),
                        combat=dict(weapons=[dict(id='weapon_smg_1')]))
        def reset(self):
            return 0,{}
        def step(self, action):
            self.last_state=dict(self.last_state,dead=True)
            return 0,1.,True,False,dict(safety_overridden=False)
    player=live_linux.ArenaPlayer.__new__(live_linux.ArenaPlayer)
    player.model=object()
    player.steps=player.updates=player.inference_only=0
    player.predict=lambda x:(1,None,None)
    menu=SimpleNamespace(character='character_well_rounded',starts=[],
                         setup_views={'DifficultySelection':dict(build=Game.last_state['combat'])})
    assert live_linux.train(Game(),menu,player,tmp_path,0)=='death'
    status=json.loads((tmp_path/'status.json').read_text())
    assert status['coach_focus']=='frozen' and status['coach_lr']==0.
    assert status['inference_only']==status['match_steps']==1
    assert status['updates']==status['steps']==0
