"""Reward search, paired comparisons and checkpoint handoff without a game."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tools.launch import bull_alternate as handoff
from tools.launch.bull_cycle import STANDARD, utility
from tools.launch.bull_cycle_eval import scored
from tools.launch.bull_reward_sweep import choose, confirm, describe, profiles
from v4.practice.runtime import digest


def test_swaps_and_control_use_a_fixed_external_measure():
    values = np.array([[0., 1., 30., 15., 5., 3., 5., 10., 10., 20., 40.]])
    rows = np.array([[7.]])
    expected = .50*(1+.4-.35*10/50) + .40*(.75*10+.25*5)/40
    for index in range(3):
        choices = profiles(index)
        assert choices['control'] == STANDARD
        assert len(set(choices.values())) == 9
        for reward in choices.values():
            params = describe(reward)
            assert params['materials']+params['kills']==pytest.approx(1.)
            values[0,0] = utility(values[0],7,10,reward)
            test = scored(values,rows,10)
            assert test[0,0] == pytest.approx(expected)
            np.testing.assert_array_equal(test[:,1:],values[:,1:])
    assert profiles(0) != profiles(1)


def test_keep_incumbent_on_uncertain_win_or_survival_regression():
    def result(u, alive, low):
        return dict(selection=dict(utility=u,survival=alive),intervals=dict(utility=[low,.1]))
    stats = {'incumbent':result(1.,.98,0.), 'uncertain':result(1.03,.99,-.01),
             'unsafe':result(1.05,.96,.01)}
    assert choose(stats)=='incumbent'
    stats['ok'] = result(1.02,.97,.01)
    assert choose(stats)=='ok'
    base = stats['incumbent']['selection']
    assert not confirm(base,dict(utility=.99,survival=1.))
    assert not confirm(base,dict(utility=1.04,survival=.95))
    assert confirm(base,dict(utility=1.01,survival=.98))


@pytest.fixture
def local(tmp_path, monkeypatch):
    runs = tmp_path/'models/live-linux'
    arena = tmp_path/'models/arena'
    first = arena/'alternate-01'
    first.mkdir(parents=True)
    bank = arena/'alternating'
    session = runs/'match'
    session.mkdir(parents=True)
    for key, value in dict(ROOT=tmp_path,RUNS=runs,BASE=arena,FIRST=first,BANK=bank).items():
        monkeypatch.setattr(handoff,key,value)
    checkpoint = first/'offline.zip'
    checkpoint.write_bytes(b'previous')
    (first/'best.json').write_text(json.dumps(dict(path=str(checkpoint.relative_to(tmp_path)),
                                                       sha256=digest(checkpoint))))
    for name in ('current','verified'):
        (runs/name).write_text(session.name)
    (session/'integrity.json').write_text(json.dumps(dict(arena_trial=dict(reload=True))))
    return session


def test_timeout_keeps_good_model_and_honors_stop(local, monkeypatch):
    request = local.parent/'bull-arena-once.json'
    def timeout(cmd,**options):
        assert options['timeout'] > 0
        assert options['env']['OMP_NUM_THREADS'] == '1'
        raise subprocess.TimeoutExpired(cmd,options['timeout'])
    monkeypatch.setattr(handoff.subprocess,'run',timeout)
    handoff.between_matches(local)
    spec = json.loads(request.read_text())
    assert spec['parent'] == local.name and spec['mode']=='alternate'
    assert Path(spec['checkpoint']).as_posix() == 'models/arena/alternate-01/offline.zip'
    request.unlink()
    (local.parent/'stop.request').touch()
    handoff.between_matches(local)
    assert not request.exists()


def test_swap_only_after_paired_verification(local,monkeypatch):
    def finish(cmd,**options):
        previous = handoff.read_best(handoff.BANK/'best.json')
        out = handoff.BANK/local.name
        out.mkdir()
        new = out/'offline.zip'
        new.write_bytes(b'winner')
        result = dict(parent=local.name,incumbent=previous['sha256'],sha256=digest(new),
                      path=str(new.relative_to(handoff.ROOT)),reward_parameters=describe((1.,.8,.95)))
        (out/'best.json').write_text(json.dumps(result))
    monkeypatch.setattr(handoff.subprocess,'run',finish)
    handoff.between_matches(local)
    spec = json.loads((local.parent/'bull-arena-once.json').read_text())
    assert spec['reward_parameters']['materials']==.95
    assert Path(spec['checkpoint']).as_posix() == 'models/arena/alternating/match/offline.zip'
    (handoff.ROOT/spec['checkpoint']).write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='mismatch'):
        handoff.read_best(handoff.BANK/'best.json')
