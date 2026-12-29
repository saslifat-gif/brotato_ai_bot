"""Numerical arena tests only. The live controller is never attached."""
from importlib.util import find_spec

import numpy as np
import pytest

from tools.launch.bull_continuous import (COLS, HZ, INPUT, METRICS, OBS, RISK, basis,
                                         build, initialize, observe, results)

pytestmark = pytest.mark.skipif(find_spec('ziglang') is None, reason='requires ziglang cc')


@pytest.fixture(scope='module')
def lib(tmp_path_factory):
    return build(tmp_path_factory.mktemp('bull'))


def scenario():
    rows = np.zeros((1, INPUT), np.float32)
    rows[0, :20] = (9, 2048, 1536, 512, 500, 30, 50, 450, 15, 0, 0, 50, 0,
                    1, 0, 0, 1, 0, 0, 30)
    rows[0, 24:32] = (0, 0, 0, 0, 20, 16, 8, 6)
    return rows


def play(lib, rows, ticks, action=0):
    worlds = initialize(lib, rows, 71)
    for _ in range(ticks):
        lib.step_batch(worlds, len(rows), np.full(len(rows), action, np.int32))
    return dict(zip(METRICS, results(lib, worlds, ticks)[0])), observe(lib, worlds)[0]


def test_armored_blast_kills_and_loot(lib):
    r = scenario()
    r[0, 13] = r[0, 16] = 2
    r[0, 32:40] = (100, 0, 0, 0, 25, 16, 8, 6)
    v, obs = play(lib, r, HZ)
    # 8 damage * 0.5 armor * 0.94 calibration, stochastically rounded.
    assert v['hits']==1 and v['loss'] in (3, 4) and v['hp']==30-v['loss']
    r[0, 8] = 0
    unarmored, _ = play(lib, r, HZ)
    assert unarmored['loss'] in (7, 8)
    assert v['kills']==v['wallet']==2
    assert obs[8]==0


def test_repeated_hit_only_after_immunity_and_dodge(lib):
    r = scenario()
    r[0, 13] = r[0, 16] = 0
    r[0, 14] = 3
    for j, x in enumerate([25, 75, 200]):
        r[0, 120+5*j:125+5*j] = (x, 0, -600, 0, 17)
    v, _ = play(lib, r, 10)
    assert v['hits']==2 and v['kills']==0
    r[0, 9] = 100
    v, _ = play(lib, r, 10)
    assert v['hits']==0 and v['hp']==30


def test_regeneration_spawn_and_death(lib):
    r = scenario()
    r[0, 10] = 3
    v, _ = play(lib, r, HZ)
    assert v['healed']==3 and v['hp']==33-v['loss']
    r[0, 12] = HZ
    v, _ = play(lib, r, 5)
    assert v['arrivals']==5
    r[0, 5] = 1
    v, _ = play(lib, r, 120)
    assert not v['survival'] and v['seconds']==pytest.approx(1/HZ) and v['hp']==0


def test_observation_and_boundaries(lib):
    r = scenario()
    r[0, 13] = r[0, 16] = 0
    v, o = play(lib, r, 48, action=3)
    assert len(o)==OBS and np.isfinite(o).all() and abs(o).max()<=1
    assert o[0]==pytest.approx(2*24/2048-1)
    assert o[16+3]==o[RISK+18+3]==1 and o[RISK+18+4]==0
    assert o[3941+7*16+3]==1
    assert v['loss']==0


def test_unique_cells_and_deterministic_rollouts(lib):
    rows = scenario()
    def batch():
        cells = np.empty(2000, np.uint32)
        scores = np.empty(len(METRICS), np.float64)
        lib.rollout(rows, 1, 0, len(cells), 99, 120, np.zeros((9, 32), np.float32), scores, cells)
        return cells, scores
    cells, scores = batch()
    assert np.unique(cells).size==len(cells) and np.isfinite(scores).all()
    other, values = batch()
    np.testing.assert_array_equal(other, cells)
    np.testing.assert_array_equal(values, scores)
    assert basis().shape[1:] == (9, 1+len(COLS)+3)


def test_live_load_defaults_follow_the_active_match(tmp_path, monkeypatch):
    from tools.launch import bull_continuous as arena
    monkeypatch.setattr(arena,'LIVE',tmp_path)
    assert not arena.live_training()
    (tmp_path/'current').write_text('parent')
    (tmp_path/'parent').mkdir()
    status = tmp_path/'parent/session.json'
    status.write_text('{"state":"running"}')
    assert arena.live_training()
    status.write_text('{"state":"death"}')
    assert not arena.live_training()
