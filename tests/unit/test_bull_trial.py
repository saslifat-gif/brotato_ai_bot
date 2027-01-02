"""One-match model selection and isolation, using a fake learner and game."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from v4 import live_linux, fresh_progress, shop_handoff
from v4.practice.runtime import digest


@pytest.mark.parametrize('selected,frozen', [(True,False),(False,False),(True,True)])
def test_bull_trial_keeps_parent_separate(tmp_path, monkeypatch, selected, frozen):
    pytest.importorskip('fcntl', reason='Linux launcher takes an advisory file lock')
    from v4 import live_storage
    monkeypatch.setattr(live_storage, 'usage', lambda models: (0, 20 * live_storage.GiB))
    runs = tmp_path / 'models/live-linux'
    parent = runs / 'parent'
    parent.mkdir(parents=True)
    candidate = tmp_path / 'models/arena/continuous-10m/bull.zip'
    candidate.parent.mkdir(parents=True)
    candidate.write_text('arena')
    (parent/'policy_final.zip').write_text('base')
    (parent/'integrity.json').write_text(json.dumps(dict(final='base')))
    (parent/'session.json').write_text(json.dumps(dict(state='death')))
    request = runs / 'bull-arena-once.json'
    request.write_text(json.dumps(dict(parent='parent' if selected else 'elsewhere',
                                        mode='arena_only' if frozen else 'one_match',
                                        checkpoint=str(candidate.relative_to(tmp_path)),
                                        sha256=digest(candidate))))

    class Learner:
        def __init__(self, name, path, output):
            self.name = name
            self.output = output
            self.initial = self.previous = path.read_text()
            self.model = SimpleNamespace(num_timesteps=0)

        def save(self, tag):
            self.latest = self.output / f'{self.name}_{tag}.zip'
            self.latest.write_text(self.previous)

        def close(self):
            pass

    def frozen_init(self, name, source, output):
        self.source = source
        Learner.__init__(self, name, source, output)
        self.steps = self.updates = self.inference_only = 0

    def play(game, menu, learner, match, steps):
        assert learner.initial == ('arena' if selected else 'base')
        assert learner.movement_budget
        if frozen:
            assert learner.frozen
            for _ in range(2*live_linux.ROLLOUT + 3):
                learner.observe(None,None,1.,None,False,None)
            assert learner.inference_only == 515 and learner.steps == learner.updates == 0
            learner.model = learner.initial
            return 'victory'
        learner.updates, learner.steps = 1, live_linux.ROLLOUT
        learner.previous = learner.initial + '-trained'
        return 'death'

    monkeypatch.setattr(sys, 'argv', ['trainer', '--next-profile', str(parent),
                                      '--audio', '--character', 'character_bull', '--danger', '5'])
    monkeypatch.delenv('BROTATO_MARATHON', raising=False)
    monkeypatch.setattr(live_linux, 'ROOT', tmp_path)
    monkeypatch.setattr(live_linux, 'RUNS', runs)
    monkeypatch.setattr(live_linux, 'ContinuousLearner', Learner)
    monkeypatch.setattr(live_linux.ArenaPlayer, '__init__', frozen_init)
    monkeypatch.setattr(live_linux, 'train', play)
    monkeypatch.setattr(live_linux, 'session_gc', nullcontext)
    monkeypatch.setattr(live_linux, 'session', lambda *a, **kw: nullcontext(None))
    monkeypatch.setattr(live_linux, 'live_game', lambda *a: nullcontext(SimpleNamespace(
        decision_pipeline=SimpleNamespace())))
    monkeypatch.setattr(live_linux, 'D5Menu', lambda *a, **kw: None)
    monkeypatch.setattr(live_linux, 'load_temporal_checkpoint', lambda p, **kw: Path(p).read_text())
    monkeypatch.setattr(live_linux, 'weights', lambda obj: obj)
    monkeypatch.setattr(live_linux, 'os', SimpleNamespace(
        getenv=live_linux.os.getenv, environ={}, umask=lambda _: None, getpid=lambda: 42))
    monkeypatch.setattr(live_linux, 'torch', SimpleNamespace(
        set_num_threads=lambda _: None, set_num_interop_threads=lambda _: None,
        manual_seed=lambda _: None))
    monkeypatch.setattr(live_linux, 'signal', SimpleNamespace(SIGTERM=15, signal=lambda *a: None))
    monkeypatch.setattr(shop_handoff, 'report_shop', lambda *a: None)
    monkeypatch.setattr(fresh_progress, 'progress', lambda _: ({'character_bull': 5}, {}))
    live_linux.main()
    out = runs / (runs/'verified').read_text()
    check = json.loads((out/'integrity.json').read_text())
    assert check['initial'] == 'base'
    assert check['final'] == (out/'policy_final.zip').read_text()
    assert request.exists() != selected
    if selected:
        assert check['final'] == 'base'
        assert check['arena_trial']['initial'] == 'arena'
        assert check['arena_trial']['final'] == (out/'arena_final.zip').read_text()
        if frozen:
            cfg = json.loads((out/'config.json').read_text())
            assert cfg['inference_only'] and not cfg['background_updates']
            assert check['arena_trial']['final'] == 'arena'
            active = json.loads((runs/'bull-arena-active.json').read_text())
            assert 'parent' not in active
            assert active['mode']=='arena_only' and active['sha256']==digest(candidate)
            assert check['inference_only']==515 and check['trained_steps']==check['updates']==0
        else:
            assert check['arena_trial']['final']=='arena-trained'
    else:
        assert check['final'] == 'base-trained'
        assert 'arena_trial' not in check
