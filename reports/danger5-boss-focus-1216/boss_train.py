"""Train a separate Danger 5 elite policy. Normal waves use a frozen model."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from tempfile import mkdtemp

from common import d, root, run, Live, load_config, BrotatoApiEnv, load_temporal_checkpoint, torch
from economy import EconomyVectorizer
from encounters import targets, retry_action, Encounters
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from v4.reward import ApiRewardEngine
import gymnasium as gym
import numpy as np

PREV = root / "reports/danger5-mantis-1216"
TASK = "Brotato-Danger5-Mantis-1216-eval-wall"
SOURCE = Path((d/"source.txt").read_text())
BUDGET = 3600
ROLLOUT = 256
os.environ["BROTATO_V4_LATE_WAVE_FOCUS"] = "1"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def weights(model):
    h = hashlib.sha256()
    for param in model.policy.state_dict().values():
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def atomic_json(p, data):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(data, default=str))
    temp.replace(p)


class Finished(Exception):
    pass


class PracticeShop(Live):
    retries = 0

    def decide(self, s):
        action = retry_action(s)
        if action is not None:
            self.retries += 1
            print("Retry wave", s["wave"]["number"], action["name"], self.retries, flush=True)
            return action
        return super().decide(s)


class BossEnv(gym.Wrapper):
    def __init__(self, game, frozen, output):
        super().__init__(game)
        self.out = output
        self.start = time.monotonic()
        self.session = Encounters(game, frozen, self.record, self.check)
        self.totals = Counter()
        self.ended = []
        self.updates = 0
        self.latest = str(output/"baseline.zip")
        self.live = {}
        self.episode = {}
        self.names = Counter()
        self.last_write = 0
        self.saved = set()

    def check(self):
        if time.monotonic()-self.start >= BUDGET or (self.out/"stop.request").exists() or (d/"stop.request").exists():
            raise Finished

    def reset(self, *, seed=None, options=None):
        return self.session.reset()

    def step(self, action):
        return self.session.step(action)

    def write(self, running=True, mode=None):
        now = time.monotonic()
        elapsed = now-self.start
        self.last_write = now
        status = dict(running=running, seconds=round(elapsed,2), remaining_seconds=max(0,round(BUDGET-elapsed)),
            steps=self.session.steps, frozen_steps=self.session.frozen_steps, attempts=self.session.encounters,
            finished=len(self.ended), retries=self.env.ui_controller.retries, updates=self.updates,
            weights_changed=bool(self.updates), latest_checkpoint=self.latest, source=str(SOURCE),
            mean_reward=round(sum(self.ended[-20:])/len(self.ended[-20:]),2) if self.ended else None,
            clock=time.strftime("%H:%M:%S"), totals=dict(self.totals), names=dict(self.names), **self.live)
        if mode is not None:
            status["mode"]=mode
        atomic_json(self.out/"status.json",status)

    def record(self, before, after, info, reward, end):
        wave = int(before["wave"]["number"])
        active = reward is not None
        player=before["player"]
        names = targets(before) if active else []
        session = self.session
        if active:
            if session.at_start:
                self.episode = dict(attempt=session.encounters, wave=wave, names=names, reward=0.,
                     start_hp=player["health"], steps=0, idle=0, damage=0., warnings=0, corrections=0)
                self.names.update(set(names))
                print('Encounter',session.encounters, wave, names, flush=True)
                if wave not in self.saved and run.exists():
                    try:
                        raw=run.read_bytes()
                        snap=json.loads(raw.decode('utf8'))['current_run_state']
                        if snap.get('current_wave')==wave-1 and snap.get('current_difficulty')==5:
                            (self.out/f'pre-wave-{wave}.json').write_bytes(raw)
                            self.saved.add(wave)
                    except (OSError, ValueError, KeyError):
                        pass
            ep=self.episode
            ep['steps']+=1
            ep['reward']+=reward
            ep['idle']+=int(info['applied_action']==0)
            ep['warnings']+=int(bool(before.get("attack_indicators")))
            ep['corrections']+=int(info.get("hazard_source")=="elite_escape")
            if after.get('dead') or after['wave']['number']==wave:
                ep['damage']+=max(0,player['health']-after['player']['health'])
            if end:
                outcome = ("victory" if after.get('victory') else "death" if after.get('dead')
                           else "wave_clear" if after['wave']['number']>wave else "target_gone")
                self.totals[outcome]+=1
                self.ended.append(ep['reward'])
                row=dict(ep,outcome=outcome,total_steps=session.steps,clock=time.strftime('%H:%M:%S'))
                with (d/"fights.jsonl").open("a",encoding="utf8") as log:
                    print(json.dumps(row),file=log)
                print('Fight result',row,flush=True)
        if end or (active and session.at_start) or time.monotonic()-self.last_write>=1:
            self.live=dict(mode='training' if active else 'frozen', wave=wave, bosses=names,
                hp=player["health"],max_hp=player["max_health"], materials=before["counters"]["materials"],
                seconds_left=round(before['wave']['time_left'],1), current_reward=round(self.episode['reward'],2) if active else None)
            self.write()


class Progress(BaseCallback):
    def __init__(self, focus, initial):
        super().__init__()
        self.focus=focus
        self.previous=initial
        self.last_updates=None

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.focus.env.set_training_paused(True)

    def _on_rollout_start(self):
        model=self.model
        f=self.focus
        try:
            if self.last_updates is not None and model._n_updates>self.last_updates:
                new=weights(model)
                if new == self.previous:
                    raise RuntimeError("No policy parameter changed")
                self.previous=new
                f.updates+=1
                if f.updates==1 or f.updates%5==0:
                    target=f.out/f"boss_{self.num_timesteps:06d}.zip"
                    model.save(str(target))
                    f.latest=str(target)
                print("Boss update",f.updates,self.num_timesteps,"frozen steps", f.session.frozen_steps,flush=True)
            self.last_updates=model._n_updates
            f.write()
        finally:
            self.focus.env.set_training_paused(False)


def start():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert digest(SOURCE)==(d/'source.sha256').read_text()
    frozen=load_temporal_checkpoint(str(SOURCE),device="cpu")
    model=load_temporal_checkpoint(str(SOURCE),device="cpu",n_steps=ROLLOUT,batch_size=64,n_epochs=4)
    model.learning_rate=2e-5
    model.lr_schedule=lambda _: 2e-5
    for group in model.policy.optimizer.param_groups:
        group['lr']=2e-5
    model.ent_coef=.001
    model.bc_coefficient=model.bc_final_coefficient=0.
    model.bc_batches=0
    cfg=load_config()
    assert cfg.safety_shield and cfg.automate_menus
    initial=weights(model)
    assert initial==weights(frozen) and model.n_steps==ROLLOUT
    assert tuple(model.observation_space.shape)==(EconomyVectorizer().observation_size,)
    frozen.predict(np.zeros(model.observation_space.shape,dtype=np.float32))
    shop=PracticeShop(build_profile='ranged_sustain',decision_log_path=d/'shop.jsonl')
    if '--check' in sys.argv:
        print("PREFLIGHT PASS",initial, cfg.ui_build_profile, model.observation_space,flush=True)
        return
    assert not (d/'model_dir.txt').exists()
    assert not (d/'stop.request').exists()
    out=Path(mkdtemp(prefix=datetime.now().strftime('online-learning-%Y%m%d-%H%M%S-boss-only-'),dir=SOURCE.parent.parent))
    shutil.copy2(SOURCE,out/'baseline.zip')
    assert digest(out/'baseline.zip')==digest(SOURCE)
    atomic_json(out/'settings.json',dict(source=str(SOURCE),sha256=digest(SOURCE),policy_hash=initial,seconds=BUDGET,
                rollout=ROLLOUT,minibatch=64,lr=2e-5,epochs=4,training='live boss or elite only',regular='frozen'))
    model.set_logger(configure(str(out/"logs"),["stdout","csv"]))
    # Load both policies before releasing the existing game connection.
    latest=json.loads((PREV/'watch.jsonl').read_text().splitlines()[-1])
    assert time.time()-(PREV/'watch.jsonl').stat().st_mtime<30
    print("Switching from evaluation",latest['trial'],latest['wave'],out,flush=True)
    verify = "Get-ScheduledTask -TaskName '"+TASK+"' | ForEach-Object { if ($_.State -ne 'Running' -or $_.Actions[0].Arguments -ne '-B "+str(PREV/'eval_slide.py')+"') {exit 2}; Stop-ScheduledTask -TaskName $_.TaskName -ErrorAction Stop }"
    subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',verify],check=True)
    (d/'model_dir.txt').write_text(str(out))
    time.sleep(.3)
    game=BrotatoApiEnv(cfg,vectorizer=EconomyVectorizer(),state_hz=24)
    game.ui_controller=shop
    game.reward_engine=ApiRewardEngine(late_wave_focus=True)
    focus=BossEnv(game,frozen,out)
    completed=False
    try:
        model.set_env(Monitor(focus))
        focus.write(mode="connecting")
        try:
            model.learn(total_timesteps=10_000_000,callback=Progress(focus,initial),reset_num_timesteps=True)
        except Finished:
            pass
        completed=True
    finally:
        game.set_training_paused(False)
        game.close()
        path=out/('boss_final.zip' if completed else 'boss_interrupted.zip')
        model.save(str(path))
        focus.latest=str(path)
        focus.write(False,"finished" if completed else "interrupted")
        intact=digest(SOURCE)==digest(out/'baseline.zip') and weights(frozen)==initial
        atomic_json(out/'integrity.json',dict(original_unchanged=intact,trained_policy_sha256=weights(model)))
        assert intact


if __name__=="__main__":
    start()
