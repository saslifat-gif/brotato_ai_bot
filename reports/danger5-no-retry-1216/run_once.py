"""Single fresh run of the frozen policies. Full game restart only before wave one."""
import json, os, sys, time, hashlib, traceback
from collections import Counter
from pathlib import Path

from common import (d,root,run,Live,load_config,BrotatoApiEnv,load_temporal_checkpoint,torch,
                    key, tracked)
from routing import branch
from encounters import targets
from economy import EconomyVectorizer
from v4.reward import ApiRewardEngine
import numpy as np

practice=root/"reports/danger5-horde-focus-1216"
models=Path((practice/"model_dir.txt").read_text())
os.environ["BROTATO_V4_LATE_WAVE_FOCUS"]="1"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def weights(policy):
    h=hashlib.sha256()
    for param in policy.policy.state_dict().values():
        h.update(param.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def save_json(name,data):
    tmp=d/(name+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=True,default=str))
    tmp.replace(d/name)

def wave(s):
    return int(s["wave"]["number"])

def log(name,data):
    with (d/name).open("a",encoding="utf8") as f:
        print(json.dumps(data,ensure_ascii=True,default=str),file=f)

def read_build(n):
    try:
        raw=run.read_bytes()
        saved=json.loads(raw.decode("utf8"))["current_run_state"]
        if saved.get("current_wave")!=n or not saved.get("players_data"):
            return None
        pl=saved["players_data"][0]
        data=dict(difficulty=saved["current_difficulty"],character=pl["current_character"],
                  endless=saved.get("is_endless_run"),schedule=saved.get("elites_spawn",[])[:5],
                  weapons=[v["my_id"] for v in pl["weapons"]],items=[v["my_id"] for v in pl["items"]],
                  gold=pl["gold"],stats={k:pl["effects"].get(key(k)) for k in tracked})
        (d/f"shop-{n:02d}.json").write_bytes(raw)
        return data
    except (KeyError,ValueError,TypeError,IndexError,OSError):
        return None

class ReachedShop(Exception):
    pass

class SingleRun(Live):
    active=False
    starts=0
    final_shop=None
    def decide(self,s):
        if self.active:
            if s.get("phase") in ("game_over","victory","menu"):
                return None
            if wave(s)==20 and s.get("phase")=="shop" and not s.get("dead"):
                self.final_shop=s
                raise ReachedShop
        a=super().decide(s)
        if a and a["role"] in ("restart","start","resume"):
            if self.active or a["name"] not in ("CancelButton","RestartButton") or a["id"].startswith("bridge:"):
                raise RuntimeError(f"Unexpected restart action {a['name']}")
            if a["name"]=="RestartButton":
                self.starts+=1
                assert self.starts==1
        return a

def policies(check):
    paths={"frozen":models/"horde_baseline.zip", "boss":models/"boss_final.zip",
           "horde":models/"horde_final.zip"}
    if check:
        for k in ("boss","horde"):
            paths[k]=sorted(models.glob(k+"_[0-9]*.zip"))[-1]
    source=json.loads((models/"settings.json").read_text())
    assert digest(paths["frozen"])==source["original"]
    objects={}
    for k,p in paths.items():
        model=load_temporal_checkpoint(str(p),device="cpu")
        assert model.observation_space.shape==(EconomyVectorizer().observation_size,)
        model.policy.set_training_mode(False)
        model.predict(np.zeros(model.observation_space.shape,np.float32),deterministic=False)
        objects[k]=model
    if not check:
        pre=json.loads((models/"integrity.json").read_text())
        assert pre["original_unchanged"]
        for k in ("boss","horde"):
            assert weights(objects[k])==pre["policy_hashes"][k]
        save_json("weights.json",{k:dict(path=str(p),sha256=digest(p),weights=weights(objects[k])) for k,p in paths.items()})
    return objects

def action(policy,obs):
    return int(policy.predict(obs,deterministic=False)[0].item())

def main():
    check="--check" in sys.argv
    cfg=load_config()
    assert cfg.automate_menus and cfg.safety_shield
    shop=SingleRun(build_profile="ranged_sustain",decision_log_path=d/"shop.jsonl")
    policy=policies(check)
    if check:
        fake=dict(phase="game_over",wave={"number":14},counters={"materials":0},ui={"actions":[
            dict(name=name,id="/root/UI/RetryWave/"+name,enabled=True,role="restart") for name in ("ConfirmButton","CancelButton")]})
        assert shop.decide(fake)["name"]=="CancelButton"
        fake["ui"]["actions"]=[dict(name="RestartButton",id="/root/EndRun/RestartButton",role="restart",enabled=True)]
        assert shop.decide(fake)["name"]=="RestartButton"
        shop.active=True
        assert shop.decide(fake) is None
        print("Evaluation preflight passed",flush=True)
        return
    assert not (d/"started.json").exists()
    env=BrotatoApiEnv(cfg,vectorizer=EconomyVectorizer(),state_hz=24)
    env.ui_controller=shop
    env.reward_engine=ApiRewardEngine(late_wave_focus=True)
    by=Counter()
    results=[]
    build={}
    start=time.time()
    cur={}
    def write(stage,state,kind="",outcome=None):
        player=state.get("player",{})
        data=dict(stage=stage,outcome=outcome,clock=time.strftime("%H:%M:%S"),elapsed=round(time.time()-start),
                  wave=wave(state),time_left=round(state["wave"].get("time_left",0),2),kind=kind,
                  hp=player.get("health"),max_hp=player.get("max_health"),materials=state["counters"]["materials"],
                  current=cur,results=results,steps=dict(by),retries=0,build=build,targets=targets(state))
        save_json("status.json",data)
    try:
        print("Waiting for native restart",flush=True)
        obs,meta=env.reset()
        # Only the native full Restart button can start the scored game.
        while wave(env.last_state)!=1 and not shop.starts:
            s=env.last_state
            obs,_,done,trunc,_=env.step(action(policy[branch(s)],obs))
            if done or trunc:
                obs,meta=env.reset()
        state=env.last_state
        assert wave(state)==1 and shop.starts==1 and state["phase"]=="combat"
        assert state["wave"]["time_left"]>=state["wave"]["duration"]-3
        shop.active=True
        start=time.time()
        save_json("started.json",dict(clock=time.strftime("%H:%M:%S"),wave=state["wave"],hp=state["player"]["health"],
                  materials=state["counters"]["materials"],combat=state.get("combat"),native_restarts=shop.starts,
                  sent=meta.get("ui_sent"),bridge=(env.server.last_hello or {}).get("mod_version")))
        print("Fresh attempt",state["wave"],shop.starts,flush=True)
        last=0
        previous_hp=state["player"]["health"]
        while True:
            s=env.last_state
            n=wave(s)
            kind=branch(s)
            names=targets(s)
            hp=s["player"]["health"]
            if not cur:
                cur=dict(wave=n,steps=0,kind="ordinary",names=[],kills=0,damage=0,low_hp=hp,start_hp=hp,
                         end_hp=hp,max_hp=s["player"]["max_health"],start_cash=s["counters"]["materials"],
                         cash=s["counters"]["materials"],warnings=0,overrides=0,idle=0,reward=0,steps_by={})
                previous_hp=hp
                print("Wave",n,"start",hp,"cash",cur["start_cash"],flush=True)
            if kind!="frozen":cur["kind"]=kind
            if names:cur["names"]=sorted(set(cur["names"]+names))
            cur["kills"]=max(cur["kills"],s["counters"]["kills"])
            cur["cash"]=s["counters"]["materials"]
            cur["damage"]+=max(0,previous_hp-hp)
            cur["low_hp"]=min(cur["low_hp"],hp)
            cur["end_hp"]=hp
            cur["max_hp"]=s["player"]["max_health"]
            previous_hp=hp
            cur["warnings"]+=int(bool(s.get("attack_indicators")))
            cur["steps"]+=1
            cur["steps_by"][kind]=cur["steps_by"].get(kind,0)+1
            by[kind]+=1
            if time.time()-last>=1:
                write("playing",s,kind)
                last=time.time()
            shop_clear=False
            try:
                obs,reward,done,trunc,info=env.step(action(policy[kind],obs))
                after=env.last_state
                cur["overrides"]+=int(bool(info.get("safety_overridden")))
                cur["idle"]+=int(info.get("applied_action")==0)
                cur["reward"]+=float(reward)
            except ReachedShop:
                after=shop.final_shop
                shop_clear=True
                done=trunc=False
            if not (shop_clear or done or trunc or wave(after)!=n):
                continue
            victory=bool(after.get("victory"))
            dead=bool(after.get("dead") or after.get("phase")=="game_over") and not victory
            if dead:
                cur["damage"]+=max(0,previous_hp-after["player"]["health"])
                cur["end_hp"]=0
                cur["low_hp"]=0
                cur["seconds_left"]=s["wave"].get("time_left")
            reached=wave(after)>n and not dead
            win= (n==20 and (victory or shop_clear or reached) and not dead)
            outcome=("clear" if win or reached else "death" if dead else "interrupted")
            cur["outcome"]=outcome
            cur["reward"]=round(cur["reward"],2)
            cur["clock"]=time.strftime("%H:%M:%S")
            results.append(cur.copy())
            log("waves.jsonl",cur)
            print("Wave result",cur,flush=True)
            if reached or shop_clear:
                new_build=read_build(n)
                if new_build:
                    build=new_build
                    assert build["difficulty"]==5 and build["character"]=="character_well_rounded"
                    log("builds.jsonl",dict(wave=n,**build))
            if win or outcome!="clear":
                final="victory" if victory and win else "wave_20_clear" if win else outcome
                write("finished",after if dead else s,kind,final)
                save_json("finish.json",dict(outcome=final,wave=n,actual_phase=after["phase"],actual_wave=wave(after),
                          victory=victory,dead=dead,shop_after_20=shop_clear,retries=0,
                          native_restarts_before_start=shop.starts,scored_steps=dict(by),clock=time.strftime("%H:%M:%S")))
                break
            assert wave(after)==n+1
            cur={}
            last=0
    finally:
        env.close()

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        save_json("error.json",dict(clock=time.strftime("%H:%M:%S"),error=str(exc),trace=traceback.format_exc()[-1500:]))
        raise
