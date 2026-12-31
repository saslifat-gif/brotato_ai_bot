"""Operator records completed live matches from the isolated fresh marathon only."""
import argparse,datetime,functools,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FILE=ROOT/"live-team/marathon/progress.json"
PROFILE=FILE.parent/"fresh/profile/Brotato"

def check_slot(save):
    require(save.parent.parent==PROFILE and save.name=="save_v3_0.json",
            "Expected fresh marathon profile 1")
    require(read(save.with_name("settings.json"))["current_profile_id"]==0,
            "Marathon profile 1 is not active")

def read(p):
    return json.loads(p.read_bytes())

def require(ok,reason):
    if not ok: raise ValueError(reason)

def native_id(name):
    return functools.reduce(lambda x,y:(33*x+ord(y))%2**32,name,5381)

def native_count(state):
    skipped=state.get("interruptions",[])
    seen={r["match"] for r in state["records"]}
    for item in skipped:
        folder=ROOT/"trial-marathon"/("match-%03d"%item["native_start"])
        require(item["match"]==folder.relative_to(ROOT).as_posix() and item["match"] not in seen
                and read(folder/"interruption.json")==item and not (folder/"verified.json").exists()
                and not (folder/"finish.json").exists(),"Unverified interruption evidence")
        seen.add(item["match"])
    return len(state["records"])+len(skipped)

def record(state,match,save):
    started=datetime.datetime.fromisoformat(state["started"]).timestamp()
    require((match/"settings.json").stat().st_mtime>=started and save.stat().st_mtime>=started,"Pre-marathon record")
    cfg,verified,end,finish=[read(match/name) for name in ("settings.json","verified.json","terminal.json","finish.json")]
    profile=read(save)
    require(profile["data"].get("is_unlock_all_save")==0,"Unlock-all and practice profiles excluded")
    require(profile["data"].get("run_started",0)<=1 or state["records"],"First record must start from a fresh career")
    roster=set(state["roster"])
    unlocked={c for c in roster if native_id(c) in profile["characters_unlocked"]}
    c=cfg["character"]
    require(c in unlocked and c==end["build"]["character_id"],"Character mismatch")
    require(set(state["unlocked"])<=unlocked,"Inconsistent progression")
    require(cfg["settings"]["retry_wave"] is False and verified["retries"]==0 and verified["bridge_retry_disabled"] is True,"Retry enabled")
    require(cfg["settings"]["coop_mode_toggled"] is False and cfg["settings"]["endless_mode_toggled"] is False and all(cfg["settings"]["enemy_scaling"][k]==1 for k in ("damage","health","speed")),"Nonstandard settings")
    require(verified["danger"]==cfg["difficulty"],"Difficulty mismatch")
    key=match.relative_to(ROOT).as_posix()
    require(all(r["match"]!=key for r in state["records"]),"Already recorded")
    win=(verified["victory"] is True and verified["native_win_marker"] is True and verified["wave"]==verified["native_waves"]==20 and finish["native_victory"] is True and finish["outcome"]=="victory" and end["victory"] is True and end["phase"]=="victory" and end["dead"] is False)
    lost=(verified["victory"] is False and finish["outcome"]=="death" and end["victory"] is False and end["dead"] is True)
    require(win or lost,"Missing native result or interrupted match")
    require(profile["data"]["run_started"]==native_count(state)+1,"Native run count differs from ledger")
    require(profile["data"]["run_won"]==sum(r["victory"] for r in state["records"])+int(win),
            "Native win count differs from ledger")
    require(save.stat().st_mtime>=(match/"settings.json").stat().st_mtime,"Save predates this match")
    require(read(save.with_name("run_v3_0.json"))["current_run_state"]["has_run_state"] is False,
            "Native run is still active")
    cleared=set(state["cleared"])
    if win and cfg["difficulty"]==6: cleared.add(c)
    state["records"].append(dict(match=key,character=c,danger=cfg["difficulty"],victory=win,unlocked=len(unlocked)))
    state.update(unlocked=sorted(unlocked),cleared=sorted(cleared))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live-match",type=Path)
    parser.add_argument("--isolated-save",type=Path)
    args=parser.parse_args()
    state=read(FILE)
    if args.live_match or args.isolated_save:
        require(args.live_match and args.isolated_save,"Supply both live match and corresponding isolated profile save")
        match,save=args.live_match.resolve(),args.isolated_save.resolve()
        require(ROOT in match.parents,"Expected project-local match")
        check_slot(save)
        from builder_marathon_audit import audit
        cfg=read(match/"settings.json")
        require(match.parent==ROOT/"trial-marathon","Unexpected recording folder")
        pins=read(match.parent/"preflight/settings.json")["weights"]
        review=audit(match,cfg["difficulty"],cfg["character"],pins)
        native=(match/"native.log").read_bytes()
        require(save.with_name("log.txt").read_bytes().startswith(native),"Isolated native log does not match")
        before=set(state["unlocked"])
        record(state,match,save)
        review["newly_counted"]=sorted(set(state["unlocked"])-before)
        review["kills"]=read(match/"verified.json")["total_kills"]
        event=dict(time=datetime.datetime.now().astimezone().isoformat(),
                   match_id=match.relative_to(ROOT).as_posix(),role="Live Operator",source="live",
                   model_version=pins,event="Native result verified",evidence=review,
                   next_action="Check broadcast status and next unlocked difficulty. Retain Champion.")
        temp=FILE.with_suffix(".tmp")
        temp.write_text(json.dumps(state,indent=2),encoding="utf8")
        os.replace(temp,FILE)
        with (FILE.parent.parent/"events.jsonl").open("a",encoding="utf8") as stream:
            print(json.dumps(event),file=stream)
        print(json.dumps(review))
    print("Unlocked %d/%d | Nightmare %d/%d"%(len(state["unlocked"]),len(state["roster"]),len(state["cleared"]),len(state["roster"])))
