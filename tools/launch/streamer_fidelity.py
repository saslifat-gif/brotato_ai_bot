"""Measure elite trajectory and physical contact error on recorded player routes."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from tools.launch import bull_continuous as sim
from tools.launch.streamer_elites import metadata,tracks,RADII
from tools.launch.streamer_shop import RUNS
from v4.practice.runtime import atomic_json
from v4.live_storage import open_log


def samples(name,ticks):
    m=RUNS/name/'match-001'
    combat=defaultdict(list)
    with (m/'combat.jsonl').open() as f:
        for r in map(json.loads,f):
            for b in r['elites']:
                combat[r['wave'],b['id']].append((r,b))
    series=defaultdict(list)
    with open_log(m/'decisions.jsonl') as f:
        for r in tracks(json.loads(line) for line in f if b'"threats"' in line):
            series[r['wave'],r['name']].append(r)
    for key,seq in series.items():
        if not combat[key]:
            continue
        times=np.array([r['time'] for r in seq])
        positions=np.array([(*r['player'],*r['position']) for r in seq])
        for i in range(0,len(seq),6):
            tr=seq[i]
            t=times[i]+np.arange(1,ticks+1)*1000/sim.HZ
            end=np.searchsorted(times,t[-1])
            if end>=len(times) or np.diff(times[i:end+1]).max()>120:
                continue
            prior=[pair for pair in combat[key] if pair[0]['time']<=times[i]]
            if not prior:
                continue
            c,b=prior[-1]
            x,y=tr['player']
            ex,ey=tr['position']
            row=np.zeros(219,'f')
            row[:20]=(key[0],c['width'],c['height'],x,y,100,100,450,0,0,0,1,0,1,0,0,1,0,0,
                      c['left']-(times[i]-c['time'])/1000)
            row[21:23]=(24,300)
            row[24:32]=(ex-x,ey-y,*tr['velocity'],b['hp'],RADII.get(key[1],40),15,
                        {'croc':4,'predator':4,'invoker':3}.get(key[1],0))
            row[195:207]=metadata(tr,0,b['max_hp'])
            path=np.stack([np.interp(t,times,p) for p in positions.T],axis=1)
            yield key[1],row,path


def measure(lib,cases):
    kinds,rows,paths=zip(*cases)
    rows=np.stack(rows)
    paths=np.stack(paths)
    player=np.ascontiguousarray(paths[:,:,:2],np.float32)
    truth=paths[:,:,2:]
    def evaluate(use_elites):
        batch=rows.copy()
        if not use_elites:
            batch[:,195:]=0.
        worlds=sim.initialize(lib,batch,271)
        out=np.empty_like(player)
        lib.probe_route(worlds,len(batch),player,player.shape[1],out)
        error=np.linalg.norm(out-truth,axis=2)
        # Compare body overlap, independent of armor, dodge and immunity.
        threshold=21+rows[:,29,None]
        observed=np.linalg.norm(truth-player,axis=2)<threshold
        predicted=np.linalg.norm(out-player,axis=2)<threshold
        def stats(which):
            a,b=observed[which,:12].any(1),predicted[which,:12].any(1)
            return dict(samples=int(which.sum()),error_250ms=float(error[which,5].mean()),
                        error_500ms=float(error[which,11].mean()),error_1s=float(error[which,23].mean()),
                        actual=int(a.sum()),detected=int((a&b).sum()),false_alarm=int((~a&b).sum()))
        return dict(all=stats(np.ones(len(kinds),bool)),
                    **{k:stats(np.array(kinds)==k) for k in sorted(set(kinds))})
    return dict(baseline=evaluate(False),elite=evaluate(True))


def run(out,names):
    out.mkdir(parents=True,exist_ok=False)
    lib=sim.build(out,streamer=True)
    cases=[item for name in names for item in samples(name,24)]
    if not cases:
        raise ValueError('No complete elite tracks in these games')
    report=dict(games=names,**measure(lib,cases))
    atomic_json(out/'fidelity.json',report)
    print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('games',nargs='+')
    args=parser.parse_args()
    run(args.out,args.games)
