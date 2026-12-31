"""Passive reconstruction; not a new native attempt or an exact trace of model outputs."""
from pathlib import Path
from collections import Counter
import json,gzip,statistics
import adapter as ad
import torch
import numpy as np
D=ad.D.parent/'match-046'
out=ad.R/'runs/flint-046-forecast'
def rows(name):
    with gzip.open(D/(name+'.jsonl.gz')) as fp:return [json.loads(x) for x in fp]
def wave(s):return int(s['wave']['number'])
def left(s):return s['wave']['time_left']
def main():
    out.mkdir(exist_ok=False)
    samples=rows('samples')
    hits=rows('hits')
    end=rows('wave-end')
    events=[x['frames'][-1] for x in hits]
    assert ad.pins()==ad.read(D/'settings.json')['weights']
    assert sum(json.loads(x)['hits'] for x in (D/'waves.jsonl').read_bytes().splitlines())==len(events)
    model=ad.Movement()
    model.jepa.eval()
    torch.manual_seed(276)
    raw=model.jepa.predict
    risks=[]
    def probe(x,h,near):
        z=raw(x,h,near)
        risks.append(model.jepa.readout(z).sigmoid().flatten().tolist())
        return z
    model.jepa.predict=probe
    # Regular recorder sample every twelfth step. Use only prior packets,
    # never pre-hit windows to fill holes. Historical features are approximate.
    sequence=[]
    for s in samples:
        w=wave(s)
        prev=sequence[-1]['a'] if sequence and w==sequence[-1]['w'] else 0
        model.predict(s,prev)
        last=model.past[-1]
        model.past.extend(last for _ in range(11))
        a=s['applied']
        targets=[j for j,h in enumerate(events) if wave(h)==w and 0<=left(s)-left(h)<1.]
        sequence.append(dict(w=w,tick=s['tick'],left=left(s),a=a,risk=risks[-1][a],targets=targets))
    # Exclude right-censored negatives. If a hit occurred during the horizon,
    # the binary outcome is known even when it ended a run.
    cutoff=left(events[-1])
    scored=[q for q in sequence if q['targets'] or q['left']>=(1+cutoff if q['w']==8 else 1)]
    pos=[q for q in scored if q['targets']];neg=[q for q in scored if not q['targets']]
    def avg(a):return statistics.mean(x['risk'] for x in a)
    # Separate diagnostic: true constant-action stretches with full-density
    # evidence. Their selection is not representative of the match.
    holds=[]
    for i,s in enumerate(end):
        window=end[i:i+25]
        if len(window)==25 and wave(window[-1])==wave(s) and len(set(x['applied'] for x in window[:-1]))==1 and .9<=left(s)-left(window[-1])<=1.1:
            holds.append((wave(s),s['tick']))
    stats=dict(samples=len(samples),scored=len(scored),hit_windows=len(pos),events=len(events),
        positive_mean=avg(pos),negative_mean=avg(neg),over_half_hit=sum(q['risk']>=.5 for q in pos),
        over_half_nohit=sum(q['risk']>=.5 for q in neg),event_coverage=sorted(set(i+1 for q in pos if q['risk']>=.5 for i in q['targets'])),
        same_action_dense_segments=len(holds),
        brier=statistics.mean((q['risk']-bool(q['targets']))**2 for q in scored),
        auroc=statistics.mean((x['risk']>y['risk'])+.5*(x['risk']==y['risk']) for x in pos for y in neg),
        labels='Replayed sparse snapshots, actual initial applied action, subsequent policy moves may change. Not a counterfactual validation.',
        jepa=ad.sha(ad.W/'jepa.pt'))
    (out/'diagnostic.json').write_text(json.dumps(dict(stats=stats,scored=scored),indent=1))
    print(stats)
    for x in pos:print(x['w'],round(x['left'],2),x['a'],round(x['risk'],3),x['targets'])
if __name__=='__main__':main()
