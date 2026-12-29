"""Estimate reserve opportunity cost from completed Slingshot trajectories."""
from itertools import groupby
import json
from pathlib import Path

from brotato_ai.domain.streamer import FULL_BALANCE, payout
from tools.launch.control_timing import samples
from tools.launch.streamer_review import replay


def payments(session):
    m=session/'match-001'
    with (m/'combat.jsonl').open() as f:
        eligible={r['wave'] for r in map(json.loads,f)
                  if r['wave']>=5 and 4<=len(r['weapons'])<=6 and
                  all(x['id']=='weapon_slingshot' for x in r['weapons'])}
    if not eligible:
        return []
    rates=[]
    for w,rs in groupby(samples(m/'control-timing.jsonl'),key=lambda r:r['wave']):
        if w not in eligible:
            continue
        review=replay(list(rs))
        if review['seconds']>=15 and review['gaps']==0:
            rates.append(dict(wave=w,seconds=review['seconds'],matches=review['matches']))
    return rates


def value(cap,periods):
    """One-minute marginal income against mobility and moving attack penalties.

    Sample the same pre-sale wallets for every candidate. Price 100 materials
    as one early wave's pickup budget. Credit no stats for purchases made
    below the old reserve. Reroll and starter budgets remain separate.
    """
    scores=[]
    for r in periods:
        seconds=min(60,round(60*r['matches']/r['seconds']))
        for wallet in (120,210,320,450,600,834):
            held=min(wallet,cap)
            scores.append(-.50*(held//30)/100+.40*(payout(held,seconds)-held//15)/100)
    return sum(scores)/len(scores)


def fit_budget(root,names):
    # Hold out the newest game with usable observations. Short openings
    # without four Slingshots carry no new evidence about a reserve.
    observed=[(name, rows) for name in names if (rows:=payments(root/name))]
    # The linked opening simulation evaluates reserves in shops 5–7.
    # The regular reserve governs waves 9 onward when movement dominates.
    late=[(name,[r for r in rows if r['wave']>=9]) for name,rows in observed
          if any(r['wave']>=9 for r in rows)]
    if len(late)>=2:
        observed=late
    if len(observed)<2:
        return dict(cap=FULL_BALANCE,fit=[],test=[])
    held_out,test=observed[-1]
    fit=[r for _,rows in observed[:-1] for r in rows]
    caps=(FULL_BALANCE,420,210,100,50)
    trained=max(caps,key=lambda c:value(c,fit))
    baseline=value(FULL_BALANCE,test)
    score=value(trained,test)
    return dict(cap=trained if score>baseline else FULL_BALANCE,fit=fit,test=test,
                first_wave=9 if len(late)>=2 else 5,
                chosen=trained,before=baseline,after=score,held_out=held_out)
