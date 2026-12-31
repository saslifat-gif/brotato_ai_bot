"""Offline Ghost Flint scoring subprocess. No W&B, bridge, optimizer or save access."""
import json, sys, time
from collections import Counter
from statistics import mean
import flint_trial as f
from flint_train import make,record,SOURCE
from flint_trial import r,torch,tune,Flint,D,digest

SCREEN, HOLD, COUNT = 83110001,83120001,64

class SweepEngine(Flint):
    def setting(self,x,w):
        if w==9 and x.setting is not None:
            v=x.setting
            return (v['radius'],v['orbit'],v['risk'],v['inertia'],2.,v['lookahead'])
        return super().setting(x,w)


def game(seed,cfg=None):
    x=make(seed,False)
    x.setting=cfg
    return x


def advance(engine,games,w):
    rows,_=engine.combat(games,w)
    for x,row in zip(games,rows):
        x.log.append(dict(tiers=[t+1 for _,t in x.build.weapons],
                          **{key:int(row[key]) for key in ('ticks','damage','kills','income','bonus')}))
        r.finish_wave(x,row)
    live=[x for x in games if x.phase!='done']
    r.menus(engine,live)
    return live


def screen(engine,openings,cfg):
    # combat() copies opening state, spawn queues and RNG to the native lanes.
    # Do not advance Python's campaign objects past the opening during search.
    for x in openings:x.setting=cfg
    rows,_=engine.combat(openings,9)
    rows=[dict(seed=x.seed,**{k:int(row[k]) for k in ('status','damage','income','kills','ticks')})
          for x,row in zip(openings,rows)]
    wins=sum(q['status']==2 for q in rows)
    stats=dict(clears=wins,n=len(rows),survival=wins/len(rows),
               calls=sum(q['ticks'] for q in rows),
               **{k:mean(q[k] for q in rows) for k in ('damage','income','kills')})
    return dict(metrics=stats,rows=rows)


def holdout(engine,cfg):
    # The settings are fixed before entering the holdout. Count every run,
    # including deaths before the first policy difference on wave 9.
    games=[game(seed,setting) for seed in range(HOLD,HOLD+COUNT) for setting in (None,cfg)]
    active=games
    for w in range(1,21):
        if not active:break
        active=advance(engine,active,w)
        if w in (4,8,9,11,14,17,20):
            live=Counter('baseline' if x.setting is None else 'swept' for x in games
                         if x.phase!='done' or x.outcome!='death')
            print(f"Test W{w:02d} | original {live['baseline']}/64 | swept {live['swept']}/64",flush=True)
    assert not active
    before,after=[list(map(record,games[i::2])) for i in range(2)]
    for a,b in zip(before,after):
        assert a['seed']==b['seed'] and a['waves'][:8]==b['waves'][:8]
    def report(rows):
        return dict(wins=sum(x['outcome']!='death' for x in rows),n=len(rows),
            w9_reached=sum(x['wave']>=9 for x in rows),w9_clears=sum(x['wave']>9 for x in rows),
            deaths=Counter(x['wave'] for x in rows if x['outcome']=='death'),
            mean_wave=mean(x['wave'] for x in rows),moves=sum(x['ticks'] for x in rows),
            shop_calls=sum(x['shop_calls'] for x in rows))
    gained=sum(a['outcome']=='death' and b['outcome']!='death' for a,b in zip(before,after))
    lost=sum(a['outcome']!='death' and b['outcome']=='death' for a,b in zip(before,after))
    return dict(original=report(before),swept=report(after),gained=gained,lost=lost,
                seed_range=[HOLD,HOLD+COUNT-1],before=before,after=after)


def reply(data):
    print('RESULT '+json.dumps(data,separators=(',',':'),allow_nan=False),flush=True)


@torch.no_grad()
def main():
    meta=json.loads((SOURCE/'trained/trained.json').read_bytes())
    assert all(digest(SOURCE/'trained'/k)==v for k,v in meta['hashes'].items())
    assert set(meta['train_seeds']).isdisjoint(range(SCREEN,HOLD+COUNT))
    tune.rank=f.score
    engine=SweepEngine(128,6,{'loud':SOURCE})
    try:
        all_games=[game(seed) for seed in range(SCREEN,SCREEN+128)]
        openings=all_games
        for w in range(1,9):
            openings=advance(engine,openings,w)
            if w in (1,4,8):print(f'Screen W{w:02d}: {len(openings)}/128 alive',flush=True)
        assert all(x.battle.wave==9 for x in openings) and len(openings)>10
        baseline=screen(engine,openings,None)
        reply(dict(baseline=baseline,weights=meta['hashes'],fallback=False,
                  arena='offline-roster-builds-v1',backend=digest(D/'combat_v2.dll'),
                  prefix_steps=sum(q['ticks'] for x in all_games for q in x.log),
                  prefix_shops=sum(x.build.trial_calls for x in all_games)))
        for line in sys.stdin:
            msg=json.loads(line)
            if msg['op']=='trial':
                reply(screen(engine,openings,msg['config']))
            elif msg['op']=='test':
                if baseline!=screen(engine,openings,None):
                    raise RuntimeError('Wave 9 replay did not reset')
                reply(holdout(engine,msg['config']))
                break
            else:raise ValueError('Unknown operation')
    finally:engine.close()

if __name__=='__main__':main()
