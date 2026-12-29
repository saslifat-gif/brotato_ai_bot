"""Frozen Slingshot shop policy. Only revalue guide-approved stat offers."""
from collections import Counter
from math import isfinite, log
from types import SimpleNamespace
from brotato_ai.domain.streamer import payout
from brotato_ai.ui.smg_survival import stat_changes

FEATURES = ('firepower', 'durability', 'avoidance', 'recovery', 'harvest', 'range',
            'cost', 'lost_income', 'shortfall', 'damage_gap', 'low_hp', 'luck')
RECOVERY_FEATURES = FEATURES + ('on_hit_recovery',)
BURST_FEATURES = RECOVERY_FEATURES + ('burst_survival',)
CHAR = 'character_streamer'
STRUCTURES={'item_turret','item_turret_healing','item_turret_flame','item_turret_laser',
            'item_turret_rocket','item_garden','item_landmines','item_tyler'}


def value_structure(card):
    """Translate Streamer's +2 armor per structure for appraisal only."""
    name=card.get('id','')
    if name not in STRUCTURES or card.get('_structure_credit'):
        return card
    effects=card.get('effects') or ()
    key='effect_'+name.removeprefix('item_')
    if not any(e.get('text_key')==key and e.get('value')==1 for e in effects):
        return card
    return dict(card,effects=[*effects,dict(key='stat_armor',value=2)],_structure_credit=True)


def restore_estimate(stats,build):
    # Approximate 1.5 successful hits per shot including bounces. Limit credit
    # to time spent injured and account for loss of healing at full health.
    count=len(build.weapons)
    attempts=count*60/55*max(.1,1.4+stats['attack_speed']/100)
    per_second=min(10.,1.5*attempts*max(0,stats['lifesteal'])/100)
    per_second+=max(0,stats['hp_regeneration'])/11.25
    wounded=min(30,max(3,4*(build.wave-3)))
    return log(1+wounded*per_second/max(10,build.hp))


def later_build(build):
    """Price a lasting upgrade again after up to six more Slingshot shops."""
    steps=min(6,max(0,10-build.wave))
    if steps==0:
        return build
    guns=tuple(build.weapons)+('weapon_slingshot_1',)*max(0,min(steps,6-len(build.weapons)))
    return SimpleNamespace(wave=build.wave+steps,stats=build.stats,
                           weapons=guns,hp=build.hp+2*steps)


def recovery_change(build,card):
    before=Counter(build.stats)
    after=before.copy()
    after.update(stat_changes(card))
    return restore_estimate(after,build)-restore_estimate(before,build)


def features(build, card, cash, *, recovery=True, burst=False):
    # Relative changes at the same wallet, then account for the material penalties.
    w, s, d = build.wave, build.stats, stat_changes(card)
    fee = card.get('price', 0) if cash is not None else 0
    wallet = max(0, cash or 0)
    balance = max(0, wallet-fee)
    def power(a, money):
        # Moving grants both bonuses. Sample stationary attacks separately in training.
        return (max(1,10+a['ranged_damage'])*max(10,140+a['percent_damage']-money//15)
                *max(10,140+a['attack_speed'])*(1+max(0,min(100,a['crit_chance']))/100))
    def life(a):
        armor = a['armor']
        return max(1,a['max_hp'])/((1-armor/(15+abs(armor)))*(1-min(60,max(0,a['dodge']))/100))
    before = Counter(s)
    before['max_hp'] = build.hp
    after = before.copy()
    after.update(d)
    damage = log(power(after, balance)/power(before, wallet))
    health = log(life(after)/life(before))
    budget = 18+3*w
    income = payout(wallet, 5)-payout(balance, 5) if w < 19 else 0
    base=(damage, health, (d['speed']+wallet//30-balance//30)/100,
            (d['hp_regeneration']+.6*d['lifesteal'])/max(10,build.hp),
            d['harvesting']*min(4,19-w)/100, d['range']/300,
            fee/(100+10*w), income/50, float(len(build.weapons)<6 and balance<budget<=wallet),
            damage*max(0,1-len(build.weapons)/6), health*max(0,1-build.hp/(15+3*w)),d['luck']/100)
    if not recovery:
        return base
    delta=restore_estimate(after,build)-restore_estimate(before,build)
    if not burst:
        return (*base,delta)
    # A short charge sequence can end the wave before sustain pays back.
    # Approximate survival for three hits across a range of raw damage.
    def survives(a):
        armor=a['armor']
        effective=max(1,a['max_hp'])/(1-armor/(15+abs(armor)))
        return min(1.,max(0.,(effective/(3*(w+6))-.65)/.7))
    return (*base,delta,survives(after)-survives(before))


class TradeWeights(tuple):
    """Keep the fitted upgrade calibration with the immutable coefficients."""
    def __new__(cls, values, guide=.4, scale=1., later=0., structures=False, reserve=None):
        obj=super().__new__(cls, values)
        if not (0<=guide<=2 and .5<=scale<=3 and 0<=later<=1):
            raise ValueError('Invalid shop calibration')
        obj.guide=guide
        obj.scale=scale
        obj.later=later
        obj.structures=structures
        if reserve not in (None,50,100,210):
            raise ValueError('Invalid opening reserve')
        obj.reserve=reserve
        return obj


def validate(data):
    names={1:FEATURES,2:RECOVERY_FEATURES,3:BURST_FEATURES}.get(data['schema'])
    if (not names or data['character']!=CHAR or data['features']!=list(names)
            or len(data['weights'])!=len(names) or not all(map(isfinite,data['weights']))):
        raise ValueError('Incompatible shop policy')
    if data.get('budget',{}).get('cap',834) not in (50,100,210,420,834):
        raise ValueError('Invalid Slingshot shop budget')
    cfg=data.get('calibration',{})
    return TradeWeights(data['weights'],cfg.get('guide',.4),cfg.get('scale',1.),cfg.get('later',0.),
                        data.get('structure_armor')==2,data.get('opening_reserve'))


def score(weights, build, card, cash, prior):
    name=card['id']
    recovery=bool(weights) and len(weights)>=len(RECOVERY_FEATURES)
    burst=bool(weights) and len(weights)==len(BURST_FEATURES)
    if (not weights or prior<=0 or build.character!=CHAR or (not recovery and build.wave>10)
            or not any(g.startswith('weapon_slingshot') for g in build.weapons)
            or not name.startswith(('item_', 'upgrade_')) or (cash is not None and not card.get('affordable'))
            or not any(stat_changes(card).values())):
        return prior
    x=features(build,card,cash,recovery=recovery,burst=burst)
    change=sum(a*y for a,y in zip(x,weights))
    # Retain the guide's value for effects the simulator does not price.
    if name.startswith('upgrade_') and isinstance(weights,TradeWeights):
        if burst and weights.later and build.wave<10:
            change+=weights.later*weights[-2]*(recovery_change(later_build(build),card)-x[-2])
        return max(0.,weights.scale*(weights.guide*prior+min(45.,100*change)))
    return max(0.,.4*prior+min(45.,100*change))


def freeze(root,output):
    import json
    from v4.practice.runtime import atomic_json, digest
    base=(root/'models/arena/streamer').resolve()
    pointer=base/'shop-active.json'
    if not pointer.exists():
        return None
    spec=json.loads(pointer.read_bytes())
    path=(root/spec['path']).resolve(strict=True)
    if not path.is_relative_to(base) or digest(path)!=spec['sha256']:
        raise ValueError('Unexpected shop checkpoint')
    policy=json.loads(path.read_bytes())
    validate(policy)
    if policy['validation']['delta']<0:
        raise ValueError('Regressed on held-out offers')
    atomic_json(output/'shop-frozen.json',policy)
    if digest(output/'shop-frozen.json')!=spec['sha256']:
        raise ValueError('Shop policy changed during loading')
    return spec
