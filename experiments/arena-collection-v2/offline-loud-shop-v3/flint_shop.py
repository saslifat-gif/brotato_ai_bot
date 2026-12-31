"""Early Loud-only economy overlay. Reads only cards and wallet visible on this page."""
from prior import rank as original

def rank(m,ids,logits,profile):
    b=m.build
    mode=getattr(b,'flint_policy','original')
    if profile!='loud' or mode=='original' or m.wave>8 or len(b.weapons)>=b.limit:
        return original(m,ids,logits,profile)
    def best(legal):
        return original(m,legal,[logits[ids.index(i)] for i in legal],profile)
    if m.phase=='upgrade':
        return best([i for i in ids if i!=4]) if len(ids)>1 else best(ids)
    if m.phase!='shop':return best(ids)
    flints=[i for i in ids if i<4 and m.cards[i]['weapon']=='weapon_ghost_flint']
    if flints:return best(flints)
    budget=12+m.wave
    if mode=='save':
        return best(ids)
    if 4 in ids and (m.fee==0 or (b.cash>=budget+m.fee and m.paid<6)):
        if mode=='search' or len(b.weapons)<min(4,m.wave+1):return 4
    return best(ids)
