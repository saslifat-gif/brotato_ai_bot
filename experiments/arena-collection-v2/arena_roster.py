"""Cross-check wave 10 source table, simulated binary and sampled native entities."""
from pathlib import Path
import hashlib,json,re,struct
from collections import Counter,defaultdict
from arena_audit import ROOT,OUT,load,write

def main():
    project=Path(__file__).resolve().parents[2]
    header=(project/'native/streamer_roster.h').read_text()
    dll=(project/'tools/boss_lab/boss_paths/sim.dll').read_bytes()
    expected=json.loads((ROOT/'Nightmare-Dots/settings.json').read_text())['weights']['sim.dll']
    assert hashlib.sha256(dll).hexdigest()==expected
    line=next(s for s in header.splitlines() if s.strip().startswith('[10]='))
    table=[list(map(float,entry.split(','))) for entry in re.findall(r'\{([^{}]+)\}',line)]
    ids=['baby_alien','chaser','charger','bruiser','helmet_alien']
    assert [r[0] for r in table]==[0,6,1,4,0]
    encoded=b''.join(struct.pack('<i5f',int(t),*fields) for t,*fields in table)
    assert dll.count(encoded)==1
    observed=defaultdict(dict)
    for f in load('Nightmare-Dots','samples'):
        if f['wave']['number']!=10:
            continue
        for o in f['enemies']:
            observed[o['id']].setdefault(o['runtime_id'],(o['max_health'],o['contact_damage'],o['radius']))
    assert set(observed)==set(ids)
    rows=[]
    for name,(_,_,hp,speed,radius,damage) in zip(ids,table):
        counts=Counter(observed[name].values())
        for (maxhp,contact,r),n in counts.most_common():
            rows.append(dict(enemy=name,unique_first_sightings=n,native_hp=maxhp,arena_hp=hp,
                             native_contact=contact,arena_contact=damage,native_radius=r,arena_radius=radius))
    OUT.mkdir(exist_ok=True)
    write('wave10-roster.csv',rows)

if __name__=='__main__':
    main()
