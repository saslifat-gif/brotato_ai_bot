"""Independent overlap tests; Match 046 inputs are never passed to a trainer."""
from volume_model import names,api,VOL,ROOT,sw,ct,I,VLIB,digest,save
import gzip,json,math,random,collections
from common_arena.encounters import reference

def dist2(x,y,dx,dy,t):
    return max(0,abs(x+t*dx)-72)**2+max(0,abs(y+t*dy)-16)**2

def probe():
    rng=random.Random(89110001)
    api.corner_probe.argtypes=[ct.c_double]*7
    api.corner_probe.restype=I
    count=0
    for i in range(10000):
        x,y,dx,dy=[rng.uniform(-240,240) for _ in range(4)]
        r=rng.uniform(2,74);angle=rng.random()*math.tau
        co,si=math.cos(angle),math.sin(angle)
        result=api.corner_probe(x*co-y*si,x*si+y*co,dx*co-dy*si,dx*si+dy*co,co,si,r)
        # Minimize convex squared distance to the box independently.
        a,b=0.,1.
        for _ in range(65):
            u=(2*a+b)/3;v=(a+2*b)/3
            if dist2(x,y,dx,dy,u)<dist2(x,y,dx,dy,v):b=v
            else:a=u
        assert (dist2(x,y,dx,dy,(a+b)/2)<=r*r)==bool(result),i
        count+=result
    return count

def check():
    data=sw.read(VOL/'geometry.json')['data']
    roster=set()
    for plan in reference(5).values():
        for name,item in plan['templates'].items():
            assert abs(data['enemies'][name][1][-1]-item['radius'])<.001
            roster.add(name)
    assert len(roster)==23 and roster<=set(names)
    assert api.tests()==0 and api.volume_tests(*map(names.index,['charger','bruiser','baby_alien']))==0
    counts=collections.Counter()
    with gzip.open(ROOT.parent/'trial-marathon/match-046/samples.jsonl.gz') as f:
        for line in f:
            q=json.loads(line)
            def circle(item,kind,shape):
                assert item['size_known'] and item['shape']=='circle'
                assert abs(item['radius']-shape[-1])<.001
                counts[kind]+=1
            circle(q['player'],'player',data['player'])
            for e in q['enemies']:circle(e,'enemy',data['enemies'][e['id']][1])
            for e in q['projectiles']:circle(e,'shot',data['shot'])
            for e in q['pickups']:
                assert e['shape']=='rectangle' and [e['width']/2,e['height']/2]==data['item'][2:]
                counts['pickup']+=1
    assert counts['player']==571
    results=dict(dll=digest(VLIB),fixtures=14,match046_dimensions=dict(counts),roster=len(roster),
       random_sweeps=10000,overlaps=probe(),mismatches=0,checks='static dimensions only, not damage event parity')
    print(results)
    save(VLIB.parent/'checks.json',results)
if __name__=='__main__':check()
