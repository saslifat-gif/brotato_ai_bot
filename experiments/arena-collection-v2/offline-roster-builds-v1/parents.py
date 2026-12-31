from runner import CODE as D,root,trial,read,digest,save
import runner as r
import shutil
NAMES='sick mutant apprentice multitasker loud lucky streamer soldier bull well_rounded'.split()
BASE=root/'offline-wr-campaign11-fast/runs/matched64/trained'
def prepare():
    for name in NAMES:
        parent=D/'parents'/name/'trained'
        parent.mkdir(exist_ok=True,parents=True)
        src={f:BASE/f for f in ['temporal.pt','jepa.pt','refiner.pt','wr-shop.pt']}
        if name in NAMES[:4]:
            src={f:root/'offline-five-smg-campaign11'/name/'trained'/f for f in src}
        if name=='well_rounded':
            src={f:root/'offline-wr-smg-transformer-v2'/f for f in src}
        if name=='loud':src={f:root/'loud-live-11/weights'/f for f in src}
        if name=='lucky':
            src={f:root/'offline-lucky-pursuer-fix/pursuer-candidate'/('lucky-shop.pt' if f=='wr-shop.pt' else f) for f in src}
        if name in ('soldier','bull','streamer'):
            base=root/('offline-bull-shop-256k-v1/runtime' if name=='bull' else 'soldier-windows')
            for f in ('temporal.pt','jepa.pt','refiner.pt'):
                src[f]=base/('refine' if f=='refiner.pt' else 'jepa')/f
        paths={}
        pinfile=trial/(('wr-v2' if name=='well_rounded' else name)+'-pins.json')
        for f,p in src.items():
            if pinfile.exists() and (f!='wr-shop.pt' or name not in ['bull','soldier']):
                expected=read(pinfile)
                if not p.exists() or digest(p) not in expected.values():
                    matches=[x for x in (root/'offline-wr-smg-transformer-v2').rglob(f) if digest(x) in expected.values()]
                    if not matches:raise ValueError((name,f,str(p)))
                    p=matches[0]
            paths[f]=str(p.relative_to(root));shutil.copyfile(p,parent/f)
        hashes={f:digest(parent/f) for f in src}
        if name=='streamer':
            assert hashes['jepa.pt']=='220f01062fabd89a7a18b14091d513ccb1d2fe9d61213b74bfc199bd06808468'
            assert hashes['temporal.pt']=='f63527738203254c9a928e67ec48f0d9b993f3ad808131dc448336a1d0774faa'
        save(parent/'trained.json',dict(hashes=hashes,source=paths))
        r.D=parent.parent;r.policies(True)
        print(name,hashes['temporal.pt'][:10],hashes['wr-shop.pt'][:10])
if __name__=='__main__':prepare()
