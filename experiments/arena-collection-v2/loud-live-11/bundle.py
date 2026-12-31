"""Create source and Windows bundles with validated results."""
from report import *
def package(groups):
    export(groups)
    source=D.parent/'offline-wr-campaign11-fast'
    orig=D.parent/'offline-wr-campaign11-target90'
    weights=source/'runs/matched64/trained'
    assert digest(D/'combat.dll')==digest(orig/'combat.dll')
    assert all(digest(D/'common_arena'/n)==v for n,v in read(D/'source.json').items())
    assert (D/'combat.cpp').read_bytes()==(orig/'combat.cpp').read_bytes()
    assert read(D/'physics.json')['ticks']>3000
    experiments=[read(D/'trials'/name/'results.json') for name in groups]
    used=set(read(weights/'trained.json')['train_seeds'])
    for e in experiments:
        ids=set(range(e['start'],e['start']+e['count']))
        assert not used.intersection(ids)
        used.update(ids)
    files=[*sorted(D.glob('*.py')),*sorted(D.glob('*.cpp')),D/'source.json',D/'README.md',*sorted((D/'common_arena').glob('*.py'))]
    files.extend([D/'audit.json',D/'physics.json',D/'campaigns.csv',D/'summary.json',*D.glob('drill*.json'),*D.glob('compare*.json')])
    for name in groups:files.append(D/'trials'/name/'results.json')
    mapping={p.relative_to(D).as_posix():p for p in files}
    binaries={p.name:p for p in [D/'combat.dll',D/'turn.dll',*D.glob('route*.dll')]}
    binaries['weights/trained.json']=weights/'trained.json'
    for f,h in read(weights/'trained.json')['hashes'].items():
        assert digest(weights/f)==h
        binaries['weights/'+f]=weights/f
    manifest={k:digest(v) for k,v in (mapping|binaries).items()}
    (D/'manifest.json').write_text(json.dumps(manifest,indent=2))
    mapping['manifest.json']=D/'manifest.json'
    for kind,items in [('source',mapping),('windows',mapping|binaries)]:
        archive=D/f'Loud-SMG-{kind}.zip'
        with zipfile.ZipFile(archive,'w',8) as z:
            for k,p in items.items():z.write(p,k)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            assert all(z.read(k)==p.read_bytes() for k,p in items.items())
        print(archive.name,archive.stat().st_size,digest(archive),flush=True)
if __name__=='__main__':package(sys.argv[1:] or ['pilot','sweep','evaluation','burst','validation'])
