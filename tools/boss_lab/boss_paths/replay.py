from evaluate import test
from audit import records,Counter,Path,json
import campaign,csv
seed=6039
for legacy in [False,True]:
    campaign.legacy_encounter=legacy
    for v in ('original','combined'):
        rows=test(v,seed,1,seed)
        folder=Path(('old-' if legacy else '')+v)
        with open(f'{folder}-6000.csv') as f:
            expected=[r for r in csv.DictReader(f) if int(r['seed'])==seed]
        assert len(rows)==len(expected)
        for a,b in zip(rows,expected):
            assert all(str(a[k])==z for k,z in b.items()),(a,b)
        folder.mkdir(exist_ok=True)
        (folder/'replay.json').write_text(json.dumps(rows,indent=2))
        for row in rows:
            k=str(row['wave'])+'.json'
            (Path('frames')/k).replace(folder/k)
        print('Recorded',folder,seed,len(rows),rows[-1]['ticks'],flush=True)
