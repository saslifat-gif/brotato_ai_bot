"""Compare the two risk heads on exactly the same sparse Match 046 observations."""
from attention import load_policy,inputs,OUT,sw,save,torch,digest
from pathlib import Path
from statistics import mean
import sys
sys.path.insert(0,str(OUT.parents[2]/'trial-marathon/flint046'))
import forecast_check as fc

@torch.inference_mode()
def main():
    assert not (OUT/'replay.json').exists()
    assert fc.ad.pins()==fc.ad.read(fc.D/'settings.json')['weights']
    old=sw.read(fc.out/'diagnostic.json')
    base=fc.ad.Movement()
    # Use the original adapter as a read-only observation encoder. Compute both
    # raw risk heads from its identical x/h/near, before any refiner updates.
    new=load_policy(True)[0].jepa
    risk=[]
    predict=base.jepa.predict
    def probe(x,h,n):
        z=predict(x,h,n)
        risk.append((base.jepa.readout(z).squeeze(-1).sigmoid()[0],new(x,h,n)[0]))
        return z
    base.jepa.predict=probe
    torch.manual_seed(276)
    prior=0;w=0
    reference={q['tick']:q for q in old['scored']}
    rows=[]
    for s in fc.rows('samples'):
        base.predict(s,prior if w==fc.wave(s) else 0)
        last=base.past[-1]
        base.past.extend(last for _ in range(11))
        prior=s['applied'];w=fc.wave(s)
        if s['tick'] not in reference:continue
        q=reference[s['tick']]
        assert (q['w'],q['a'])==(w,prior)
        a,b=[float(v[prior]) for v in risk[-1]]
        assert abs(q['risk']-a)<1e-5
        rows.append(dict(tick=q['tick'],wave=w,action=prior,left=q['left'],targets=q['targets'],jepa=a,transformer=b))
    assert len(rows)==len(reference)==len(old['scored']) and len(risk)==old['stats']['samples']
    pos=[q for q in rows if q['targets']]
    neg=[q for q in rows if not q['targets']]
    def report(k):
        return dict(auroc=mean((x[k]>y[k])+.5*(x[k]==y[k]) for x in pos for y in neg),
            brier=mean((q[k]-bool(q['targets']))**2 for q in rows),
            mean_before_hit=mean(q[k] for q in pos),mean_other=mean(q[k] for q in neg),
            false_alarms=sum(q[k]>=.5 for q in neg),positive_flags=sum(q[k]>=.5 for q in pos))
    metrics={k:report(k) for k in ('jepa','transformer')}
    assert abs(metrics['jepa']['auroc']-old['stats']['auroc'])<1e-6
    print(len(rows),len(pos),len(neg),metrics)
    print('Last warning:',pos[-1])
    save(OUT/'replay.json',dict(metrics=metrics,predictions=rows,checkpoints=sw.read(OUT/'manifest.json')['candidate'],
        fallback=False,script=digest(Path(__file__)),calls=len(risk),
        note='Sparse replay with repeated historical observations, not actual online outputs. Real actions change; archive labels assume constant direction.'))
if __name__=='__main__':main()
