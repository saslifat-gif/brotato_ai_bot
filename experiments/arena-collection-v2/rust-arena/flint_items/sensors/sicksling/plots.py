"""Local-only W&B observer. Consumes only aggregate metrics for policy-only runs."""
import os,json,time,sys,csv,math
from pathlib import Path
os.environ.update(WANDB_MODE='offline',WANDB_DISABLE_CODE='true',WANDB_DISABLE_GIT='true',
                  WANDB_SILENT='true',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
import wandb,psutil
D=Path(__file__).resolve().parents[3]/'runs/sling-validation-95110001'
KEYS=['win_rate','mean_wave','w6_survival','w9_survival']
TITLES=['Danger 5 campaign win rate','Mean wave reached','Wave 6 survival','Wave 9 survival']
def read(name):return json.loads((D/name).read_bytes())
def flat(row):
    r=row['metrics']
    out={'generation':row['generation'],'n':r['n']}
    for k in KEYS:
        lo,hi=r['ci95'][k]
        assert lo<=r[k]+1e-10 and hi>=r[k]-1e-10
        out.update({k:r[k],k+'_low95':lo,k+'_high95':hi})
    return out
def draw(records):
    x=[r['generation'] for r in records]
    fig,panels=plt.subplots(2,2,figsize=(12,7.4),layout='constrained')
    fig.suptitle('Sick + Slingshot   /   Joint validation by checkpoint',fontsize=17,fontweight='bold',color='#192d47')
    for ax,k,title,col in zip(panels.flat,KEYS,TITLES,['#006b84','#5943a9','#137556','#a34315']):
        y=[r[k] for r in records];lo=[r[k+'_low95'] for r in records];hi=[r[k+'_high95'] for r in records]
        ax.set_title(title,loc='left',fontsize=12,fontweight='bold',color='#192d47')
        ax.fill_between(x,lo,hi,color=col,alpha=.15)
        ax.plot(x,y,'o-',color=col,lw=2,ms=5)
        ax.errorbar(x,y,yerr=[[max(0,a-b) for a,b in zip(y,lo)],[max(0,b-a) for a,b in zip(y,hi)]],
            fmt='none',ecolor=col,capsize=4,alpha=.8,lw=1.2)
        ax.set_xlim(.6,max(2.4,x[-1]+.6));ax.set_xlabel('Checkpoint')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=12))
        if k!='mean_wave':
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.set_ylim(0,min(1.,max(.10,math.ceil(max(hi)*11)/10)))
        else:ax.set_ylim(max(1,min(lo)-.5),min(20,max(hi)+.5))
        ax.grid(axis='y',alpha=.22);ax.spines[['top','right']].set_visible(False)
    fig.supxlabel('256 fixed offline campaigns per point   |   95% pointwise intervals: Wilson for rates, Student t for mean wave',fontsize=10,color='#465668')
    fig.savefig(D/'pending.png',dpi=115)
    plt.close(fig)
    os.replace(D/'pending.png',D/'validation.png')
    with (D/'pending.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    os.replace(D/'pending.csv',D/'validation.csv')
def main(pid):
    proto=read('protocol.json')
    conf={'selection':proto['rule'],'validation_seeds':256,'test_seeds':1000,'intervals':proto['ci'],'survival':proto['survival']}
    with wandb.init(project='sick-sling-local',name='Sick Slingshot large multi-task D5 no MPC 256',group=D.name,mode='offline',
         dir=str(D),config=conf,save_code=False,settings=wandb.Settings(x_disable_stats=True,console='off',silent=True)) as run:
        assert run.offline
        run.define_metric('generation')
        run.define_metric('validation/*',step_metric='generation')
        print('W&B offline',run.id,run.dir,flush=True)
        points=[];ntrain=0
        training=D.parent/'sling-mtl-94910001'
        while True:
            while (training/f'batch-{ntrain+1:02}'/'checkpoint.json').exists():
                ntrain+=1
                tr=json.loads((training/f'batch-{ntrain:02}'/'checkpoint.json').read_bytes())
                metrics={'train/'+k:v for k,v in tr['metrics'].items() if isinstance(v,(float,int))}
                metrics.update({'delta/'+k:v for k,v in tr['delta'].items()})
                metrics.update({'loss/'+k:v for k,v in zip(['direction','harm','kills','collection','shop','survive'],tr['train']['loss'])})
                run.log(dict(metrics,training_steps=tr['steps'],batch=ntrain))
                print('Logged training batch',ntrain,flush=True)
            data=read('validation.json') if (D/'validation.json').exists() else []
            for q in data[len(points):]:
                r=flat(q)
                assert r['generation']==len(points)+1 and r['n']==256
                points.append(r);draw(points)
                metrics={'validation/'+k:v for k,v in r.items() if k!='generation'}
                run.log(dict(metrics,generation=r['generation'],training_steps=q['steps'],
                    chart=wandb.Image(str(D/'validation.png'),caption='Validation with 95% confidence intervals')))
                print('Logged G',r['generation'],'wins',q['metrics']['wins'],'/256',flush=True)
            if (D/'final.json').exists() and len(points)==len(read('validation.json')):
                result=flat(read('final.json'))
                assert result['n']==1000
                run.log({'final/'+k:v for k,v in result.items()})
                print('Final test logged separately.',flush=True)
                return
            if not psutil.pid_exists(pid):
                if (D/'final.json').exists():continue
                print('Worker exited before final; partial validation only.',flush=True)
                return
            time.sleep(4)
if __name__=='__main__':main(int(sys.argv[1]))
