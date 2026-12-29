"""Expose batched decisions in the offline simulation, without changing physics."""
from pathlib import Path
import subprocess
native=Path(__file__).resolve().parents[3]/'native'
source=(native/'bull_continuous.c').read_text()
def section(text,left,right):
    return text[text.index(left):text.index(right,text.index(left))]
init=section(source,'        w->detailed=1;\n        memset(d,0','        for(int t=0;t<ticks && w->hp')
trace=Path('trace.c').read_text()
demo=section(trace,'    // Illustrative compact head','    printf("{\\"wave')
demo=demo.replace('float weights[9*35]={0};','float *weights=e->weights;').replace(',arrivals[2*HZ*90],out[14]','').replace('    for(int i=0;i<sec*HZ;i++){arrivals[2*i]=rates[i/(10*HZ)]/HZ;arrivals[2*i+1]=-1;}','')
source='static const float *penalty;\nstatic float prob[9],roll,stay_bias;\n'+source.replace('z[a]=v; top=fmaxf(top,v);','if(penalty)v-=penalty[a]; if(!a)v+=stay_bias; z[a]=v; top=fmaxf(top,v);').replace('float u=sum*draw(&w->action_rng);','for(int k=0;k<9;k++)prob[k]=(z[k]-(k?z[k-1]:0))/sum;roll=draw(&w->action_rng);float u=sum*roll;')
code=source+'\n'+trace.split('static void run(')[0]+Path('env.c').read_text().replace('/*demo*/',demo).replace('/*init*/',init)
Path('sim.c').write_text(code)
subprocess.run(['cc','-DSTREAMER','-I',str(native),'-O3','-ffast-math','-fPIC','-shared','sim.c','-lm','-o','new.so'],check=True)
Path('new.so').replace('sim.so')
