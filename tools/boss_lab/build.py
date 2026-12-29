"""Build the offline batch simulator from the same native code as the trainer."""
from pathlib import Path
import subprocess

native = Path('../../native')
source = (native / 'bull_continuous.c').read_text()


def replace_once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise RuntimeError(f'Check the native simulator integration near {anchor!r}')
    return text.replace(anchor, replacement)


# Borrow the setup block before the campaign's first movement decision.
start = source.index('        w->detailed=1;\n        memset(d,0')
stop = source.index('        for(int t=0;t<ticks && w->hp', start)
env = replace_once(Path('env.c').read_text(), '/*init*/', source[start:stop])
source = replace_once(source, 'z[a]=v; top=fmaxf(top,v);', '''
        if(penalty)v-=penalty[a];
        z[a]=v; top=fmaxf(top,v);''')
source = replace_once(source, 'float u=sum*draw(&w->action_rng);', '''
    for(int k=0;k<9;k++)prob[k]=(z[k]-(k?z[k-1]:0))/sum;
    roll=draw(&w->action_rng);
    float u=sum*roll;''')
declarations = 'static const float *penalty;\nstatic float prob[9],roll;\n'
Path('sim.c').write_text(declarations + source + '\n' + Path('trace.c').read_text() + env)
subprocess.run(['cc', '-DSTREAMER', '-I', str(native), '-O3', '-ffast-math',
                '-fPIC', '-shared', 'sim.c', '-lm', '-o', 'sim.so'], check=True)
