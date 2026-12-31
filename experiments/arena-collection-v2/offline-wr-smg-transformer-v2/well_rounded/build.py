from pathlib import Path
import os,sys,subprocess,re
d=Path(__file__).resolve().parents[1]
lab=d/'source/builder-calibration/tools/boss_lab/boss_paths'
subprocess.run([sys.executable,str(d/'refine/build.py')],check=True)
s=(lab/'sim.c').read_text()
part=s[s.index('void move_all('):s.index('__declspec(dllexport) void flush_trace')]
(d/'mpc/step.inc').write_text(part.replace('void move_all(', 'void move_mpc(').replace('int a=sample_action(w,env[i].weights);','int a=plan(w,sample_action(w,env[i].weights),i==0);'))
flags=['-O3','-DSTREAMER','-ffast-math','-I../jepa','-I'+str(lab),'-I'+str(d/'source/builder-calibration/native'),'-shared','plan.c','-lm']
if os.name=='nt':
    for file in [lab/'sim.c',*(d/p for p in ['jepa/branches.c','refine/probe.c','boss/boss.c','allwaves/extend.c','mpc/plan.c','mpc/step.inc'])]:
        file.write_text(re.sub('^void ', '__declspec(dllexport) void ',file.read_text(),flags=re.M))
    zig=Path.home()/'Documents/ChatGPT/brotato live/.builder-compiler/ziglang/zig.exe'
    cmd=[os.environ.get('ZIG',str(zig)),'cc','-target','x86_64-windows-gnu',*flags,'-o','plan.dll']
else:
    cmd=['cc','-fPIC','-D__declspec(x)=',*flags,'-o','plan.so']
subprocess.run(cmd,cwd=d/'mpc',check=True)
