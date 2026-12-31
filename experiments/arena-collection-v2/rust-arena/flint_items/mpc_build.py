"""Build an offline configurable copy of the active receding-horizon planner."""
from pathlib import Path
import subprocess
D=Path(__file__).resolve().parent
M=D.parents[1]/'mpc-trial/tools/boss_lab/transformer_mpc'
T=D.parent/'target/mpc8701'
src=M/'source/builder-calibration'
zig=D.parents[1]/'.builder-compiler/ziglang/zig.exe'
def build():
    T.mkdir(exist_ok=True)
    plan=(M/'mpc/plan.c').read_text()
    # Six tunable scalar MPC costs, not the neural prior or post-routing weights.
    for a,b in [
      ('static int enabled=', 'static float costs[6]={1.4f,.55f,.18f,.12f,1.f,.10f};\n'
       '__declspec(dllexport) void set_costs(const float *v){memcpy(costs,v,sizeof(costs));}\nstatic int enabled='),
      ('direct+continuation<1.4f','direct+continuation<costs[0]'),
      ('0:.55f+fminf(2.4f,-.18f*','0:costs[1]+fminf(2.4f,-costs[2]*'),
      ('if(keep<=.55f)','if(keep<=costs[1])'),
      ('worst+.12f*sum+boundary','worst+costs[3]*sum+costs[4]*boundary'),
      ('+.10f*(a!=b)','+costs[5]*(a!=b)')]:
        assert plan.count(a)==1
        plan=plan.replace(a,b)
    source=(M/'rounded.c').read_text().replace('#include "mpc/plan.c"',plan)
    (T/'planner.c').write_text(source)
    args=[zig,'cc','-target','x86_64-windows-gnu','-O3','-ffp-contract=off','-fno-fast-math','-mfma']
    subprocess.run(args+['-DSTREAMER','-I'+str(M/'mpc'),'-I'+str(M/'jepa'),'-I'+str(src/'tools/boss_lab/boss_paths'),'-I'+str(src/'native'),'-shared','planner.c','-o','planner.dll'],cwd=T,check=True)
    subprocess.run(args+['-std=c++17','-fno-exceptions','-fno-rtti','-shared',D/'mpc_dispatch.cpp','-o','dispatch.dll'],cwd=T,check=True)
if __name__=='__main__':build()
