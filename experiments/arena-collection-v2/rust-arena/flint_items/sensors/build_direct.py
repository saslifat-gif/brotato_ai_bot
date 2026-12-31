"""Build the standalone MPC with the same observation and collision libraries."""
from pathlib import Path
import subprocess
D=Path(__file__).resolve().parent
T=D.parents[1]/'target/direct8761'
M=D.parents[2]/'mpc-trial/tools/boss_lab/transformer_mpc'
src=M/'source/builder-calibration'
if __name__=='__main__':
    T.mkdir(exist_ok=True,parents=True)
    zig=D.parents[2]/'.builder-compiler/ziglang/zig.exe'
    subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-O3','-ffp-contract=off','-fno-fast-math','-mfma',
        '-DSTREAMER','-I'+str(M/'mpc'),'-I'+str(M/'jepa'),'-I'+str(src/'tools/boss_lab/boss_paths'),
        '-I'+str(src/'native'),'-shared',D/'direct.c','-o',T/'planner.dll'],cwd=T,check=True)
