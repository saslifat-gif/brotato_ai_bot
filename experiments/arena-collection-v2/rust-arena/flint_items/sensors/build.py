from pathlib import Path
import subprocess
D=Path(__file__).resolve().parent
LIB=D.parents[1]/'target/sensors8751/sensors.dll'
if __name__=='__main__':
    LIB.parent.mkdir(exist_ok=True,parents=True)
    zig=D.parents[2]/'.builder-compiler/ziglang/zig.exe'
    subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-O3','-std=c++17','-fno-exceptions','-fno-rtti',
        '-ffp-contract=off','-fno-fast-math','-mfma','-shared',D/'sensors.cpp','-o',LIB],cwd=LIB.parent,check=True)
