from pathlib import Path
import subprocess,sys
D=Path(__file__).resolve().parent
LIB=D.parents[2]/'target/volume8881/volumes.dll'
if __name__=='__main__':
    LIB.parent.mkdir(exist_ok=True,parents=True)
    subprocess.run([sys.executable,'-B',D/'scene_shapes.py'],check=True)
    zig=D.parents[3]/'.builder-compiler/ziglang/zig.exe'
    subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-O3','-std=c++17','-fno-exceptions','-fno-rtti',
        '-ffp-contract=off','-fno-fast-math','-mfma','-shared',D/'sensors.cpp','-o',LIB],cwd=LIB.parent,check=True)
