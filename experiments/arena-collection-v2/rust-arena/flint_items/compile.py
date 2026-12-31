from pathlib import Path
import subprocess,os
D=Path(__file__).resolve().parent
os.chdir(D)
zig=D.parents[1]/'.builder-compiler/ziglang/zig.exe'
cmd=[zig,'cc','-target','x86_64-windows-gnu']
subprocess.run(cmd+['-std=c++17','-O3','-fno-exceptions','-fno-rtti','-ffp-contract=off','-fno-fast-math','-mfma','-c','items.cpp','-o','items.o'],check=True)
subprocess.run(cmd+['-shared','items.o','-o','items.dll'],check=True)
