from pathlib import Path
import hashlib,os,subprocess,json
D=Path(__file__).resolve().parent
zig=D.parent/'.builder-compiler/ziglang/zig.exe'
def build():
    os.chdir(D)
    assert all(hashlib.sha256((D/'common_arena'/f).read_bytes()).hexdigest()==h for f,h in json.loads(Path('source.json').read_bytes()).items())
    subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-std=c++17','-O3','-fno-exceptions','-fno-rtti','-ffp-contract=off','-fno-fast-math','-mfma','-c','route.cpp','-o','route.o'],check=True)
    subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-shared','route.o','-o','route.dll'],check=True)
    print('built',hashlib.sha256(Path('route.dll').read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':build()
