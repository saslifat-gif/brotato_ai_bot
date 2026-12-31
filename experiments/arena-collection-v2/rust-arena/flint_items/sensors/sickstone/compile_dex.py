from pathlib import Path
import subprocess,hashlib,json
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
OUT=ROOT/'target/sickstone9581'
DLL=OUT/'stone.dll'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    zig=ROOT.parent/'.builder-compiler/ziglang/zig.exe'
    subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-O3','-std=c++17','-fno-exceptions','-fno-rtti',
        '-ffp-contract=off','-fno-fast-math','-mfma','-shared',D/'dex.cpp','-o',DLL],cwd=OUT,check=True)
    (OUT/'pins.json').write_text(json.dumps(dict(dll=sha(DLL),src={p.name:sha(p) for p in D.iterdir()
        if p.suffix in ('.h','.cpp','.inc') or p.name in ('dex_trial.py','dexguide.py','compile_dex.py')}),indent=2))
    print(sha(DLL))
