from pathlib import Path
import hashlib,subprocess,json,sys
D=Path(__file__).resolve().parent
ROOT=D.parent
T=ROOT/'target/collection961'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pins():
    paths=[*sorted((D/'dynamics').glob('*.*')),*sorted((D/'sim').glob('*.rs')),D/'fork.rs',D/'sim.rs',D/'compile.py',D/'bridge.cpp',T/'arena.dll',T/'fork.dll']
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}
if __name__=='__main__':
    T.mkdir(exist_ok=True)
    assert not (T/'pins.json').exists()
    assert (D/'sim.rs').read_text().replace('#[derive(Clone)]\npub struct Arena','pub struct Arena')==(ROOT/'src/sim.rs').read_text()
    for name in ('tests','replay'):assert sha(D/f'sim/{name}.rs')==sha(ROOT/f'src/sim/{name}.rs')
    zig=ROOT.parent/'.builder-compiler/ziglang/zig.exe'
    def run(*args):subprocess.run(list(args),cwd=T,check=True)
    run('rustc','--edition=2021','-O','--test',D/'fork.rs','-o','checks.exe')
    run(str(T/'checks.exe'))
    run('rustc','--edition=2021','--crate-type=cdylib','-O',D/'fork.rs','-o','fork.dll')
    run(zig,'cc','-target','x86_64-windows-gnu','-O3','-std=c++17','-fno-exceptions','-fno-rtti',
        '-ffp-contract=off','-fno-fast-math','-mfma','-shared',D/'bridge.cpp','-o','arena.dll')
    (T/'pins.json').write_text(json.dumps(pins(),indent=2))
