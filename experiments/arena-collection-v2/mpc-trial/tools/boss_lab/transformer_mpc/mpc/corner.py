import os
from controller import *

seed = 291202
root = ROOT / "allwaves/replay/291202-all"
frames = json.loads("[" + (root / "transformer/frames/15.json").read_text() + "]")
b, ref = load(root / "transformer.csv")[seed]
agent = Guard("all")
agent.init_wave([seed], 15, {seed: b})
start = int(sys.argv[1])
install(True, start)
folder = D / ("corner" + str(start))
(folder / "frames").mkdir(parents=True, exist_ok=True)
os.chdir(folder)
records = []
times = []
nettimes = []
orig = lib.move_mpc


def move(*args):
    stamp = time.perf_counter_ns()
    orig(*args)
    end = time.perf_counter_ns()
    times.append((end - stamp) / 1e6)
    records.append(stats().tolist())


lib.move_all = move


@torch.inference_mode()
def call(x):
    stamp = time.perf_counter_ns()
    out = agent.score(torch.from_numpy(x))[0].numpy()
    nettimes.append((time.perf_counter_ns() - stamp) / 1e6)
    return out


r, d, m = sim.batch([seed], 15, {seed: b}, {seed: sim.schedule(seed)}, call, seed)
fs = json.loads("[" + Path("frames/15.json").read_text() + "]")
assert frames[:start] == fs[:start]
assert (frames[start]["x"], frames[start]["y"], frames[start]["hp"]) == (
    fs[start]["x"],
    fs[start]["y"],
    fs[start]["hp"],
)
print(
    "start",
    start,
    "end",
    len(fs) - 1,
    "damage",
    r[0, 3],
    "end HP",
    r[0, 2],
    "plan",
    records[start],
    "at 901",
    fs[901]["hp"],
)
print("hits", [(i, f["hit"]) for i, f in enumerate(fs) if f["hit"]])
print("changed", records[-1][:3])
Path("plans.json").write_text(json.dumps(records))
Path("timing.json").write_text(json.dumps(dict(network=nettimes, plan=times)))
