"""Run the Bull, with an optional combat predictor and planner."""

import os, sys, json, ctypes as ct
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[1] / "mpc"))
os.environ["BULL_ARENA"] = "1"
from campaign_mpc import Guard, lib, torch, np, run
from controller import sim, ev
sys.path.insert(0, str(D.parents[2]))
import arena

arena.install(sim, ev)
from collections import Counter
from replay_io import read

W = D / "work"
mode, first, n, folder = sys.argv[1:5]
assert mode in ("before", "after", "collect", "fixed")
if mode in ("after", "fixed"):
    import offensive

    if mode == "fixed":
        avg = torch.tensor(
            json.loads((D / "average.json").read_text()), dtype=torch.float32
        )

        def predictor(z, x, near, guns):
            return avg.unsqueeze(0).expand(len(x), -1, -1)
    else:
        predictor = offensive.load()
if mode in ("after", "fixed", "before", "collect"):
    lib.move_attack.argtypes = lib.move_mpc.argtypes
    lib.move_attack.restype = None
    lib.attack_trace.argtypes = lib.attack_forecast.argtypes = [ct.c_void_p]
    lib.attack_trace.restype = lib.attack_forecast.restype = None
    lib.move_mpc = lib.move_attack
    if len(sys.argv) > 5:
        import campaign_mpc

        basic = campaign_mpc.stats

        def stats():
            trace = np.zeros(6, "f")
            lib.attack_trace(trace.ctypes.data)
            return np.concatenate([basic(), trace])

        campaign_mpc.stats = stats


def attack(self, x, near, z):
    guns = np.zeros((len(x), 48), "f")
    lib.attack_data(guns.ctypes.data, None)
    self.forecast = predictor(z, x, near, torch.from_numpy(guns)).contiguous()
    lib.attack_forecast(self.forecast.data_ptr())


first, n = int(first), int(n)
dest = Path(folder).resolve()
dest.mkdir(parents=True, exist_ok=True)
if mode != "before":
    lib.attack_data.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.attack_data.restype = None
    original = Guard.__init__
    begin = Guard.init_wave
    rows = []

    def start(self, ids, w, b):
        begin(self, ids, w, b)
        self.tick = 0

    def init(self, policy):
        original(self, policy)
        predict = self.jepa.predict

        def wrapped(x, h, near):
            z = predict(x, h, near)
            t = self.tick
            self.tick += 1
            if self.wave < 11:
                return z
            if mode == "collect":
                if (t + first + self.wave) % 30:
                    return z
                info = np.zeros((len(x), 48), "f")
                future = np.full((len(x), 9, 32), -1, "f")
                lib.attack_data(info.ctypes.data, future.ctypes.data)
                valid = future[:, 0, 0] >= 0
                if valid.any():
                    rows.append(
                        (
                            z.numpy()[valid].copy(),
                            x.numpy()[valid].copy(),
                            near.numpy()[valid].copy(),
                            info[valid],
                            future[valid],
                        )
                    )
            else:
                attack(self, x, near, z)
            return z

        self.jepa.predict = wrapped

    Guard.__init__ = init
    Guard.init_wave = start
record = len(sys.argv) > 5
if record:
    ref = Path(sys.argv[5])
    expected = read(ref / "transformer.csv")
    rows = [r for r in expected if r["seed"] == first]
    assert rows and n == 1
    for widths in [None, Counter(r["wave"] for r in expected)]:
        run("all", first, n, dest, True, widths, variant="combined")
        if read(dest / "transformer.csv") == rows:
            break
    else:
        raise RuntimeError("Replay does not match the batch")
    print("verified", mode, first, flush=True)
else:
    run("all", first, n, dest, variant="combined")
if mode == "collect":
    data = dict(
        zip(
            ("z", "x", "near", "guns", "future"),
            [np.concatenate(items) for items in zip(*rows)],
        )
    )
    assert all(np.isfinite(r).all() for r in data.values())
    np.savez(dest / "data.npz", **data)
    print("states", len(data["x"]))
