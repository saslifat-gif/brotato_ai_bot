from pathlib import Path
import sys, types, ctypes as ct, json, csv

D = Path(__file__).resolve().parent
ROOT = D.parent
sys.path.insert(0, str(ROOT / "refine"))
from bridge import torch, np, lib, ev
from experiment import Refined, run_shop

lib.adjust.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
lib.adjust.restype = None
lib.player_health.argtypes = [ct.c_void_p]
lib.player_health.restype = None
weights = json.loads((ROOT / "boss/selection.json").read_text())[0]["weights"]
assert weights == [12, 160, 0.12, 0, 4]
modes = ["base", "final", "elite", "all"]


class Guard(Refined):
    def __init__(self, mode):
        super().__init__()
        self.mode = modes.index(mode)
        self.events = []

    def init_wave(self, ids, w, builds):
        self.ids = ids.copy()
        self.wave = w
        self.hp0 = np.array([builds[k].stats["max_hp"] for k in ids])
        n = len(ids)
        self.hp = np.empty(n, "f")
        self.report = np.zeros((n, 6), "f")
        self.params = np.tile(np.array(weights, "f"), (n, 1))
        self.enabled = np.zeros(n, "i")

    def score(self, x, near=None):
        p, r = super().score(x, near)
        if not self.mode or (self.mode == 1 and self.wave < 20):
            return p, r
        lib.player_health(self.hp.ctypes.data)
        self.params[:, 0] = weights[0] * np.clip(
            (self.hp / self.hp0 - 0.45) / (0.85 - 0.45), 0, 1
        )
        lib.adjust(
            p.data_ptr(), self.params.ctypes.data, self.mode, self.report.ctypes.data
        )
        self.enabled += (self.report[:, 2] > 0) & (self.params[:, 0] > 0)
        return p, r

    def finish(self):
        if self.wave == 20:
            lib.adjust(
                np.zeros((len(self.ids), 9), "f").ctypes.data,
                self.params.ctypes.data,
                self.mode,
                self.report.ctypes.data,
            )
        for i, k in enumerate(self.ids):
            self.events.append(
                dict(
                    seed=k,
                    wave=self.wave,
                    pressure_ticks=int(self.enabled[i]),
                    boss_damage=61424 - int(self.report[i, :2].sum())
                    if self.wave == 20
                    else 0,
                )
            )


def play(mode, seed, n, dst, record=False, pad=None, variant="combined"):
    agent = Guard(mode)
    run_shop.Controller = lambda _: agent
    batch = ev.sim.batch

    def collect(ids, w, builds, *args):
        agent.init_wave(ids, w, builds)
        res = batch(ids, w, builds, *args)
        agent.finish()
        return res

    ev.sim.batch = collect
    try:
        run_shop.campaign("transformer", seed, n, dst, record, pad, variant)
    finally:
        ev.sim.batch = batch
    with open(dst / "pressure.csv", "w") as f:
        wr = csv.DictWriter(f, fieldnames=list(agent.events[0]))
        wr.writeheader()
        wr.writerows(agent.events)


if __name__ == "__main__":
    mode = sys.argv[1]
    seed = int(sys.argv[2])
    play(mode, seed, 128, D / (mode + str(seed)))
