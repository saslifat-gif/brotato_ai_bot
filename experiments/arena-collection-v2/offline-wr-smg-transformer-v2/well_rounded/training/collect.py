"""Collect causal Well-Rounded targets on parallel, fresh campaign seeds."""

import ctypes as ct
import json
import sys
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mpc"))
from campaign_mpc import run
from controller import Guard, lib, np, sim, torch
from small_net import AGES


def transfer(folder):
    if folder == "base":
        return
    path = Path(folder)
    original = Guard.__init__

    def init(self, mode):
        original(self, mode)
        for model, name in [(self.model, "temporal"), (self.jepa, "jepa")]:
            model.load_state_dict(
                torch.load(path / (name + ".pt"), map_location="cpu", weights_only=True)
            )

    Guard.__init__ = init


def dump(path, item):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(item))
    temp.replace(path)


def collect(folder, seed, n, checkpoint, training):
    transfer(checkpoint)
    folder.mkdir(exist_ok=True, parents=True)
    observe, move, batch = lib.observe_all, lib.move_mpc, sim.batch
    past = deque(maxlen=max(AGES))
    data = []
    futures = []
    completed = 0
    labels = 0
    ended = 0

    def report(steps):
        dump(
            folder / "status.json",
            dict(steps=steps, wave=wave, labels=labels, entered=size, clears=ended),
        )

    def wrap(ids, w, *args):
        nonlocal size, t, wave, completed, ended
        size = len(ids)
        t = 0
        wave = w
        past.clear()
        report(completed)
        r, d, m = batch(ids, w, *args)
        assert int(d[:, 7].sum()) == int(m[:, 0].sum())
        completed += int(d[:, 7].sum())
        ended = int(r[:, 1].sum())
        report(completed)
        return r, d, m

    size = t = wave = 0

    def watch(x, y, h):
        nonlocal labels
        sample = training and (t + wave * 7 + seed) % 24 == 0
        if not training:
            observe(x, y, h)
            return
        target = np.full((size, 9), -1, "f") if sample else None
        observe(x, target.ctypes.data if sample else None, h)
        obs = np.ctypeslib.as_array(
            (ct.c_float * (216 * size)).from_address(x)
        ).reshape(size, 216)
        if sample:
            active = target[:, 0] >= 0
            history = np.stack(
                [past[-min(len(past), age)] if past else obs for age in AGES], 1
            )
            data.append(
                (
                    obs[active].copy(),
                    history[active].astype("f2"),
                    target[active],
                    np.full(active.sum(), wave, "i"),
                )
            )
            if (t // 24 + wave) % 3 == 0 and t + 24 <= sim.duration(wave) * 24:
                near = np.zeros((size, 64), "f")
                future = np.zeros((size, 9, 64), "f")
                lib.local_summary(near.ctypes.data)
                lib.branch_futures(future.ctypes.data)
                assert (future[active, 0, :2].sum(-1) > 0).all()
                futures.append(
                    (
                        np.arange(labels, labels + active.sum()),
                        near[active],
                        future[active],
                    )
                )
            labels += int(active.sum())
        past.append(obs.copy())

    def advance(x, m, a, rec):
        nonlocal t
        move(x, m, a, rec)
        t += 1
        if t % 64 == 0:
            v = np.ctypeslib.as_array((ct.c_float * (size * 10)).from_address(m))
            report(completed + int(v[::10].sum()))

    sim.batch = wrap
    lib.observe_all = watch
    lib.move_mpc = advance
    run("all", seed, n, folder, variant="original")
    import csv

    with open(folder / "transformer.csv") as f:
        rows = list(csv.DictReader(f))
    assert completed == sum(int(r["ticks"]) for r in rows)
    wins = sum(int(r["clear"]) for r in rows if r["wave"] == "20")
    if training:
        x, h, y, w = [np.concatenate(q) for q in zip(*data)]
        ix, near, f = [np.concatenate(q) for q in zip(*futures)]
        assert len(x) == labels and ix.max() < labels
        np.savez(folder / "samples.npz", x=x, h=h, y=y, w=w, ix=ix, near=near, f=f)
    dump(
        folder / "done.json",
        dict(steps=completed, labels=labels, seed=seed, n=n, wins=wins),
    )


if __name__ == "__main__":
    p, first, n, model, mode = sys.argv[1:]
    collect(Path(p).resolve(), int(first), int(n), model, mode == "train")
