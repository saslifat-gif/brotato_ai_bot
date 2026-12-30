"""Run the combat controller with the shop installed by the Bull arena."""

import os, ctypes
from eval_pair import Controller, torch, ev, lib, np


def campaign(name, seed, count, out, record=False, counts=None, variant="combined"):
    torch.set_num_threads(1)
    agent = Controller(False)
    lib.calibration_mode.argtypes = [ctypes.c_int]
    lib.calibration_mode.restype = None
    lib.calibration_mode(1)
    lib.spawn_count.argtypes = [ctypes.c_int]
    ev.shop.observed_prices = {1: 17, 2: 20, 3: 22, 4: 25, 6: 30, 7: 33, 9: 38}
    base_batch = ev.sim.batch
    scores = []

    def start(*args):
        agent.reset()
        if record:
            scores.append([])
        return base_batch(*args)

    @torch.inference_mode()
    def cost(x):
        penalty, risk = agent.score(torch.from_numpy(x))
        if risk is not None and record:
            scores[-1].append(risk[0].numpy().copy())
        return penalty.numpy()

    ev.sim.load = lambda _: cost
    ev.sim.batch = start
    out.mkdir(exist_ok=True)
    path = out / (name + ".csv")
    prev = os.getcwd()
    if record:
        folder = out / name
        folder.mkdir(exist_ok=True)
        os.chdir(folder)
    try:
        rows = ev.test(variant, seed, count, seed if record else None, counts)
    finally:
        os.chdir(prev)
        ev.sim.batch = base_batch
    assert {r["seed"] for r in rows} == set(
        range(seed, seed + count)
    ) and lib.spawn_count(-1) == 0
    for r in rows:
        r["policy"] = name
    ev.sim.write(path, rows)
    if record and agent.jepa is not None:
        np.savez(
            out / "costs.npz", **{str(i + 1): np.array(w) for i, w in enumerate(scores)}
        )
    print(
        name,
        len(rows),
        sum(r["clear"] for r in rows if r["wave"] == 20),
        "/",
        count,
        flush=True,
    )
