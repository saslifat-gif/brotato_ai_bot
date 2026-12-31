from models import HERE, ROOT, load, NAMES
from eval_pair import Controller, torch, ev, lib, np
import sys, os, json, ctypes, hashlib


def campaign(name, seed, count, out, record=False, counts=None, variant="combined"):
    torch.set_num_threads(1)
    agent = Controller(False)
    shop = load(name)
    names = [s.replace("sling","shotgun") for s in NAMES] if variant.startswith("soldier") else NAMES
    log = []
    lib.calibration_mode.argtypes = [ctypes.c_int]
    lib.calibration_mode.restype = None
    lib.calibration_mode(1)
    lib.spawn_count.argtypes = [ctypes.c_int]
    ev.shop.observed_prices = {}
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

    @torch.inference_mode()
    def choose(x, valid, *args):
        vals = shop(torch.tensor([x], dtype=torch.float32))[0].tolist()
        assert all(vals[i] > -1e8 for i in valid)
        a = max(sorted(valid), key=vals.__getitem__)
        b, w, prices, free, roll = args
        log.append(
            dict(
                wave=w,
                cash=b.cash,
                free=bool(free),
                roll=roll,
                action=names[a],
                price=prices[a],
                legal=[(names[i], prices[i]) for i in sorted(valid)],
                stats=[b.stats[k] for k in ev.shop.KEYS],
                weapons=list(b.weapons),
            )
        )
        return a

    ev.sim.load = lambda _: cost
    ev.shop.policy = lambda: choose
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
    (out / (name + "-decisions.json")).write_text(
        json.dumps(log, separators=(",", ":"))
    )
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
