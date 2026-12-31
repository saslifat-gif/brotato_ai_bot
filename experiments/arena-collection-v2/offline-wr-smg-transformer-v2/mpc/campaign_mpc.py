from controller import *


def run(mode, seed, n, dest, record=False, pad=None, enabled=True, variant="combined"):
    install(enabled)
    original = lib.move_mpc
    log = []
    timings = []
    counters = []
    batch = sim.batch
    current = [0]
    mpcstats = []

    def batchlog(ids, w, *args):
        current[0] = w
        lib.config(enabled and w >= 11, 0)
        res = batch(ids, w, *args)
        counters.append([w, *map(int, stats()[:3])])
        return res

    sim.batch = batchlog

    def observed(*args):
        tic = time.perf_counter_ns()
        original(*args)
        elapsed = (time.perf_counter_ns() - tic) * 1e-6
        log.append(stats()[3:].tolist() if current[0] >= 11 and enabled else [])
        timings.append([current[0], elapsed])

    if record:
        lib.move_all = observed
    try:
        play(mode, seed, n, dest, record, pad, variant)
    finally:
        sim.batch = batch
        lib.move_all = original
    (dest / "counts.json").write_text(json.dumps(counters))
    if record:
        (dest / "plans.json").write_text(json.dumps(log))
        (dest / "times.json").write_text(json.dumps(timings))


if __name__ == "__main__":
    mode, seed = sys.argv[1], int(sys.argv[2])
    run(mode, seed, 128, D / (mode + str(seed)))
