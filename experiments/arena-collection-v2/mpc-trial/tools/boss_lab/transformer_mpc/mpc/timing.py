"""Single-board CPU timings. Include observations, inference and action plus environment step. No trace drawing, file I/O or live game."""

from controller import *

seed = 291202
b, ref = load(ROOT / "allwaves/replay/291202-all/transformer.csv")[seed]
agent = Guard("all")
raw_observe = lib.observe_all
raw_move = lib.move_mpc


def observe(*args):
    global tic
    tic = time.perf_counter_ns()
    raw_observe(*args)


def move(*args):
    mark = time.perf_counter_ns()
    raw_move(*args)
    end = time.perf_counter_ns()
    times.append([(end - tic) / 1e6, (end - mark) / 1e6])


@torch.inference_mode()
def net(x):
    return agent.score(torch.from_numpy(x))[0].numpy()


lib.observe_all = observe
out = {}
for active, start in [(False, 0), (True, 0), (True, 877)]:
    series = []
    state = []
    for j in range(3):
        times = []
        agent.reset()
        agent.init_wave([seed], 15, {seed: b})
        install(active, start)
        lib.move_all = move
        r, d, m = sim.batch(
            [seed], 15, {seed: b}, {seed: sim.schedule(seed)}, net, None
        )
        state.append((len(times), int(r[0, 3]), int(r[0, 2]), int(stats()[2])))
        series += times[start:]
    assert len(set(state)) == 1
    a = np.array(series)
    item = dict(
        outcome=state[0],
        decisions=len(a),
        median_ms=float(np.median(a[:, 0])),
        p95_ms=float(np.percentile(a[:, 0], 95)),
        p99_ms=float(np.percentile(a[:, 0], 99)),
        max_ms=float(a[:, 0].max()),
        late=int((a[:, 0] > 1000 / 24).sum()),
        move_p99_ms=float(np.percentile(a[:, 1], 99)),
    )
    out[str((active, start))] = item
    print(active, start, item, flush=True)
(D / "timing.json").write_text(json.dumps(out, indent=2))
