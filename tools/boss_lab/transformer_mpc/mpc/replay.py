from results import D, examples, blocks, Counter, data, grouped, read
import sys, subprocess, concurrent.futures


def record(seed, arm):
    from campaign_mpc import run

    dest = D / "replay" / (str(seed) + "-" + arm)
    dest.mkdir(exist_ok=True, parents=True)
    block = next(i for i in blocks if i <= seed < i + 128)
    for widths in (
        None,
        Counter(r["wave"] for r in data[arm] if block <= r["seed"] < block + 128),
    ):
        run(arm.rstrip("M"), seed, 1, dest, True, widths, arm.endswith("M"))
        if read(dest / "transformer.csv") == grouped[arm][seed]:
            print("verified", arm, seed, flush=True)
            return
    raise ValueError((seed, arm))


def task(pair):
    seed, arm = pair
    with (D / f"replay{seed}-{arm}.log").open("w") as log:
        subprocess.run(
            [sys.executable, __file__, str(seed), arm], stdout=log, check=True
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(int(sys.argv[1]), sys.argv[2])
    else:
        pairs = list(
            dict.fromkeys((s["seed"], a) for s in examples.values() for a in s["arms"])
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(task, pairs))
