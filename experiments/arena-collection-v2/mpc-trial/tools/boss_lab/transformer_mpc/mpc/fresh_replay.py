import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from holdout import BLOCKS, ROOT, evaluate, folder, records


def record(arm, k):
    from campaign_mpc import run

    seed = next(i for i in BLOCKS if i <= k < i + 128)
    rows = records(folder(arm, seed) / "transformer.csv")
    out = ROOT / "replay" / f"{k}-{arm}"
    out.mkdir(exist_ok=True, parents=True)
    exp = [r for r in rows if int(r["seed"]) == k]
    for pad in [None, Counter(int(r["wave"]) for r in rows)]:
        run("all", k, 1, out, True, pad, arm == "on")
        if records(out / "transformer.csv") == exp:
            break
    else:
        raise ValueError((arm, k))
    print("verified", arm, k, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        record(sys.argv[1], int(sys.argv[2]))
    else:
        data, result, gained, lost = evaluate()
        main = min(
            k for k in data["on"] if len(data["on"][k]) == len(data["off"][k]) == 20
        )
        examples = {"main": main, "gain": min(gained), "loss": min(lost)}
        print(examples, flush=True)
        (ROOT / "samples.json").write_text(json.dumps(examples))

        def job(pair):
            arm, k = pair
            with (ROOT / f"{arm}-{k}.log").open("w") as f:
                subprocess.run(
                    [sys.executable, __file__, arm, str(k)], stdout=f, check=True
                )

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(
                pool.map(
                    job, [(a, k) for k in examples.values() for a in ["off", "on"]]
                )
            )
