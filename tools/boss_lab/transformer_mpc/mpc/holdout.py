"""Paired evaluation of the frozen all-wave HP-aware controller on unused seeds."""

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "holdout"
BLOCKS = (722001, 822001)
ARMS = ("off", "on")


def folder(arm, seed):
    return ROOT / f"{arm}-{seed}"


def simulate(arm, seed):
    from campaign_mpc import run

    assert arm in ARMS and seed in BLOCKS
    ROOT.mkdir(exist_ok=True)
    run("all", seed, 128, folder(arm, seed), enabled=arm == "on")


if __name__ == "__main__" and len(sys.argv) > 1:
    simulate(sys.argv[1], int(sys.argv[2]))


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(arm):
    batches = []
    report = []
    for s in BLOCKS:
        path = folder(arm, s)
        b = records(path / "transformer.csv")
        assert {int(r["seed"]) for r in b} == set(range(s, s + 128))
        stats = json.loads((path / "counts.json").read_text())
        assert [r[0] for r in stats] == list(range(1, 21))
        for w, n, search, change in stats:
            assert 0 <= change <= search <= n
            assert n == (
                sum(int(r["ticks"]) for r in b if int(r["wave"]) == w)
                if arm == "on" and w >= 11
                else 0
            )
        report.extend(stats)
        batches.extend(b)
    by_seed = {}
    for r in batches:
        seq = by_seed.setdefault(int(r["seed"]), [])
        assert int(r["wave"]) == len(seq) + 1 and (not seq or int(seq[-1]["clear"]))
        seq.append(r)
    assert all(len(seq) == 20 or not int(seq[-1]["clear"]) for seq in by_seed.values())
    return by_seed, report


def evaluate():
    data = {}
    result = {}
    wins = {}
    for arm in ARMS:
        data[arm], counts = load(arm)
        end = [seq[-1] for seq in data[arm].values() if len(seq) == 20]
        wins[arm] = {int(r["seed"]) for r in end if int(r["clear"])}
        waves = []
        for w in range(1, 21):
            rows = [seq[w - 1] for seq in data[arm].values() if len(seq) >= w]
            clear = sum(int(r["clear"]) for r in rows)
            waves.append(
                dict(wave=w, entered=len(rows), cleared=clear, died=len(rows) - clear)
            )
        result[arm] = dict(
            blocks=[len(wins[arm] & set(range(s, s + 128))) for s in BLOCKS],
            cleared=len(wins[arm]),
            reached=len(end),
            both=sum(int(r["both_killed"]) for r in end),
            one_or_more=sum(int(r["bosses_left"]) < 2 for r in end),
            decisions=sum(r[1] for r in counts),
            searches=sum(r[2] for r in counts),
            overrides=sum(r[3] for r in counts),
            waves=waves,
        )
    assert data["off"].keys() == data["on"].keys()
    for k, seq in data["off"].items():
        assert seq[:10] == data["on"][k][:10]
        assert all(l["event"] == r["event"] for l, r in zip(seq, data["on"][k]))
    gained = wins["on"] - wins["off"]
    lost = wins["off"] - wins["on"]
    n = len(gained) + len(lost)
    p = min(
        1,
        2 * sum(math.comb(n, i) for i in range(min(len(gained), len(lost)) + 1)) / 2**n,
    )
    out = dict(
        blocks=BLOCKS,
        seeds=len(data["on"]),
        results=result,
        gained=len(gained),
        lost=len(lost),
        p_exact_mcnemar=p,
    )
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    with (ROOT / "by_wave.csv").open("w") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["wave", "off_clears", "on_clears", "off_deaths", "on_deaths"])
        for l, r in zip(result["off"]["waves"], result["on"]["waves"]):
            wr.writerow([l["wave"], l["cleared"], r["cleared"], l["died"], r["died"]])
    print({a: {k: v for k, v in s.items() if k != "waves"} for a, s in result.items()})
    print("gained", len(gained), "lost", len(lost), "p", p)
    return data, result, gained, lost


if __name__ == "__main__" and len(sys.argv) == 1:
    evaluate()
