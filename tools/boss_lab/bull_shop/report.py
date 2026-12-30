"""Produce paired receipts and verify that the two runs used the same combat model."""

import csv, json, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean

root = Path(__file__).resolve().parent


def read(path):
    x = defaultdict(list)
    with (path / "transformer.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])
            w = int(r["wave"])
            assert w == len(x[seed]) + 1
            acts = json.loads(r["shop_transactions"])
            if acts:
                bal = int(r["shop_cash_in"])
                for wave, act, cost, after in acts:
                    assert w == wave and bal - cost == after >= 0
                    bal = after
                assert (
                    bal == int(r["shop_cash_out"])
                    and int(r["spent"]) == int(r["shop_cash_in"]) - bal
                    and acts[-1][1] == "next_wave"
                )
            else:
                assert w == 20 or not int(r["clear"])
            x[seed].append(
                dict(
                    h=int(r["hp_end"]),
                    max=int(r["hp_max"]),
                    ok=int(r["clear"]),
                    boss=int(r["both_killed"]),
                    cash=r["shop_cash_in"],
                    end=r["shop_cash_out"],
                    spent=int(r["spent"]),
                    acts=[a[1:] for a in acts],
                    event=r["event"],
                    blast=int(r["blast"]),
                    part=r["partial_effects"],
                )
            )
    assert sorted(x) == list(range(6722000, 6722128))
    return x, json.loads((path / "manifest.json").read_bytes())


def win(seq):
    return int(len(seq) == 20 and seq[-1]["ok"])


def describe(x, both):
    events = Counter(
        a[0].split(":")[0] for seq in x.values() for r in seq for a in r["acts"]
    )
    return dict(
        wins=sum(map(win, x.values())),
        losses={k: len(v) for k, v in x.items() if not win(v)},
        boss_kills=sum(v[-1]["boss"] for v in x.values() if win(v)),
        events=events,
        mean_end_hp=round(mean(x[k][-1]["h"] for k in both), 2),
        mean_spent=round(mean(sum(r["spent"] for r in x[k]) for k in both), 2),
        mean_blast=round(mean(x[k][-1]["blast"] for k in both), 2),
    )


def main():
    a, p = read(root / "runs/shop5-6722000-128")
    b, q = read(root / "runs/transformer5-6722000-128")
    for k, h in p["hashes"].items():
        assert q["hashes"][k] == h, k
    assert (
        hashlib.sha256((root / "bull_shop.pt").read_bytes()).hexdigest()
        == q["hashes"]["bull_shop.pt"]
    )
    for s in a:
        assert all(r["event"] == t["event"] for r, t in zip(a[s], b[s]))
        assert a[s][0]["h"] == b[s][0]["h"] and a[s][0]["cash"] == b[s][0]["cash"]
    both = [k for k in a if win(a[k]) and win(b[k])]
    paired = [
        [
            s,
            win(a[s]),
            win(b[s]),
            len(a[s]),
            len(b[s]),
            a[s][-1]["h"],
            b[s][-1]["h"],
            sum(r["spent"] for r in a[s]),
            sum(r["spent"] for r in b[s]),
        ]
        for s in sorted(a)
    ]
    with (root / "pairs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "seed rule_clear net_clear rule_wave net_wave rule_last_hp net_last_hp rule_spent net_spent".split()
        )
        w.writerows(paired)
    results = dict(
        rules=describe(a, both),
        transformer=describe(b, both),
        both=len(both),
        guards=q["decisions"]["guard_changes"],
    )
    print(results)
    (root / "results.json").write_text(json.dumps(results, indent=2))
    payload = dict(
        stats=results,
        runs={s: [a[s], b[s]] for s in a},
        learn=json.loads((root / "benchmark" / "learning.json").read_bytes()),
        live=json.loads((root / "benchmark" / "agreement.json").read_bytes()),
    )
    html = (
        (root / "comparison.template")
        .read_text()
        .replace(
            "DATA_HERE",
            json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c"),
        )
    )
    (root / "Compare.html").write_text(html)


if __name__ == "__main__":
    main()
