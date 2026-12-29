from pathlib import Path
import csv, json, math, statistics
from collections import Counter

D = Path(__file__).resolve().parent
ROOT = D.parent
blocks = [291201, 391201]
arms = ["elite", "eliteM", "all", "allM"]
seeds = [i for s in blocks for i in range(s, s + 128)]


def read(path):
    with path.open() as f:
        return [
            {
                k: v
                if k in ("actions", "policy", "guns", "event")
                else float(v)
                if k
                in (
                    "scale",
                    "xp",
                    "predator",
                    "invoker",
                    "boss_damage",
                    "total_damage",
                    "predator_range",
                    "invoker_range",
                )
                else int(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(f)
        ]


def win(key, w=20):
    return {r["seed"] for r in data[key] if r["wave"] == w and r["clear"]}


def cmp(a, b):
    g = len(a - b)
    l = len(b - a)
    p = min(
        1, 2 * sum(math.comb(g + l, j) for j in range(min(g, l) + 1)) / 2 ** (g + l)
    )
    return dict(gained=g, lost=l, p=p)


data = {}
grouped = {}
table = {}
aux = {}
summary = {}
for a in arms:
    data[a] = []
    grouped[a] = {k: [] for k in seeds}
    aux[a] = {}
    ct = Counter()
    mode = a.rstrip("M")
    for s in blocks:
        folder = (D if a != mode else ROOT / "allwaves") / f"{mode}{s}"
        data[a] += read(folder / "transformer.csv")
        for r in read(folder / "pressure.csv"):
            aux[a][r["seed"], r["wave"]] = (r["pressure_ticks"], r["boss_damage"])
        if a != mode:
            for w, n, search, change in json.loads(
                (folder / "counts.json").read_text()
            ):
                if w <= 10:
                    assert not (n or search or change)
                ct.update(decisions=n, searches=search, overrides=change)
    for r in data[a]:
        grouped[a][r["seed"]].append(r)
    table[a] = {(r["seed"], r["wave"]): r for r in data[a]}
    assert len(table[a]) == len(data[a]) == len(aux[a])
    if mode != a:
        assert [r for r in data[a] if r["wave"] <= 10] == [
            r for r in data[mode] if r["wave"] <= 10
        ]
        assert ct["decisions"] == sum(r["ticks"] for r in data[a] if r["wave"] >= 11)
    waves = []
    reached = set(seeds)
    for w in range(1, 21):
        rows = [r for r in data[a] if r["wave"] == w]
        assert {r["seed"] for r in rows} == reached
        survived = win(a, w)
        waves.append(
            dict(
                wave=w,
                entered=len(reached),
                clear=len(survived),
                deaths=len(reached - survived),
                damage=sum(r["damage"] for r in rows),
            )
        )
        reached = survived
    last = [r for r in data[a] if r["wave"] == 20]
    elites = [
        r for r in data[a] if r["wave"] < 20 and r["event"] not in ("regular", "horde")
    ]
    summary[a] = dict(
        waves=waves,
        clears=len(reached),
        reached=len(last),
        both=sum(r["both_killed"] for r in last),
        one_plus=sum(r["bosses_left"] < 2 for r in last),
        elite_kills=sum(r["bosses_left"] == 0 for r in elites),
        elite_fights=len(elites),
        paired=cmp(reached, win(mode)),
        exclude_corner=cmp(reached - {291202}, win(mode) - {291202}),
        blocks=[len(reached & set(range(k, k + 128))) for k in blocks],
        **ct,
    )
examples = {}
common = min(k for k in seeds if all(len(grouped[a][k]) == 20 for a in arms))
examples["main"] = dict(seed=common, arms=arms, waves=list(range(1, 21)))
for case, subset in [
    ("gain", win("eliteM") - win("elite")),
    ("loss", win("elite") - win("eliteM")),
]:
    if subset:
        k = min(subset)
        examples[case] = dict(
            seed=k,
            arms=["elite", "eliteM"],
            waves=[min(len(grouped[a][k]) for a in ["elite", "eliteM"])],
        )
if __name__ == "__main__":
    for a, x in summary.items():
        print(a, {k: v for k, v in x.items() if k != "waves"}, flush=True)
        print([r["clear"] for r in x["waves"]])
    print(examples, flush=True)
    (D / "summary.json").write_text(
        json.dumps(dict(summary=summary, examples=examples), indent=2)
    )
    with (D / "by_wave.csv").open("w") as f:
        wr = csv.DictWriter(f, ["controller"] + list(waves[0]))
        wr.writeheader()
        for a in arms:
            for r in summary[a]["waves"]:
                wr.writerow(dict(controller=a, **r))
