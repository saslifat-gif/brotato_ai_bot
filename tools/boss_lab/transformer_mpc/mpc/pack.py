from results import *
import gzip, base64, hashlib


def frames(path, row, arm, plans=None):
    buf = path.read_bytes()
    cache = D / "cache"
    cache.mkdir(exist_ok=True)
    file = cache / (hashlib.sha256(buf + str(plans).encode()).hexdigest() + ".txt")
    if not file.exists():
        fs = json.loads(b"[" + buf + b"]")
        assert (
            len(fs) == row["ticks"] + 1
            and fs[-1]["hp"] == row["hp_end"]
            and fs[-1]["k"] == row["kills"]
        )
        assert (
            sum(f["hit"] for f in fs) == row["damage"]
            and fs[0]["hp"] == row["hp_start"]
            and fs[-1]["a"] == -1
        )
        spawned = False
        if plans is not None:
            assert len(plans) == len(fs) - 1
        for i, f in enumerate(fs):
            if plans is not None and i < len(plans) and plans[i]:
                p = plans[i]
                assert int(p[1]) == f["a"]
                if p[2] >= 0:
                    f["plan"] = [round(v, 2) for v in p]
            bosses = {e[3]: e[4] for e in f["e"] if e[3]}
            if bosses:
                spawned = True
            if row["wave"] == 20:
                f["boss"] = [bosses.get(k, 0 if spawned else 30712) for k in (4, 5)]
            elif row["event"] not in ("regular", "horde"):
                f["boss"] = [
                    next(iter(bosses.values()), 0 if spawned else row["elitehp"])
                ]
            else:
                f["boss"] = []
            for drop in ("risk", "roll", "speed", "immune", "p"):
                del f[drop]
            for k in ("x", "y"):
                f[k] = round(f[k], 1)
            f["e"] = [e[:4] + [round(v, 1) for v in e[6:8]] for e in f["e"]]
            f["s"] = [[round(v, 1) for v in q] for q in f["s"]]
            f["b"] = [q[:2] for q in f["b"]]
        if row["wave"] == 20:
            assert 61424 - sum(fs[-1]["boss"]) == aux[arm][row["seed"], 20][1]
        assert sum(h > 0 for h in fs[-1]["boss"]) == row["bosses_left"]
        file.write_text(
            base64.b64encode(
                gzip.compress(
                    json.dumps(fs, separators=(",", ":")).encode(),
                    compresslevel=3,
                    mtime=0,
                )
            ).decode()
        )
    return file.stem, file.read_text()


cases = {}
packed = {}
for case, info in examples.items():
    cases[case] = {}
    for arm in info["arms"]:
        seed = info["seed"]
        dest = D / "replay" / (str(seed) + "-" + arm)
        assert read(dest / "transformer.csv") == grouped[arm][seed]
        rows = {}
        trace = json.loads((dest / "plans.json").read_text())
        # When both bosses die early, batch polls once more on the inactive world.
        wave_end=grouped[arm][seed][-1]
        assert len(trace)==sum(r["ticks"] for r in grouped[arm][seed])+int(wave_end["both_killed"] and wave_end["ticks"]<2160)
        for w in info["waves"]:
            r = table[arm][seed, w].copy()
            r["elitehp"] = 6000 if w < 14 else 9000 if w < 17 else 12000
            r["enabled"] = aux[arm][seed, w][0]
            offset = sum(v["ticks"] for v in grouped[arm][seed] if v["wave"] < w)
            plans = (
                trace[offset : offset + r["ticks"]]
                if arm.endswith("M") and w >= 11
                else None
            )
            r["data"], payload = frames(
                dest / f"transformer/frames/{w}.json", r, arm, plans
            )
            packed[r["data"]] = payload
            rows[w] = r
        cases[case][arm] = rows
        print(case, arm, len(rows), flush=True)
for case, start in [("corner", 877), ("whole", 0), ("first", -1)]:
    dest = ROOT / "allwaves/replay/291202-all"
    row = read(dest / "transformer.csv")[-1]
    assert row["wave"] == 15
    cases[case] = {}
    for a in ["all", "allM"]:
        r = row.copy()
        if a == "all":
            path = dest / "transformer/frames/15.json"
            plans = None
        else:
            path = (
                D / "firstframes.json"
                if start < 0
                else D / f"corner{start}/frames/15.json"
            )
            raw = json.loads("[" + path.read_text() + "]")
            records = json.loads(
                (
                    D / "firstplans.json"
                    if start < 0
                    else D / f"corner{start}/plans.json"
                ).read_text()
            )
            plans = [
                p[3:] if j >= (start if start >= 0 else 877) else []
                for j, p in enumerate(records)
            ]
            r.update(
                ticks=len(raw) - 1,
                hp_end=raw[-1]["hp"],
                clear=int(raw[-1]["hp"] > 0),
                kills=raw[-1]["k"],
                damage=sum(v["hit"] for v in raw),
            )
        r["data"], payload = frames(path, r, a, plans)
        packed[r["data"]] = payload
        cases[case][a] = {15: r}
s = (
    (D / "viewer.html")
    .read_text()
    .replace("/*LICENSE*/", (ROOT / "LICENSE").read_text())
)
for key, content in [("CASES", cases), ("SUMMARY", summary), ("DATA", packed)]:
    s = s.replace("/*" + key + "*/", json.dumps(content, separators=(",", ":")))
(D / "MPC.html").write_text(s)
print(len(packed), len(s))
