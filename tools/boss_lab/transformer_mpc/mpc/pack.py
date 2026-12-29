from functools import partial

from replay_io import frames as encode_frames
from results import D, ROOT, aux, examples, grouped, json, read, summary, table

frames = partial(encode_frames, root=D, aux=aux)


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
    .replace("/*LICENSE*/", (ROOT.parents[2] / "LICENSE").read_text())
)
for key, content in [("CASES", cases), ("SUMMARY", summary), ("DATA", packed)]:
    s = s.replace("/*" + key + "*/", json.dumps(content, separators=(",", ":")))
(D / "MPC.html").write_text(s)
print(len(packed), len(s))
