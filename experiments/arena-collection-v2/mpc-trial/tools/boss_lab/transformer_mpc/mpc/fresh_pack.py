import json
from functools import partial
from pathlib import Path

from holdout import BLOCKS, evaluate, folder
from holdout import ROOT as D
from replay_io import frames as encode_frames
from replay_io import read

data, metrics, _, _ = evaluate()
samples = json.loads((D / "samples.json").read_text())
summary = {}
cases = {}
packed = {}
aux = {}
for arm, name in [("off", "all"), ("on", "allM")]:
    summary[name] = dict(
        clears=metrics[arm]["cleared"],
        both=metrics[arm]["both"],
        reached=metrics[arm]["reached"],
        waves=[dict(clear=x["cleared"]) for x in metrics[arm]["waves"]],
    )
    full = [
        r
        for k in data[arm]
        for r in data[arm][k]
        if int(r["wave"]) < 20 and r["event"] not in ("regular", "horde")
    ]
    summary[name].update(
        elite_kills=sum(int(r["bosses_left"]) == 0 for r in full),
        elite_fights=len(full),
    )
    aux[name] = {
        (r["seed"], r["wave"]): (r["pressure_ticks"], r["boss_damage"])
        for i in BLOCKS
        for r in read(folder(arm, i) / "pressure.csv")
    }
frames = partial(encode_frames, root=D, aux=aux)
for case, seed in samples.items():
    cases[case] = {}
    for arm, name in [("off", "all"), ("on", "allM")]:
        dest = D / "replay" / f"{seed}-{arm}"
        rows = read(dest / "transformer.csv")
        plans = json.loads((dest / "plans.json").read_text())
        offset = 0
        cases[case][name] = {}
        for r in rows:
            w = r["wave"]
            trace = (
                plans[offset : offset + r["ticks"]] if w >= 11 and arm == "on" else None
            )
            offset += r["ticks"]
            if case != "main" and w != min(len(data[a][seed]) for a in ["off", "on"]):
                continue
            r["elitehp"] = 6000 if w < 14 else 9000 if w < 17 else 12000
            r["data"], buf = frames(
                dest / f"transformer/frames/{w}.json", r, name, trace
            )
            packed[r["data"]] = buf
            cases[case][name][w] = r
p = Path(__file__).resolve().parent
s = (
    (p / "viewer.html")
    .read_text()
    .replace("/*LICENSE*/", (p.parents[3] / "LICENSE").read_text())
    .replace("'elite','eliteM'", "'all','allM'")
    .replace("cases[k].elite", "cases[k].all")
    .replace(
        "choose('corner',15,'all','allM',877);",
        "closeup=false;$('speed').value='1';choose('main',19,'all','allM',1000);",
    )
    .replace("256 paired campaigns", "256 fresh campaigns")
)
s = (
    s[: s.index("The three corner demos")]
    + """Win gained and Win lost show the first seed where only one controller survived, at the wave where the other died. The full replay shows the first seed where both reached wave 20. Use Space to play and the arrow keys to step."""
    + s[s.index("</footer>") :]
)
for key, value in [("CASES", cases), ("SUMMARY", summary), ("DATA", packed)]:
    s = s.replace("/*" + key + "*/", json.dumps(value, separators=(",", ":")))
(D / "Fresh.html").write_text(s)
print(len(s))
