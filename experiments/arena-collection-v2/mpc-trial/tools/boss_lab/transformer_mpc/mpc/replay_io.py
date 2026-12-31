import base64
import csv
import gzip
import hashlib
import json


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


def frames(path, row, arm, plans=None, *, root, aux):
    buf = path.read_bytes()
    cache = root / "cache"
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
