"""Run the isolated Bull-Attack arena. Refuse to replace a previous result."""

import argparse, csv, hashlib, json, os, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
target = here / "runtime/bull/attack"
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--count", type=int, default=1)
parser.add_argument("--shop-danger", type=int, choices=(5, 6), default=5)
args = parser.parse_args()
if not 1 <= args.count <= 128:
    parser.error("Use batches of 1 to 128")
out = here / "runs" / f"shop{args.shop_danger}-{args.seed}-{args.count}"
from import_weights import require_files

require_files(parser, learned=False)
out.mkdir(parents=True, exist_ok=False)
manifest = dict(
    vars(args),
    sources=json.loads((here / "pool.json").read_bytes())["sources"],
    hashes={
        f.relative_to(here).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in [
            target / "attack.so",
            here / "pool.json",
            here / "arena.py",
            here / "native_shop.py",
            *sorted((here / "runtime").rglob("*.pt")),
        ]
    },
)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
env = dict(
    os.environ,
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    PYTHONUTF8="1",
    BULL_SHOP_DANGER=str(args.shop_danger),
)
with (out / "battle.log").open("w") as log:
    subprocess.run(
        [
            sys.executable,
            "-u",
            "battle.py",
            "after",
            str(args.seed),
            str(args.count),
            str(out),
        ],
        cwd=target,
        env=env,
        check=True,
        stdout=log,
    )
with (out / "transformer.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    events = json.loads(row["shop_transactions"])
    if row["clear"] == "1" and int(row["wave"]) < 20:
        assert events and events[-1][1] == "next_wave"
        assert sum(x[2] for x in events) == int(row["spent"])
        assert all(x[3] >= 0 for x in events)
    else:
        assert not events
print(
    out, len(rows), "waves", sum(bool(r["shop_cash_in"]) for r in rows), "shop visits"
)
