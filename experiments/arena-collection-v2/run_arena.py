"""Workspace default offline arena. Run with the bota_ai interpreter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


BASE = Path(__file__).resolve().parent / "arena-upstream"
ARENA = BASE / "tools/boss_lab/bull_shop"
REVISION = "d63c56a657ee9b9b43c251df3b2cc53c0f9a69ad"


def main():
    p = argparse.ArgumentParser(description="Common data export, coupled campaign or legacy Bull campaign")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--arena", choices=("common", "campaign", "bull"))
    p.add_argument("--until",type=int,choices=range(1,21),help="Stop campaign evaluation after this wave")
    p.add_argument("--train-pairs",type=int,help="Offline paired policy updates before evaluation")
    p.add_argument("--train-until",type=int,choices=range(2,21),help="Training wave limit")
    p.add_argument("--policies",type=Path,help="Existing offline campaign policy directory")
    p.add_argument("--compare",type=Path,help="Pair against a frozen offline policy directory")
    p.add_argument("--shop", choices=("transformer", "rules"), help="Legacy Bull campaign only")
    p.add_argument("--match", type=int, action="append", help="Common training match, repeatable")
    p.add_argument("--wave", type=int, choices=range(1,21), help="Filter common samples")
    args = p.parse_args()
    if not 1 <= args.count <= 128:
        p.error("Use 1 to 128 samples per match or campaigns per batch")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    if revision != REVISION:
        p.error(f"Unexpected arena revision {revision}. See ARENA.md")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    if args.arena is None:
        args.arena = "bull" if args.shop else "common"
    if args.arena=="campaign":
        from common_arena.records import TRAIN, training_folder
        if args.shop or args.wave or (args.match and len(args.match)>1):
            p.error("Campaign starts at wave 1 with one --match and its own menu policy")
        match = (args.match or [15])[0]
        if match not in TRAIN:
            p.error(f"Choose a campaign opening from {TRAIN}")
        if args.train_pairs is not None and args.train_pairs<0:
            p.error("Use zero or more training pairs")
        if args.compare and (args.train_pairs or args.train_until):
            p.error("A frozen comparison runs without training")
        try:
            training_folder(match)
        except ValueError as error:
            p.error(str(error))
        out = BASE.parent / "campaign-runs" / f"match-{match:03}-seed-{args.seed}"
        if out.exists():
            p.error(f"Output already exists at {out}. Choose a fresh seed.")
        cmd = [sys.executable,"-u","-m","common_arena.run_campaign","--revision",revision,
               "--match",str(match),"--seed",str(args.seed),"--count",str(args.count),
               "--until",str(args.until or 20),"--train-pairs",str(args.train_pairs or 0),
               "--train-until",str(args.train_until or 20),"--out",str(out)]
        if args.policies:
            cmd.extend(["--policies",str(args.policies.resolve())])
        if args.compare:
            cmd.extend(["--compare",str(args.compare.resolve())])
        subprocess.run(cmd,cwd=BASE.parent,env=env,check=True,
                       creationflags=getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0))
        print(f"Offline campaign at {out}")
        return
    if any(v is not None for v in (args.train_pairs,args.until,args.train_until,args.policies,args.compare)):
        p.error("Use --arena campaign for campaign options")
    if args.arena == "common":
        from common_arena.records import TRAIN, training_folder
        if args.shop:
            p.error("Use --shop only for the Bull campaign")
        matches = list(dict.fromkeys(args.match or TRAIN))
        try:
            for match in matches:
                _, metadata = training_folder(match)
                if args.wave and metadata["wave"] < args.wave:
                    p.error(f"Match {match} did not reach wave {args.wave}")
        except ValueError as error:
            p.error(str(error))
        out = BASE.parent / "common-runs" / f"seed-{args.seed}"
        if out.exists():
            p.error(f"Output already exists at {out}. Choose a fresh seed.")
        cmd = [sys.executable, "-u", "-m", "common_arena.export", "--revision", revision,
               "--seed", str(args.seed), "--count", str(args.count), "--out", str(out),
               "--matches", *map(str,matches)]
        if args.wave:
            cmd.extend(["--wave", str(args.wave)])
        subprocess.run(cmd, cwd=BASE.parent, env=env, check=True,
                       creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        print(f"Common training data at {out}")
        return
    if args.match or args.wave:
        p.error("--match and --wave apply only to the common arena")
    args.shop = args.shop or "transformer"
    learned = args.shop == "transformer"
    for name, expected in json.loads((ARENA / "weights.json").read_bytes()).items():
        if name == "bull_shop.pt" and not learned:
            continue
        path = ARENA / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            p.error(f"Missing or mismatched checkpoint {name}")

    script = "play_shop.py" if learned else "run.py"
    prefix = "transformer5" if learned else "shop5"
    out = ARENA / "runs" / f"{prefix}-{args.seed}-{args.count}"
    if out.exists():
        p.error(f"Output already exists at {out}. Choose a fresh seed.")
    print(f"Offline Bull | {revision[:12]} | {args.shop} shop | D5", flush=True)
    subprocess.run(
        [sys.executable, "-u", script, "--seed", str(args.seed), "--count", str(args.count)],
        cwd=ARENA, env=env, check=True,
        creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
    )
    (out / "base.json").write_text(json.dumps(dict(revision=revision, **vars(args)), indent=2))


if __name__ == "__main__":
    main()
