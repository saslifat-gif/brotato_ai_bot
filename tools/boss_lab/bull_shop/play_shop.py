"""Play isolated campaigns using learned shop actions, with combat frozen."""

import argparse, os, sys, csv, hashlib, json, runpy
from pathlib import Path
from collections import Counter
from policy import torch, ns, HERE, load, arrays, encode, frame, track


class Student:
    net = None
    counts = Counter()

    def __init__(self, danger):
        if danger != 5:
            raise ValueError("Trained with Danger 5 shop only")
        self.paid = self.free = 0
        self.last_wave = None

    @torch.inference_mode()
    def decide(self, *args):
        row = frame(self, *args)
        w, phase, cash, build, actions, stats = args
        x = arrays(1)
        encode(row, x, 0)
        logits = self.net(*(torch.from_numpy(a) for a in x))[0][: len(actions)]
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits")
        raw = int(logits.argmax())
        for i, (role, name, on, cost, locked, num, age, flipped) in enumerate(row[-1]):
            if (
                (role == "lock" and (flipped or (not locked and row[5] >= 2)))
                or (phase == "upgrade" and role == "reroll" and self.uproll >= 4)
                or (phase == "shop" and self.steps >= 90 and role != "next_wave")
            ):
                logits[i] = -torch.inf
        idx = int(logits.argmax())
        a = actions[idx]
        if not a["enabled"] or logits[idx] <= -1e5:
            raise ValueError("No legal action")
        self.counts["actions"] += 1
        self.counts["guard_changes"] += int(raw != idx)
        self.counts[a["role"]] += 1
        track(self, phase, a, row, idx)
        return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    if not 1 <= args.count <= 128:
        p.error("Use batches of 1 to 128")
    out = HERE / "runs" / f"transformer5-{args.seed}-{args.count}"
    from import_weights import require_files

    require_files(p, learned=True)
    os.environ["BULL_SHOP_DANGER"] = "5"
    dest = HERE / "runtime/bull/attack"
    ck = HERE / "bull_shop.pt"
    torch.set_num_threads(1)
    Student.net = load(ck)
    out.mkdir(parents=True, exist_ok=False)
    ns.OfflineMenu = Student
    os.chdir(dest)
    sys.path.insert(0, str(dest))
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    files = [
        ck,
        HERE / "policy.py",
        HERE / "collect.py",
        HERE / "play_shop.py",
        HERE / "pool.json",
        HERE / "arena.py",
        HERE / "native_shop.py",
        dest / "attack.so",
        *sorted((HERE / "runtime").rglob("*.pt")),
    ]
    meta = dict(
        vars(args),
        shop_danger=5,
        shop_model="bull_shop_transformer_256025",
        hashes={f.relative_to(HERE).as_posix(): sha(f) for f in files},
    )
    sys.argv = ["battle.py", "after", str(args.seed), str(args.count), str(out)]
    runpy.run_path(str(dest / "battle.py"), run_name="__main__")
    with (out / "transformer.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    receipts = 0
    for r in rows:
        r["shop_model"] = meta["shop_model"]
        events = json.loads(r["shop_transactions"])
        if r["clear"] == "1" and int(r["wave"]) < 20:
            cash = int(r["shop_cash_in"])
            assert events[-1][1] == "next_wave"
            for w, name, cost, balance in events:
                assert w == int(r["wave"]) and balance == cash - cost and balance >= 0
                cash = balance
            assert cash == int(r["shop_cash_out"]) and int(
                r["shop_cash_in"]
            ) - cash == int(r["spent"])
            receipts += len(events)
        else:
            assert not events
    assert receipts == Student.counts["actions"] > 0
    with (out / "transformer.csv").open("w", newline="") as f:
        a = csv.DictWriter(f, fieldnames=rows[0].keys())
        a.writeheader()
        a.writerows(rows)
    meta["decisions"] = Student.counts
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(out, len(rows), "waves", Student.counts, flush=True)


if __name__ == "__main__":
    main()
