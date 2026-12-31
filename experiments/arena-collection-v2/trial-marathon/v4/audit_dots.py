"""Replay logged shop decisions with the exact candidate. Check the live movement counts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from v4.dots_windows import SIM, DotsShop, NAMES


def audit(folder):
    def read(name):
        return json.loads((folder/name).read_bytes())

    def rows(name):
        path = folder/name
        return [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []

    settings = read("settings.json")
    verified = read("verified.json")
    counts = read("dots.json")
    manifest = json.loads((SIM/"candidate/metrics.json").read_bytes())
    for name in ("shop1M.pt", "large.pt", "sim.dll"):
        path = SIM/name if name == "sim.dll" else SIM/"candidate"/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != settings["weights"][name]:
            raise ValueError(f"Mismatch for {name}")
    if verified["danger"] != 6 or verified["policy_steps"] != {"dots": counts["movement"]}:
        raise ValueError("Unexpected difficulty or movement counts")
    shop = DotsShop(manifest)
    ui = rows("shop.jsonl")
    decisions = rows("dots-shop.jsonl")
    sent = [r for r in ui if r.get("policy_source") == "dots_shop"]
    if len(sent) != len(decisions) or len(sent) != counts["shop"]:
        raise ValueError("Shop decision count mismatch")
    with torch.inference_mode():
        for action, row in zip(sent, decisions):
            logits = shop.net(torch.tensor(row["x"], dtype=torch.float32))
            choice = max(sorted(row["legal"]), key=lambda i: logits[i].item())
            if (row["selected"] != choice or NAMES[choice] != row["category"]
                    or action["selected_id"] != row["button"] or row["wave"] != action["wave"]["number"]
                    or not torch.allclose(logits, torch.tensor(row["logits"]), atol=1e-4)):
                raise ValueError("Shop prediction differs from recorded command")
    return dict(**counts, other_ui=len(ui)-len(sent), categories=Counter(d["category"] for d in decisions),
                weights=settings["weights"], danger=verified["danger"], wave=verified["wave"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    torch.set_num_threads(1)
    result = json.dumps(audit(folder), indent=2)
    (folder/"model-audit.json").write_text(result, encoding="utf8")
    print(result)
