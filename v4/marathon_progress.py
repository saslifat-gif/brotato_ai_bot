"""Read only the local AI's completed Danger 5 matches, never the Steam save."""
import json
from pathlib import Path


def progress(runs: Path, roster):
    wins = set()
    for path in runs.glob("*/match-*/status.json"):
        try:
            result = json.loads(path.read_text())
            if result["outcome"] != "victory" or result["wave"] != 20:
                continue
            choices = json.loads(path.with_name("opening.json").read_text())["choices"]
            ids = {choice["selection"] for choice in choices}
            names = ids.intersection(roster)
            if len(names) == 1 and "difficulty_5" in ids:
                wins.update(names)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return len(wins), len(roster)
