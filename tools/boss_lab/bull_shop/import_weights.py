"""Verify and copy pinned external weights from an extracted arena package."""

import argparse, hashlib, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def require_files(parser, learned):
    if not (HERE / "runtime/bull/attack/attack.so").is_file():
        parser.error("Run build.py first")
    for rel in json.loads((HERE / "weights.json").read_bytes()):
        if rel == "bull_shop.pt" and not learned:
            continue
        if not (HERE / rel).is_file():
            parser.error(f"Missing {rel}. See README.md for checkpoint setup.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "source", type=Path, help="Path to the extracted arena-bull-shop directory"
    )
    parser.add_argument(
        "--combat-only", action="store_true", help="Use a separately trained shop"
    )
    args = parser.parse_args()
    files = []
    for rel, expected in json.loads((HERE / "weights.json").read_bytes()).items():
        if rel == "bull_shop.pt" and args.combat_only:
            continue
        src = args.source / rel
        dst = HERE / rel
        if (
            not src.is_file()
            or hashlib.sha256(src.read_bytes()).hexdigest() != expected
        ):
            parser.error(f"Missing or unexpected checkpoint {src}")
        if dst.exists():
            if hashlib.sha256(dst.read_bytes()).hexdigest() != expected:
                parser.error(f"Refusing to overwrite {dst}")
        else:
            files.append((src, dst))
    for src, dst in files:
        shutil.copyfile(src, dst)
    print(f"Verified checkpoints, copied {len(files)}")


if __name__ == "__main__":
    main()
