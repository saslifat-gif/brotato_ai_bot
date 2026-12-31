"""Copy local generated C++ headers into isolated backends without overwrites."""
import argparse
from pathlib import Path
from shutil import copyfileobj

ROOT = Path(__file__).resolve().parent / "rust-arena"
SENSORS = ROOT / "flint_items" / "sensors"


def links():
    for name in ("motion", "strike", "cadence", "cadence51"):
        yield SENSORS / "volumes" / "dimensions.inc", SENSORS / name
    for folder in [SENSORS / name for name in ("sick", "sickdex", "sickstone")] + [
        ROOT / "collection961" / "dynamics"
    ]:
        yield SENSORS / "volumes" / "dimensions.inc", folder
        for header in ("all_dims.inc", "motion_specs.inc", "attack_specs.inc", "tempo.inc"):
            yield SENSORS / "cadence51" / header, folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write missing includes (default: preview)")
    args = parser.parse_args()
    pending = []
    missing = set()
    for source, folder in links():
        target = folder / source.name
        if not folder.resolve().is_relative_to(ROOT) or target.is_symlink() or source.is_symlink():
            raise SystemExit(f"Unsafe local path: {target}")
        if not source.is_file():
            missing.add(source.relative_to(ROOT))
        elif target.exists():
            if target.read_bytes() != source.read_bytes():
                raise SystemExit(f"Refusing to overwrite different header: {target}")
        else:
            pending.append((source, target))
    if missing:
        raise SystemExit("Generate these headers locally first:\n" + "\n".join(map(str, sorted(missing))))
    for source, target in pending:
        print(source.relative_to(ROOT), "->", target.relative_to(ROOT))
        if args.apply:
            with source.open("rb") as src, target.open("xb") as dst:
                copyfileobj(src, dst)


if __name__ == "__main__":
    main()
