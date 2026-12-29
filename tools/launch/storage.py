"""Inspect storage or compress only verified, retired Linux decision journals."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

from v4.live_storage import (FREE_RESERVE, GiB, MiB, MODEL_BUDGET, PLAIN_LOG_BUDGET,
                             archive_path, usage)

RUNS = Path(__file__).resolve().parents[2] / "models/live-linux"
SESSION = re.compile(r"[0-9]{8}-[0-9]{6}-[a-z0-9_]{8}")


def retired(path, runs):
    """A verified single-match game, excluding both live pointers and resumable games."""
    session = path.parent.parent
    if (not SESSION.fullmatch(session.name)
            or path != runs / session.name / "match-001/decisions.jsonl"
            or runs.is_symlink() or session.is_symlink() or path.parent.is_symlink()):
        return False
    try:
        for marker in ("current", "verified"):
            name = (runs / marker).read_text().strip()
            if not SESSION.fullmatch(name) or name == session.name:
                return False
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.getuid() or not info.st_size):
            return False
        game = json.loads((session / "verified-game.json").read_bytes())
        state = json.loads((session / "session.json").read_bytes())
        status = json.loads((path.parent / "status.json").read_bytes())
        integrity = json.loads((session / "integrity.json").read_bytes())
        return (game["session"] == session.name and game["result"] in ("victory", "death")
                and state["state"] == status["outcome"] == game["result"]
                and integrity["reload"] is True)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def plan(runs, budget=PLAIN_LOG_BUDGET):
    files = sorted(path for path in runs.glob("*/match-001/decisions.jsonl")
                   if retired(path, runs))
    sizes = [path.stat().st_size for path in files]
    remaining = total = sum(sizes)
    selected = []
    for path, size in zip(files, sizes):
        if remaining <= budget:
            break
        # A previous interrupted publication can leave both names. Leave both
        # untouched and keep processing independent games.
        if os.path.lexists(archive_path(path)):
            continue
        selected.append(path)
        remaining -= size
    return total, selected


def fingerprint(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def sync_directory(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def compress(path, runs):
    """Publish without overwriting, and require a full decompression and SHA-256 check."""
    if not retired(path, runs):
        raise ValueError(f"Game is not eligible for archiving: {path}")
    original = path.lstat()
    dest = archive_path(path)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    if shutil.disk_usage(path).free < original.st_size + 64 * MiB:
        raise OSError("Insufficient scratch space for a verified archive")
    checksum = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".decisions-") as temp:
        with path.open("rb") as src, gzip.GzipFile(
                filename="", mode="wb", fileobj=temp, compresslevel=1, mtime=0) as out:
            if fingerprint(os.fstat(src.fileno())) != fingerprint(original):
                raise ValueError(f"Journal changed before opening: {path}")
            while block := src.read(MiB):
                checksum.update(block)
                out.write(block)
        temp.flush()
        os.fsync(temp.fileno())
        if temp.tell() >= original.st_size:
            return 0
        with gzip.open(temp.name, "rb") as check:
            if hashlib.file_digest(check, "sha256").digest() != checksum.digest():
                raise ValueError(f"Archive verification failed: {path}")
        # A crash during publication can leave both copies. Readers prefer the original.
        os.link(temp.name, dest)
        sync_directory(path.parent)
        if (not retired(path, runs) or fingerprint(path.lstat()) != fingerprint(original)
                or not os.path.samefile(temp.name, dest)):
            raise ValueError(f"Journal or session changed during archiving: {path}")
        path.unlink()
        sync_directory(path.parent)
        return original.st_size - temp.tell()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Archive eligible logs above budget")
    args = parser.parse_args()
    # The current pointer is replaced between matches, so lock its stable parent.
    lock = os.open(RUNS, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        total, files = plan(RUNS)
        print(f"Retired plain logs {total/MiB:.1f}/{PLAIN_LOG_BUDGET/MiB:g} MiB, "
              f"{len(files)} to archive", flush=True)
        if args.apply:
            saved = 0
            for index, path in enumerate(files, 1):
                saved += compress(path, RUNS)
                if index % 20 == 0 or index == len(files):
                    print(f"Checked {index}/{len(files)}, saved {saved/GiB:.3f} GiB", flush=True)
    finally:
        os.close(lock)
    used, free = usage(RUNS.parent)
    print(f"Models {used/GiB:.2f}/{MODEL_BUDGET/GiB:g} GiB, free {free/GiB:.2f} GiB, "
          f"reserve {FREE_RESERVE/GiB:g} GiB")


if __name__ == "__main__":
    main()
