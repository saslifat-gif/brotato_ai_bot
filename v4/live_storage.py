"""Read the active journal or a losslessly archived, completed game."""
import gzip
from pathlib import Path
import shutil
import subprocess

MiB = 1024**2
GiB = 1024**3
PLAIN_LOG_BUDGET = 512 * MiB
MODEL_BUDGET = 26 * GiB
FREE_RESERVE = 8 * GiB
MODELS = Path(__file__).resolve().parents[1] / "models"


def archive_path(path):
    return path.with_name(path.name + ".gz")


def has_log(path):
    return path.is_file() or archive_path(path).is_file()


def open_log(path, mode="rb"):
    """Open the plain file first, including during publication of the archive."""
    if mode not in ("rb", "rt"):
        raise ValueError("Journal reader requires rb or rt")
    options = {"encoding": "utf-8"} if mode == "rt" else {}
    try:
        return path.open(mode, **options)
    except FileNotFoundError:
        return gzip.open(archive_path(path), mode, **options)


def usage(models):
    # The Linux runner uses one filesystem. Count allocated blocks once per inode.
    if not models.exists():
        return 0, shutil.disk_usage(models.parent).free
    command = ["du", "-sx", "-B1", "--", str(models)]
    try:
        used = subprocess.check_output(command, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        # An active writer may have replaced a temporary status file mid-scan.
        used = subprocess.check_output(command)
    return int(used.split()[0]), shutil.disk_usage(models).free


def require_space(models, *, allowance=GiB):
    """Check before launching a new job, never during combat or a checkpoint write."""
    used, free = usage(models)
    if used + allowance > MODEL_BUDGET or free < FREE_RESERVE + allowance:
        raise RuntimeError(
            f"Storage limit reached. Models {used/GiB:.2f}/{MODEL_BUDGET/GiB:g} GiB, "
            f"free {free/GiB:.2f} GiB, reserve {FREE_RESERVE/GiB:g} GiB, "
            f"next job allowance {allowance/GiB:g} GiB. "
            "Run python3 -m tools.launch.storage to inspect."
        )


def require_arena_space(destination):
    """Apply the project budget to offline jobs writing under models/."""
    if destination.resolve().is_relative_to(MODELS.resolve()):
        require_space(MODELS)
