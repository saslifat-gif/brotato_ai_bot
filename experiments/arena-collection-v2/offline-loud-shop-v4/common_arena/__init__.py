"""Offline movement training with the GitHub project's V4 interfaces."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "arena-upstream"
sys.path[:0] = [str(UPSTREAM / "src"), str(UPSTREAM)]
