from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "jepa"), str(ROOT / "shop256")]
import os, sys, ctypes as ct, numpy as np

LAB = HERE.parent / "source/builder-calibration/tools/boss_lab/boss_paths"
sys.path.insert(0, str(LAB))
import run


lib = run.lib
lib.observe_all.argtypes = [run.P, run.P, ct.c_int]
lib.move_all.argtypes = [run.P, run.P, run.P, ct.c_int]
for name in (
    "observe_all",
    "move_all",
    "start",
    "flush_trace",
    "branch_futures",
    "local_summary",
    "frame_summary",
):
    getattr(lib, name).restype = None
lib.local_summary.argtypes = lib.branch_futures.argtypes = [run.P]
lib.frame_summary.argtypes = [run.P, ct.c_int, run.P]
from small_net import BASE, torch, load, AGES
import evaluate as ev
assert ev.sim.lib is lib
lib.inspect_base.argtypes = [run.P]
lib.inspect_base.restype = None
