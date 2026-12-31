import ctypes as ct, numpy as np,sys,time,os,json,csv
from pathlib import Path

root=Path(__file__).resolve().parents[5]
native='mpc/plan.dll' if os.name=='nt' else 'mpc/plan.so'
lib=ct.CDLL(str(root/native))
P=ct.c_void_p
lib.observe_all.argtypes=[P,P,ct.c_int]
lib.move_all.argtypes=[P,P,P,ct.c_int]
for name in ('observe_all','move_all','start','flush_trace'):getattr(lib,name).restype=None
