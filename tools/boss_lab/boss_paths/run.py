import ctypes as ct, numpy as np,sys,time,os,json,csv
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
lib=ct.CDLL('./sim.so')
P=ct.c_void_p
lib.observe_all.argtypes=[P,P,ct.c_int]
lib.move_all.argtypes=[P,P,P,ct.c_int]
for name in ('observe_all','move_all','start','flush_trace'):getattr(lib,name).restype=None
