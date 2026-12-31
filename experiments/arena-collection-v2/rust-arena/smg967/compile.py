"""Read-only import of the exact tested lane engine; no DLL rebuild here."""
from pathlib import Path
import importlib.util
D=Path(__file__).resolve().parent
ROOT=D.parent
def existing(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
engine=existing('pinned_collection_engine',ROOT/'collection961/compile.py')
profiles=existing('smg_resource_floor',ROOT/'flint_items/sensors/sickforce/profiles.py')
T,sha,pins=engine.T,engine.sha,engine.pins
