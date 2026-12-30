from pathlib import Path
import sys, time

D = Path(__file__).resolve().parent
ROOT = D.parent
sys.path.insert(0, str(ROOT / "allwaves"))
from roll import Guard, play, lib, ev, np, torch, ct, csv, json
from collections import defaultdict

sim = ev.sim
lib.move_mpc.argtypes = lib.move_all.argtypes
lib.move_mpc.restype = None
lib.config.argtypes = [ct.c_int, ct.c_int]
lib.config.restype = None
lib.diagnostics.argtypes = [ct.c_void_p]
lib.diagnostics.restype = None
torch.set_num_threads(1)
lib.calibration_mode.argtypes = [ct.c_int]
lib.calibration_mode(1)
lib.use_stance(1)


def stats():
    z = np.zeros(12, "f")
    lib.diagnostics(z.ctypes.data)
    return z


def install(on=True, start=0):
    lib.config(on, start)
    lib.move_all = lib.move_mpc


def load(path):
    builds = defaultdict(sim.Loadout)
    end = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            k = int(r["seed"])
            b = builds[k]
            b.stats["max_hp"] += int(r["level"]) - b.level
            b.level = int(r["level"])
            b.xp = float(r["xp"])
            b.cash = int(r["cash"])
            b.bank = int(r["bag"])
            assert [
                b.stats[n]
                for n in [
                    "armor",
                    "speed",
                    "dodge",
                    "ranged_damage",
                    "damage_turrets",
                    "harvesting",
                ]
            ] == [
                int(r[n])
                for n in ["armor", "speed", "dodge", "ranged", "turrets", "harvest"]
            ]
            assert b.stats["max_hp"] == int(r["hp_start"]) and sorted(
                b.weapons, reverse=True
            ) == list(map(int, r["guns"].split("-")))
            if int(r["wave"]) == 15:
                end[k] = (b, r)
                continue
            if int(r["clear"]):
                b.harvest()
            for a in r["actions"].split():
                a = a.removeprefix("crate_").removeprefix("free_")
                if a in sim.cards:
                    b.stats[a] += sim.cards[a]
                elif a.startswith("sling"):
                    assert b.promote(int(a[-1]))
                elif a == "turret":
                    b.stats["damage_turrets"] += 1
                    b.stats["armor"] += 2
                else:
                    assert a in ("reroll", "leave")
    return end
