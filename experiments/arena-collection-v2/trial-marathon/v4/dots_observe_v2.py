"""Frozen Boss Paths models. Native button IDs and prices always come from the bridge."""
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from brotato_ai.ui.smg_survival import stat_changes, reroll_fee
from v4.d5_menu import label
from v4.dots_predict import LivePredictor
from v4.streamer_projectiles import ShotTracker
from v4.ui_automation import available_actions

LAB = Path(__file__).resolve().parents[1] / "tools/boss_lab"
SIM = LAB / "boss_paths"
CARDS = dict(max_hp=3, armor=1, dodge=3, speed=3, hp_regeneration=2, lifesteal=1,
             percent_damage=5, attack_speed=5, ranged_damage=2, range=15, crit_chance=3, harvesting=5)
NAMES = [*CARDS, "sling1", "sling2", "sling3", "reroll", "leave"]


def frozen(path, digest, sizes):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected checkpoint {path}")
    layers = []
    for i, j in zip(sizes, sizes[1:]):
        layers.extend((nn.Linear(i, j), nn.ReLU()))
    model = nn.Sequential(*layers[:-1])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


class DotsMovement(LivePredictor):
    def __init__(self, weights):
        self.net = frozen(SIM/"candidate/large.pt", weights["large.pt"]["sha256"], (216, 1024, 1024, 256, 9))
        self.lib = ct.CDLL(str(SIM/"sim.dll"))
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.lab_live.argtypes = [f, ct.c_int, f, f, f]
        self.lib.lab_demo_head.argtypes = [f]
        self.lib.lab_live.restype = self.lib.lab_demo_head.restype = None
        self.actor = np.zeros((9, 35), np.float32)
        self.lib.lab_demo_head(self.actor)
        self.frame = np.empty((321, 10), np.float32)
        self.features = np.empty((1, 216), np.float32)
        self.logits = np.empty(9, np.float32)
        self.tensor = torch.from_numpy(self.features)
        self.base = torch.from_numpy(self.logits)
        self.lib.live_stance.argtypes = [f, ct.c_int, f, f]
        self.lib.live_stance.restype = ct.c_float
        self.context = np.zeros(7, np.float32)
        self.wave = None
        self.tracker = ShotTracker()
        self.steps = 0


    def stance(self, state, prev, n, cost):
        wave = state["wave"]
        if self.wave != wave["number"]:
            self.wave = wave["number"]
            self.context.fill(0)
        c = self.context
        c[0] = state["counters"]["materials"]
        c[1] = wave["duration"] - wave["time_left"]
        c[2] = bool(wave.get("is_horde"))
        c[3] = any(e.get("is_boss") or e.get("is_elite") for e in state.get("enemies", ()))
        c[4] = min(24, c[4]+1) if prev == 0 else 0
        return self.lib.live_stance(self.frame, n, cost.numpy(), c)


def categories(choice):
    name = choice["id"]
    if name.startswith("weapon_"):
        return {11+int(name[-1]): 1} if name in {
            "weapon_slingshot_1", "weapon_slingshot_2", "weapon_slingshot_3"} else {}
    changes = stat_changes(choice)
    # A real card may expose several positive attributes or none at all.
    return {i: changes[k]/unit for i, (k, unit) in enumerate(CARDS.items()) if changes[k] > 0}


class DotsShop:
    def __init__(self, weights):
        self.net = frozen(SIM/"candidate/shop1M.pt", weights["shop1M.pt"]["sha256"], (40, 895, 874, 202, 17))
        self.steps = 0

    @torch.inference_mode()
    def choose(self, menu, state, saved):
        w = state["wave"]["number"]
        cash = state["counters"]["materials"]
        free = state["phase"] == "upgrade"
        roll = 0 if free else menu._shop_rerolls
        saved = saved or {}
        fee = reroll_fee(w, saved.get("paid", roll), saved.get("free", 0),
                         menu.stats["reroll_price_reduction"])
        guns = [int(g["id"][-1]) for g in state["build"]["weapons"]
                if g["id"].startswith("weapon_slingshot_")]
        if not free and len(guns) == 6:
            cash = max(0, cash - (100 if 5 <= w <= 7 else 50 if 8 <= w <= 16 else 0))
        page, legal = set(), {}
        enabled = {a["id"] for a in available_actions(state, "upgrade_choice" if free else "buy")}
        role = "upgrade_choice" if free else "buy"
        for a in state["ui"]["actions"]:
            c = a.get("choice")
            if a["role"] != role or not c or not a["id"].startswith("/"):
                continue
            if not free and a.get("name") != "BuyButton":
                continue
            options = categories(c)
            page.update(options)
            price = 0 if free else c.get("price", -1)
            if a["id"] not in enabled or not 0 <= price <= cash:
                continue
            if not free and (not c.get("affordable") or (a["id"], c["id"], state["counters"]["materials"]) in menu.rejected):
                continue
            for i, gain in options.items():
                # Prefer more of the chosen stat per material for duplicate buttons.
                value = gain/max(price, 1)
                if i not in legal or value > legal[i][0]:
                    legal[i] = value, a
        if not free:
            for i, role in [(15, "reroll"), (16, "next_wave")]:
                actions = list(available_actions(state, role))
                if actions and (i == 16 or (roll < 8 and fee <= cash)):
                    legal[i] = 1, actions[0]
        if not legal:
            return None
        scale = max(.1, 1 + (saved.get("item_price_modifier") or 0)/100)
        unit = max(1, round((18+4*w)*scale))
        x = [menu.stats[k]/(v*8) for k, v in CARDS.items()]
        x += [guns.count(i)/6 for i in range(1, 5)]
        x += [float(i in page) for i in range(15)]
        x += [w/20, cash/300, min(cash/unit, 6)/6, scale, fee/50, roll/8, float(free),
              (saved.get("bag_after_wave") or 0)/200, (saved.get("level") or menu.stats["level"] or 1)/20]
        scores = self.net(torch.tensor(x, dtype=torch.float32)).tolist()
        index = max(sorted(legal), key=scores.__getitem__)
        action = legal[index][1]
        # Observation only. The original choice goes to the game unchanged.
        from v4.slot_guard import unavailable_tiers
        blocked = unavailable_tiers(state, saved)
        from v4.slot_observe_v2 import observed_blocked
        v2 = observed_blocked(state, menu.builds)
        self.steps += 1
        with (menu.output/"dots-shop.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(dict(wave=w, slot_shadow=blocked, slot_v2=v2, slot_snapshot=bool(saved), x=x, legal=sorted(legal), logits=scores, selected=index,
                                  category=NAMES[index], button=action["id"])), file=log)
        return label(action, "dots_shop", scores[index])
