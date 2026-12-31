from v4.soldier_move import D
import live_shop,torch,json
from brotato_ai.ui.smg_survival import stat_changes,reroll_fee
from v4.rounded_menu import label
from v4.ui_automation import available_actions
CARDS = dict(max_hp=3, armor=1, dodge=3, speed=3, hp_regeneration=2, lifesteal=1,
             percent_damage=5, attack_speed=5, ranged_damage=2, range=15, crit_chance=3, harvesting=5)
NAMES = [*CARDS, "shotgun1", "shotgun2", "shotgun3", "reroll", "leave"]
def categories(choice):
    name = choice["id"]
    if name.startswith("weapon_"):
        return {11+int(name[-1]): 1} if name in {
            "weapon_double_barrel_shotgun_1", "weapon_double_barrel_shotgun_2", "weapon_double_barrel_shotgun_3"} else {}
    changes = stat_changes(choice)
    # A real card may expose several positive attributes or none at all.
    return {i: changes[k]/unit for i, (k, unit) in enumerate(CARDS.items()) if changes[k] > 0}


class Shop:
    def __init__(self):
        self.net=live_shop.load('transformer').eval().requires_grad_(False)
        self.steps=0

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
                if g["id"].startswith("weapon_double_barrel_shotgun_")]
        if not guns or len(guns)!=len(state["build"]["weapons"]) or state["build"]["character_id"]!="character_soldier":
            raise ValueError("Expected Soldier shotgun")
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
        logits=self.net(torch.tensor([x],dtype=torch.float32))[0]
        if not torch.isfinite(logits).all():raise ValueError('Bad shop scores')
        scores=logits.tolist()
        index = max(sorted(legal), key=scores.__getitem__)
        action = legal[index][1]
        self.steps += 1
        with (menu.output/"soldier-shop.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(dict(wave=w, x=x, legal=sorted(legal), logits=scores, selected=index,
                                  category=NAMES[index], button=action["id"])), file=log)
        return label(action, "hf_soldier_shop", scores[index])
