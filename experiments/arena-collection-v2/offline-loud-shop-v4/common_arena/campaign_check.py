"""Score the campaign economy on held-out menus and branch a training shop."""
from collections import Counter
from copy import deepcopy
import json
from .records import TEST,folder,read
from .campaign import Campaign
from .economy import Build,WEAPONS,weapon_allowed,price,reroll_fee


def audit(match):
    path,meta = folder(match)
    rows = [json.loads(line) for line in (path/"shop.jsonl").read_bytes().splitlines()]
    counts = Counter(false_blocks=0)
    paid = 0
    wave = None
    for i,r in enumerate(rows):
        if r["phase"]!="shop":
            continue
        w = r["wave"]["number"]
        if w!=wave:
            wave,paid = w,0
        stats = Counter()
        for c in r["build"]["items"]:
            for e in c["effects"]:
                if e["key"] and not e.get("custom_key") and isinstance(e.get("value"),(int,float)):
                    stats[e["key"]] += e["value"]
        for a in r["actions"]:
            c = a.get("choice")
            if a["name"]=="BuyButton" and c and not c.get("locked"):
                counts["unlocked_rows"] += 1
                counts["price_matches"] += price(c["base_value"],w,stats["items_price"])==c["price"]
                if a["enabled"]:
                    counts["enabled_rows"] += 1
                    counts["enabled_price_matches"] += price(c["base_value"],w,stats["items_price"])==c["price"]
        if i+1==len(rows) or rows[i+1]["wave"]["number"]!=wave:
            continue
        spent = r["counters"]["materials"]-rows[i+1]["counters"]["materials"]
        if r["selected_role"]=="reroll":
            if spent==0:
                counts["zero_cost_rerolls"] += 1
                continue
            counts["paid_rerolls"] += 1
            counts["fee_matches"] += spent==reroll_fee(w,paid,0,stats["reroll_price_reduction"])
            paid += 1
        elif r["selected_role"]=="buy":
            c = r["actions"][r["selected_index"]]["choice"]
            counts["buy_attempts"] += 1
            counts["paid_as_displayed"] += spent==c["price"]
            if c["category"]=="weapon":
                limit = 0 if meta["character"]=="Bull" else 6
                inventory = [(g["base_id"],g["tier"]) for g in r["build"]["weapons"]]
                available = weapon_allowed(inventory,limit,c["base_id"],c["tier"])
                if spent==c["price"]:
                    counts["paid_weapons"] += 1
                    counts["false_blocks"] += not available
                elif spent==0:
                    counts["zero_cost_weapon_attempts"] += 1
                    counts["blocked_zero_cost"] += not available
    return counts


FIELDS = ("damage","cooldown_frames","range")


def next_wave(match):
    """Use only the previous receipt as input. Never reset a campaign to a test build."""
    receipts = json.loads((folder(match)[0]/"builds.json").read_bytes())
    counts = Counter(missing_receipts=0,unmatched_loadouts=0,unsupported_slots=0,slots=0)
    seen = set()
    for frame in read(match,"samples"):
        w = frame["wave"]["number"]
        if w==1 or w in seen:
            continue
        seen.add(w)
        receipt = receipts.get(str(w-1))
        if not receipt or receipt["wave"]!=w-1:
            counts["missing_receipts"] += 1
            continue
        stats = Counter(receipt["stats"])
        hp = max(1,min(stats["max_hp"],stats["hp_cap"] or 99999999))
        counts["waves"] += 1
        counts["max_hp_matches"] += hp==frame["player"]["max_health"]
        slots = [name.rsplit("_",1) for name in receipt["weapons"]]
        actual = frame["combat"]["weapons"]
        if [name for name,_ in slots]!=[g["id"] for g in actual]:
            counts["unmatched_loadouts"] += 1
            continue
        for (name,tier),gun in zip(slots,actual):
            if name not in WEAPONS or tier not in ("1","2","3","4"):
                counts["unsupported_slots"] += 1
                continue
            predicted, = Build.gun_stats([(name,int(tier)-1)],stats)
            counts["slots"] += 1
            for key in FIELDS:
                counts[key+"_matches"] += predicted[key]==gun[key]
                counts[key+"_absolute_error"] += abs(predicted[key]-gun[key])
    return counts


def branch(seed=902):
    game = Campaign(1,seed,until=2)
    while game.phase=="combat":
        game.step(2)
    while game.phase in ("upgrade","item_found"):
        game.step(next(i for i,valid in enumerate(game.mask()[:4]) if valid))
    if game.phase!="shop":
        raise ValueError("No shop to branch")
    action = next(i for i,c in enumerate(game.menu.cards) if c["weapon"] and game.mask()[i])
    result = {}
    for name in ("skip","buy"):
        g = deepcopy(game)
        if name=="buy":
            g.step(action)
        g.step(5)
        while g.phase=="combat":
            g.step(2)
        result[name] = dict(wave=g.waves[-1],transactions=g.events)
    return result


def report(seed=902):
    counts,combat = Counter(),Counter()
    rows,openings = {},{}
    for m in TEST:
        rows[m] = audit(m)
        counts.update(rows[m])
        openings[m] = next_wave(m)
        combat.update(openings[m])
    errors = {k:round(combat[k+"_absolute_error"]/combat["slots"],4) for k in FIELDS}
    return dict(simulator="common_campaign_v1.1",held_out=rows,total=counts,
                receipt_to_next_wave=dict(matches=openings,total=combat,mean_absolute_error=errors),
                simulated_branch=branch(seed),match=1,seed=seed)


if __name__=="__main__":
    print(json.dumps(report(),indent=2))
