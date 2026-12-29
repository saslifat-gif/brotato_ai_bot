"""Send one decision per wave and one training milestone to the local feed."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

from tools.launch.decision_chat import send

STATS = {"ranged_damage":"远程伤害", "attack_speed":"攻速", "armor":"护甲",
         "max_hp":"生命上限", "speed":"移速", "dodge":"闪避", "damage":"伤害",
         "crit_chance":"暴击率", "hp_regeneration":"生命再生", "lifesteal":"吸血",
         "harvesting":"收获", "luck":"幸运", "range":"射程", "percent_damage":"伤害",
         "melee_damage":"近战伤害", "elemental_damage":"元素伤害", "engineering":"工程学"}
PERCENT = {"attack_speed", "speed", "crit_chance", "dodge", "lifesteal", "percent_damage"}


def upgrade_summary(item, final_stats):
    key = item.get("base_id", "").removeprefix("upgrade_")
    if key == "damage":
        key = "percent_damage"
    stat = STATS.get(key)
    if not stat:
        return "升级选了" + item["display_name"]
    value = final_stats.get("stat_" + key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{stat}现为{value:g}" + ("%" if key in PERCENT else "")
    return "提升" + stat


def confirmed_rows(rows):
    """Discard shop clicks that left both the wallet and inventory unchanged."""
    for index, row in enumerate(rows):
        if row["selected_role"] == "buy" and "counters" in row:
            if index + 1 >= len(rows):
                continue
            after = rows[index + 1]
            before_build = row.get("build") or {}
            after_build = after.get("build") or {}
            changed = any(before_build.get(k) != after_build.get(k) for k in ("items", "weapons"))
            if not changed and (row["counters"].get("materials")
                                == after.get("counters", {}).get("materials")):
                continue
        yield row


def decision(rows):
    rows = list(confirmed_rows(rows))
    guns = 0
    picks = []
    final_stats = (rows[-1].get("build", {}).get("stats", {})
                   if rows and rows[-1]["selected_role"] == "next_wave" else {})
    if rows and rows[-1]["selected_role"] == "next_wave" and any(
            r["selected_role"] == "recycle_spare" for r in rows):
        guns_left = rows[-1].get("build", {}).get("weapons", ())
        sticks = sum(w.get("base_id") == "weapon_stick" for w in guns_left)
        if sticks and sticks == len(guns_left):
            return f"回收备用武器，保留{sticks}根树枝"
    for row in rows:
        action = row["actions"][row["selected_index"]]
        item = action.get("choice") or {}
        name = item.get("display_name", "")
        if row["selected_role"] == "buy" and item.get("base_id") == "weapon_smg":
            guns += 1
        elif row["selected_role"] == "buy" and name:
            picks.append("买入" + ("连帽衫" if item.get("id") == "item_retromations_hoodie" else name))
        elif row["selected_role"] == "upgrade_choice" and name:
            picks.append(upgrade_summary(item, final_stats))
        elif row["selected_role"] == "take_item" and name:
            picks.append("宝箱拿了" + name)
    if guns and rows[-1]["selected_role"] == "next_wave":
        # Purchases can be merged immediately. Describe the actual loadout.
        weapons = rows[-1].get("build", {}).get("weapons", [])
        smgs = [w for w in weapons if w.get("base_id") == "weapon_smg"]
        if smgs and all(type(w.get("tier")) is int and 0 <= w["tier"] < 4 for w in smgs):
            tiers = Counter(w["tier"] for w in smgs)
            if len(tiers) == 1 and max(tiers) and len(smgs) > 1:
                return f"{len(smgs)}把冲锋枪都升到{'一二三四'[max(tiers)]}级了"
            if max(tiers):
                spread = "、".join(f"{tiers[t]}把{'一二三四'[t]}级" for t in sorted(tiers, reverse=True))
                return f"带上{len(smgs)}把冲锋枪。{spread}"
            return f"买入{guns}把冲锋枪。现在有{len(smgs)}把一起开火"
    if guns:
        picks.insert(0, f"买入{guns}把冲锋枪")
    return "，".join(list(dict.fromkeys(picks))[:2])


def main(match):
    previous = 0
    config = match.parent / "config.json"
    resumed = config.is_file() and bool(json.loads(config.read_bytes()).get("continued_from"))
    milestone = resumed
    while True:
        try:
            if not (match / "status.json").exists():
                time.sleep(1)
                continue
            status = json.loads((match / "status.json").read_bytes())
            if status["outcome"] != "training":
                return
            wave = status["wave"]
            if previous != wave:
                if resumed and previous == 0:
                    msg = f"从第{wave}波继续，保留之前的装备和训练进度。"
                elif wave == 1:
                    opening = json.loads((match / "opening.json").read_bytes())
                    danger = opening["choices"][-1]["selection"].split("_")[-1]
                    msg = f"全能者，危险{danger}。冲锋枪开局，从零训练走位。"
                else:
                    rows = [json.loads(line) for line in (match/"shop.jsonl").read_bytes().splitlines()]
                    choice = decision([r for r in rows if r["wave"]["number"] == wave-1])
                    msg = f"第{wave}波，{choice}。" if choice else ""
                if msg:
                    send(msg)
                    print(msg, flush=True)
                previous = wave
            elif not milestone and status["updates"] >= 1:
                send("第一次训练更新完成！继续练习走位。")
                milestone = True
        except (OSError, ValueError, KeyError, IndexError) as exc:
            print(type(exc).__name__, flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

