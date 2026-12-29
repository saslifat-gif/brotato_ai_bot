"""Append one local shop summary after a finished live match."""
import json
from datetime import datetime


def shop_summary(path):
    """Measure successive wallet readings within a shop, excluding wave income."""
    with path.open(encoding="utf8") as stream:
        return _summarize(stream)


def _summarize(stream):
    previous = None
    paid = rolls = investments = 0
    exits = {}
    for line in stream:
        row = json.loads(line)
        if row["phase"] != "shop":
            previous = None
            continue
        wave = int(row["wave"]["number"])
        cash = int(row["counters"]["materials"])
        if previous and previous[0] == wave:
            _, balance, role, source = previous
            spent = balance - cash
            if spent > 0 and role == "buy":
                paid += spent
                if source == "streamer_investment":
                    investments += spent
            elif spent > 0 and role == "reroll":
                rolls += spent
        if row["selected_role"] == "next_wave":
            exits[wave] = cash, len(row["build"]["weapons"])
        previous = wave, cash, row["selected_role"], row.get("policy_source")
    if not exits:
        return None
    last = max(exits)
    cash, slots = exits[last]
    detail = f"（其中主播预留特例{investments}）" if investments else ""
    return (f"记录到{len(exits)}次出店选择。同店相邻钱包读数，购买后减少{paid}{detail}，"
            f"刷新后减少{rolls}材料。第{last}店离开时余{cash}，武器{slots}把。")


def report_shop(match, character, outcome):
    if outcome not in ("death", "victory"):
        return
    source = match / "shop.jsonl"
    if not source.exists():
        return
    summary = shop_summary(source)
    if not summary:
        return
    run = match.parent
    log = run.parent / "viewer-feedback.md"
    stamp = "-".join(run.name.split("-")[:2])
    marker = f"商店结算 {stamp}/{match.name} "
    if log.exists() and marker in log.read_text(encoding="utf8"):
        return
    name = character.removeprefix("character_")
    result = "阵亡" if outcome == "death" else "胜利"
    with log.open("a", encoding="utf8") as stream:
        stream.write(f"\n**trainer** · {datetime.now():%H:%M} {marker}{name} {result}。{summary}\n")
