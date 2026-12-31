"""Small offline match sheet built from a verified run. No game assets or live save."""
from __future__ import annotations

from collections import defaultdict
from html import escape
import json
from pathlib import Path

from brotato_ai.ui.roster import PROFILES, main_stat
from v4.d5_loadout import DEMON, PISTOL, RANGER, WELL_ROUNDED, starting_guns, weapon_label


STYLE = """
:root{font-family:system-ui,sans-serif;color:#e4e9ef;background:#111820;color-scheme:dark}
body{margin:0 auto;padding:32px 22px 42px;max-width:1090px}
header{border-bottom:1px solid #42505c;padding-bottom:19px}
h1{font-size:clamp(26px,5vw,46px);letter-spacing:-.04em;line-height:1.16;margin:.35em 0}
h2{font-size:20px;margin:32px 0 6px}p,summary{font-size:15px;line-height:1.6;color:#bdcbd6;margin:5px 0}
small{font-size:12px;letter-spacing:.15em;font-weight:700;color:#6be3ba}
section{display:flex;gap:25px 52px;flex-wrap:wrap;margin:24px 0}
strong{font-size:26px;font-weight:620;display:block}section div{color:#bdcbd6;font-size:13px}
section strong{color:#fff;font-variant-numeric:tabular-nums}
.wrap{overflow:auto;margin:15px 0}table{border-spacing:0;width:100%;font-variant-numeric:tabular-nums}
td,th{font-size:14px;padding:10px 8px;border-bottom:1px solid #2f3c4a;text-align:right;white-space:nowrap}
td:nth-child(2),td:nth-child(3),th:nth-child(2),th:nth-child(3){text-align:left}
th{color:#adc0d1;font-size:12px}tbody tr:hover{background:#1b2c37}
.tier{background:#758198;color:#0b1420;font-size:12px;display:inline-block;border-radius:3px;min-width:16px;text-align:center;margin:0 1px;font-weight:700}
.t2{background:#76c4ee}.t3{background:#c39bff}.t4{background:#ff8b88}
.bar{display:inline-block;min-width:75px;height:7px;background:#364857;border-radius:2px;vertical-align:middle;margin-right:8px;overflow:hidden}
.bar span{display:block;height:100%;background:#61d8b0}.warn span{background:#ffb677}
details{border-bottom:1px solid #2f3c4a;padding:5px 0}
summary{cursor:pointer;color:#e4e9ef}summary:hover{color:#6be3ba}details p{margin:0 0 9px 17px}
footer{margin-top:32px;border-top:1px solid #42505c;padding-top:14px}
"""


def trades(path: Path):
    """UI requests are distinct from the confirmed inventory at the next wave."""
    choices = defaultdict(list)
    if path.exists():
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            role = row["selected_role"]
            if role == "recycle_pistol":
                choices[row["wave"]["number"]].append("Recycle starter pistol")
                continue
            if role not in {"buy", "upgrade_choice", "take_item", "recycle_item"}:
                continue
            a = row["actions"][row["selected_index"]].get("choice", {})
            name = a.get("id", "").removeprefix("item_").removeprefix("weapon_").removeprefix("upgrade_")
            name = name.replace("smg_", "SMG ").replace("_", " ")
            prefix = {"buy": "Buy", "upgrade_choice": "Level up", "take_item": "Take",
                      "recycle_item": "Recycle"}[role]
            price = f' ({a["price"]})' if role == "buy" and "price" in a else ""
            choices[row["wave"]["number"]].append(escape(f"{prefix} {name}{price}"))
    return choices


def render(directory: Path, summary: dict) -> str:
    finish = json.loads((directory / "finish.json").read_bytes())
    builds = json.loads((directory / "builds.json").read_bytes()) if summary["verified_shops"] else {}
    settings = json.loads((directory / "settings.json").read_bytes())
    character = settings.get("character", WELL_ROUNDED)
    roster = character in PROFILES
    opening = json.loads((directory/"opening.json").read_bytes()).get("difficulty_build", {}) if roster or character == RANGER else {}
    equipment = [w["id"] for w in opening.get("weapons", [])] if opening else starting_guns(character)
    weapon = escape(weapon_label(character, equipment))
    starter = "2 × SMG" if equipment == ["weapon_smg_1"]*2 else weapon
    screen = summary.get("display", {}).get("screen")
    display = f" · Borderless {screen[0]} × {screen[1]}" if screen else ""
    currency = "max HP" if character == DEMON else "materials"
    stat = main_stat(character, equipment) if roster else ("melee_damage" if character == DEMON else "ranged_damage")
    flat_stat = stat.removesuffix("_damage").title()
    legend = " P marks the starting pistol." if character == RANGER and PISTOL in equipment else ""
    rows, shops = [], []
    decisions = trades(directory / "shop.jsonl")
    for w in finish["waves"]:
        n = w["wave"]
        base_stats = {k.removeprefix("stat_"): v for k, v in opening.get("stats", {}).items()}
        b = builds.get(str(n-1), {"weapons": equipment,
                                  "stats": base_stats or {"speed": 5 if character == WELL_ROUNDED else 0}})
        stats = b["stats"]
        encounter = ", ".join(i.removeprefix("boss_").replace("_", " ").title() for i in w["names"])
        name = escape(encounter or ("Horde" if w["horde"] else "Standard"))
        before = b.get("elites_killed")
        after = builds.get(str(n), {}).get("elites_killed")
        if encounter and n < 20 and before is not None and after is not None:
            name += " · defeated" if after > before else " · survived"
        guns = "".join(f'<span class="tier t{x[-1]}" title="{escape(x)}">{x[-1]}</span>'
                       for x in sorted(b["weapons"], key=lambda x: x[-1])
                       if character != RANGER or x != PISTOL)
        if character == RANGER and PISTOL in b["weapons"]:
            guns += ' <span class="tier" title="Starting pistol">P</span>'
        hp = w["low_hp"]
        pct = min(100., 100 * hp / max(1, w["max_hp"]))
        bar = f'<i class="bar{" warn" if pct < 50 else ""}"><span style="width:{pct:.1f}%"></span></i>'
        numbers = (w["hits"], stats.get(stat, 0), stats.get("percent_damage", 0),
                   stats.get("attack_speed", 0), stats.get("armor", 0), stats.get("lifesteal", 0),
                   stats.get("speed", 0))
        rows.append(f'<tr><td>{n:02}</td><td>{name}</td><td>{guns}</td>'
                    f'<td>{bar}{hp:g} / {w["max_hp"]:g}</td>'
                    + "".join(f"<td>{v:g}</td>" for v in numbers) + "</tr>")
        if n in decisions:
            shops.append(f'<details><summary>After wave {n} &nbsp; · &nbsp; {len(decisions[n])} selections'
                         f'</summary><p>{" &nbsp; · &nbsp; ".join(decisions[n])}</p></details>')
    outcome = "Victory" if summary["victory"] else "Defeat"
    last = summary["final_wave"]
    secs = round(summary["elapsed_seconds"])
    metrics = (("Native waves", summary["native_waves"]), ("Shops checked", summary["verified_shops"]),
               ("Waves without a hit", len(summary["no_hit_waves"])), ("Retries", summary["retries"]),
               ("Run time", f"{secs//60}:{secs%60:02}"), ("HP at finish", f'{last["hp"]:g} / {last["max_hp"]:g}'))
    cards = "".join(f"<div><strong>{v}</strong>{k}</div>" for k, v in metrics)
    title = f'{outcome} on wave {summary["wave"]}'
    control = ("Title screen start" if summary.get("startup_selections", [])[:1] == ["start"]
               else "Bot chose the weapon and difficulty" if settings.get("from_weapon")
               else "Full restart from results" if settings["restart"]
               else "Fresh start from difficulty selection")
    fight = summary.get("final_fight")
    ending = ""
    if fight and fight["bosses"]:
        names = " and ".join(escape(k.removeprefix("boss_").title()) for k in fight["bosses"])
        ended = ("Both bosses defeated" if fight.get("early_double_boss_clear")
                 else "Victory" if summary["victory"] else "Defeat")
        ending = (f'<h2>Wave 20 · {names}</h2><p>{ended} after {fight["seconds"]:.2f} seconds '
                  f'of a {fight["duration"]:g}-second wave. The lowest recorded HP was {last["low_hp"]:g}. '
                  f'HP fell {last["hits"]} {"time" if last["hits"] == 1 else "times"} during the fight.</p>')
    audit = summary["control_audit"]
    damage = ""
    axe = summary.get("ghost_axes")
    if axe:
        end_damage = axe["ending_damage"]
        last_note = (f' The final recorded stat was {end_damage:+g}%.' if end_damage is not None else "")
        damage = (f'<h2>Ghost Axe damage</h2><p>Entering wave {summary["wave"]}, the build had '
                  f'{axe["entering_damage"]:+g}% damage, {axe["melee"]:+g} melee damage and '
                  f'{axe["attack_speed"]:+g}% attack speed.{last_note} '
                  'The percentage includes equipment and upgrades as well as axe kills.</p>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Brotato · {'Nightmare' if summary.get('danger') == 6 else 'Danger ' + str(summary['danger'])} · {title}</title><style>{STYLE}</style>
<body><header><small>BROTATO &nbsp; / &nbsp; CRASH ZONE &nbsp; / &nbsp; {'NIGHTMARE' if summary.get('danger') == 6 else 'DANGER ' + str(summary['danger'])}</small>
<h1>{title}</h1><p>{escape(summary["character"])} · {starter} · Solo · Standard enemy HP, speed and damage · Endless off{display}</p></header>
<section>{cards}</section>{ending}{damage}
<h2>Combat and build</h2><p>Each row shows the equipped tiers and base stats entering combat.
The bar shows the lowest observed HP as a share of maximum HP during the wave.{legend}</p>
<div class="wrap"><table><thead><tr><th>Wave</th><th>Encounter</th><th>{"Weapon" if roster else weapon} tiers</th><th>Min / max HP</th>
<th>Hits</th><th>{flat_stat}</th><th>Damage %</th><th>Atk speed %</th><th>Armor</th><th>Steal %</th><th>Speed %</th>
</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<h2>Between waves</h2><p>Expand a wave to inspect upgrades, crate decisions and purchase requests.
Prices are in {currency}. Rerolls and locks are omitted.</p>{"".join(shops)}
<footer><small>VERIFICATION</small><p>{control}. Checked {audit["ui_commands"]:,} native menu actions
and {audit["samples"]:,} combat samples. The opening inventory and materials in each wave matched the
game log. The terminal signal confirmed the result. Hit counts use observed health decreases.
HP at the finish excludes post-wave rewards. Conditional bonuses may change effective stats in combat.</p>
<p>Game {escape(str(settings["settings"].get("version", "")))} · Bridge {escape(str(summary["bridge"]))}
· Policy seed {settings["seed"]} · {sum(summary["policy_steps"].values()):,} movement decisions</p></footer>
</body></html>"""
