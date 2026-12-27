"""Publish a local, read-only index of verified Danger 5 games."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from html import escape
import io
import json
from pathlib import Path

from brotato_ai.ui.roster import PROFILES
from v4.d5_loadout import LABEL, RANGER, weapon_label

ROSTER = (RANGER, *PROFILES)
COLUMNS = ("character", "localized", "weapon", "result", "wave", "kills", "hp",
           "max_hp", "clean_waves", "boss_seconds", "retries", "attempt", "display")
PUBLIC = ("verified.json", "progress.csv", "report.html")


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, data):
    tmp = path.with_suffix(path.suffix+".pending")
    tmp.write_bytes(data)
    tmp.replace(path)


def completed_rows(lab, report):
    games = {}
    for marker in sorted(lab.glob("*/verified.json")):
        src = marker.parent
        if not all((src/f).is_file() for f in PUBLIC):
            continue
        settings, result = read(src/"settings.json"), read(marker)
        cid = settings["character"]
        if cid not in ROSTER or result["danger"] != 5 or result["retries"]:
            continue
        if cid in games:
            raise ValueError(f"More than one verified result for {cid}")
        if result["character"] != LABEL[cid] or result["native_waves"] != result["wave"]:
            raise ValueError("Mismatched native run")
        folder = report/cid.removeprefix("character_")
        folder.mkdir(exist_ok=True)
        for filename in PUBLIC:
            target = folder/filename
            if not target.exists() or target.stat().st_mtime_ns < (src/filename).stat().st_mtime_ns:
                atomic(target, (src/filename).read_bytes())
        fight = result.get("final_fight") or {}
        final = result["final_wave"]
        outcome = "Defeat"
        if result["victory"]:
            outcome = "Both bosses" if fight.get("early_double_boss_clear") else "Survived"
        start = read(src/"opening.json").get("difficulty_build", {})
        weapons = [w["id"] for w in start.get("weapons", [])]
        localized = next((i.get("display_name", "") for i in start.get("items", []) if i["id"] == cid), "")
        label = "2 × SMG" if weapons == ["weapon_smg_1"]*2 else result["weapon"]
        screen = result.get("display", {}).get("screen")
        display = (f"Borderless {screen[0]} × {screen[1]}" if screen else
                   "Fullscreen" if settings["settings"]["fullscreen"] else "Windowed")
        games[cid] = dict(character=LABEL[cid], localized=localized, weapon=label, result=outcome,
                          wave=result["wave"], kills=result["total_kills"], hp=final["hp"],
                          max_hp=final["max_hp"], clean_waves=len(result["no_hit_waves"]),
                          boss_seconds=fight.get("seconds", ""), retries=result["retries"], attempt=src.name,
                          display=display)
    return games


def active_row(src):
    if not (src/"opening.json").exists() or not (src/"status.json").exists():
        return None
    cid = read(src/"settings.json")["character"]
    if cid not in ROSTER:
        return None
    start = read(src/"opening.json").get("difficulty_build", {})
    weapons = [w["id"] for w in start.get("weapons", [])]
    localized = next((i.get("display_name", "") for i in start.get("items", []) if i["id"] == cid), "")
    row = read(src/"status.json")
    if row.get("outcome") or (src/"error.json").exists():
        return None
    c = row["current"]
    return cid, dict(character=LABEL[cid], localized=localized, wave=c["wave"], hp=c["hp"],
                     max_hp=c["max_hp"], result="Playing",
                     weapon="2 × SMG" if weapons == ["weapon_smg_1"]*2 else weapon_label(cid, weapons))


def render(records, live, updated, *, paused=False):
    rows = []
    wins = sum(x["result"] != "Defeat" for x in records.values())
    clears = sum(x["result"] == "Both bosses" for x in records.values())
    total, n = len(ROSTER), len(records)
    for index, cid in enumerate(ROSTER, 1):
        game = records.get(cid, live[1] if live and live[0] == cid else {})
        outcome = game.get("result", "Pending")
        state = {"Playing": "live", "Pending": "pending", "Defeat": "lost"}.get(outcome, "won")
        player = escape(LABEL[cid])
        if cid in records:
            player = f'<a href="{cid[10:]}/report.html">{player}</a>'
        local = escape(game.get("localized", ""))
        loadout = escape(game.get("weapon", "—"))
        secs = game.get("boss_seconds")
        clock = f"{secs:.2f}s" if secs else "—"
        health = f'{game["hp"]:g}/{game["max_hp"]:g}' if game else "—"
        kills = f'{game["kills"]:,}' if "kills" in game else "—"
        high = game.get("wave", "—")
        rows.append(f'<tr data-state="{state}"><td>{index:02}</td><td>{player} <small>{local}</small></td>'
                    f'<td>{loadout}</td><td><span class="{state}">{outcome}</span></td>'
                    f'<td>{high}</td><td>{kills}</td><td>{health}</td><td>{clock}</td></tr>')
    now = f'{escape(LABEL[live[0]])} · Wave {live[1]["wave"]}' if live else (
        "Series complete" if n == total else "Between games")
    if paused and n < total:
        if live:
            now += " · Pausing after this game"
        else:
            next_player = next(cid for cid in ROSTER if cid not in records)
            now = f"Paused · {total-n} remaining · {escape(LABEL[next_player])} next"
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Danger 5 · Character results</title>
<style>
*{{box-sizing:border-box}}body{{background:#0e151a;color:#eff5fc;font:15px/1.55 system-ui;margin:0}}
main{{max-width:1180px;margin:auto;padding:46px 24px}}h1{{font-size:clamp(30px,5vw,55px);letter-spacing:-.055em;line-height:1.1;margin:10px 0}}
p,small{{color:#aab9c5}}small{{font-size:13px;margin-left:5px}}a{{color:#b4dcff;text-decoration-thickness:1px;text-underline-offset:4px}}
header,nav,.totals{{display:flex;align-items:center;gap:14px;flex-wrap:wrap}}header{{justify-content:space-between}}
b{{font-size:12px;letter-spacing:.18em;color:#69e6b1}}.totals{{margin:20px 0;gap:38px;color:#b8c8d2}}
strong{{display:block;color:#fff;font-size:26px}}.track{{background:#25323b;height:6px;border-radius:4px;overflow:hidden}}
.track div{{height:100%;background:#69e6b1}}nav{{margin:25px 0 15px;gap:8px}}button,input{{border:1px solid #3e505c;border-radius:6px;background:#17242d;color:#f1f4f6;font:inherit;padding:6px 13px}}
button{{cursor:pointer}}button[aria-pressed=true]{{background:#b5ffe0;color:#0b2d20}}input{{margin-left:auto;max-width:100%}}
section{{overflow:auto;max-height:70vh}}table{{width:100%;border-spacing:0;font-variant-numeric:tabular-nums;white-space:nowrap}}
td,th{{padding:11px 10px;text-align:right;border-bottom:1px solid #24333e}}
th{{position:sticky;top:0;font-weight:550;font-size:13px;color:#bdcdd8;background:#1a2934}}
td:nth-child(-n+4),th:nth-child(-n+4){{text-align:left}}td:first-child{{color:#7991a2}}tr:hover td{{background:#1a2934}}
span{{font-size:13px;font-weight:620}}.won{{color:#75edbb}}.lost{{color:#ffae95}}.pending{{color:#93a4b0}}.live{{color:#ffe086}}
footer{{font-size:14px;color:#a9becc;margin-top:22px}}@media(max-width:750px){{main{{padding:22px 12px}}.totals{{gap:16px}}input{{margin:0}}}}
</style>
<main><header><b>BROTATO &nbsp; / &nbsp; CRASH ZONE &nbsp; / &nbsp; SOLO</b><span class="live">{now}</span></header>
<h1>Danger 5 character results</h1><p>One fresh game per previously untried character. Standard enemy stats, retries off, Endless off.</p>
<div class="totals"><div><strong>{n}/{total}</strong>Verified runs</div><div><strong>{wins}</strong>Wins</div>
<div><strong>{clears}</strong>Both bosses defeated</div><div><strong>{n-wins}</strong>Losses</div></div>
<div class="track"><div style="width:{100*n/total:.2f}%"></div></div>
<nav><button data-filter="all" aria-pressed="true">All</button><button data-filter="won">Wins</button>
<button data-filter="lost">Losses</button><button data-filter="pending">Pending</button>
<input id="search" type="search" placeholder="Find character or weapon" aria-label="Find character or weapon"></nav>
<section><table><thead><tr><th>#</th><th>Character</th><th>Opening</th><th>Result</th><th>Wave</th><th>Kills</th><th>HP</th><th>Wave 20</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>
<footer>Open a character name to see its verified waves and shopping history. “Survived” means a timer victory.
The HP column shows the last combat reading. Interrupted attempts do not count.
<p>Updated {updated} local time. Reload to see new results. &nbsp; <a href="summary.csv">Download results CSV</a></p></footer></main>
<script>
let view='all'; const field=document.querySelector('#search');
function applyFilters(){{for (const row of document.querySelectorAll('tbody tr')) row.hidden=(view!=='all'&&view!==row.dataset.state)||!row.textContent.toLowerCase().includes(field.value.toLowerCase().trim())}}
field.oninput=applyFilters;
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{{view=b.dataset.filter;
document.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b?'true':'false'));applyFilters()}});
</script></html>"""


def publish(lab, report, current=None):
    report.mkdir(exist_ok=True, parents=True)
    games = completed_rows(lab, report)
    live = active_row(lab/current) if current else None
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(games[c] for c in ROSTER if c in games)
    page = render(games, live, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                  paused=(lab/"stop-after-match").exists())
    atomic(report/"index.html", page.encode("utf8"))
    atomic(report/"summary.csv", table.getvalue().encode("utf-8-sig"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--current")
    args = parser.parse_args()
    publish(args.lab, args.report, args.current)
