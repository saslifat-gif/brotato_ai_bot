"""Persistent local coach for Linux training. Reads only this project's game records."""
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

from tools.launch.decision_chat import layout, send
from tools.launch.run_bubbles import confirmed_rows, decision
from v4.coach import fit, recommendation
from v4.live_storage import has_log, open_log

ROOT = Path(__file__).resolve().parents[2] / "models/live-linux"
NOTE_INTERVAL = 24
PRACTICE = {
    "enemy": "和怪群拉开距离",
    "projectile": "从弹幕空隙穿过去",
    "telegraph": "及时离开预警区",
    "boundary": "别让自己被堵在墙边",
}
OPENING_PLAN = {
    "doctor": "医生靠医疗武器吸血，受伤后保住射程",
    "lich": "巫妖回血也能打伤害，受伤后找安全的攻击位置",
    "cyborg": "赛博格前半波用机枪，后半波靠工程",
    "cryptid": "神秘生物要留活树，靠树回血",
    "masochist": "受虐狂先找弱怪叠伤害，血少就撤",
    "golem": "魔像不能回血，优先守住血量",
    "brawler": "斗士靠高攻速，贴着近战范围打",
    "bull": "公牛血量够时找小怪触发爆炸",
    "arms_dealer": "军火商每波换武器，按新射程走位",
    "pacifist": "和平主义者留活怪，先找退路",
    "soldier": "士兵要停下才能攻击，找空隙开火",
    "streamer": "主播站定赚材料，怪多就动起来",
    "generalist": "博学家远近搭配，找两种武器都能打到的位置",
    "chunky": "大壮靠血量加伤，受伤就找水果",
    "artificer": "爆破流优先打怪群，让爆炸多命中几只",
    "king": "国王优先合并白武器，争取早点拿红装",
    "technomage": "元素提高炮塔攻速，炮塔再补元素伤害",
    "vagabond": "每把武器都算已有套装，优先补新类别",
    "baby": "宝宝升级加武器栏，优先填满空位",
    "beast_master": "驯兽师靠宠物输出，先保命，再找支援宠物",
    "jack": "杰克打首领有加成，找没有小怪挡枪的角度",
    "vampire": "吸血鬼掉血会增伤，受伤后靠命中回血",
}
GUIDED_OPENINGS = {
    ("masochist", "ghost_axe"): "受虐狂开局用幽魂斧，靠击杀叠永久伤害，回血够再接小怪轻击",
    ("masochist", "scissors"): "受虐狂用剪刀，接小怪轻击叠伤害，靠吸血回复",
    ("golem", "spiky_shield"): "魔像用尖刺盾，沿怪群边缘移动，堆护甲增伤",
    ("brawler", "claw"): "斗士用爪，绕近身打连击，优先攻速和闪避",
    ("arms_dealer", "ghost_scepter"): "军火商用幽魂权杖起步，每波看新武器调整距离",
    ("pacifist", "hand"): "和平主义者用掌推开怪群，先堆收获再补防御",
    ("soldier", "revolver"): "士兵用左轮手枪，站定开火，趁换弹转移",
    ("streamer", "wrench"): "主播用扳手，在炮塔附近站定攒材料",
    ("streamer", "slingshot"): "主播用弹弓，移动加快输出，安全时驻足收钱",
    ("generalist", "ghost_axe"): "博学家用幽魂武器，绕着怪群边缘叠属性",
    ("chunky", "chopper"): "大壮拿砍刀，沿路找水果，堆生命上限",
    ("artificer", "shredder"): "爆破流用粉碎者，在空旷处瞄准密集怪群",
    ("king", "pistol"): "国王拿手枪，尽早把白手枪合成蓝手枪",
    ("technomage", "wrench"): "扳手起步，围着炮塔移动，补工程和元素伤害",
    ("vagabond", "plank"): "木板起步，多凑武器类别，靠爆炸和燃烧清怪",
    ("vagabond", "torch"): "火把起步，多凑武器类别，靠爆炸和燃烧清怪",
    ("baby", "stick"): "宝宝用树枝，升级开新槽，继续叠树枝伤害",
    ("jack", "icicle"): "杰克用冰锥，拉开距离，优先攻速和暴击",
    ("vampire", "spiky_shield"): "吸血鬼拿尖刺盾，靠护甲增伤，贴着怪群横扫",
    ("lich", "sharp_tooth"): "巫妖用尖牙，靠近怪群吸血，让回复触发伤害",
}
TACTIC_NOTE = {
    "shot_step": "预判弹道后侧移，争取躲开子弹又不断火",
    "dash_step": "横移让开冲锋路线，让敌人留在射程内",
    "pillar_turn": "先横移躲开精英冲锋，再转向避开外圈地刺",
    "pierce": "调整射角，争取一箭穿过多只怪",
    "pistols": "让手枪子弹穿过前排，顺路收材料",
    "snipe": "保持远距离，留出狙击枪的射界",
    "kite": "这波靠远程武器，边退边打",
    "sticks": "沿怪群边缘挥棍，让更多木棍同时打到怪",
    "food": "贴着怪群边缘挥刀，留好去捡水果的路",
    "focus_elite": "换个角度，减少小怪挡住精英的机会",
    "finish_elite": "看血量和剩余时间，找角度收掉精英",
    "heal_hit": "受伤后留在射程内，靠吸血触发伤害",
    "lich_guard": "满血时让落单小怪靠近，争取靠回复打伤害",
    "fangs": "从怪群侧面切入，边打边吸血",
    "medical": "留在医疗武器射程内，掉血时靠命中回复",
    "minigun": "前半波留在远程武器射程内，争取多打几轮",
    "turrets": "拉开距离，给工程装置留出输出时间",
    "trees": "绕开活树，尽量别让近战武器扫到树",
    "preserve": "趁包围圈没合拢，先往空地撤",
    "shield_kite": "沿怪群边缘横移，保持盾牌能打到的距离",
    "isolate": "和小怪拉开距离，争取单独打目标",
    "mixed": "趁空隙靠近，争取远近武器一起打",
    "pellets": "在安全距离内靠近，让更多弹丸命中",
    "bounce": "优先打密集的怪群，方便子弹弹跳",
    "sweep": "沿怪群边缘横扫，打完留出退路",
    "fruit": "趁路上没有危险，靠近水果",
    "combo": "从侧面出拳，争取多打几只怪",
    "blast": "瞄准怪群，让爆炸覆盖更多目标",
    "burst": "停下开火，留出躲下一击的时间",
    "stop_volley": "算好追兵距离，短停齐射再走",
    "slash_shot": "斩击扫不到这里，短停开火后还有路可走",
    "pillar_shot": "地刺之间有空隙，短停开枪，留两条退路",
    "buffer_shot": "顺路调整射角，争取先打掉会强化怪群的辅助怪",
    "bank": "趁空位站定，积攒材料",
    "cluster": "往炮塔扎堆的地方走，让几座炮塔一起打",
    "tower_lane": "把追兵往炮塔火力交叠的地方引，拉开距离再停下赚钱",
    "tower_cross": "墙边快被包住了，先穿回炮塔这边，让追兵吃火力",
    "rhino_step": "犀牛准备冲了，提前横移让开冲锋路线",
    "turret_hold": "炮塔火力能重叠，趁安全在这里守一会儿",
    "pet_hold": "宠物够多了，趁附近安全先站稳",
    "center": "回到中场，争取照顾到几个方向的怪",
    "aura": "往支援宠物身边靠，遇到危险就让开",
    "explode": "靠近小怪，争取引爆怪群",
    "detonate": "找怪群外侧的小怪引爆，给自己留出回血的路",
    "pack_blast": "看准聚在一起的脆皮怪，争取一次爆炸清掉几只",
    "support_blast": "靠近吐弹怪或强化怪，用爆炸打断它们",
    "elite_blast": "趁精英还在远处，先贴近小怪引爆",
    "stack": "算过护甲和回血速度，接一次轻伤来叠伤害",
    "double_stack": "能扛住两次轻伤，靠近小怪叠伤害，顺势用剪刀吸血",
    "pack_stack": "这群小怪打得轻，趁血量充足贴近叠伤害",
    "heal_trade": "满血时接一次轻伤，让后续回血也能打伤害",
    "farm": "选材料多的一侧走，同时保留两条退路",
    "farm_strike": "往材料堆侧移，让更多武器打得到怪",
    "retaliate": "血量够时靠近小怪，争取叠伤害",
    "reap": "沿怪群边缘挥动幽魂武器，争取叠加属性",
    "brace": "站稳等小怪靠近，争取用医疗武器回血",
    "recover": "先绕大圈拉开，等血量或伤害恢复再靠近",
    "evade": "主动给自己留两条以上的退路",
    "forage": "趁宠物输出，找安全的拾取路线",
}


def read(path):
    return json.loads(path.read_bytes())


def active(root=ROOT):
    name = (root / "current").read_text().strip()
    if not name or name.startswith(".") or Path(name).name != name:
        return None
    session = root / name
    if read(session / "session.json")["state"] != "running":
        return None
    matches = sorted(session.glob("match-*"))
    if not matches:
        return None
    match = matches[-1]
    status = match / "status.json"
    if not status.is_file() or time.time() - status.stat().st_mtime > 25:
        return None
    return match


def lines(path, offset):
    if not has_log(path):
        return [], offset
    rows = []
    with open_log(path) as f:
        f.seek(offset)
        while line := f.readline():
            if not line.endswith(b"\n"):
                break
            offset = f.tell()
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows, offset


def latest_kl(match):
    log = match.parent / "logs/policy/progress.csv"
    if not log.exists():
        return 0.
    with log.open() as f:
        rows = list(csv.DictReader(f))
    return float(rows[-1].get("train/approx_kl") or 0) if rows else 0.


def summarize(match, wave):
    if wave == 1:
        opening = read(match / "opening.json")
        level = opening["choices"][-1]["selection"].split("_")[-1]
        difficulty = "噩梦" if level == "6" else f"危险{level}"
        config = match.parent / "config.json"
        settings = read(config) if config.is_file() else {}
        character = (settings.get("character") or "").removeprefix("character_")
        objective = settings.get("objective_text") or OPENING_PLAN.get(character)
        if level == "5" and not settings.get("objective_text"):
            for gear in opening.get("weapon", ()):
                key = gear.removeprefix("weapon_").rsplit("_", 1)[0]
                if (character, key) in GUIDED_OPENINGS:
                    objective = GUIDED_OPENINGS[character, key]
                    break
        if character == "hunter" and "weapon_crossbow_1" in opening.get("weapon", ()):
            objective = "猎人用弩，找直线让暴击穿透怪群"
        if (settings.get("guide") or {}).get("attack_first") and objective:
            objective = "极限输出，靠走位躲伤害。" + objective
        return f"第1波，{difficulty}。{objective or '开始观察走位和伤害'}。"
    records, _ = lines(match / "shop.jsonl", 0)
    rows = [r for r in records if r["wave"]["number"] == wave - 1]
    if rows and rows[-1]["selected_role"] == "next_wave":
        # Ranger and other characters can modify a raw shop stat. The
        # actual health bar already reflects that modifier at wave entry.
        status = read(match / "status.json")
        stats = rows[-1].get("build", {}).get("stats", {})
        if status["wave"] == wave and status.get("max_hp"):
            stats["stat_max_hp"] = status["max_hp"]
    picks = decision(rows)
    if not picks and rows and rows[-1]["selected_role"] == "next_wave":
        cash = rows[-1].get("counters", {}).get("materials")
        if cash:
            picks = f"保留{cash}材料，等下个商店"
    return f"第{wave}波，{picks}。" if picks else ""


def evasion_note(status):
    """Distinguish measured clearance from a planned move or a dodge roll."""
    event = status.get("close_pass")
    if (not event or event.get("wave") != status["wave"] or event.get("seconds_left") is None
            or status.get("wave_left") is None or status["wave_left"] < 4
            or not 0 <= event["seconds_left"] - status["wave_left"] <= 3
            or event.get("hp") != status.get("hp") or not 3 <= event.get("clearance", 0) <= 42):
        return ""
    threat = {"charge": "冲锋", "projectile": "子弹"}.get(event.get("kind"))
    if not threat:
        return ""
    return f"刚才变向躲过{threat}，最近估计只差{round(event['clearance'])}像素。"


def training_note(status, start, prior=0, tactics=None):
    """Use completed PPO updates and settings confirmed by the trainer."""
    updates = status["updates"]
    if updates <= start["updates"]:
        return ""
    intro = f"本局已更新{updates}次。"
    if tactics:
        for turn in ("pillar_turn", "dash_step", "shot_step"):
            if tactics.get(turn, 0) >= 3:
                return intro + TACTIC_NOTE[turn] + "。"
    if tactics and status["wave"] % 3 == 0 and status["wave"] % 5 != 0:
        tactic, count = tactics.most_common(1)[0]
        if count >= 3 and tactic in TACTIC_NOTE:
            return intro + TACTIC_NOTE[tactic] + "。"
    if status.get("coach_lr") == 7.5e-5:
        return intro + "学习率已调低，每次少改一点。"
    steps = status["match_steps"] - start["match_steps"]
    changes = status["safety_overrides"] - start["safety_overrides"]
    if prior and status["wave"] % 5 == 0:
        return f"本局训练更新{updates}次。新档累计更新{prior + updates}次。"
    if status["wave"] % 6 == 0 and steps > 0:
        return intro + f"这波新记录了{steps}步走位。"
    if status["wave"] % 2 == 0 and steps > 0 and 0 <= changes <= steps:
        return intro + f"控制器调整了本波{changes / steps:.0%}的走位。"
    target = PRACTICE.get(status.get("coach_focus"))
    if target:
        return intro + f"这波练习{target}。"
    return intro + f"这波已记录{steps}步走位。"


def gear_recap(match, wave, first):
    """Keep purchases visible after the shop closes, without repeating the first bubble."""
    if wave < 2:
        return ""
    rows, _ = lines(match / "shop.jsonl", 0)
    names = Counter()
    locked = []
    previous = [row for row in rows if row["wave"]["number"] == wave - 1]
    for row in confirmed_rows(previous):
        if row["selected_role"] == "next_wave":
            # A locked offer can still be bought before leaving. Inspect
            # only the final inventory and deduplicate alternate buttons.
            for action in row["actions"]:
                choice = action.get("choice") or {}
                name = choice.get("display_name", "")
                if action.get("role") == "buy" and choice.get("locked") and name and name not in locked:
                    locked.append(name)
            continue
        if row["selected_role"] not in ("buy", "take_item"):
            continue
        choice = row["actions"][row["selected_index"]].get("choice") or {}
        name = choice.get("display_name", "")
        if choice.get("id") == "item_retromations_hoodie":
            name = "连帽衫"
        if name and name not in first:
            names[name] += 1
    hold = ""
    for size in range(min(2, len(locked)), 0, -1):
        candidate = "锁定了" + "、".join(locked[:size]) + "，下次进店再看。"
        try:
            layout(candidate)
        except ValueError:
            continue
        hold = candidate
        break
    picks = []
    for name, count in names.items():
        item = name if count == 1 else f"{name}×{count}"
        try:
            layout("上波还拿了" + "、".join([*picks, item]) + "。" + hold)
        except ValueError:
            continue
        picks.append(item)
    return ("上波还拿了" + "、".join(picks) + "。" if picks else "") + hold


def prior_updates(match):
    """Use only verified training totals from this session's parent."""
    try:
        config = read(match.parent / "config.json")
        parent = config.get("continued_from")
        if not parent or parent.startswith(".") or Path(parent).name != parent:
            return 0
        folder = match.parent.parent / parent
        previous = read(folder / "verified-game.json")
        integrity = read(folder / "integrity.json")
        if (previous["session"] == parent and integrity["reload"]
                and config["initial"] == integrity["final"]):
            return int(previous["total_updates"])
    except (KeyError, ValueError, OSError, TypeError):
        pass
    return 0


class Agent:
    def __init__(self, match):
        self.match = match
        self.prior_updates = prior_updates(match)
        self.offset = self.steps = self.wave = 0
        self.scores = None
        self.hp = 0
        self.applied = None
        self.last_note = 0
        self.last_proposal = None
        self.pending = None
        self.wave_start = None
        self.noted_wave = 0
        self.evasion_wave = 0
        self.gear = ""
        self.tactics = Counter()
        path = match / "coach.json"
        if path.exists():
            old = read(path)
            self.offset, self.scores = old["offset"], old["scores"]
            self.steps, self.wave = old["steps"], old["wave"]
            events, _ = lines(match / "coach-events.jsonl", 0)
            for event in events:
                if event.get("message"):
                    self.last_note = event["time"]
                if event.get("kind") == "training":
                    self.noted_wave = event["wave"]
                if event.get("kind") == "evasion":
                    self.evasion_wave = event["wave"]

    def log(self, **entry):
        with (self.match / "coach-events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(time=time.time(), **entry), ensure_ascii=False)+"\n")

    def announce(self, message, now, kind, until=None):
        if not message:
            return
        try:
            send(message)
        except OSError:
            self.pending = (message, kind, until or now + 12)
            return
        except ValueError:
            self.pending = None
            print("Skipped invalid bubble", flush=True)
            return
        self.pending = None
        self.last_note = now
        self.log(message=message, wave=self.wave, kind=kind)
        print(message, flush=True)

    def poll(self):
        s = read(self.match / "status.json")
        if s["outcome"] != "training":
            return
        now = time.time()
        wave, step = s["wave"], s["match_steps"]
        if self.pending:
            message, kind, until = self.pending
            self.pending = None
            if wave == self.wave and now < until:
                self.announce(message, now, kind, until)
        if step <= self.steps:
            return
        entering = wave != self.wave and (self.wave != 0 or step < 100)
        if wave != self.wave or not self.wave_start:
            self.tactics.clear()
            starts, _ = lines(self.match / "waves.jsonl", 0)
            self.wave_start = next((r for r in starts if r["wave"] == wave), s)
            self.wave = wave
        # A shop trade can lower max HP without a single hit.
        self.hp = s.get("max_hp") or max(s["hp"], self.hp)
        rows, offset = lines(self.match / "decisions.jsonl", self.offset)
        self.tactics.update(r["battle_tactic"] for r in rows
                            if r.get("wave_number") == wave and r.get("battle_tactic") in TACTIC_NOTE)
        self.scores = fit(rows, self.scores)
        self.offset = offset
        self.steps = step
        drop = max(0., self.hp - s["hp"]) / max(1, self.hp)
        kl = latest_kl(self.match)
        focus, cautious = recommendation(self.scores, drop, kl)
        if step < 192:
            focus, cautious = "base", False
        record = dict(time=now, steps=step, wave=wave, scores=self.scores, offset=offset,
                      focus=focus, cautious=cautious, health_loss=drop, kl=kl)
        path = self.match / "coach.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, allow_nan=False))
        tmp.replace(path)
        if (focus, cautious) != self.last_proposal:
            self.log(proposal=record)
            self.last_proposal = focus, cautious
        applied = s.get("coach_focus"), s.get("coach_lr")
        if applied != self.applied:
            self.log(steps=step, applied=applied)
            self.applied = applied
        if entering:
            message = summarize(self.match, wave)
            self.announce(message, now, "wave")
            self.gear = gear_recap(self.match, wave, message)
            return
        if self.gear and not self.pending and now - self.last_note >= 10:
            self.announce(self.gear, now, "gear")
            self.gear = ""
            return
        if (wave != self.evasion_wave and not self.pending and now - self.last_note >= 11
                and (msg := evasion_note(s))):
            self.evasion_wave = wave
            self.announce(msg, now, "evasion", now + 2)
            return
        if (self.noted_wave == wave or self.pending or now - self.last_note < 12
                or s["elapsed"] - self.wave_start["elapsed"] < NOTE_INTERVAL):
            return
        msg = training_note(s, self.wave_start, self.prior_updates, self.tactics)
        if msg:
            self.noted_wave = wave
            self.announce(msg, now, "training")


def main():
    os.umask(0o077)
    agent = None
    while True:
        try:
            match = active()
            if match:
                if not agent or agent.match != match:
                    agent = Agent(match)
                agent.poll()
            else:
                agent = None
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, IndexError) as err:
            print(type(err).__name__, str(err)[:120], flush=True)
            time.sleep(3)
        time.sleep(1 if agent else 4)


if __name__ == "__main__":
    main()
