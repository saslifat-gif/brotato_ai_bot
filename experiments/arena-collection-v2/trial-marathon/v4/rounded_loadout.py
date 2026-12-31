"""Native opening options shared by the game controller and the match audit."""
from brotato_ai.ui.roster import PROFILES, family, inventory_ok

WELL_ROUNDED = "character_well_rounded"
RANGER = "character_ranger"
DEMON = "character_demon"
ENTREPRENEUR = "character_entrepreneur"
AXE = "weapon_ghost_axe_1"
SHOTGUN = "weapon_double_barrel_shotgun_1"
PISTOL = "weapon_pistol_1"
LABEL = {WELL_ROUNDED: "Well-Rounded", RANGER: "Ranger", DEMON: "Demon",
         ENTREPRENEUR: "Entrepreneur"}
PICKER = frozenset(LABEL)
LABEL.update({c: c.removeprefix("character_").replace("_", " ").title() for c in PROFILES})
LABEL["character_one_arm"] = "One-Armed"
START_SCENES = ("TitleScreen", "CharacterSelection", "WeaponSelection", "DifficultySelection")


def check_display(hello):
    """Read the actual engine window and monitor bounds from this connection."""
    layout = hello.get("display") or {}
    window, position = layout.get("window"), layout.get("position")

    def pair(v):
        return (isinstance(v, list) and len(v) == 2
                and all(type(n) in (int, float) and float(n).is_integer() for n in v))

    return (layout.get("borderless") is True and layout.get("fullscreen") is False
            and pair(window) and min(window) > 0 and window == layout.get("screen")
            and pair(position) and position == layout.get("origin"))


def choices_for(character):
    if character not in LABEL:
        raise ValueError("Unsupported profile")
    return ("start", character, *starting_guns(character)[:1], "difficulty_0")


def weapon_label(character, weapons=None):
    if character==WELL_ROUNDED:return "SMG"
    if character in PROFILES:
        weapons = starting_guns(character) if weapons is None else weapons
        labels = [family(w).replace("_", " ").title().replace("Smg", "SMG") for w in weapons]
        return " + ".join(labels) if labels else "Unarmed"
    if character == ENTREPRENEUR:
        return "Double Barrel Shotgun"
    return "Ghost Axe" if character == DEMON else "Slingshot"


def starting_guns(character):
    if character==WELL_ROUNDED:return ["weapon_smg_1"]
    if character in PROFILES:
        return [f"weapon_{w}_1" for w in PROFILES[character].families[:1]]
    if character == ENTREPRENEUR:
        return [SHOTGUN]
    if character == DEMON:
        return [AXE]
    return ["weapon_smg_1", PISTOL] if character == RANGER else ["weapon_slingshot_1"]


def opening_health(character):
    if character in (DEMON, ENTREPRENEUR) or character in PROFILES:
        return 10
    return 7 if character == RANGER else 15


def check_opening(combat, character, selected=None):
    """Leave control with the player if a different character or loadout was chosen."""
    observed = combat.get("character_id")
    if observed and observed != character:
        raise ValueError(f"Expected {LABEL[character]} but found {observed}")
    weapons = combat.get("weapons", ())
    if character in PROFILES:
        if observed != character or selected is None or not inventory_ok(character, selected):
            raise ValueError("Missing or inconsistent roster opening")
        ids = [family(w["id"]) or w["id"].removeprefix("weapon_") for w in weapons]
        if sorted(ids) != sorted(map(family, selected)):
            raise ValueError(f"Opening equipment differs from the difficulty screen: {ids}, {selected}")
        return
    ids = [w.get("id", "").removesuffix("_1") for w in weapons]
    expected = [g.removesuffix("_1") for g in starting_guns(character)]
    if character == RANGER and selected == ["weapon_smg_1"]*2:
        expected = ["weapon_smg"]*2
    if ids and sorted(ids) != sorted(expected):
        raise ValueError(f"Unexpected starting weapons for {LABEL[character]}: {ids}")


def valid_inventory(character, guns):
    if character in PROFILES:
        return inventory_ok(character, guns)
    prefix = starting_guns(character)[0][:-1]
    family = {f"{prefix}{i}" for i in range(1, 5)}
    return (character in LABEL and 1 <= len(guns) <= 6
            and any(g in family for g in guns)
            and all(g in family or g == PISTOL for g in guns)
            and guns.count(PISTOL) <= int(character == RANGER))


def starting_choice(controls, step, character=WELL_ROUNDED):
    """Choose one enabled native button. Inventory node numbers change on every launch."""
    options = choices_for(character)
    if not 0 <= step < len(options):
        return None
    return native_choice(controls, step, options[step])


def native_choice(controls, step, expected):
    """Validate a single choice against its scene and native inventory path."""
    if step not in range(4):
        return None
    eligible = []
    for c in controls:
        path = c.get("path", "")
        if not (path.startswith(f"/root/{START_SCENES[step]}/") and c.get("button")
                and c.get("enabled") and ".." not in path and "retry" not in path.lower()):
            continue
        if step == 0:
            match = (path.startswith("/root/TitleScreen/Menus/MainMenu/")
                     and path.endswith("/ButtonsLeft/StartButton"))
        else:
            match = (c.get("item") == expected and "/Inventories/" in path
                     and path.rsplit("/", 1)[-1].lstrip("@").startswith("InventoryElement"))
        if match:
            eligible.append(dict(selection=expected, path=path))
    return eligible[0] if len(eligible) == 1 else None


def pistol_action(state, opened):
    """Use the Ranger's weapon inventory, then the resulting recycle dialog."""
    guns = [g["id"] for g in state["build"].get("weapons", ())]
    if (state["phase"] != "shop" or state["build"].get("character_id") != RANGER
            or not valid_inventory(RANGER, guns) or PISTOL not in guns):
        return None
    return inventory_trade(state, PISTOL, opened, "pistol")


def spare_action(state, opened):
    """Recycle a single low-tier spare while keeping the Multitasker's sticks."""
    character = "character_multitasker"
    guns = [g["id"] for g in state["build"].get("weapons", ())]
    if (state["phase"] != "shop" or state["build"].get("character_id") != character
            or not valid_inventory(character, guns) or sum(family(g) == "stick" for g in guns) < 3):
        return None
    spare = [g for g in guns if family(g) != "stick" and g.endswith("_1")]
    if len(spare) != 1 or (opened and opened != spare[0]):
        return None
    return inventory_trade(state, spare[0], bool(opened), "spare")


def inventory_trade(state, target, opened, suffix):
    matches = []
    for c in state["ui"].get("inventory", ()):
        path = c.get("path", "")
        if not (c.get("button") and c.get("enabled") and path.startswith("/root/Shop/")):
            continue
        if any(s in path.lower() for s in ("shopitem", "banbutton", "retry", "..")):
            continue
        name = path.rsplit("/", 1)[-1]
        if not opened:
            if c.get("item") != target or not name.lstrip("@").startswith("InventoryElement"):
                continue
        elif (name not in ("RecycleButton", "DiscardButton", "SellButton")
              or c.get("item") not in (None, target)):
            continue
        role = ("recycle_" if opened else "open_") + suffix
        matches.append(dict(id=path, name=name, role=role, enabled=True, choice=dict(id=target)))
    return matches[0] if len(matches) == 1 else None
