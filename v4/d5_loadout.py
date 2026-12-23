"""Native opening options shared by the game controller and the match audit."""

WELL_ROUNDED = "character_well_rounded"
RANGER = "character_ranger"
DEMON = "character_demon"
ENTREPRENEUR = "character_entrepreneur"
AXE = "weapon_ghost_axe_1"
SHOTGUN = "weapon_double_barrel_shotgun_1"
PISTOL = "weapon_pistol_1"
LABEL = {WELL_ROUNDED: "Well-Rounded", RANGER: "Ranger", DEMON: "Demon",
         ENTREPRENEUR: "Entrepreneur"}
START_SCENES = ("TitleScreen", "CharacterSelection", "WeaponSelection", "DifficultySelection")


def choices_for(character):
    if character not in LABEL:
        raise ValueError("Unsupported profile")
    return ("start", character, starting_guns(character)[0], "difficulty_5")


def weapon_label(character):
    if character == ENTREPRENEUR:
        return "Double Barrel Shotgun"
    return "Ghost Axe" if character == DEMON else "SMG"


def starting_guns(character):
    if character == ENTREPRENEUR:
        return [SHOTGUN]
    if character == DEMON:
        return [AXE]
    return ["weapon_smg_1", PISTOL] if character == RANGER else ["weapon_smg_1"]


def opening_health(character):
    if character in (DEMON, ENTREPRENEUR):
        return 10
    return 7 if character == RANGER else 15


def check_opening(combat, character):
    """Leave control with the player if a different character or loadout was chosen."""
    observed = combat.get("character_id")
    if observed and observed != character:
        raise ValueError(f"Expected {LABEL[character]} but found {observed}")
    weapons = combat.get("weapons", ())
    ids = [w.get("id", "").removesuffix("_1") for w in weapons]
    expected = [g.removesuffix("_1") for g in starting_guns(character)]
    if ids and sorted(ids) != sorted(expected):
        raise ValueError(f"Unexpected starting weapons for {LABEL[character]}: {ids}")


def valid_inventory(character, guns):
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
    expected = options[step]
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
    matches = []
    for c in state["ui"].get("inventory", ()):
        path = c.get("path", "")
        if not (c.get("button") and c.get("enabled") and path.startswith("/root/Shop/")):
            continue
        if any(s in path.lower() for s in ("shopitem", "banbutton", "retry", "..")):
            continue
        name = path.rsplit("/", 1)[-1]
        if not opened:
            if c.get("item") != PISTOL or not name.lstrip("@").startswith("InventoryElement"):
                continue
        elif (name not in ("RecycleButton", "DiscardButton", "SellButton")
              or c.get("item") not in (None, PISTOL)):
            continue
        role = "recycle_pistol" if opened else "open_pistol"
        matches.append(dict(id=path, name=name, role=role, enabled=True, choice=dict(id=PISTOL)))
    return matches[0] if len(matches) == 1 else None
