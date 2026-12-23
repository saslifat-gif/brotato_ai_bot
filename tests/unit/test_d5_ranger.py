"""The Ranger starts with the selected SMG plus a free pistol."""
from collections import Counter

import pytest

from brotato_ai.ui.smg_survival import Build
from v4.d5_loadout import PISTOL, RANGER, WELL_ROUNDED, check_opening, pistol_action, starting_choice, valid_inventory
from v4.verify_danger5 import native_rows


def test_ranger_opening_requires_the_right_character_and_pistol():
    path = "/root/CharacterSelection/Inventories/Inventory1/@InventoryElement@231"
    cell = dict(path=path, button=True, enabled=True, item=RANGER)
    assert starting_choice([cell], 1, RANGER) == dict(selection=RANGER, path=path)
    assert starting_choice([cell], 1) is None
    log = ("--Run Data--\nWave: 1\nGold: 30\nLevel ups: 0\nDanger: 5\n"
           "Character: character_ranger\nWeapons: weapon_pistol_1, weapon_smg_1, \n--Run Data end--")
    assert native_rows(log, RANGER)[0][0] == 1
    with pytest.raises(ValueError):
        native_rows(log, WELL_ROUNDED)
    with pytest.raises(ValueError):
        native_rows(log.replace("weapon_pistol_1, ", ""), RANGER)
    assert valid_inventory(RANGER, [PISTOL, "weapon_smg_1"])
    assert valid_inventory(RANGER, ["weapon_smg_4"]*6)
    assert not valid_inventory(RANGER, [PISTOL, PISTOL, "weapon_smg_1"])
    assert not valid_inventory(RANGER, [PISTOL])
    assert not valid_inventory(WELL_ROUNDED, [PISTOL, "weapon_smg_1"])


def test_other_manual_selection_declined_before_first_input():
    combat = dict(character_id=RANGER, weapons=[dict(id="weapon_smg"), dict(id=PISTOL)])
    check_opening(combat, RANGER)
    with pytest.raises(ValueError):
        check_opening(combat, WELL_ROUNDED)
    with pytest.raises(ValueError):
        check_opening(dict(combat, weapons=[dict(id="weapon_wrench")]), RANGER)


def cell(path, item=None):
    c = dict(path="/root/Shop/Content/"+path, button=True, enabled=True)
    if item:
        c["item"] = item
    return c


def shop(*buttons):
    return dict(phase="shop", ui=dict(inventory=list(buttons)),
                build=dict(character_id=RANGER, weapons=[dict(id="weapon_smg_1"), dict(id=PISTOL)]))


def test_pistol_selection_ignores_store_offers_and_smg():
    smg = cell("Weapons/InventoryElement", "weapon_smg_1")
    gun = cell("Weapons/@InventoryElement@128", PISTOL)
    offer = cell("ShopItemsContainer/ShopItem1/InventoryElement", PISTOL)
    assert not pistol_action(shop(smg, offer), False)
    assert pistol_action(shop(gun, smg, offer), False)["id"] == gun["path"]
    assert not pistol_action(shop(gun, gun), False)
    assert not pistol_action(shop(dict(gun, enabled=False)), False)
    assert not pistol_action(dict(shop(gun), phase="item_found"), False)
    assert not pistol_action(shop(gun), True)


def test_weapon_recycling_requires_the_right_dialog():
    c = cell("WeaponPopup/RecycleButton", PISTOL)
    assert not pistol_action(shop(c), False)
    assert pistol_action(shop(c), True)["role"] == "recycle_pistol"
    for wrong in [dict(c, item="weapon_smg_1"), cell("ShopItem/RecycleButton"),
                  cell("Block/Retry/RecycleButton"), cell("WeaponPopup/BanButton"), dict(c, enabled=False)]:
        assert not pistol_action(shop(wrong), True)


def test_low_start_hp_allows_guns_and_economy_without_sacrificing_hp():
    build = Build(1, (1,), Counter(), Counter(), 8)
    assert build.buy_priority(dict(id="item_coupon", price=17), 39) > 0
    assert build.score(dict(id="weapon_smg_1", price=23)) > 80
    bad = dict(id="item_injection", effects=[dict(key="stat_max_hp", value=-2),
                                           dict(key="stat_percent_damage", value=7)])
    assert build.score(bad) < 0
