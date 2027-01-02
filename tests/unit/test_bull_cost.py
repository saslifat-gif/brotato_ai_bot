"""Bull's exchanges with Pursuers on the fresh profile."""
from collections import Counter
from math import ceil

import pytest

from brotato_ai.domain.bull import pressure_cost, pursuit_margin_hp, saved_hp, seek_upgrade, shop_hit
from brotato_ai.ui.build_guides import priority
from brotato_ai.ui.roster import RosterBuild
from brotato_ai.ui.smg_survival import stat_changes


@pytest.mark.parametrize("melee,ranged,elemental,attack,blast,speed,power,hit,cost", [
    (20, -1, 0, 20, 30, 21, 1, 149, 3),
    (10, 3, -2, 5, 0, 17, 0, 66, 6),
    (12, -4, 4, 7, 30, 12, 0, 90, 4),
    (10, -1, 2, 5, 15, 19, 0, 76, 5),
])
def test_observed_w11_damage_and_required_explosions(
        melee, ranged, elemental, attack, blast, speed, power, hit, cost):
    a = Counter(melee_damage=melee, ranged_damage=ranged, elemental_damage=elemental,
                percent_damage=attack, explosion_damage=blast, speed=speed)
    assert shop_hit(a, power) == hit
    assert ceil(350/shop_hit(a, power)) == cost
    assert a["percent_damage"] == attack


def test_upgrade_before_w11_prices_avoided_blast_and_falls_back_afterward():
    stats = Counter(armor=10, melee_damage=9, percent_damage=5, hp_regeneration=45, speed=19)
    build = RosterBuild.from_state("character_bull", 9, stats, Counter(), 74, {})
    card = dict(id="upgrade_ranged_damage_3", effects=[dict(key="stat_ranged_damage", value=3)])
    assert priority(build, card, 12., None) > 14.
    assert saved_hp(build, card, stat_changes(card)) > 0.
    assert pressure_cost(117) == pressure_cost(149)
    assert pressure_cost(116) > pressure_cost(117)
    build.wave = 11
    assert saved_hp(build, card, stat_changes(card)) == 0.
    assert stats["ranged_damage"] == 0


def test_price_dynamite_once_and_include_lost_attack_in_mixed_offers():
    effect = dict(key="explosion_damage", value=15)
    gear = dict(native_stats=True, items=[dict(id="item_dynamite", effects=[effect])])
    a = Counter(melee_damage=11, elemental_damage=1, percent_damage=5, armor=9, hp_regeneration=60)
    build = RosterBuild.from_state("character_bull", 10, a, Counter(item_dynamite=1), 75, gear)
    assert build.stats["explosion_damage"] == 15 and "explosion_damage" not in a
    assert saved_hp(build, dict(id="item_dynamite", effects=[effect]), Counter()) > 0
    assert saved_hp(build, dict(id="item_peaceful_bee"), Counter(melee_damage=-1, ranged_damage=-1)) < 0
    assert shop_hit(build.stats) == 79


def test_w17_damage_threshold_changes_the_offer_order_for_bull():
    raw = Counter(melee_damage=24, ranged_damage=-1, elemental_damage=1, percent_damage=41,
                  hp_regeneration=64.5, armor=25, speed=15, dodge=28, max_hp=91)
    dynamite = dict(id="item_dynamite", effects=[dict(key="explosion_damage", value=15)])
    build = RosterBuild.from_state("character_bull", 16, raw, Counter(item_dynamite=2), 91,
                                   dict(native_stats=True, items=[dynamite, dynamite]))
    riposte = dict(id="item_riposte", price=96, effects=[
        dict(key="stat_melee_damage", value=2),
        dict(key="stat_melee_damage", value=300, custom_key="dmg_on_dodge")])
    delta = stat_changes(riposte)
    assert delta["melee_damage"] == 2
    assert shop_hit(build.stats) == 174
    assert shop_hit(dict(build.stats, melee_damage=26)) == 185
    assert pressure_cost(183, 552) > pressure_cost(184, 552) == pressure_cost(185, 552)
    assert saved_hp(build, riposte, delta) == pytest.approx(10.5 * (1 + 552/174 - 3)/2)
    assert priority(build, riposte, 0., 122) > 6.1
    build.stats["ranged_damage"] += 3
    assert shop_hit(build.stats) == 190
    assert saved_hp(build, riposte, delta) == 0
    assert pressure_cost(206, 619) > pressure_cost(207, 619)
    build.wave = 19
    assert saved_hp(build, riposte, delta) == 0


def test_tyler_is_a_native_technomage_structure():
    c = "character_technomage"
    b = RosterBuild.from_state(c, 10, Counter(engineering=21), Counter(), 35,
                               dict(weapons=[dict(id="weapon_wrench_2")]*6))
    offer = dict(id="item_tyler", price=134, effects=[dict(key="", text_key="effect_tyler", value=1)],
                 tags=["stat_engineering", "stat_elemental_damage", "structure"])
    assert b.buy_priority(offer, 319) > 0
    assert b.score(offer) == b.score(dict(offer, tags=[]))+33


def test_refresh_preserves_shop_cash_and_the_three_blast_breakpoint():
    b = RosterBuild.from_state("character_bull", 11, Counter(melee_damage=38, speed=4), Counter(), 66, {})
    delta = dict(percent_damage=12)
    assert seek_upgrade(b, 14.6, delta, 256, 12)
    assert not seek_upgrade(b, 14.6, delta, 99, 12)
    assert not seek_upgrade(b, 18., delta, 256, 12)
    assert not seek_upgrade(b, 14., dict(dodge=6), 256, 12)
    b.stats["melee_damage"] = 48  # 174 to 195 against 552 HP.
    assert not seek_upgrade(b, 14.6, delta, 256, 12)
    b.stats["speed"] = 34
    assert not seek_upgrade(b, 14.6, {}, 256, 12)


def test_late_pursuit_margin_priced_in_hp_stops_at_target_speed():
    a = Counter(speed=19, armor=15, hp_regeneration=50)
    b = RosterBuild.from_state("character_bull", 14, a, Counter(), 72, {})
    assert pursuit_margin_hp(b, dict(speed=6)) == pytest.approx(14*3*8.1/47)
    assert pursuit_margin_hp(b, dict(speed=-6)) == pytest.approx(-14*3*8.1/47)
    b.stats["speed"] = 39
    assert pursuit_margin_hp(b, dict(speed=6)) == pytest.approx(14*3*1.35/47)
    b.stats["speed"] = 40
    assert pursuit_margin_hp(b, dict(speed=3)) == 0.
    b.stats["speed"] = 19
    # Three approaches by wave 10, one on wave 8, none before wave 8.
    b.wave = 10
    assert pursuit_margin_hp(b, dict(speed=6)) == pytest.approx(9*3*8.1/47)
    b.wave = 8
    assert pursuit_margin_hp(b, dict(speed=6)) == pytest.approx(9*8.1/47)
    b.wave = 7
    assert pursuit_margin_hp(b, dict(speed=6)) == 0.
