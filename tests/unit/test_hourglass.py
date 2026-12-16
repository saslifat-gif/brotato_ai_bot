"""Hourglass must never rewind a live training run."""
import pytest

from v4.ui_automation import AutoUiController, available_actions


def action(role, choice=None, enabled=True):
    return dict(role=role, name=role, id="/ItemsContainer/" + role,
                enabled=enabled, choice=choice or {})


def crate(*actions):
    return dict(phase="item_found", wave=dict(number=14),
                ui=dict(actions=list(actions)), counters=dict(materials=250))


@pytest.mark.parametrize("data", [
    dict(id="item_hourglass"), dict(name_key="ITEM_HOURGLASS"),
    dict(display_name="沙漏"), dict(display_name="Hourglass"),
    dict(effects=[dict(key="item_hourglass")]),
    dict(effects=[dict(text_key="EFFECT_HOURGLASS")]),
])
def test_hourglass_is_recycled_and_never_purchased(data):
    bot = AutoUiController()
    state = crate(action("take_item", data), action("recycle_item"))
    assert bot.choose(state)["role"] == "recycle_item"
    assert not available_actions(state, "take_item")
    good = action("buy", dict(id="item_coffee"))
    shop = crate(action("buy", data), good)
    shop["phase"] = "shop"
    assert available_actions(shop, "buy") == [good]


def test_wait_for_discard_and_handle_metadata_on_either_button():
    bot = AutoUiController()
    hourglass = {"id": "item_hourglass"}
    assert bot.choose(crate(action("take_item", hourglass))) is None
    assert bot.choose(crate(action("take_item"), action("recycle_item", hourglass, False))) is None
    assert bot.choose(crate(action("take_item"), action("recycle_item", hourglass)))["role"] == "recycle_item"


def test_no_substring_match_or_change_to_legacy_crates():
    assert AutoUiController().choose(crate(action("take_item")))["role"] == "take_item"
    broken = action("buy", dict(id="item_broken_hourglass", name_key="ITEM_BROKEN_HOURGLASS"))
    assert available_actions(crate(broken), "buy") == [broken]
