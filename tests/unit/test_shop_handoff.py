import json

from v4.shop_handoff import report_shop


def test_local_report_reads_wallet_deltas_once(tmp_path):
    match = tmp_path / "20261228-210753-test" / "match-001"
    match.mkdir(parents=True)
    log = tmp_path / "viewer-feedback.md"
    log.write_text("prior\n")
    rows = [(1, 99, "buy"), (1, 99, "buy"), (1, 69, "reroll"), (1, 65, "next_wave"),
            (2, 56, "next_wave")]
    with (match / "shop.jsonl").open("w") as stream:
        for wave, cash, role in rows:
            row = dict(phase="shop", wave=dict(number=wave), counters=dict(materials=cash),
                       selected_role=role, build=dict(weapons=[{}]*6), policy_source="streamer_investment")
            print(json.dumps(row), file=stream)
    report_shop(match, "character_streamer", "stop")
    assert log.read_text() == "prior\n"
    for _ in range(2):
        report_shop(match, "character_streamer", "death")
    text = log.read_text(encoding='utf8')
    assert text.startswith("prior\n") and text.count("**trainer**") == 1
    assert "购买后减少30（其中主播预留特例30）" in text
    assert "刷新后减少4材料" in text and "第2店离开时余56，武器6把" in text


def test_no_shop_no_report(tmp_path):
    report_shop(tmp_path, "character_bull", "victory")
    assert not (tmp_path / "viewer-feedback.md").exists()
