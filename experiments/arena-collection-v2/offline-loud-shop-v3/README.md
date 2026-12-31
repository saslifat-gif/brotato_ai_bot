# Loud shop fix v3

This patch is staged for the Windows Live Operator. No game inputs, save edits, weight changes, or live promotion occurred during testing.

## Loud with SMGs

The patch filters unaffordable offers and incompatible merges before scoring them, excludes items with ongoing HP drain, and discounts price penalties for useful purchases when late-wave funds exceed the reserve. Paid rerolls are limited to seven and total attempts to twelve per shop. The log records the estimate source, fees, counters, legal actions and scores.

The adapter uses the saved counters when available. Otherwise it starts from visible free-reroll effects and compares successive offers, inventory and material counts. An unsuccessful click does not use a reroll. Upgrade rerolls remain separate. Reconnecting mid-shop without a save leaves an estimate based on visible grants and attempts.

### Recorded decisions

The Windows test fed 206 shop observations from matches 37 and 38 to the two adapters without supplying future counters or save snapshots. The original reproduced 201 decisions. The patch avoided all 14 recorded unsuccessful purchase choices. Test inputs follow the historical actions, so later offers do not simulate what would have followed a changed decision.

Match 38 after wave 16 had two free and two paid rerolls. The original fallback counted four paid and quoted 42. The patch quoted 30 at 1,937 materials and selected Alien Baby for 224. This does not establish what would have happened in wave 17.

### Paired offline Danger 5 test

Both arms used the same 64 seeds from 46273001, starting equipment, weights, simulator and movement. The simulator supplies legal actions and counters directly, so this checks the ranking change. The recorded decisions and unit tests check the live adapter.

| Metric | Original | Patched |
|---|---:|---:|
| Clears | 62/64 | 62/64 |
| Timer clears | 57 | 56 |
| Boss clears | 5 | 6 |
| Average wave reached | 19.52 | 19.52 |
| Mean total damage taken | 100.19 | 100.41 |
| Average carried into waves 14–20 | 126.18 | 70.65 |
| Maximum carried into waves 14–20 | 1,010 | 293 |
| Wave starts with at least 500 in waves 14–20 | 16 | 0 |
| Median shop adapter time on recorded observations | 2.34 ms | 2.34 ms |

## Windows operator

Use the prepared offline-loud-shop-v3 folder directly under the existing Windows project. This is an overlay and requires the original installation. Keep the original directory intact for rollback. The installer checks the recorded source hashes, the existing weights and the launcher's full pin set. It writes only the two Loud controller files and their pin manifest in the live project. It records changes locally in history.jsonl.

Run these checks in PowerShell from this folder.

```powershell
$py = "$env:USERPROFILE\miniconda3\envs\bota_ai\python.exe"
& $py -B loud_patch.py status
& $py -B loud_patch.py selftest
& $py -B test_rolls.py
```

Only the Live Operator should apply after verification, between matches with the game and live controllers closed. Check early shop decisions in smg-shop.jsonl during the next authorized Loud run.

```powershell
& $py -B loud_patch.py apply --between-matches
```

To roll back in an idle gap, use `& $py -B loud_patch.py rollback --between-matches`. A changed live revision requires a fresh review.

## Ghost Flint experiment

The separate offline experiment uses the existing offline-roster-builds-v1 arena and frozen Loud weights. All four alternate movement settings reduced clears in a 24-seed screen. The search shop option retains original movement, buys offered Ghost Flints first while filling slots through shop 8, skips paid level-up searches in this window, and reserves the estimated next Flint price when rerolling. The simulator approximates family offers using recorded SMG slots. This experiment never modifies the SMG installer or the released roster.

To reproduce the independent comparison run `& $py -B ghost.py 76716001 64 original search`. The JSON files contain all paired outcomes.

### Independent Ghost Flint result

In 64 paired runs the original cleared 7 and the early search option cleared 13. The new option gained 11 clears and lost 5 on individual seeds. These are offline results only.
