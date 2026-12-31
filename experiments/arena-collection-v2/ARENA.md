# Common offline training arena v2

The default launcher builds movement and shopping examples from completed recordings. The simulator uses the [pinned GitHub project](https://github.com/saslifat-gif/brotato_ai_bot/tree/d63c56a657ee9b9b43c251df3b2cc53c0f9a69ad) for nine movement actions, the V4 observation encoder, charge checks and damage arithmetic. The runtime, dataset and evaluation are local. The launcher leaves live weights and game controls untouched.

**Accuracy status** — The three short-window position errors meet the requested thresholds with recent observations. Collision detection and long-horizon accuracy still fall short. Use recorded outcomes to check simulated contact labels. Treat longer simulations as exploratory.

## Measured accuracy

The [v2 report](common_arena/validation-v2.json) compares identical recorded actions and elapsed times against the [original report](common_arena/validation.json). The v1 code path reproduces the original five metrics. The v2 forecast uses only the start state, past observations, prior commands and the preceding shop's available stats. Each rollout advances without correcting its state from later frames. A separate one-decision diagnostic refreshes the state before the final command.

| Metric | Original | v2 with history | Excellent |
|---|---:|---:|---:|
| Mean player position error | 8.30 | 2.62 | <5 |
| Mean relative enemy position error | 18.96 | 8.62 | <10 |
| Mean relative bullet position error | 8.24 | 2.23 | <5 |
| Endpoint overlap recall | 38/51 | 41/51 (80.4%) | >95% |
| False positives on clear endpoints | 14/132 | 11/132 (8.3%) | <2% |
| Maximum simulated duration | 250 ms | 1 s | 1 s |

These results use the same 183 disjoint pre-hit windows of 161–250 ms, 1,389 enemy tracks and 83 hostile projectile tracks. The seven matches (005, 006, 008, 013, 020, 025 and 026) cover Well-Rounded, Lucky, Loud, Apprentice, Bull and Soldier. They are excluded from fitting and export. Their diagnostic results were inspected during development. Fresh matches are still needed for a prospective test. Soldier contributed only three short windows.

History matters. On the same short windows, resetting from one isolated frame gave mean errors of 6.79, 16.52 and 6.01. Refreshing at the last decision gave 45/51 recall and 2/132 false alarms over just 61 ms on average. Neither condition replaces the primary test. For the primary result, 1 of the 10 misses involved an object absent at reset. In 3 of the 11 false positives the predicted overlapping objects were absent at the native endpoint.

### Longer forecasts

The simulator can advance exactly one second. Native comparisons use real observations within the last 20 ms before the target time. This avoids interpolation. The inputs come from the final 5.5 seconds of waves in matches 020, 025 and 026. A separate test joins consecutive pre-hit buffers only when they share an observed command, tick and timestamp. The groups can overlap and must be reported separately. Extending v1 dynamics beyond their original limit supplies a reference only.

| Native interval | Windows | Player | Enemy | Bullet, all IDs | Bullet, continuous | Recall | False positives |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wave end 480–500 ms | 317 | 4.45 | 22.86 | 81.25 | 5.98 (138/164) | 3/4 | 14/313 |
| Wave end 982–1,000 ms | 156 | 6.90 | 44.43 | 245.17 | 9.34 (39/65) | 3/4 | 15/152 |
| Pre-hit 981–1,000 ms | 30 | 10.27 | 42.42 | 277.27 | 32.74 (1/7) | 6/11 | 2/19 |

All 15 wave-end false positives near one second involved objects absent at the native endpoint. Only four positive endpoints limit recall estimates. Match 020 accounts for 26 of the 30 long pre-hit windows.

Position errors are mean Euclidean distances in arena units. Enemy and bullet errors use player-relative positions for tracks visible at both ends within 300 units of the player at the observed endpoint. Predicted casualties keep a motion trace for this calculation. The primary bullet measure matches runtime IDs as in v1. Some IDs disappear or reappear too far away for the reported velocity. The secondary continuous measure additionally requires presence and plausible travel throughout. It never replaces the primary score. Endpoint overlap includes unmatched bodies and hostile circular bullets. It excludes slashes and measures geometry independently of HP loss, dodges and immunity.

## Run and verify

Use a fresh seed for each export. The check command deliberately exits with code 1 while any accuracy threshold fails. Omit `--check` to print results without enforcing the thresholds. The older `common_arena.fit` and `common_arena.audit` reproduce v1 only.

```powershell
$py = "$env:USERPROFILE\miniconda3\envs\bota_ai\python.exe"
& $py -m unittest test_common_arena
& $py -m common_arena.benchmark --check
& $py run_arena.py --seed 815001 --count 24
& $py run_arena.py --seed 815002 --match 9 --match 10 --wave 19 --count 32
```

The loader rejects partial matches, retries and reserved recordings. Each `--match` selects a verified match in `trial-marathon`. The default covers 17 training recordings. New matches can use the same schema. For each recording, the exporter draws up to `--count` regular snapshots and up to half as many extra states from each available high-rate stream, with a minimum allowance of one per stream. A wave filter excludes pre-hit extras. Wait for `manifest.json` in the new `common-runs/seed-*` directory before loading the dataset. The [checked example](common-runs/seed-815201/manifest.json) contains 75 observations, 675 movement alternatives, 185 recorded steps and 2,174 menu examples.

* **Simulation** — Each numbered NPZ has an N × 1512 `observation` matrix. Use only these features as policy inputs. Filter by `has_history` for high-rate starts. The N × 9 `clearance_250ms`, `clearance_500ms` and `clearance` targets measure minimum signed gap while holding each action for 0.25, 0.5 and 1 second. Values clip to ±300. A nonpositive gap means exposure somewhere along the route, which differs from the endpoint metric. Columns follow idle, up, down, left, right, up-left, up-right, down-left and down-right. All alternatives share a zero-padded `interval_seconds` schedule.
* **Recorded targets** — Each companion `*-native.npz` contains only actual recorded transitions. For sequence i, `row[i]` selects its initial observation in the numbered file. Slice from `offset[i]` up to `offset[i+1]` for applied `command`, `elapsed` seconds and the following observed `player_xy` and `overlap`. These commands may change mid-sequence. Use the targets to check that recorded route only. Keep all these arrays separate from policy features.
* **Pickups** — `material_touches` and its horizon variants count distinct material objects crossed. They do not measure credited income. Use them only to break ties between safe routes.
* **Shopping** — Shop JSONL files separate `observation` from the recorded `selected_index` label. The label represents a controller choice and carries no guarantee of optimality or execution. A wave with no menu yields an empty file.

## Interactive training

```python
from common_arena.records import starts
from common_arena.env import CommonArena

pool = starts(9, seed=212, contextual=True) + starts(15, seed=213, contextual=True)
env = CommonArena([s for s in pool if s.past], horizon=1.)
obs, info = env.reset(seed=214)
obs, reward, terminated, truncated, info = env.step(4)
```

A drill ends on exposure or truncates at the horizon or wave boundary. The V4 feature vector starts with idle in the previous-action slot. The simulator uses recent commands privately to estimate motion timing and charge age. It estimates a fixed 60 Hz physics phase using earlier displacements, then advances motion on the scheduled intervals. The crowd solver uses observed spacing between enemies independently of damage radii. Circles use swept tests and moving slash boxes use sampled interpolation.

Combat estimates include direct fire from SMGs, Slingshots and double-barrel shotguns, Soldier's stationary firing condition and a contact burst using the preceding build when available. A provisional ranged kill remains hazardous for another 250 ms because immediate removal missed real contacts in development. Unknown weapon effects, random turns, new threats, critical hits, piercing, bounces, exact health changes and future shop branches remain unresolved. This environment does not establish native win rates or Danger 6 performance.

## Common campaign with a dynamic shop

Use `--arena campaign` to train movement and buying decisions together. The default `--arena common` still exports short movement examples and recorded menu labels. The campaign starts at wave 1, collects drops, grants XP and harvesting income, resolves crates and level-ups, opens a shop, and carries the resulting inventory and wallet into the next wave. It ends on death, surviving wave 20 or killing the scheduled final bosses. A shorter wave limit records a truncation.

From the workspace root in PowerShell, use fresh seeds for each command. The first is a short smoke test. The second trains and evaluates. The third compares that frozen candidate with the built-in baseline on a different character.

```powershell
$py = "$env:USERPROFILE\miniconda3\envs\bota_ai\python.exe"
& $py run_arena.py --arena campaign --match 1 --seed 8550001 --until 3
& $py run_arena.py --arena campaign --match 15 --seed 8550010 --count 2 --train-pairs 2 --train-until 7
& $py run_arena.py --arena campaign --match 7 --seed 8550020 --compare campaign-runs/match-015-seed-8550010
& $py -m unittest test_common_arena test_campaign
& $py -m common_arena.campaign_check
```

| Character | Start | Opening match and recorded danger |
|---|---|---|
| Well-Rounded | Slingshot | 1 D0, 2–4 D1 |
| Loud | Slingshot | 7 D1 |
| Apprentice | Slingshot | 9–11 D1, 12 D2 |
| Well-Rounded | SMG | 15 D2 (default), 16 D3, 17–18 D4, 23–24 D5 |
| Bull | Unarmed | 19 D4, 21 D5 |

The opening comes from one closed training match. Each danger uses one verified full recording to estimate arrivals and enemy types by wave. The simulator draws new encounters, drops and offers from seeded streams. Only the training split supplies the menu pool. Test receipts, future positions, selected actions and future rewards stay outside the policy inputs. A paired seed keeps the random sources common. Actions can change spawn positions, kills, loot, offer eligibility and the number of draws.

### Policies and results

The small CPU pilot scores nine moves with eight weights and menu actions with twelve. A training pair perturbs both policies in opposite directions on the same seed and takes half a step toward the higher return. Ties leave both unchanged. Return rewards survival and wave clears, gives full survival credit for an early boss kill, penalizes death and includes a small final HP and XP bonus. Buying has no immediate reward.

Training defaults to zero pairs. With N pairs, training starts at `seed - 1` and ends at `seed - N`. Evaluation starts at `seed` for `--count` consecutive seeds. Keep these ranges separate between experiments. Use `--policies DIRECTORY` to load a different initial policy and `--compare DIRECTORY` for a frozen comparison without training. Every new directory under `campaign-runs` contains separate `movement.json` and `shop.json`, per-seed wave and transaction logs, and a final `report.json`. These small policies have their own format. They cannot replace the live neural checkpoints.

**Offline pilot, version 1.1** — Two training pairs through wave 7 using match 015 and seeds 8547003 and 8547002. Both policies were then frozen. Each link below includes damage, materials, purchases, calls and timing for the same simulated starting builds and evaluation seeds.

| Opening | Evaluation seed | Baseline | Candidate |
|---|---:|---|---|
| [Well-Rounded D2](campaign-runs/match-015-seed-8547004/report.json) | 8547004 | Boss clear | Boss clear |
| [Well-Rounded D2](campaign-runs/match-015-seed-8547004/report.json) | 8547005 | Death on 19 | Boss clear |
| [Loud D1](campaign-runs/match-007-seed-8547107/report.json) | 8547107 | Boss clear | Death on 19 |
| [Apprentice D1](campaign-runs/match-009-seed-8547109/report.json) | 8547109 | Death on 6 | Death on 5 |
| [Bull D4](campaign-runs/match-019-seed-8547119/report.json) | 8547119 | Death on 9 | Death on 9 |

Both cleared 2/5 by boss kill with zero timer-only clears. The candidate lost the Loud clear and finished earlier on Apprentice. Keep the baseline. The [candidate movement weights](campaign-runs/match-015-seed-8547004/movement.json) and [candidate shopping weights](campaign-runs/match-015-seed-8547004/shop.json) remain isolated. The sample is too small to estimate transfer or native win rate. Earlier experiments used different cooldown and damage rounding.

### Gymnasium interface

```python
from common_arena.campaign import CampaignEnv, PHASES

env = CampaignEnv(match=1, until=3)
obs, info = env.reset(seed=8550030)
phase = PHASES[obs["phase"]]
action = env.action_space.sample(mask=obs["mask"])
obs, reward, terminated, truncated, info = env.step(action)
```

Select the movement policy in combat and the menu policy otherwise. Each observation contains the phase, character, 1,512 combat values, build, six weapon slots, four cards and a legal-action mask. Combat values are zeroed outside combat. Always sample through the mask. Terminal masks are empty. The training pilot uses the current visible state to score features directly. A custom Gymnasium policy can use the whole observation and select locks and combinations that the pilot leaves unscored.

| Phase | Available action indices, subject to the mask |
|---|---|
| Combat | 0–8 for the nine movement directions including idle |
| Crate | 0 take, 5 recycle |
| Upgrade | 0–3 choose, 4 reroll |
| Shop | 0–3 buy, 4 reroll, 5 leave, 6–9 toggle lock, 10–15 combine a matching weapon pair |

### Calibration and limits

The [campaign check](common_arena/campaign-validation.json) uses seven reserved recordings for shop and weapon checks. It also branches one simulated shop on match 001, seed 902. With identical movement and wave-two enemy schedules, skipping the 23-material SMG led to death after 21 seconds with 27 kills. Buying it led to a 25-second timer clear with 35 kills. This verifies that a purchase can change combat in the simulator.

| Check | Agreement |
|---|---:|
| Enabled, unlocked price rows | 1,906/1,906 |
| All unlocked price rows, including disabled cards | 2,425/2,438 |
| Paid reroll fees | 238/238, plus 3 zero-cost rerolls excluded |
| Paid weapon purchases allowed by slot check | 85/85 |
| Zero-spend weapon attempts blocked by slot check | 25/25 |
| Receipt maximum HP at first recorded sample of the next wave | 100/100 |
| Weapon damage and range from receipt stats and tiers | 467/467 each |
| Weapon cooldown in frames | 360/467, mean absolute error 2.27 frames |

The weapon check takes the previous shop's effective stats and inventory as given. It tests the conversion to equipped weapons. It does not establish that simulated builds will reproduce those stats across an entire run. All 101 shotgun cooldowns in match 026 and six SMG cooldowns in match 025 differed. Shop prices count repeated observations. Slot checks use wallet changes as evidence of purchase.

The campaign approximates enemy arrivals, attacks, drops, banked materials, XP, level effects, regeneration, weapon bounces, set bonuses, shop frequencies and item effects. It supports Slingshot, SMG and double-barrel shotgun offers and unarmed contact bursts. Unsupported custom items are filtered. Engineering has no turret simulation and some stats matter only to certain builds. The recordings provide no Streamer opening or Danger 6 schedule. The separate v2 short-window accuracy checks above still apply to movement. Full campaigns remain exploratory.

## Legacy Bull campaign

The separate [bull_shop](https://github.com/saslifat-gif/brotato_ai_bot/tree/d63c56a657ee9b9b43c251df3b2cc53c0f9a69ad/tools/boss_lab/bull_shop) campaign uses frozen Bull combat and the trained Danger 5 shop Transformer. The rules shop provides a paired control. An explicit `--shop` also selects this mode for compatibility.

From the workspace root in PowerShell, choose a fresh seed for each new pair.

```powershell
$py = "$env:USERPROFILE\miniconda3\envs\bota_ai\python.exe"
& $py run_arena.py --arena bull --seed 7820001
& $py run_arena.py --arena bull --seed 7820001 --shop rules
```

Each invocation attempts one campaign from wave 1 until death or wave 20. Set `--count` to 1–128 for consecutive seeds. Use the same count for paired runs. The launcher checks the revision and selected checkpoint hashes. Results go into the arena's `runs` directory with separate `transformer5-` and `shop5-` prefixes. Each folder contains `base.json`, `manifest.json` and per-wave `transformer.csv`. Count timer clears and both bosses killed separately.

### Bull scope

This base uses Bull's starting stats, explosions and no guns. Other characters need their own loadout, combat and shop adapters before evaluation here. The shop difficulty controls purchase decisions only. The offer pool and modeled item effects have known limits. Keep native matches and simulation results separate. Older local arenas and live profiles remain independent.

### Rebuild and check Bull

The sparse checkout includes `/tools/boss_lab/bull_shop/`, `/src/brotato_ai/` and `/v4/` at the same revision. The local trained package supplies the five files listed in `weights.json`. Run these steps in PowerShell from the workspace root with the interpreter above.

```powershell
$env:PATH = "$(Resolve-Path .builder-compiler/ziglang);$env:PATH"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD\.arena-build\global"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD\.arena-build\local"
$weights = (Resolve-Path offline-bull-shop-256k-v1).Path
Push-Location arena-upstream/tools/boss_lab/bull_shop
try {
    & $py import_weights.py $weights
    & $py build.py --test
    & $py build.py
    & $py -m unittest test_shop test_policy
} finally {
    Pop-Location
}
```

Keep training outputs in a separate copy. Upstream `learn.py` writes to the local shop checkpoint.
