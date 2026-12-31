# Ten Brotato Transformer candidates

Use these as offline Danger 5 candidates. Each was trained for one character and a specific opening. The builds adapt the linked guides to a 20-wave run. The lists below are priorities when legal offers appear. They are not fixed inventories granted to a model.

## Matched Danger 5 checks

Each column counts wins in 12 matches per character. Both columns use the guide-based loadout and character controller. Parent means the starting neural weights. Trained means the new weights. The test is small and cannot establish live win rates.

| Character | Parent | Trained | Both bosses defeated with new weights | Mean wave reached |
|---|---:|---:|---:|---:|
| Apprentice | 12 | 12 | 3 | 20 |
| Bull | 12 | 12 | 0 | 20 |
| Loud | 3 | 1 | 0 | 9.2 |
| Lucky | 0 | 0 | 0 | 7.7 |
| Multitasker | 10 | 9 | 8 | 16.6 |
| Mutant | 1 | 3 | 0 | 13.3 |
| Sick | 12 | 12 | 3 | 20 |
| Soldier | 3 | 6 | 0 | 16.1 |
| Streamer | 2 | 1 | 0 | 12.2 |
| Well-Rounded | 12 | 12 | 2 | 20 |

Overall the new models cleared 68/120, compared with 67/120 for their parents. The 120 campaigns used for fitting contained 2,202,270 decision steps. The training sets supplied 275,285 movement samples and 11,957 menu examples.

- Apprentice, Sick, Bull and Well-Rounded matched their parent clear counts. Their average kill counts fell. There is no demonstrated reason to replace a working live controller.
- Soldier and Mutant improved in this sample. Both still lost at least half their runs. Keep them in testing.
- Multitasker, Loud and Streamer cleared fewer runs. Keep their previous versions available.
- Lucky failed all 12 tests with both sets of weights. Its new checkpoint is experimental.

Use the paired table to inspect individual runs and final weapon counts. The documented number of weapons is the goal for surviving builds, not a guarantee.

## Character instructions

| Character and guide | Opening and weapon plan | How to play and shop |
|---|---|---|
| [Sick](https://brotato-builds.com/builds/Sick) | SMG, build to six | Use frequent hits to offset the health drain. Buy ranged damage and attack speed, then armor, HP and piercing. Skip regeneration upgrades while regeneration is deeply negative. |
| [Apprentice](https://brotato-builds.com/builds/Apprentice) | SMG, build to six | Use level-up damage for offense. Add range, dodge, crit and piercing. Keep an HP buffer against level losses. This is a more defensive adaptation of the guide for Danger 5. |
| [Multitasker](https://brotato-builds.com/builds/Multitasker) | Stick, build to twelve | Fill weapon slots before upgrading duplicates. Each extra Stick boosts the others. Buy percentage damage to offset the weapon penalty, then attack speed, HP and armor. Approach to thrust range and retreat on low HP. |
| [Bull](https://brotato-builds.com/builds/Bull) | No weapon | Group enemies within explosion range. Prioritize regeneration, armor, HP and explosion size. Buy Blood Donation if offered to trigger explosions. Limit exposure when wounded. Flat melee, ranged and elemental damage all contribute. |
| [Well-Rounded](https://brotato-builds.com/builds/Well-Rounded) | SMG, aim for three SMGs and three double-barrel shotguns | Buy harvesting early, then ranged damage, attack speed, HP and life steal. Use close-range shotgun penetration to clear groups. Keep moving into open lanes. |
| [Loud](https://brotato-builds.com/builds/Loud) | Ghost Flint, build to six | Seek clustered targets early. Kill counts accrue per weapon within the wave. The attack speed earned carries forward. Add melee damage, crit and life steal. Buy armor to cover the Ethereal set penalty and spend surplus in late shops. |
| [Mutant](https://brotato-builds.com/builds/Mutant) | Double-barrel shotgun, aim for two shotguns and four pistols | Use the lower XP requirement for extra upgrades. Seek XP gain and discounts early. Prioritize ranged damage, attack speed, movement speed, regeneration and armor as the shop gets expensive. |
| [Soldier](https://brotato-builds.com/builds/Soldier) | Double-barrel shotgun, build to six | Stop when a shotgun is ready and the firing lane is safe. Move during cooldown and when threatened. Prioritize ranged damage, range, attack speed, crit, armor and life steal. Continuous movement prevents firing. |
| [Lucky](https://brotato-builds.com/builds/Lucky) | Slingshot, build to six | Repair the attack-speed penalty early. Sweep materials to trigger random-enemy damage. Add luck, ranged damage and pickup range, then speed and armor. Avoid chasing a material through dense fire. |
| [Streamer](https://brotato-builds.com/builds/Streamer) | Slingshot, build to six | Stand still in safe gaps to grow the wallet. Move to gain damage and attack speed. Keep a modest early reserve when possible, then spend down to reduce speed and damage penalties. Seek ranged damage, life steal, structures and armor. |

## Using the files

The full Windows folder is under the existing Brotato live project in offline-roster-builds-v1. Each models/<character>/trained directory contains temporal.pt, jepa.pt, refiner.pt, wr-shop.pt and trained.json. The shop filename is kept for compatibility. Every shop checkpoint has its own trained weights. Use well_rounded as the directory name for Well-Rounded. Read summary.csv before choosing a candidate. The package does not change the game, live launchers or approved checkpoint pins.

Use the existing Windows bota_ai environment and the project with trial-marathon, its v4 controller code, the training records and the original rounded.dll. The Windows archive includes the offline native extensions. The source archive requires running build.py, build_turn.py and build_route.py using the project's Zig installation. Run from a sibling of trial-marathon, keeping the paths intact.

Example for loading Soldier and checking one offline campaign batch on new seeds in Python:

    import torch
    from runs import r, D, play
    r.D = D / "models" / "soldier"
    movement, shop, parts = r.policies(True)
    play(["soldier"], 12, 77221001, "after")

The play call writes after.json. Use a fresh directory for experiments. In runs.py the tag after selects trained checkpoints and applies the per-character seed offsets. The loader checks hashes and loads the state dictionaries strictly. For a different character replace both occurrences of soldier. Read gear.py for the actual target inventory, prior.py for shop priorities, runs.py for movement settings, turn.cpp for melee approach, weapons.inc for weapon simulation and combat.cpp for the character abilities. The buyer filters incompatible full-inventory purchases and the late-game price penalty shrinks when there is a large surplus.

## Live compatibility

A live adapter must map the native offer and tier to the same 100-feature shop encoding as runner.offers. The four inherited weapon tier slots represent a preferred family. The adapter must preserve the actual weapon ID, tier and family when selecting the game button. The three repurposed flags in runner.py indicate passive drain, structure or explosion-size effects, and secondary weapon family. A full inventory permits a matching merge only below tier IV. Never bind a weapon purchase to Bull. Use the per-character action rules at 24 Hz, including Soldier's stationary firing, and check legal actions against the current shop. Old SMG-only adapters and legacy shop encoders do not implement these mappings.

Before any live promotion, the operator should verify the opening, pin the matching weights and controller, and test the correct character and weapon on recorded menus. Keep the previous active policy for rollback. These results are offline estimates. No live victory or unlock is claimed.

## How to interpret the results

The comparison holds the recommended build, planner and shop rules fixed and changes the neural weights. It measures fine-tuning under those rules. It does not compare with an older live loadout. Each model learned from 12 campaigns of its own, using three epochs of weighted imitation, with planning and visible shop offers. Movement samples are taken every eighth decision. The weights reward surviving, killing, triggering abilities and collecting income. Training and evaluation seeds are disjoint. A set of 12 evaluation runs per character is a screening test. A timer clear and a double-boss clear both count as wins.

The starting temporal Transformer, JEPA and refiner were reused from compatible saved checkpoints. Bull, Soldier and Streamer share the earlier movement backbone and begin with the compatible Well-Rounded shop because their legacy shop layouts differ. The old separate attack predictors are not part of this architecture. Each new set has 255,920 temporal parameters, 255,920 JEPA parameters, 22,041 refiner parameters and 256,667 shop parameters.

The simulator uses a recorded Danger 5 encounter template and seeded variants. Its shop remaps recorded preferred weapon slots, fills hybrid families by target proportions, and samples a limited item catalog. It does not model every recommended item, unlock or Endless interaction. It approximates thrusts, pellet spread, knockback, piercing, bounce timing, explosions and the timing of stationary income. Turrets contribute armor but their own attacks are omitted. Baby Gecko uses a pickup-range approximation. SMG timing inherits the existing arena calibration. The simulator applies full intrinsic Slingshot bounce damage. See the [bounce rules](https://brotato.wiki.spellsandguns.com/Bounce), [Ghost Flint](https://brotato.wiki.spellsandguns.com/Ghost_Flint), [Stick](https://brotato.wiki.spellsandguns.com/Stick), [shotgun](https://brotato.wiki.spellsandguns.com/Double_Barrel_Shotgun) and [pistol](https://brotato.wiki.spellsandguns.com/Pistol) references.
