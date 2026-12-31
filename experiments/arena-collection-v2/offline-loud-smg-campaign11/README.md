# Loud SMG on common_campaign_v1.1

Offline Windows controller for Danger 5. This folder depends on the existing Brotato project, its training recordings, the common arena data, trial-marathon, arena-upstream, mpc-trial, the Well-Rounded model loaders and offline-wr-campaign11-fast. It does not send input to a game or change a live profile.

## How the transfer works

The opening takes Loud's actual character data from training match 7. That run started with a Slingshot at Danger 1. Only the starting weapon and danger setting come from match 23. Encounter schedule 21 supplies the Arena 1.1 Danger 5 reference as in the Well-Rounded experiment. Battle generation restarts before tick one. The build starts at 10 HP, 30 materials, 450 speed and one tier-I SMG. It includes +30% damage, +50% ordinary enemy spawns and a loss of three harvesting points at each wave end. The simulator rounds the spawn count within each five-second interval. audit.json records the starting values and schedule counts by wave. verify_physics.py checks the native engine against Python on fixed action inputs.

The model weights are frozen from the matched64 checkpoint. The Temporal Transformer, JEPA, refiner and shop Transformer feed the same 24 Hz controller with MPC. Policy tuning adjusts prices assigned to stats, movement scores and the turning radius using available information. It leaves combat.dll, source encounter data, the shop offer pool, rewards, timers and legal action checks intact. The menu controller buys SMGs and stat items, chooses upgrades, handles free items, uses legal rerolls and can save cash. It does not manually combine or lock items.

## Experiments

Each row of campaigns.csv is one run. Different configurations within the same tuning experiment use matched seeds. Trial groups use separate ranges. Missing milestone fields indicate the run did not reach that point. In summary.json measurement pairs are sample count and mean. Damage includes runs ending in death on that wave. Interval estimates use the Wilson method and describe simulator sampling uncertainty only.

* pilot compares the transferred controller and three alternatives.
* sweep tests stronger collection and turning settings with different shop priorities.
* evaluation tests the first selected version. Losses informed further tuning.
* burst tests shop values around the SMG firing cooldown thresholds, including 34% attack speed.
* validation tests the selected burst configuration independently.

The targeted opening tests in drill.py and compare.py use existing builds to compare movement. These cases do not count as full campaigns. A win requires clearing wave 20 by survival or both boss kills. The simulator uses approximate mechanics and one underlying reference schedule. Results do not estimate a live win rate.

## Selected setup

The final holdout uses burst:radius on separate full campaigns. Wave 14 and wave 19 add a second movement score after MPC. For each of the nine actions, route.cpp predicts closest approaches to visible hazards up to 0.65 seconds ahead. It accounts for input delay, walls, crowd density, the current heading, the orbit and both the sampled and planned moves. The policy does not read upcoming spawns, control random rolls or modify contact rules. All other waves retain the cooldown-aware candidate. compare14.json and compare19.json contain targeted tests with columns for losses, mean damage, ending health, kills and materials. The fast row is the prior controller. The radius row is the selected controller. The first full tests helped refine later versions and should be kept separate from the holdout result.

## Run on the original Windows installation

Use a new name and unused seed range. The controller validates the hashes of the arena and all four model components. Each experiment writes its own trials subdirectory.

```powershell
Set-Location "$HOME\Documents\ChatGPT\brotato live\offline-loud-smg-campaign11"
$py = "$HOME\miniconda3\envs\bota_ai\python.exe"
& $py -B play_loud.py --name fresh01 --start 11030001 --count 128
```

Loud-SMG-windows.zip contains the Windows controller, native libraries, reports and a backup of the matched64 checkpoint. The source ZIP omits binaries and checkpoint files. The runners use the verified checkpoint in offline-wr-campaign11-fast/runs/matched64/trained. Restore that directory from the weights backup if needed. Keep the original project, its recordings and assets alongside this directory. Restore the matching combat.dll from the fast trainer if installing from source, then build turn.cpp and route.cpp using build_turn.py and build_route.py with the existing Zig installation. verify_physics.py provides an optional check against Python. No live adapter is enabled by these scripts.
