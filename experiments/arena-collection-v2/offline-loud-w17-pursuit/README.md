# Loud D5, wave 17 — offline pursuit diagnostic

Isolated fork of offline-loud-smg-campaign11. No live controller change or training.
The native batched backend in this folder is the only one changed. Its Lane and
Spawn layouts are different: never copy its DLLs into another folder.

## What changed

- native.py passes enemy kind to physics on D5 wave 17 only. combat.cpp and w17.h
  simulate a Pursuer starting at 150, gaining 45 per second for ten seconds and
  resetting on contact. A boost adds 75 to base speed (600 vs 675 peak), increases
  contact damage from 28 to 35 and restores 1,379 HP instead of 552.
- Buffers keep distance and periodically strengthen eligible nearby enemies once.
  Timing, radius, contact reset and coverage are estimates. The wave's base stats
  use observations from 030/031, not the +10% enemy HP modifier on reference 021.
  No extra policy inputs, schedule changes, reward or difficulty adjustments.
- The Python-only Battle.advance reference is **not** updated. Use Route.combat.
  The stock shooting model still queues direct hits on a selected target, without
  projectile misses. It also retains the stock elite schedule and item limitations.

## Checks

motion.json: noisy, overlapping native tracks; not independent trials. For 575
consecutive Pursuer pairs 0.4–0.6 s apart starting within 850 units, average
endpoint error was 62.93 at fixed 330 speed, 14.97 holding the initial measured
speed, and 14.54 with the new model. Replay uses the same interpolated player
positions and estimates age from past sightings. The nearest Pursuer crossed
the collision boundary in 2/7 pre-hit windows from 038 and 3/4 from 044, vs
0 in both stock tests. This is geometry, not confirmed attacker attribution.
The earlier forced-speed test (675 throughout) is distinct. Both recordings
have been inspected previously and are not a prospective validation set.

paired-wave.json: 64 paired offline wave-17 simulations (seeds 69352001–69352064),
with frozen burst:radius, recorded opening stats, and equal generated schedules.
Stock and candidate cleared 32 vs 29 for 038 and 32 vs 23 for 044, each out of 32.
The first 240 steps on waves 14/16/18/19 gave identical result hashes for the
four control lanes. stock.json and dynamic.json contain per-seed results,
weight hashes and 96,000 vs 95,317 movement decisions including controls; zero
shopping decisions. No live safety arbiter, XP progress assumed 0, and no special
Torture or Blood Donation handling.

**Not calibrated for win rates.** All 64 corrected runs were damage-free at
24.08 seconds. With 044's build, median kills were 70 vs 21 live when Loud died
at about 24 seconds. Check early spawn grouping and actual SMG hits next.

## Reproduction

Use the bota_ai environment and workspace Zig. In a fresh sibling copy of this
directory with no old result JSONs (keep source.json and audit.json), run
build.py, build_turn.py, build_route.py, check.py and paired_wave.py in order
with python -B. The result writers use exclusive creation. Keep the original
arena and checkpoint paths in place.
