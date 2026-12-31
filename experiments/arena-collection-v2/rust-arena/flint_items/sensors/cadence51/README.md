# Cadence 5.1 – isolated Loud Ghost Flint Danger 5 arena

Use this directory's motion_model.session(network) in a **fresh interpreter**
for this revision. Not a replacement for the live adapter, any prior DLL or
a pinned trainer. The ABI is private. Never pass a pool to another DLL.
Simulated combat and cloned labels use the same library. No MPC search.

## Changes from Strike V4
* Species value from numeric enemy stats. Separate material rolls, bag
  bonuses, pickup effects and XP. The 1.5 percentage point roll decay per
  wave is approximate, not extracted code. Horde normalization uses the
  expected normal/group reward ratio, not a fixed materials target. V5.0 in
  ../cadence lacks this adjustment. All 1,378 non-horde comparison results
  were unchanged between V5.0 and V5.1.
* Local shoot animation release at 0.8 seconds divided by attack animation
  speed. Death during windup cancels the shot. The simulated cooldown
  starts on release. Removed out-of-arena bullets. Recovery, range checks,
  standing still and phase patterns are estimates; shot timing has not
  been verified event by event.
* Native Crash Zone wave groups selected by D5 bounds, group clocks, count
  ranges, horde additions and per-build enemy count. Stochastic rounding,
  spawn delay, placement, rollover and suppression above 100 are estimates.
  Special waves 11/12, 14/15 and 17/18. Horde probability and elite mix
  are approximate. Four supported elites (Mom, Colossus, Monk, Gargoyle);
  wave 20 uses both bosses. Added egg hatching and Spawner death children.
  Monk summons and Gargoyle attacks are approximations. Shape tables
  append the two new species; previous shapes and HP formulas are preserved.
* Flint reload clocks per tier (40/36/31/27 frames before speed modifiers),
  independent per-weapon randomness, separate attack and return time with
  a high-speed floor. Animation timing estimated from wave-end samples;
  only the outward stroke hits. Not a native animation or exact frame model.
  The old Python gun dictionaries still carry nominal periods for bootstrap;
  C++ owns repeat attacks.

## Verification
The shipped build is target/cadence9101/cadence.dll. Never rebuild it in place
after pinning. For new revisions choose an isolated source/target pair and
fresh output paths. build_motion.py reads local numeric resources only.
evaluate.py smoke runs clock/calendar, lane isolation and cloned label checks.
evaluate.py full wrote runs/cadence-check-91010001/; report.py wrote
comparison.csv and summary.json. campaign_check.py is a small frozen
integration check of normal shopping and progression on separate seeds.
All scripts with results use exclusive files or directories.

All comparison arms use the Match 047 checkpoint; reset to recorded builds,
opening HP, gun damage, range, crit and carryover on every wave. No replay
of recorded actions or fitting of neural weights. Native safety arbitration
is absent. Native HP loss is net observed damage, not a complete damage log.
This is a calibration diagnostic, not independent checkpoint validation.

* natural: V5.1 randomly seeded calendars and native numerical groups.
* matched: V5.1 groups with Match 047 special encounters specified.
* recorded: approximate recorded arrivals (diagnose047/compare.py); disables
  extra births and suppression so reconstructed arrivals are not counted twice.
* v4_standard and v4_recorded: prior results on identical seeds. V4 could
  not reconstruct the Monk or Gargoyle waves.
* The 16-wave comparison excludes W7 (1 HP start and early deaths), W14/18
  (unsupported in V4 recorded), W20 (early boss termination). W20 reported
  separately. Bullet density means average concurrent 600-speed projectiles
  on waves 4,5,8,11,13,15, not firing frequency. See summary for each arm.
  V5.1 improves income, but simulated density and damage remain high;
  do not infer campaign odds from independently reset waves.
