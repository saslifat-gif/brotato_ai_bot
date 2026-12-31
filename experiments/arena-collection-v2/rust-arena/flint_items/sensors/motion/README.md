# Motion-corrected Ghost Flint arena (offline only)

This is a separate revision of the Collision V2 simulator. No change to
the already-running volume10 experiment, its evaluation, personal saves,
the native game, or the installed controller. The two DLL layouts cannot
share a pool. Use motion_model.session(net) rather than volume_model.session
for subsequent movement-corrected work. Do not re-label old rollouts or
compare checkpoint scores as if they used this backend.

Build with the arena interpreter: python -B build_motion.py
Check with: python -B motion_check.py
The build under rust-arena/target/motion8931 contains motion.dll,
motion.json (source hashes and derived numeric parameters) and checks.json.
Never load unverified edits or mix a previous DLL and changed geometry.
The motion adapter binds the worker pool, graph input, movement selector,
simulation steps and label generation to a single verified library per
process. Policy callbacks stay MPC-free. Do not run overlapping sessions
in the same process.

## Changes
- Use isolated local game scene and stat parameters indexed by the same
  enemy IDs as Collision V2. All 23 D5 schedule species have a base speed,
  integer speed variation, movement style and per-actor timing. The extra
  evil_mob shape remains unused. PRNG streams depend on campaign seed,
  wave and spawn slot, not lane order, rewards, drop RNG or CUDA padding.
- Slasher Eggs have zero commanded speed, but can still be displaced by
  external knockback or crowd pressure. Ranged standoff, random map targets,
  player-relative offsets and snapshot waypoints replace generic homing.
- Pursuers start at 150, gain 45 every second for ten seconds and restart
  the ramp on player contact. Buffer speed pulses affect one eligible unit
  at a time (nearest center within 309.04, 250 ms poll, 4 s success cooldown).
  +50% applies to the base, not the additive ramp. Pursuers can therefore
  reach 600 or 675 before item modifiers. Snail's enemy speed and Ugly Tooth's
  cumulative slow apply to speed recalculations. Non-speed rewards, HP,
  damage, bullet behavior and gravity-free collision solver are unchanged.
- For ordinary chargers / bruisers use 400 ms windup, 750 ms dash, locked
  direction, per-type range, bonus, randomized cooldown, and repeated attacks.
  Initial phase Predator charge has separate parameters. Player speed stays
  as in Collision V2 (all 563 nonzero Match 046 speed magnitudes agreed).
- This is a motion approximation, not a Godot implementation. Target choice,
  range jitter distribution, exact transition and recovery timing, cooldown
  start, item stacking and pulse eligibility are approximated; boss phase
  changes and attack patterns are not reconstructed. Buffer HP/damage effects
  are outside the scope of this speed correction. Rebuild the predictor's
  support labels under this DLL before any future authorized retraining.

## Diagnostics
The replay check uses the first enemy observation and previous track history
to estimate its ramp age. Both controllers receive the same interpolated
recorded player path. No inferred future enemy motion is fed back. Adjacent
pairs from matches 038, 044 and 045 overlap and are not independent trials.
It measures approximately 0.5-second Pursuer endpoint error only, not
full-campaign validation. 038 and 044 were used for earlier calibration.
The smoke test uses frozen weights and isolated seeds 89310001–89310012;
no optimizer updates, policy promotion or deployment.
