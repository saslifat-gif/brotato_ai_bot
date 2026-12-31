# Strike V4 — offline Loud / Ghost Flint, Danger 5

This sibling of motion/ replaces the recorded enemy HP/contact medians with
wave-scaled numeric stats. It uses the same per-spawn motion and collision
profiles in active and cloned combat. Never pass pools to another revision.
No MPC or orbit selector. Parent: Collision V2 batch-06.

* attacks.py extracts numeric fields from the local install at build time.
  build_motion.py builds strike.dll. Do not overwrite target/strike9011
  while retaining pinned evidence; allocate a different target for rebuilds.
* attacks.h and attacks.inc handle HP, contact, boosts, bullets, slashes
  and pillars. Recompute boosts from unrounded base values, not from a
  previously rounded or boosted recording. checks.py validates 9,303
  comparable Match 046 and 3,527 W17 Match 044/045 enemy observations,
  attack fixtures and sample collection. The count is observations, not
  unique enemies. Absent templates are excluded.
* These checks do **not** establish actual hit-rate parity. Timing, attack
  animation delay, spread, phase switching, slash and pillar geometry,
  boosted current HP, boost selection and spawning remain approximations.
  In particular zero initial cooldown permits immediate firing in range.
  Projectiles can reuse native runtime IDs; sampled IDs alone are not casts.
* train_strike.py saved one checkpoint in runs/flint-strike1-90110001
  before a machine restart. resume_strike.py verified and copied it into
  runs/flint-strike1-resume-90610001, reset AdamW moments and used fresh
  seeds from 90610001. Count batch 01 only once. No partial batch counted.
  Support generation was frozen. Last checkpoint, not validation-selected,
  is batch-03/joint.pt (4265c740b364b721049f97d0f4cffb0c3c36f880501175f90e98028bf0eb9bd3).
* paired_resume.py: runs/flint-strike-check-90210001/paired.json, 16 matched
  starts only. Neither a promotion nor a 256+1000 evaluation. These 16 seeds
  have been seen and must not be used as untouched test seeds.
* trial-marathon/flint047 is a separate one-shot adapter. Real shop history
  uses observed HP and counter changes. Income approximates materials;
  disappearing fruit/crates proxy pickups. Immunity and charge are estimated.
  The installed controller remains untouched. Never relaunch once.py.
