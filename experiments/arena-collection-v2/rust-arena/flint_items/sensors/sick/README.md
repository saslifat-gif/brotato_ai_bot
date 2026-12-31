# Sick — Sustainable SMG, offline D5

Source: https://brotato-builds.com/build/Sick/1897f893-d0fc-4ecc-acbd-ed89200463d1

This implements the item and stat priorities in the linked Endless guide for
the marathon's 20-wave Danger 5 condition. It does not enable Endless, grant
weapons or set a run result. Separate process, no changes to live controls,
Loud, ongoing evaluation, profile data or checkpoint weights.

* Start with one white SMG and Sick's 22 HP, 25 lifesteal, -100 HP regeneration
  and one nonlethal point of drain per second. Sustain can change with items.
* sustainable.py ranks legal and affordable offers using the Sick network
  scores. Fill six SMG slots before automatic matching-tier merges. Favor flat
  ranged damage and armor first, blue SMGs, movement and dodge in midgame,
  then attack speed and defenses. No priority for extra leech or regeneration.
  Hard rejects include Butterfly, Whetstone and effects that turn off sustain.
  Stat ratios, reroll limits and phase boundaries are assistant-chosen
  heuristics, not claimed native mechanics.
* Baby with a Beard, Leather Vest, Sharp Bullet, Metal Plate and the other
  supported guide items compete only when naturally offered. The current
  profile lacks Community Support and Fin. Trees are not simulated; do not
  value or offer Lumberjack Shirt. Unsupported items and bounces are excluded.
* trial.py verifies the isolated profile and the existing Sick checkpoint
  quartet. CPU only, one dedicated MPC-free identity callback. Both arms use
  the same frozen Sick movement, learned shopping logits, movement prior,
  seeded D5 event calendar, combat, legal menu sampler and profile. The stock
  arm uses prior.rank, not the old simulator. Different choices lead to
  different cash, rerolls and later offers. Full-wave seeds are paired.
* C++ derives from Cadence 5.1, not ABI-compatible. The Sick branch uses
  stat-based SMG damage, travel delay and successive penetration multipliers;
  targets intersect a firing-time ray rather than simulated projectiles in
  continuous motion. Corpse shots target a nearby enemy, without leech;
  effects, timings, aim, elites and shop distribution remain approximate.
  Drain is included in total HP damage, separately logged as drain_hp.
* build.py creates target/sick9161/sick.dll only at a fresh path. This
  revision is already built. Run trial.py --smoke from this directory with
  the arena interpreter for four waves of fixtures. trial.py without flags
  runs 32 pairs and refuses to overwrite runs/sick-smg-91610001. audit.py
  checks the saved seeds, first waves, calls, spending and guide exclusions.
  Use new paths and fresh seeds for any future experiments. No live launcher.
