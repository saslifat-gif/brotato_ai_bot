# Matched collection experiments (offline only)

No live imports that issue game commands, no changes to installed policies or
personal saves. New binaries are in target/collection961; original source and
checkpoints remain immutable. Do not rerun scripts against existing run IDs.

## Diagnosis and scope
replay_audit.py screens 27 verified D5 matches through Match 050 (7 characters).
A possible path intersects an unmagnetized material's approximate attraction
disk in 0.4 s at constant speed. A change is requested != applied. This is a
geometric screen, not a reward, credited pickup, or counterfactual profit test.
No native observation is an optimizer label. There were 33,961 frames, 2,302
changed actions, 21,894 possible opportunities, 10,221 requests on such a
path, 568 switches off it and 242 switches onto one. A different direction
could still collect later. Native samples cannot expose unsaved internal logits.

Offline: same shared Cadence 5.1 Transformer (validation-selected batch 02)
and previous-wave shop for all arms. Nine unlocked complete roster adapters;
Streamer locked. Other characters do not have corresponding campaign adapters.
No new per-character movement rules; equipment and innate character mechanics
come from existing adapters. Campaign baseline means the same parent with the
same fixed routing, collector, shop and sensor safeguards, not the live
Champion or any historical specialist. The carryover bank means collecting
more immediately is not always a net gain in total income.

## Implementation
- fork.rs: uniform 10-decision (417 ms) fixed-direction interventions on a
  saved root. The Rust reference is the original Rust simulator plus Clone;
  reference.py checks against the installed Rust library (3,840 identical
  transitions, 384 roots, 3,456 futures). Its gun interface supports SMG only.
  Roster experiments use Rust-owned branching with an extended C++ transition
  callback, not a claim that the original pure Rust physics supports every
  weapon. Copies include RNG streams, delay, enemy movement, shots, attacks,
  loot and timers. Reverse branch order checked in the 27-lane smoke. No
  future data, target selection or counterfactual search at inference time.
- dynamics/: separate copy of sickstone, using the same geometry, damage,
  scheduling, physical Slingshot and knockback rules. Reopen roster loadouts,
  guard six-slot thrust indexing and allow 12 sticks. Added separate counters
  for credited material, XP, recovery excluding levels and passive drain.
  C++ character, weapon and economy models remain approximations. Results
  are not calibrated native win probabilities.
- bridge.cpp: identical categorical draw across prior, actor, raw forecast
  risk, refined risk, steering, pressure and passive stages. Raw forecast is
  a diagnostic readout, not an independent second controller. Collector,
  charge veto, fruit/crate safeguard, proposal and emergency veto are logged
  separately. Opportunity = visible directional magnet crossing. Lower/higher
  count predicted crossings; metrics.py separately measures actual outcomes.
  Pareto loss: previous move collected more without worse damage, HP, XP,
  survival or kills over the fixed short rollout. Not proof of long-term loss.
- data.py: 81 matched campaign seeds, four regimes per seed. Independent
  complete campaigns for the regime comparison, not identical states after
  divergence. Every sampled snapshot has its own 9 same-state branches with
  logged avoidance, cautious and aggressive action indices. Short interventions
  hold a direction; full campaigns can interrupt for hazards or passive actions.
  The initial coverage assertion (collection-heads-96310001) stopped before
  optimization: the Soldier magnet usually picks up everything in range.
  sparse.py replays trajectories with opportunities but no sampled snapshots
  at every 10-tick decision boundary and verifies exact episode equality.
  Zero-opportunity episodes remain in all campaign statistics. No synthetic
  detours or forced examples. Only represented groups enter the value fit.
  Raw in-memory lane copies are ephemeral. Logged input, seed, actions, branch
  results and pinned code allow replay without persisting hidden memory.
- learn.py: a three-fold seed-grouped continuation model fits binary W20
  outcomes on training campaigns only. Equal total observation weight per
  represented campaign. Conditional value estimates at branch endpoints are
  bootstrapped, not 9 independent full campaigns per snapshot. No new reward
  or damage multipliers. Two matched heads-only fits from identical initial
  weights and minibatch order, with/without auxiliary economy supervision.
  Input: shared per-action embedding and forecast, HP, defenses, recovery,
  weapon rate and damage, inventory, trait, time, nearby obstacles and loot.
  Economy predicts short enemy damage, healing, material, XP, kills and death.
  Both candidates have the same parameters. The auxiliary task shapes the
  common head features, not the score directly. The value logit compares
  feasible collection directions against the original action every 10 ticks.
  Emergency vetoes remain active. Actor, encoder, forecast, refiner and shop
  are frozen. Updates are offline, no on-policy training steps.
- validate_heads.py: 256 validation starts per arm across the supported roster,
  matched by seed, character, initial inventory, schedule and random draws.
  Lock order: wins, mean wave, lower damage/min, then earlier candidate.
  Lock both overall winner and top nonbaseline. Only baseline and locked
  challenger see 1,000 fresh matched starts each. No final tuning. Exact paired
  test for win differences; seed bootstrap CI for difference, Wilson for rates,
  Student-t for aggregate mean wave. Latency = synchronized GPU batch including
  transfer; separate amortized time per active decision, not live latency.
  Weapon units = sum of 2^zero-based-tier; report entrant and all-start means.
  Efficiency = credited pickup value / generated value, before extra item cash;
  passive drain separated from enemy damage. W6/W9 denominators are all starts.
  Macro-action decisions and frozen cloned branches do not count as optimizer
  updates. No MPC or controller fallback. STOP between completed batches.
- track.py: local W&B only. Aggregate metrics, no telemetry or model upload.
  Paths: runs/collection-fit-96210001, collection-heads-96320001,
  collection-eval-96410001. Verify final.json before reporting an outcome.
