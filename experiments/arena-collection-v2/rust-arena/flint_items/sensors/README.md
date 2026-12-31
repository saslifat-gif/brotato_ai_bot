# Ghost Flint sensor v2 — offline only

This is a separate candidate. It does not change the game, bridge, previous policies,
MPC cost search or frozen 256/1000-seed evaluation. No optimizer ran to build it.
Evidence and the package live in rust-arena/runs/flint-sensors-87510001/.

- build.py compiles sensors.cpp as one native library with the existing arena.
  Only this build owns its pool. Never mix its 1450-float rows with a stock batch.
- engine.py keeps the original 1370 positions, then 26 global and nine sets of
  six directional values. FIELDS and DIRECTION give the exact order. It loads
  the planner separately per CPU worker. For offline use call
  `with torch.no_grad(), session(128, loader) as e:` from features.py and use
  p.game(seed, costs) and p.play as in mpc_train.py. Pass explicit MPC costs.
- features.py calibrates retrieval inputs on 64 previously used training seeds.
  Version 2 uses all 4096 rebuilt support keys, not the old JEPA archive. The
  frozen temporal encoder retains its expected inputs. Camera-relative distances,
  dodge and lifesteal are in arena units and fractions respectively; attack speed
  uses percentage points and cooldown/immunity use seconds. Shop normalization
  uses train-only RMS with a unit floor, then monotone log tails rather than
  hard clipping. The original actor, refiner and shop weights remain pinned.
- For future optimizer work, call `forecast.bind_optimizer(opt, rollout)` after
  moving models to their final device. Keep the returned hook installed for
  all steps. It recomputes support keys + bias and copies into the rollout
  clone in place. Reconstruct the CUDA graph only if tensor addresses change.
  Unrefreshed eager inference fails on stale versions; graph replay itself
  cannot run Python checks. Use the v2 loader, not the old attention10 script.
- replay.py uses prior completed build stats and recorded packets. It does not
  control the game. Native immunity uses an observed timer when available,
  otherwise a 0.45s estimate after visible HP loss. Dodges or healed hits can
  be missed. The charge indicator is a velocity/behavior heuristic. Native
  slash indicators are retained; the simulator adds a charge warning proxy,
  not native slash physics. Only counts are known for hidden enemies. The
  simulator approximates bridge visibility with nearest 64 enemies and 32 drops.
- checks.py runs synthetic sensitivity, route, memory and shop tests then a
  16-start six-wave integration smoke test. A throwaway weight perturbation
  exercises the refresh hook without a learning step. No held-out win rate
  or live accuracy claim follows from these checks.

Build order for a new artifact directory: build.py, engine.py, features.py,
replay.py, checks.py. Preserve snapshots and change the output and library
paths first. The calibration archive and support seed order are required for
future refreshes. Do not use any validation, test or native replay states as
calibration examples.
