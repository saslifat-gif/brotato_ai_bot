# Collision V2 — offline Loud / Ghost Flint / Danger 5

This directory is an isolated copy of the expanded melee arena, not a patch
to a running simulator or the game. Only the new volume DLL owns its lanes.
The native install is read-only. Do not distribute the local scene extracts.

* scene_shapes.py follows inherited scene nodes for circle/rectangle parameters
  and adds parent translations. It asserts unit scales and zero static rotation
  on geometry paths. Dimensions are in native world units. The fly body has
  the Godot 3 default circle radius of 10. Training requires an explicit
  scene profile for each spawn and verifies the bridge contact radius.
* Physical enemy separation uses body circles, contact uses attack circles,
  and Flint damage uses hurt circles. Distinct player hurt, wall, magnetic
  attraction and pickup shapes. Native projectile dimensions apply to the
  existing simulation's generic enemy bullets. The sensor frame describes
  threat centers relative to the player hurt center, not sprite centers.
* Rounded sweeps test the exact linear relative path against rectangular
  items and an oriented 144 x 32 Flint. Each weapon aims independently from
  its mount and can hit each enemy once per thrust. Both active physics and
  cloned damage targets use the same code. Thrust timing and travel are
  estimates (outward travel to range minus blade half-length, active for
  min(160 ms, 45% of period)). No claim of animation or Godot solver parity.
  Special-windup slashes, boss projectile patterns, attraction speed/stat
  scaling, immunity and enemy AI are still approximations. Shape dimensions
  alone cannot establish which attack caused a recorded HP loss.
* Build using the project Python and build.py. Do not rebuild a locked run's DLL.
  check_shapes.py compares recorded dimensions, verifies all 23 scheduled
  enemy kinds and checks 10,000 swept blade cases against independent
  numerical distance minimization. volume_train.py --check tests CUDA scores,
  previous-wave summaries and gradients without applying optimizer updates.
* collect_memory.py uses only 64 separate, training-side frozen calibration
  starts (89210001+). Reuse all initial neural parameters and normalization
  from flint-joint-only-88410001/initial.pt, not its stopped checkpoints.
  Replace support targets and keys before training; refresh keys after each
  optimizer update. No MPC or orbit route. Collector and charge guards remain.
* volume_train.py: 10M active combat decisions, 88810001+, complete batches.
  Use STOP in its run directory to stop safely. volume_eval.py reads only
  completed training checkpoints, using fixed 88910001–88910256 and locked
  final 89010001–89011000. volume_charts.py is a separate offline observer.
  No calibration, menus, cloned trajectories, padded lanes or evaluation count
  toward the training budget. No automatic retries or deployment.
