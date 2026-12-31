# Arena Collection V2 — offline research sources

This directory is a source snapshot for Brotato AI, not an installed controller.
It keeps the original experiment directory layout separate from the main runtime.
No changes to production movement, shopping, or game settings are required to
run the standalone Rust tests.

## Check the Rust kernel

From this directory, with a Rust toolchain on PATH:

```sh
cd rust-arena
cargo test --release --locked --offline
rustc --edition=2021 --test collection961/fork.rs -o target/fork-tests
```

Run `target/fork-tests` (on Windows, `.\target\fork-tests.exe`) for the
isolated cloneable version. The two kernels share the same physics. The native
Rust backend is calibrated for SMGs; the multi-weapon experiments use Rust
branching with an isolated C++ roster transition function. Do not share opaque
pools across different builds.

## Source map

| Area | Entry points |
| --- | --- |
| Rust simulator, C ABI, batched CPU/GPU execution | [Rust overview](rust-arena/README.md), [kernel](rust-arena/src/sim.rs), [Python adapter](rust-arena/arena.py) |
| Early campaigns, roster models and legal shopping | [Common arena](ARENA.md), [roster](offline-roster-builds-v1/BUILDS.md), [pursuit](offline-loud-w17-pursuit/README.md) |
| Ghost Flint, item simulation and neural forecasts | [Items](rust-arena/flint_items/README.md), [attention](rust-arena/flint_items/ATTENTION.md), [sensors](rust-arena/flint_items/sensors/README.md) |
| Geometry, movement, attacks, schedules and economy | [Volumes](rust-arena/flint_items/sensors/volumes/README.md), [Motion](rust-arena/flint_items/sensors/motion/README.md), [Strike](rust-arena/flint_items/sensors/strike/README.md), [Cadence](rust-arena/flint_items/sensors/cadence51/README.md) |
| Sick, funded merges, shared multi-task network | [SMG](rust-arena/flint_items/sensors/sick/README.md), [merge](rust-arena/flint_items/sensors/sickmerge/README.md), [multi-task](rust-arena/flint_items/sensors/sickmtl/README.md) |
| Negative knockback, Slingshot flight, impacts and bounces | [Force bounds](rust-arena/flint_items/sensors/sickforce/profiles.py), [physical Slingshot](rust-arena/flint_items/sensors/sickstone/README.md) |
| Counterfactual value and economy heads | [Matched roster study](rust-arena/collection961/README.md), [SMG-only study](rust-arena/smg967/study.py) |

The collector study compares identical saved states and matched campaign seeds,
not a larger material reward or smaller damage penalty. Auxiliary supervision
covers damage, healing, materials, XP, kills and death. Future win values use a
cross-fitted continuation estimate, **not** nine complete campaign continuations
per snapshot. The validation design compares the frozen parent, value-only, and
value-plus-economy variants on 256 shared seeds, then locks a challenger for
a paired 1,000-seed test. W&B observers are configured for local use only.

**Status at export:** neither collection study has a verified final comparison.
The roster study covers nine unlocked adapters and predates the dedicated SMG
knockback guard. Do not pool these results or treat training or partial counts
as a measured improvement. The isolated SMG study checks the effective
knockback floor in every arm. No candidate is deployed by this snapshot.

## Local dependencies and boundaries

This is not a standalone distribution of the trained policies. Source paths
are relative to this directory as the original workspace root. For local
integration, use a disposable copy, not a personal game installation.

* The historical `trial-marathon/v4` directory contains the changed and added
  Python modules only. Seed a **separate** `trial-marathon` workspace with the
  repository's `src` and `v4` from commit
  `d63c56a657ee9b9b43c251df3b2cc53c0f9a69ad`, then overlay these modules.
  Historical launchers and one-attempt wrappers are for review, not setup
  scripts. Do not execute them to reconstruct earlier matches.
* Python studies additionally require the repository's Python environment,
  NumPy, PyTorch with CUDA, psutil, and for the local observer a separate W&B
  environment. The C++ builds target Windows GNU using Zig. The legacy
  `build.ps1` also runs Python integration checks; use Cargo alone for the
  dependency-free tests.
* No game files, local scene tables, player profiles, recordings, policy
  checkpoints, compiled libraries, W&B histories, or run directories are
  included. They cannot be recovered from the source. Some integration
  modules verify local files and hashes **at import time**.
* Numeric tables must be generated locally from an authorized isolated
  installation. See `rust-arena/flint_items/extract.py`,
  `sensors/volumes/scene_shapes.py` and the versioned `build_motion.py`
  scripts under `rust-arena/flint_items`. After local extraction, use
  [sync_tables.py](sync_tables.py) to populate missing include files in the
  dependent arena copies. This does not obtain assets or start a game.
* Historical READMEs reference local evidence and checkpoints that are not
  part of Git. Use new run IDs and regenerate pins when rebuilding. Never
  bypass a mismatch, fabricate a missing recording, or install research
  models over an active controller.
