# Rust offline combat arena — Loud / SMG / Danger 5

This is a separate, CPU-only combat backend for the existing AI workspace. It
doesn't launch or control Brotato. No save access, training, live promotion or
change to the C++ arena is required. Tested with the local Windows GNU Rust
toolchain and bota_ai. No external Rust crates.

## Run from this directory (PowerShell)

```powershell
.\build.ps1
$py = "$env:USERPROFILE\miniconda3\envs\bota_ai\python.exe"
# Seeded, continuous campaign with the pinned movement and shopping policies
& $py -B run.py --seed 73300001 --output new-campaign.json
# Generated encounters with an observed opening, not native RNG replay
& $py -B run.py --opening 45 --wave 17 --count 4 --seed 73310001 --output new-w17.json
```

Use fresh output filenames. The ready DLL is target/release/loud_arena.dll.
cargo build --release --locked --offline and cargo test --release --offline also
work with a standard x86-64 toolchain. build.ps1 additionally runs five local
Python integration tests. For scripted actions use arena.Wave as a context
manager, state(), step(action) and result(). Actions are 0–8 from the workspace
movement vocabulary. Status 0 = running, 1 = death, 2 = timer, 3 = boss clear.

## Boundaries

- src/sim.rs owns combat, deterministic per-wave RNG streams, delayed 24 Hz
  controls, physics substeps, walls, crowd separation, pursuit, buffs, charges,
  moving projectiles, swept collision, piercing, cooldowns, healing, HP caps,
  pickups, XP and victory/death. src/ffi.rs provides the C ABI. The policy sees
  visible actors only, not the future queue or the inferred spawn source.
- fit.py builds profile.json from verified native recordings 021, 029–032,
  034–038, 040, 043 and 044. Run it only when intentionally regenerating the
  profile. The importer reads offline JSON/JSONL, validates D5, retries and
  scaling, and fingerprints the sample logs. It aggregates two-second population
  changes and first sightings by wave and encounter type, normalizes enemy/HP
  modifiers, omits censored tails and borrows nearby bins when necessary.
  Generated spawns use randomized positions/times and a sampled campaign theme.
  Enemy speed, contact, radius, HP, projectile velocity and SMG effective rates
  come from observations. Effective rate is an upper-quartile damage proxy,
  not a measured muzzle cooldown. Off-screen deaths, reused IDs and population
  caps can bias these estimates. Pursuer steps and Buffer pulses are approximations.
- arena.py constructs input arrays and adapts Rust observations. run.py reuses
  the existing Python Build/Market, shop ranking and pinned inference stack,
  not C++ combat. Only Loud SMGs are supported. Native safety overrides, some
  item interactions, summons, melee indicators and distinct boss patterns are
  not reproduced. The generic major attack is a projectile fan. Controller
  runtime requires this workspace, including the existing frozen MPC and models.
- Independent wave tests use previous shop stats, effective capped HP, native
  starting guns and the known wave type. XP progress is unavailable and starts
  at zero. The wave is generated, not played back. The exact elite and movements
  need not match. The forecast diagnostic in src/sim/replay.rs instead conditions
  on the recorded player path with one starting enemy. It measures motion error,
  not counterfactual damage or a policy win. It never runs inside the policy.

## API coverage

The recordings are game-bridge API states. The Loud logger requests 24 Hz,
samples every 12th controller step, and saves separate pre-hit windows and
the final 5.5 seconds. Its compact snapshots omit contacts and the native
event stream. The bridge limits detailed enemy records to 64. Profile schema
2 uses counters.roster_count (fallback: visible count) plus cumulative kills
to estimate total arrivals. It still uses the visible subset for species.
The count exceeded the detailed list on 1,152 of 18,255 fitting frames.
The prior schema and evaluation files are archived under initial/.

## Local speed test

Run python -B benchmark.py after moving any old speed.json. Medians exclude
setup and one warm-up, alternate order and include the Rust ctypes calls.

- Same math on 389 native Pursuer tracks (045), prepacked inputs, 11 repeats:
  18.63 ms Python vs 0.535 ms Rust (34.85x). Maximum absolute difference
  in endpoint or minimum gap: 4.55e-13 map units.
- First 288 steps of wave 17 with 044's opening and the same action script
  derived from sparse samples, 7 repeats: 33.09 ms for common_arena.Battle
  vs 0.377 ms Rust, without generating observations or running inference.
- Same tick budget using the frozen CPU movement policy on each engine's
  own observations, 5 repeats: 604.74 vs 542.98 ms (1.11x).
  The two full engines generate different encounters and physics, so these
  last two timings compare workloads, not identical computations. Neither
  measures the old batched C++ backend, training speed or live game FPS.

## Batched wave-17 inference

Run this from rust-arena after building, with a CUDA-capable PyTorch:
```powershell
& $py -B gpu_speed.py --output new-gpu.json --sizes 8 32 64 --repeats 3
```
The scalar CPU reference parallel-speed.json was produced by parallel_speed.py.
The GPU test requires that file and matching controller pins and profile.
Each batch uses consecutive seeds starting at 75451001 and opening 045. Rust
packs observations and runs physics and the native MPC planner on the CPU;
only the three frozen wave-17 networks run on CUDA. Each loaded rounded.dll has one mutable planner. Never share that
instance across concurrent calls to arena_batch17. CPU and GPU
use the same packed adapter and seed-specific exponential samples. The GPU
graph uses FP32 and bypasses the fused Transformer fast path to reduce
numerical drift. CPU is single-threaded in the batched comparison.

Median aggregate combat decisions/s on the RTX 4070 Laptop GPU, three
timed repeats per device (gpu-speed-8.json, gpu-speed-32.json,
gpu-speed-64.json):

| Lanes | Batched CPU | CPU + CUDA | CUDA / 24 Hz |
|---:|---:|---:|---:|
| 8 | 3,012 | 9,311 | 388x |
| 32 | 5,493 | 15,017 | 626x |
| 64 | 6,434 | 16,270 | 678x |

Each timing includes wave creation, CPU/GPU transfers, inference, planning,
physics, and final result extraction. It excludes opening load, model load,
graph capture, random draw preparation, parity checks, shops and learning.
The timed CPU and CUDA final summaries matched at each size, including the
first eight against the prior independent CPU worker benchmark. Sampled
absolute model cost differences were below 0.00003; this is not a guarantee
of identical behavior for other seeds. These are concurrent simulation
rates, not single-match latency, training speed or evidence of game accuracy.

### Optimized Windows runner

```powershell
& $py -B gpu_speed.py --sizes 256 --workers 16 --pipeline --gpu-only --repeats 5 --output new-pipeline.json
& $py -B test_pipeline.py
```

The 16 persistent Rust workers use independently loaded, hash-verified temporary copies
of rounded.dll, not extra models. The stateless guide and frozen neural
weights are shared. Each tick, one group of 128 runs inference while the
other group advances in Rust. Each has separate arenas, noise, history,
input rows and score buffers. Before CPU planning starts, the CUDA stream
must finish the corresponding output transfer. The workers join before
the next dispatch. --gpu-only skips *timed CPU inference*, not physics,
planning, or checks against the serial reference. Without these flags the
original one-worker benchmark remains available. Run larger batches for
throughput; at 10 arenas the synchronization overhead can make it slower.

native-pipeline-256.json: 109,739 active decisions/s median (108,503–110,843)
across five runs; all 256 final records matched pipeline-256.json on every
run. The earlier Python worker dispatch is replaced by src/batched/pool.rs.
Workers dynamically claim two lanes at a time and write histories in their
lane slots. GPU graphs capture both transfers, use FP32 math attention for
the short sequences, and signal completion separately for each half. The
serial reference and published timing include the same 256 wave starts;
the measured speed is aggregate throughput, not single-match latency.

Previous Python-dispatch baseline (12 workers), pipeline-256.json:
median 74,675 active decisions/s over three repetitions,
versus 17,346 in gpu-capacity.json (one previous 256-lane timing).
All 256 final summaries matched the original benchmark. Each timed run
covered 368,640 movement calls in 2,880 CUDA batches, zero shop calls,
and no training or live play. Model setup, DLL loading, noise generation
and the serial parity pass are outside the timing. test_pipeline.py also
checks uneven worker splits and early deaths with the 044 opening.

## Offline training and the v4 campaign

The optional trace path in src/batched records one pre-planner proposal per
eight ticks, as well as raw and adjusted costs, the executed action, and the
current damage/income counters. No targets or RNG values enter policy inputs.
train5.py trains the wave-17 specialist separately. Its five-minute run under
runs/w17-5min-81240001/ did not improve survival on the paired evaluation.
It is not the specialist used by the v4 campaigns.

e2e_v4.py integrates the extracted shop4/ policy, finite prior, market and
weights from Loud-Shop-v4.zip. The 22-action shop uses legal actions only.
Each lane keeps its own inventory, range, cash, XP, HP cap and encounter type.
Waves 14/19 use the routing hook and wave 20 has a 90-second budget.
Training follows each episode until death or a wave-20 clear. Joint PPO uses
a shared final result plus damage and material rewards. As in the supplied
package, the existing wave-17 specialist is frozen; earlier shopping receives
credit for later survival. The packaged C++ evaluation is not a Rust result.

- runs/v4-e2e-82310001/: supplied v4, v3 and retrained v4 on 82320001–064.
- runs/v4-push-82410001/: joint_push.py, modified shop prior and movement
  settings plus a second PPO update. Evaluation starts at 82420001.
- runs/v4-kite-82530001/: kite_eval.py tests the second checkpoint with
  different speed/recovery and movement preferences, without new updates.
  Evaluation starts at 82530001.

Each comparison uses 64 matched seeds. Do not compare unpaired wins across
directories as if they were the same games. Each directory has per-game
records, model pins and aggregate scores. Keep these outputs; the scripts
refuse to overwrite them. These offline controls are not wired to live UI.
The supplied market's filters exclude Sharp Bullet and Ugly Tooth, even
though the Rust simulator can model their effects in recorded openings.
The simplified SMG and enemy behavior still need independent validation.

## Separate Ghost Flint experiment (not Rust SMG)

flint_trial.py and flint_train.py use the existing offline-roster-builds-v1
melee simulator, its verified Loud movement and shop weights, and the
Ghost Flint strategy from https://brotato-builds.com/builds/Loud. The guide
ranker and movement settings stay fixed. Offer frequency uses recorded SMG
slots remapped to Flints. Gentle Alien and Mouse are in the pool, but several
guide items (including Community Support and Hunting Trophy) are not.
Do not compare these results directly to the Rust SMG campaign.

- runs/flint-guide-82751001/results.json: paired early-search vs guide trial.
- runs/flint-10m-82810001/: 128-lane training, full episodes to roughly
  10 million active movement decisions, then paired tests on 82910001–064.
  Check progress.json for the latest verified batch. Per-batch checkpoints
  are in batch-NN/trained/. Evaluation is not included in the training budget.
- Training uses outcome-weighted distillation of planned movement and legal
  shop choices, not the SMG v4 network. Movement samples use staggered
  one-in-eight intervals. The step count is actual environment decisions,
  not sampled gradients, padded rows, shopping clicks or optimizer updates.

### Local W&B Sweeps test

flint_sweep.py uses the official sweeps 0.3.0 Bayesian controller locally,
with wandb 0.32.0 in offline mode. Run the controller in its own environment
(target/wb-sweep), passing the absolute bota_ai python.exe as its argument.
The separate flint_sweep_worker.py process runs the unchanged melee simulator
with the original, pre-10M Ghost Flint weights. No upload, optimization of
weights, or change to the live controller. Use a fresh output directory and
new seed ranges before a new experiment.

runs/flint-wb-83110001/ contains the sweep spec, original metrics, 14 trial
logs, frozen selection (locked.json), paired evaluation and W&B offline files.
The search varies orbit radius and weight, danger weight, heading inertia
and lookahead only on wave 9. All trials start from the same surviving
openings of 128 screen campaigns (83110001 onward). Survival is the primary
metric; income and then lower damage are tiebreakers. Full-campaign testing
starts at 83120001 and counts every early loss. No test seed is used to
pick the settings. The original lane is replayed before testing.

### 100M offline W&B training sweep

flint100.py runs the isolated W&B controller and flint100_worker.py runs
Ghost Flint combat/updates under the normal bota_ai interpreter. Output:
runs/flint-wb100-84110001/ and the sibling .log visible in the terminal.
Use progress.json for last verified training steps, trials.json for completed
validation rankings, locked.json for the selected configuration/checkpoint,
and evaluation.json only for the final comparison. Each trial saves its own
job.json and batch-NN/trained/ with all four hashes. An interrupted.json
indicates a stop or failure; no automatic retry. Create an empty STOP in the
output directory to request a stop at a batch or phase boundary.

- 100M total active training combat decisions across 16 Bayesian trials,
  carrying rounding differences forward; finish the final batch instead of
  truncating games. One movement sample per eight ticks; optimizer updates,
  shopping, evaluation and inactive lanes are not added to the budget.
- Each trial resets to the same pre-10M weights and shared training stream
  starting at 84110001. Learn movement and shopping with outcome-weighted
  distillation. Tune two learning rates, four movement settings (waves 5–11
  except 9) and defense/tempo bonuses on legal cards in menus 4–10. Keep the
  previous winning wave-9 route in every arm, including the comparator.
- Select by wins on 84210001–84210128 (ties: mean wave then earlier trial).
  These are tuning results, not an independent win-rate estimate. Only after
  locking, compare with previous W9 on 84310001–84310256, including early
  deaths. This tests the whole configuration, not a weight-only improvement.
  The reported timing is batched wall time per active step, not live latency.
- The W&B files are local only and the live controller is not changed.

### Direct JEPA world-model test (separate from W&B 100M)

jepa_data.py collects one-second, constant-action branches for each of nine
moves at staggered 24-tick intervals. flint_futures.cpp compiles alongside
the existing roster combat source in a separate DLL. Build it with the Zig
compiler and flags in offline-roster-builds-v1/build.py, using flint_futures.cpp
as input and target/jepa8511/futures.o and futures.dll as outputs. The label
process uses this DLL for pool allocation and simulation, compares 12 stock
wave-1 records, and never sends the futures back into the controller.
The paired evaluation uses the unmodified roster DLL in a fresh process.

jepa_fit.py learns a frozen linear target encoder on the training set only:
48 future descriptors (4 samples at 0.25s intervals) map to the parent's
24-D latent coordinates via regularized least squares. The trainable JEPA
uses a latent loss, damage-event log loss and a penalty for drifting from
the initial representation. Temporal, refiner and shop weights stay frozen.
These targets describe holding a direction for a second, not the actual
24 Hz replanning policy; prediction accuracy is separate from survival.

Results: runs/flint-jepa-85110001/ (candidate/trained/, forecast.json,
evaluation.json). 96 training campaigns from 85110001, 32 prediction-test
campaigns from 85210001, 64 new paired full campaigns from 85310001. The
old and new JEPA both use the previous wave-9 route. Branches from a single
opening are correlated. No training data, checkpoints, or selection metrics
are shared with the running 100M sweep.

## Results and limits

The campaign.json smoke run (73231013) reached wave 15 and died, with 17,070
movement calls and 129 legal menu decisions. No retries. The adapter tests also
exercise all 20 wave numbers including both-boss scheduling.

For fit44.json and holdout45.json the same current controller and seeds
73231001–73231012 were used. Match 044 was a calibration input; its original
native controller predates the current specialist. Match 045 was excluded from
profile fitting. Its result was known during development, so this is not a blind
prospective evaluation. validation.json is produced by python -B validate.py
using those files (move old validation.json first).

| Opening | Native | Rust wave clears | Median elapsed | Median damage | Median kills |
|---|---|---:|---:|---:|---:|
| 044 | death 24.07 s, 88 damage, 21 kills | 0/12 | 31.09 s | 110 | 44.5 |
| 045 | death 59.30 s, 69 damage, 276 kills | 12/12 | 60 s | 15 | 238.5 |

On 389 correlated 0.4–0.6 s Pursuer tracks from 045 the mean position error was
51.16 units at fixed 330 speed, 12.13 holding initial measured speed and 12.54
with the Rust acceleration estimate. Four of five native hit windows had a
continuous nearest-enemy track. None crossed the estimated contact threshold in
the single-body diagnostic. The final three came within 15.7, 6.2 and 5.0
units of contact. Nearest is not a confirmed attacker. The missing fifth
track is not counted as a success. Do not use this version to predict native
win rates. Validate crowded late-wave collisions, warning attacks, stagger,
spawn caps and damage on further independent recordings before training.
