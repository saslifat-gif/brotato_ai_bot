# One arena, one training command

Use `main` for shared movement work. The [Rust engine](../v4/arena/src/sim.rs) builds on the project's Arena Collection V2 simulator at bd57e63. The [trainer](../v4/hall.py) runs one PPO network across a mixture of characters. It uses the live bridge's nine movement actions, from idle through the diagonals. It never launches the game or edits a profile.

## Run

Use a current stable Rust toolchain with Cargo on PATH, Python 3.10+ with NumPy and a CUDA build of PyTorch 2.5 or later. From the repository root, run one command per training job. The CLI builds the Rust library offline with no third-party Rust crates. Build files go under `build/hall`.

```sh
python -m v4.cli hall --character all --envs 512 --workers 8 --updates 240 --out models/shared.pt
python -m v4.cli hall --character bull,mage --weights models/shared.pt --out models/pair.pt
python -m v4.cli hall --character mage --weights models/pair.pt --evaluate --wave 1 --seed 910001
```

The installed CLI also accepts `brotato-ai hall`. Run `python -m v4.cli hall --help` for all options. Keep one output path per job. Weights initialize a fresh optimizer. The hall writes the latest checkpoint every 25 updates and at completion. Greedy evaluation never updates the model.

## Profiles and scope

Each lane keeps its profile. All selected profiles have at least one lane. A multiple of the roster size gives them equal representation. To add a profile, copy [roster.csv](../v4/arena/roster.csv), add a uniquely named row and pass `--roster path/to/roster.csv`. No new runner or model head is needed. Use the same roster for evaluation.

A row describes a representative movement drill. HP and armor are starting values. Dodge, speed bonus and leech use percentage points. Pickup and reach use map units, cooldown uses seconds, and projectile speed uses map units per second. Density, enemy health, damage, speed and map size are percentages with 100 as the baseline. XP is a multiplier. Slots, pellets and additional pierces are counts. Flags can be added together.

| Flag | Behavior |
| ---: | --- |
| 1 | Damage-triggered area burst |
| 2 | Fire only while stationary |
| 4 | No regeneration or leech |
| 8 | One shield, then a lethal hit |
| 16 | Trade HP for damage on level-up |
| 32 | Expand weapon capacity with wave number |
| 64 | Raise the dodge cap to 90% |
| 128 | Carry a bonus for surviving enemies |
| 256 | Earn stationary interest and gain damage and attack speed in motion |

The simulator uses generated opponents, simplified weapon and melee profiles, and automatic loadout growth with a collection bonus. Danger 6 scales opponents and schedules two final bosses. Exact shops, item interactions, unique character abilities, Nightmare barrages and fog are outside this movement task. A new ability requires a tested rule in Rust. The 50 training profiles do not imply full game parity. Hall checkpoints use 80 features and are separate from legacy live checkpoints. No automatic promotion into live play occurs.

## Measuring training

Rust workers own independent seeded lanes. Each decision repeats for three 24 Hz ticks by default. CUDA runs batched inference and PPO updates using pinned buffers, CUDA graph replay, fused AdamW and BF16 when available. One update collects `envs × steps` decisions. The reported steady rate includes simulation, transfers, sampling and optimization, excluding the first update, loading, reporting and checkpoint I/O.

To compare worker and graph performance, use the same seed, environments, steps and updates with three different output paths. Start with `--workers 1 --eager`, then `--workers 8 --eager`, then `--workers 8`. Use `--fp32` for full precision.

The default `--wave 0` samples a starting wave from 1 through 20 after every episode. After clearing a wave, a lane advances. On death or final-wave completion it resets. Reports give per-update event counts. A final wave clear from a random start is not a complete campaign. Use `--wave 1` for full starts and a fresh seed for comparisons.

Run `python -m pytest tests/unit/test_hall.py` for the roster, episode boundaries, Rust tests and CUDA train/reload test. Rust and CUDA tests require their respective tools. To run Rust tests directly use `cargo test --locked --offline --manifest-path v4/arena/Cargo.toml`.
