# Danger 5 practice and evaluation

Both commands use the V4 game bridge, the Well-Rounded SMG shop strategy, and a 24 Hz control loop. Set the game to Well-Rounded, SMG and Danger 5. Use one controller at a time.

## Practice

Supply a compatible temporal checkpoint. The example uses PowerShell with an installed `brotato-ai` command.

```powershell
$base = "models\baseline.zip"
brotato-ai practice --baseline $base --check
brotato-ai practice --baseline $base --seconds 3600 --output reports\practice-01
```

The offline check runs one update per specialist in a temporary directory and verifies that each checkpoint reloads. It never connects to the game. For live practice, start the modded game and enter combat or a shop before launching the command.

- Ordinary waves use the frozen baseline.
- A live boss or elite activates the boss learner. Use `--boss PATH` to seed it from a previous boss checkpoint.
- Scheduled hordes activate the horde learner. In a new run with `--baseline`, it starts from the frozen policy. A live boss takes priority.
- Separate rollout buffers isolate the two learners. Practice can retry a failed wave.

Follow `status.json` and `fights.jsonl` in the output folder. To stop early, create `stop.request` there and wait for the final checkpoints and `integrity.json`. A fight that ends when a target leaves the roster does not prove a kill.

## Continue both specialists

Use a completed, trusted practice directory to start another session. Choose a new output directory and leave the previous session intact.

```powershell
brotato-ai practice --resume-from reports\practice-01 --check
brotato-ai practice --resume-from reports\practice-01 --seconds 3600 --output reports\practice-02
brotato-ai attempt --models reports\practice-02 --check
```

The trainer verifies the original baseline and both specialists against the previous session's records before connecting. It loads the boss and horde policies and their optimizer state from the final checkpoints. Ordinary waves still use the original frozen model. Each session starts with empty rollout buffers, new session counters and a fresh time budget. The command does not restore the game or an unfinished encounter.

Use `--resume-from` alone without `--baseline` or `--boss`. For compatibility with earlier evaluators, `horde_baseline.zip` always contains the frozen model. Resumed sessions also save the initial horde policy as `horde_seed.zip`.

## Score a single attempt

Use a completed practice directory containing `settings.json`, `integrity.json`, `horde_baseline.zip`, `boss_final.zip`, and `horde_final.zip`. The model directory from the earlier horde trainer also works.

```powershell
brotato-ai attempt --models reports\practice-01 --check
brotato-ai attempt --models reports\practice-01 --output reports\attempt-01
```

The check verifies all three policies offline. For a scored run, leave the game at the previous game-over screen with the same character and difficulty. The controller requests a full restart and verifies a fresh wave 1. It freezes all weights and stops on the first death. In Endless mode the post-wave-20 shop counts as a clear.

Read `finish.json` for the outcome, `waves.jsonl` for per-wave results and `builds.jsonl` for available shop snapshots. HP loss and kill totals are based on observed state updates.

## Files

Omit `--output` for a unique directory under `reports/`. Explicit output paths must be new. If several Steam profiles are present, select the right `run_v3_2.json` with `--save PATH`. Reports can contain private game saves and are ignored by Git. Keep the whole practice directory together when transferring models.

See the [archive](../archive/README.md) before switching an existing scheduled-task checkout to this branch.
