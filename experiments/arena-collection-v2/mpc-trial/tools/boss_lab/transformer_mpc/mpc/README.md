# Transformer with model predictive control

Download [MPC.html](MPC.html) and open it in a modern browser. The corner demo pauses at the decision that sent the original bot up-left. Press play at quarter speed or step with the arrow keys. Cyan dashes show a predicted path, with a possible turn at the first dot. The bot only commits to the first tick. Use Campaign for the 20-wave comparison and Next MPC turn to jump to the next override on the right board.

[Watch the comparison video](MPC.mp4) · [Wave totals](by_wave.csv) · [Paired results](summary.json)

## Method

Streamer starts with a Slingshot. The temporal Transformer, JEPA model, latent refiner and shop Transformer are frozen. The movement policy samples its usual proposal. For waves 11–20 a C planner checks that action at 24 Hz. Waves 1–10 stay unchanged to preserve early income and isolate later combat. The two pressure settings remain the same as in the preceding experiment.

The planner first scores continuing straight. If the projected danger is low it accepts the proposal. Otherwise it evaluates up to 81 action pairs. It projects six ticks of the first move and twelve ticks of a possible follow-up move, checking swept distances every three ticks. It penalizes enemy and projectile contact, attack zones, running into walls, corner entrapment, unnecessarily discarding the controller's proposal and abrupt turns. It uses current velocities, movement lag and arena boundaries. It does not read future random draws, advance the true simulator into the future or train on upcoming frames. It can mispredict turns, attacks, kills and new spawns.

## Fresh paired test with all-wave HP-aware aggression

[Fresh dots replay](holdout/Fresh.html) · [Wave totals](holdout/by_wave.csv) · [Paired results](holdout/summary.json)

Both controllers used the same frozen models, shop policy and HP-aware aggression on every wave. Only the planner changed, starting at wave 11. We ran both arms from wave 1 on seeds 722001–722128 and 822001–822128. The first ten waves matched exactly on every pair.

| MPC | Survived wave 20 | Killed both final bosses | Wave 19 deaths |
| --- | ---: | ---: | ---: |
| Off | 139/256 (54.3%) | 88 | 48 |
| On | 222/256 (86.7%) | 145 | 5 |

MPC changed 71,912 of 3,602,500 movement proposals (2.0%). It gained 96 wins and lost 13, a net improvement of 32.4 percentage points. All 222 MPC runs reaching wave 20 survived. A timer clear counts as a win. These results measure the whole campaign in the simulator, including changes in purchases as movement affects income.

Open Fresh.html locally. Campaign shows seed 722001. Win gained and Win lost jump to the first examples of each outcome, seeds 722005 and 722029.

## Original results

| HP-aware targeting | MPC | Clears / 256 | Killed both bosses | Wave 19 deaths |
| --- | --- | ---: | ---: | ---: |
| Elites and bosses | Off | 168 | 82 | 30 |
| Elites and bosses | On | 230 | 104 | 1 |
| All waves | Off | 139 | 81 | 51 |
| All waves | On | 230 | 141 | 3 |

Surviving the timer counts as a clear. Both MPC variants survived every final wave they entered. The all-wave variant changed 73,219 of 3,664,279 proposals from wave 11 on. It gained 102 clears and lost 11 compared with its baseline. The elite variant gained 73 and lost 11. The shop policy remains fixed, but diverging movement can change earnings and purchases. Baseline CSVs come from the prior experiment. The four new 128-campaign batches started at wave 1. Checks require the early waves to match exactly. The 256 seeds in blocks starting at 291201 and 391201 have been used before, so this is exploratory simulator evidence.

## Corner case and timing

The first prototype took the 16 HP hit at tick 901. Increasing the corner penalty and extending its spatial range made the revised planner turn down at tick 877, avoiding the hit and ending the wave with 65 HP after healing. The no-MPC bot died at tick 1279. With MPC enabled from the beginning of the same wave using the same starting build, the bot survived with 25 HP. These are controlled restarts. Seed 291202 was used for tuning. Excluding it, the all-wave comparison gained 101 wins and lost 11. The separate campaign replay uses the lowest shared seed reaching wave 20, 291201. The win and loss examples use the first split outcomes for elite pressure.

The CPU benchmark repeats the same wave-15 horde three times without frame capture. Across 4,320 ticks with MPC active throughout, the 99th percentile for observation, inference, planning and simulation was 1.30 ms. The maximum was 22.54 ms. No measured tick exceeded the 41.67 ms budget. This is a local simulation benchmark. Windows game capture, input delivery and live performance remain untested.

## Reproduction

From `tools/boss_lab/transformer_mpc` in the repository on macOS with Python 3.11, NumPy, PyTorch and a C compiler, run these commands to regenerate outputs. For a summary from the supplied CSVs only, use python3 mpc/results.py. Floating-point differences can affect sampled behavior. The historical prototype trace is supplied separately.

```sh
python3 mpc/build.py
python3 mpc/corner.py 877
python3 mpc/corner.py 0
python3 mpc/timing.py
for mode in elite all
do
  for seed in 291201 391201
  do
    python3 mpc/campaign_mpc.py "$mode" "$seed"
  done
done
python3 mpc/results.py
python3 mpc/replay.py
python3 mpc/pack.py
```

### Reproduce the fresh paired test

Run `python3 mpc/holdout.py` alone to verify the supplied records and recalculate the summary. To regenerate both batches and the interactive replay, use the same environment as above.

```sh
python3 mpc/build.py
for seed in 722001 822001
do
  for arm in off on
  do
    python3 mpc/holdout.py "$arm" "$seed"
  done
done
python3 mpc/holdout.py
python3 mpc/fresh_replay.py
python3 mpc/fresh_pack.py
```
