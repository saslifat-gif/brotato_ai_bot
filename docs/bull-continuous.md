# Bull continuous movement experiment

## Current mode with five minutes of numerical training

Bull trains in the numerical arena between real matches. In the game, the chosen actor only predicts moves. It never adds a training example, tunes a learning rate or runs an optimizer update. The trained weights and archive must be identical at load and at the end of the match. Every played move counts as an inference. The normal saved profile, shared 9% intervention budget, 1× clock, shop and native game rules stay in place.

The scheduler calls `tools.launch.bull_five.between_matches` after verifying a completed match. The source is the best verified offline checkpoint, independent of any updates made by the previously running game. Recorded combat situations can supply numerical templates. All nine runs train from the same weights with the same starts, including a control with unchanged reward coefficients. The first round used 40 generations with 6,000 starts per generation. It tested 240,000 distinct starts shared across nine reward settings for 2,160,000 episodes in 242 seconds including evaluation. Based on this measured runtime, the next round uses 54 generations per setting and 2,916,000 episodes for an estimated 297 seconds. Time varies with CPU load.

The live intermission screen reads a numeric progress file from the completed session once per second. It shows actual episode counts, elapsed time and the current weights. Training metrics are means over the latest generation. The horizon changes from five seconds to ten for the final fifth of training. Training rewards differ between combinations. The evaluation screen switches to a common score on matched ten-second simulations and shows the percentage difference from the previous model. Both screens report survival, remaining HP, collected materials and kills. The progress bar allocates 72% to training, 26% to evaluation and the rest to verifying the model. The viewer display excludes file paths and identifiers.

Each round writes to `models/arena/arena-only/<completed session>/`. The candidate selected for immediate use is in `play.json` and `offline.zip`. The archive in `best.json` stays separate. A promotion requires a positive lower match-bootstrap bound, a confirmation score at least as high as the archive, and at most one percentage point of survival loss on each split. Otherwise the game uses the highest-scoring new model within the same survival limit, or the best overall survivor among new models if none meet that limit. Playing a new model does not establish that it improved. The general profile checkpoint remains separate. Failed training falls back to the previously verified offline model. A stop request prevents a new game from starting.

A successful handoff saves the active selection in `models/live-linux/bull-arena-active.json`. Later full Bull Danger 5 games on the saved profile load this frozen selection unless a new explicit Bull selection is waiting. A broken archive or digest mismatch stops loading. Other characters keep their own settings. The original marathon stops on a verified clear. When Bull cleared in the last pre-switch game, `tools.launch.bull_exhibition` handled the requested single post-clear training round and frozen game on the existing feed.

The pre-switch match reached wave 20 and won with 138 HP left. The earned save verified 49 of 50 distinct Danger 5 clears. It started from the previous verified offline model and performed 86 live updates. The new arena started from that same offline checkpoint, excluding those 86 updates. New numerical training can reuse the finished match's combat measurements.

## Original ten-million-start experiment

Run the two commands below from the project root in order. The first needs a fresh output directory, the previous population model and its metrics, the recorded match folders, and the project's Python environment with CPU PyTorch, stable-baselines3 and ziglang 0.14.1. Training and evaluation read the match logs and write to the experiment directory. They do not open the bridge, touch the live policy or write to the save.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src chrt -i 0 .venv/bin/python \
  -m tools.launch.bull_continuous --out models/arena/continuous-repeat
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src chrt -i 0 .venv/bin/python \
  -m tools.launch.bull_continuous_eval --out models/arena/continuous-repeat \
  models/live-linux/20261228-{222736,223324,223756,224340,225028,225515}-*
```

## Training

The six training matches come from the previous population experiment. We sampled 536 combat frames in waves 7–9, excluding the first three seconds and the final five seconds on the wave timer. Each frame contains the measured build and up to 12 nearby enemies, 12 incoming shots and four material locations. The simulator fills the missing distant roster with a wave-specific mixture. A permutation of 24-bit indices assigns each synthetic start a unique player cell in a 4096 × 4096 grid. The trainer counts distinct cells recovered from actual floating point coordinates. It varies health, heading, pack rotation, individual offsets, movement speeds, attack phases, input lag, damage, blast size and spawn rate. These starts share builds and group compositions, so they cannot be treated as ten million independent real matches.

The first 80 generations run up to five seconds per start and the final 20 run up to ten. The simulation continues local conditions through the horizon even for templates close to wave end. Each tick uses one of nine movement commands, without scripted overrides. Each world ends at death or the time limit. All quantities carry over between decisions. The simulator approximates 24 decisions/s with 24 numerical steps/s. Real play continues at normal 60 Hz physics.

The offline return is 0.50 U + 0.40 C. U is the survival indicator plus 0.4 times the fraction of time survived plus 1.8 times net HP change divided by maximum HP. C is (0.75 × materials + 0.25 × kills) divided by the horizon in seconds and a wave-dependent reference rate of 4, 2.5 or 8 per second. The score has a different scale from the earlier 0.25-second arena.

The trainer fits a compact linear approximation of the previous actor on synthetic frames, then uses antithetic parameter perturbations and Adam ascent to learn 26 shared coefficients in the existing action head. Each of 100 updates uses 80 perturbed policies with 1,250 different starts each. The compact actor sees the nearest two enemies and one shot for path risk. Its validation match on the most probable action was only 51%, so training scores alone cannot establish improvement. The saved model adds the learned coefficients to the full previous PPO checkpoint. It preserves the original network and resets optimizer state only for the changed action weights and biases.

## Simulator and validation limits

The dynamics include pursuit with intermittent steering, charge windups, ranged fire, bounded positions, per-hit armor mitigation, dodge, six ticks of protection, passive HP recovery, a blast on each damaging hit, knockback, material drops and collection, and stochastic arrivals. Attack timing, damage multipliers, pickup reach, blast radius and the mix of distant enemies were calibrated on the six training matches. The wave-specific effective damage multipliers are 0.83, 0.81 and 0.94. These approximate net losses in telemetry. They are not game constants.

The simulator caps active enemies, projectiles and drops at 72, 40 and 96 respectively. Unknown enemy types use baby alien motion. No shop, levelling, fruit, boss logic, terrain, detailed contact separation, complete item effects or later-wave progression is simulated. The V4 observation approximates path risk, future projectile grids, trajectory tracking, entity metadata and recent history. The recorded player location, stats, visible threats, wave and current health initialize validation. Missing distant actors and attack phases are sampled. The two full policies generate commands on their own evolving states without the live controller's overrides.

The report in evaluation-10s.json uses a paired comparison. Each trial shares the initial scene, spawn stream and action sampling variates between policies. The hit sequence can diverge, so dodge draws are indexed by contact. Survival means positive HP at ten seconds. Per-episode kills and collected materials include episodes ending early. The match bootstrap resamples whole recordings 10,000 times, preserving overlapping windows and repeated seeds. Six matches are few, and these intervals do not include model error.

Calibration arrays in training.json and evaluation-10s.json list HP lost/s, HP regained/s, kills/s and materials/s. Calibration replays recorded actions over complete windows only. Evaluation uses all eligible starts, including deaths within the next ten seconds. Separate training and held-out intervals are five and ten seconds respectively. A match can supply several overlapping windows. This comparison cannot establish live clear probability.

## Results from continuous-10m

Training verified 10,000,000 distinct player cells. It took 216.17 seconds including data loading, distillation and saving. Summed simulated time was 57,406,992 seconds across short episodes. The 100 live status samples reported time scale 1 and 60 Hz physics throughout. The live run passed wave 9 and died on wave 11 with its own separate policy.

| Test | Pairs | Previous survival | Trained survival | Mean HP left, previous → trained | Mean materials, previous → trained |
|---|---:|---:|---:|---:|---:|
| 10 s | 3,768 | 92.94% | 99.63% | 32.19 → 50.04 | 42.00 → 36.14 |
| 20 s | 1,444 | 85.53% | 99.79% | 26.13 → 54.33 | 81.29 → 78.31 |

The 10-second survival difference was +6.69 percentage points. The match bootstrap gave an approximate 95% interval of +2.52 to +11.22 points. The 20-second follow-up used the same six runs with 361 eligible starting frames, four repetitions and seed 149139. To reproduce, add `--horizon 20 --repeats 4 --seed 149139` to the evaluation command. The sets of starting frames differ across horizons.

The largest downside was wave 8 income, down 42.6% over ten seconds and 29.8% over twenty. In wave 9 the candidate collected 3.7% and 14.0% more respectively. The results provide evidence for a survival benefit within this simulator only. Even when replaying real actions, the ten-second model simulated 3.67 HP lost/s on wave 8 versus 3.22 recorded, and 4.45 HP regained/s on wave 9 versus 5.35 recorded. A new movement pattern may also exploit simulator errors. These experiments leave the live controller unchanged.

## Offline reward swaps

A reward swap changes the coefficients used to train a copy of Bull. Every copy starts from the same verified policy and sees the same scenarios, optimizer perturbations and training budget. The fixed outer weights remain 0.50 universal and 0.40 character. For duration T, survival indicator A, time alive t, net health change H, materials M, kills K and wave rate r, the new offline return is

    U = s × A + 0.4 × t/T + h × H/50
    C = (m × M + (1 − m) × K)/(T × r)
    return = 0.50 × U + 0.40 × C

The control uses s = 1, h = 0.35 and m = 0.75. All evaluations use this control formula. Rates r are 4, 2.5 and 8 per second for waves 7, 8 and 9. The 50 HP denominator stays fixed across builds. Changing the training coefficients alone cannot inflate the comparison score.

The first experiment paired all eight combinations of s in {1, 2}, h in {0.15, 0.8}, and m in {0.45, 0.95} against the control and against the unchanged policy. Each trained copy saw 60,000 distinct starting cells over 15 generations. Reusing the cells across all nine copies gave 540,000 training episodes. The surrogate agreed with the full model's most likely action on only 38% of its validation frames. Each test ran the full model from the saved parent and the corresponding learned action head.

| Ten-second tests across 599 starting snapshots | Fixed score | Survival | Materials | Kills |
| --- | ---: | ---: | ---: | ---: |
| Previous best | 1.0730 | 99.50% | 39.93 | 38.19 |
| Control after equal training | 1.0751 | 99.00% | 40.58 | 38.87 |
| Leading swap with s = 1, h = 0.8 and m = 0.95 | 1.0840 | 99.17% | 41.13 | 39.53 |

The 471 selection snapshots came from six held-out recordings. For the leading swap, the approximate match bootstrap interval on the score difference versus the previous best was −0.01195 to +0.02349. Another two recordings supplied 128 confirmation snapshots. A further recording that ended during the sweep supplied 111 snapshots run with three new seeds. On those 333 tests the leader scored 1.08725 versus 1.08883 for the control and 1.08318 for the previous best. The previous best remained active. These are overlapping windows from a small number of games. The intervals omit simulator error and the effect of searching across several candidates.

Run these commands from the project root with a fresh output path. The inputs are the original compiled simulator in models/arena/continuous-10m, the recorded match logs and the verified baseline in models/arena/alternate-01.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
chrt -i 0 .venv/bin/python -m tools.launch.bull_reward_sweep \
  --out models/arena/reward-example --starts 60000 --generations 15 --limit 0 --seed 783013
chrt -i 0 .venv/bin/python -m tools.launch.bull_reward_check \
  models/arena/reward-example 20261228-232716-bu1g8jp5
chrt -i 0 .venv/bin/python -m tools.launch.bull_reward_repeat \
  models/arena/reward-example models/arena/reward-example-repeat swap4 20261228-232716-bu1g8jp5
```

## Previous trial with live updates

The earlier trial verified each finished game before running its sweep. The real Bull branch learned through the live PPO reward. Its numerical candidates started from that live model and used swapped reward weights. The prior best policy and the model after live updates are also scored without any further training. The controller, reward blend, shared nine percent override budget, shop and game timing stay fixed.

The pilot rotated three grids using 12,000 starting situations per configuration and 14 test snapshots per recording. It picks the best selection score among candidates with a positive lower bootstrap bound versus the previous best and at most one percentage point of survival loss. The finalist must also match or improve the previous score and stay within the survival limit on the two confirmation recordings. Each new match uses a new simulation seed. The recordings are reused, so repeated promotions still need checking against real games. A failed or timed-out sweep keeps the last verified candidate. The next game starts from the retained policy, with the regular profile checkpoint preserved separately.

The original ten-million-start trial reached wave 14 and died with 9.94 seconds left. The previous seven games reached waves 8, 7, 8, 9, 7, 11 and 9. This was one live trial. Its 54 PPO updates supplied the parent for the million-start follow-up, which became the initial incumbent in the reward sweep.

## Four training repeats

With four new training seeds, the leading swap and the control each saw the same 60,000 starts per seed. The repeat added 480,000 training episodes. Tests used 25 snapshots from each of nine recordings per seed, giving 900 matched ten-second trials. The new random draws reuse the recordings and their equipment.

| Checkpoint | Score | Survival | Materials | Kills |
| --- | ---: | ---: | ---: | ---: |
| Previous best | 1.08588 | 99.11% | 40.21 | 38.74 |
| Control after training | 1.09273 | 98.33% | 41.75 | 39.76 |
| Swap after training | 1.09105 | 98.67% | 41.26 | 39.29 |

The swap beat the equally trained control in one of four seeds. Its mean score was 0.15% lower, with an approximate 95% match bootstrap interval from −0.89% to +0.58% using the mean control score as denominator. Its survival was 0.33 percentage points higher, with 1.19% fewer materials and 1.19% fewer kills. Compared with the previous best, the swap scored 0.48% higher with 0.44 percentage points less survival. Neither comparison established a reliable score gain. Per-seed reports and paired outcomes are in models/arena/rewards-01-repeat.
