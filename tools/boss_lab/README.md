# Boss dodging experiment

[Transformer + MPC experiment](transformer_mpc/mpc/README.md) · [Interactive dots replay](transformer_mpc/mpc/MPC.html) · [Comparison video](transformer_mpc/mpc/MPC.mp4)

After running the reproduction commands below, open BossLab.html to compare the original dot demo or the smaller predictor with the large one. Play from the highlighted section, press Replay for the whole wave, or use Space and arrow keys. The sample replays use the original seeds 181 and 183. The results panel uses separate evaluation seeds. A player can survive a timed wave without killing the boss.

## Implementation

The simulator is based on saslifat-gif/brotato_ai_bot 282cb0a and the local close-range bullet patch. The two included checkpoints contain only synthetic experiment weights. The original demo movement sampler uses a hand-set 9 by 35 matrix. It includes the nearest warning's relative position but lacks per-move features for all active warning zones. No production checkpoint is loaded or changed.

The two new models add a soft penalty to the same nine action logits. Each input is a vector of 216 values. For each of nine moves and six future intervals, env.c computes attack, projectile and body proximity and wall pressure from current observations. The calculation uses the current warning geometry and timing, straight-line motion, lag and walls. It has no access to future random draws or recorded actions. The model does not forbid actions. Each action logit is reduced by 12 times its predicted risk, then the original sampler runs. No in-game reward was changed.

Both models have three ReLU hidden layers and nine outputs. Widths are 64, 64, 32 for small and 1024, 1024, 256 for large. The counts 20,425 and 1,536,521 exclude the shared 315 demo weights. The saved PyTorch state dictionaries are for these additional predictors only. They are not full PPO policies.

## Training and checks

Training used 40 independent starts per wave, seeds 2000 through 2039. The simulator sampled a state every third tick after the first 36 ticks, yielding 38,846 states. Nine copies of each state ran a held command for up to six ticks. First contact scores 1 on the next tick, decreasing to 0.5 at tick six. No contact scores 0. These targets include contact even when immunity or dodge prevents damage. Both models used 12 epochs with the same minibatch order and optimizer schedule. Each size was trained once.

On the original example replays, branching six ticks before each of the 16 damage events found a move that avoided contact over the next 12 ticks in all 16 cases. One tick before impact, only three of those cases had such a move. Training and evaluation do not feed these diagnostic branches into the policy.

Each policy was tested on wave 18 and wave 20 with seeds 4000 through 4255. Evaluation used frozen weights with no branch labels. All runs start with the same 90 HP build per wave. Initial seed and starting build are matched. Subsequent encounters can diverge with the actions. HP loss sums damage throughout the wave before healing. A death shortens exposure.

| Wave | Controller | Survived out of 256 | Mean HP lost | Mean damaging hits |
| --- | --- | ---: | ---: | ---: |
| 18 | Original | 29 | 146.56 | 12.07 |
| 18 | Small | 248 | 88.18 | 7.08 |
| 18 | Large | 256 | 37.61 | 3.00 |
| 20 | Original | 183 | 117.59 | 6.93 |
| 20 | Small | 252 | 53.17 | 3.13 |
| 20 | Large | 254 | 33.03 | 1.94 |

These are isolated synthetic waves with fixed builds and boss setups. The results do not measure a full run, performance on other characters, or live-game survival. The original comparison combines new forecast features and learned weights. Compare the small and large rows to assess capacity under the same inputs.

## Reproduction

Tested on macOS with a C compiler, Python 3.11, PyTorch 2.13 and NumPy 2.4.6. The simulator wrapper uses one batch per process. Run these commands from the repository root.

```sh
cd tools/boss_lab
python3 build.py
python3 train.py eval
python3 make_viewer.py
```

To train from scratch, run python3 run.py after building, then python3 train.py without the eval argument. That replaces the local experiment weights and evaluation. Different numerical libraries can change stochastic trajectories.
