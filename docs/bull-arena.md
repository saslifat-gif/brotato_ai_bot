# Bull numerical movement arena

Run from the project root with completed local runs in chronological order and a fresh output directory.

```bash
PYTHONPATH=src nice -n 10 .venv/bin/python -m tools.launch.bull_arena \
  models/live-linux/20261228-{215246,215927,220606,221041,221522,222155,222736,223324}-* \
  --variants 1000 --out models/arena/repeat
```

The final two matches are reserved for evaluation. The latest training checkpoint supplies the frozen feature extractor and initial action head. Each pre-damage observation gets nine expected returns averaged over paired velocity and lag perturbations. Only the action head is fitted, with a KL penalty against its initial distribution. The saved candidate is offline only.

Each path holds one command for six 1/24 s ticks. Actors move linearly at 90–110% speed and input delay ranges from 0 to 1/30 s. Only the first contact counts. The estimated blast radius is 200 units. Reward is −0.50 per contact plus 0.40 times health fraction times min(kills/2, 2). This proxy omits immunity, dodges, future spawns, pickups and later damage. Recorded frames have partial history and lack live path features. Near-hit sampling biases the data toward danger.

In metrics.json, base and candidate arrays give expected reward, contact probability and estimated kills per path. Greedy arrays use the highest probability action. Snapshot standard error ignores within-match correlation. Compare on more matches before deployment.

train_x divides aggregate simulated seconds by elapsed time from model loading through saving. It excludes interpreter startup and evaluation. It measures parallel short paths, with one policy input per snapshot. It cannot measure full-game learning speed.

## Randomized population experiment

```bash
PYTHONPATH=src nice -n 10 .venv/bin/python -m tools.launch.bull_population --out models/arena/population-repeat
```

This reads the thousand experiment's run list and candidate. Both branches apply the same ridge regression update to that candidate's action head. The control uses the original training rows. The population branch resamples player position, velocity signs and health, rotates packs and individual threats, rescales distances and reflects out-of-bounds actors. It checks distinctness using player position and nearest enemy and projectile offsets. These synthetic encounters share recorded builds and actor groups. The seed and generator replace storing millions of rows.

Each training situation supplies one paired draw across nine actions. The regression projects centered rewards divided by 0.08 onto 37 existing observation columns with a 0.0001 ridge penalty. Training means give nearest threat distance, health fraction and actor count. Evaluation arrays follow the order reward, contact probability and kills. The reference for deltas is the previous candidate. All policies share the same evaluation draws within each experiment. The two historical matches use seed 419. The separate fresh.json check uses seed 420 and the next completed match, 20261228-223756-gnew9vjk.
