# Bull shop arena

This offline simulator pairs a frozen Bull combat controller with either the original purchasing rules or a 256,025-parameter shop Transformer. It runs separately from the live client. The menu offers come from a pool of item, upgrade and crate screens sampled near the current wave. Raw live logs and checkpoints stay outside Git.

## Verify the arena without weights

Run these commands in `tools/boss_lab/bull_shop`. Use Python 3.11 with NumPy and PyTorch 2.5 or later. The native tests use a C compiler on macOS or Linux and Zig on Windows.

```sh
python build.py --test
python -m unittest test_shop test_policy
```

The explosion test checks piercing levels 0 through 4. A blast hits each in-range enemy once. The corrected loop temporarily disables projectile piercing while it applies area damage, then restores the original stat. This prevents a second kill from invalidating the reverse enemy traversal. Seed 6722036 exposed the issue on wave 19.

The Python tests exercise prices, damage, cash balances, lock limits and deterministic decisions. Without the trained checkpoint the policy test uses a seeded network to check the mechanics.

## Run the paired campaigns

Use the extracted **Bull-Shop-Trained** package as the checkpoint source. The importer checks each file against [weights.json](weights.json) and refuses to overwrite different weights. With a separately trained shop, pass `--combat-only` to import only the four combat files.

```sh
python build.py
python import_weights.py /path/to/Bull-Shop-Trained/arena-bull-shop
python run.py --seed 6722000 --count 128 --shop-danger 5
python play_shop.py --seed 6722000 --count 128
python report.py
```

Open `Compare.html` locally to compare purchases, rerolls, upgrades, locks and balances. The report uses the two batches above. For shorter checks, run either policy with a fresh seed and a count from 1 to 128. Each run writes a new directory under `runs/` and protects existing results. Shop difficulty changes purchasing behavior only. The learned shop uses Danger 5.

## Train a new shop policy

The generator needs the included offer pool and the rules in this repository. Shop training works without combat checkpoints. Use a separate copy if you want to keep an existing `bull_shop.pt`, since training writes that file.

```sh
python collect.py 830000 256
python collect.py 840000 256
python learn.py 24
```

The Transformer learns to imitate the rules on 448 synthetic trajectories. Another 32 trajectories select the checkpoint and 32 measure agreement. The model sees the wallet, stats, visible offers and menu history. The arena masks disabled buttons, limits locks and applies loop guards. The run manifest records how often those guards changed the choice.

## Reference results

The [paired evaluation](benchmark/results.json) used 128 shared seeds after the piercing correction. The rules cleared 127 campaigns and defeated both final bosses in zero. The learned shop cleared 126 and defeated both bosses in three. A timer clear counts as a win.

The [training record](benchmark/learning.json) shows 4,344 matches in 4,774 held-out simulated decisions. On [95 separately recorded menu decisions](benchmark/agreement.json), the model agreed 71 times. These are single-decision checks. The offer pool is limited, and some triggered item effects are approximations. Neither measure establishes a live win rate.
