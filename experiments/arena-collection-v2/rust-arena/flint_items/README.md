# Ghost Flint: item and pickup experiment

Separate offline roster fork for Loud, Danger 5, base-game equipment. The live
operator, the original combat library, the 100M sweep, and the game save are
not modified. Do not load this DLL into another process's arena: its pool and
lane layouts differ. All combat, steering and routing use the same DLL in the
item worker. The roster source remains a dependency.

## Source and coverage

- extract.py reads item, level-up, consumable and Crash Zone drop numbers from
  plain game resources in the marathon installation and unlock flags from the
  isolated marathon profile. catalog.json is a snapshot (not live save data).
  Do not republish. The extractor refuses to overwrite an existing snapshot.
- 192 base item definitions; this experiment supports 160 to varying degrees
  and offers the 135 supported and unlocked ones. 32 base items are excluded
  rather than giving unsupported effects for free. No expansion pets, New Dawn
  or DLC. manifest.json lists disabled items. Of the eight previously missing
  guide items, Community Support, Giant Belt, Anvil and Hunting Trophy were
  profile-locked at import. Their mechanics are available for isolated tests,
  not in these training or evaluation offers.
- Market keeps the recorded item/weapon slots, rarity samples, rerolls and
  prices formula. It replaces nonweapon draws with eligible same-tier choices
  without repeating a card ID on the page. All 16 unlocked upgrade families
  have four tiers. Max copies and crate eligibility are enforced. The old SMG
  slot to Flint mapping remains. Shop frequencies, luck, tags, melee contact,
  knockback, armor, capped stats and special timing are approximations.
- Materials, XP and banked drops are distinct from consumables. Per-species
  rates feed a simplified two-stage luck roll. The old automatic crate credit
  is replaced by collectible fruit, boxes and legendary boxes. Only collected
  boxes open menus, with a tier-4 card for the legendary box. Uncollected
  consumables do not turn into banked materials. Fruit trees and garden
  structures are not simulated. New item counters and upgrade IDs are in
  each rollout. Some stats (e.g. projectile or fog bonuses) have no effect
  for this melee controller. This is not full game parity.

## Job

Use bota_ai python -B with compile.py (Zig), then checks.py, then
train_items.py. checks.py runs synthetic mechanics tests including locked
items and a short market/combat smoke test; none of those seeds enter
training. Use new seed ranges, output paths and a new terminal log for
another job. Keep the output in runs/flint-items10-85810001/ intact.

The candidate starts from runs/flint-jepa-85110001/candidate with the prior
winning W9 route. The 10M job updates all four networks with outcome-weighted
distillation on real active simulation ticks, sampling every eighth decision.
It finishes the last complete batch rather than ending in the middle of a
campaign. Seeds start at 85810001. The final original vs trained comparison
uses 85910001–85910064 on the same new market, not the previous shop. Only
weights differ. Test steps are excluded. Logs show gameplay batch scores,
not a final win-rate estimate. Use evaluation.json for paired results.
