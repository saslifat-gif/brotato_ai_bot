# Sick Slingshot specialization (offline only)

Uses the exact existing sickdex DLL and sickmtl network. The SMG-trained
checkpoint 98cf710822f872dc0aa9b346a8b813c011dcc9834a5c5565e1808d1f224ee3d7
is the starting point. No gameplay launch, save changes, MPC, fallback or
W&B uploads. Same assumptions about bounces, healing turrets and shop offers
as sickdex; Whetstone locked. All experiments have aggressive raid disabled.

- sling.py: development 32 matched starts per arm under sling-dev-94810001.
  Early attack speed and lifesteal, stronger speed/armor priorities and less
  economic spending. The early guard uses existing packed sensor observations.
- improve.py: combine the new shop rule with the earlier guard on W2-7,
  original movement W1, W8-10, original W11+ guard. Slingshot actions and
  pickups are real simulator events, not copied SMG labels. Supervision is
  from the chosen action over the next second (or death). Training targets
  adjust that action's raw cost by near-term results relative to forecasts.
  Observed credit is not proof of an action's causal effect.
- 128 on-policy campaigns (sling-mtl-94910001), one checkpoint after three
  epochs. The six heads are jointly optimized; movement + input + shared
  count once to the movement allowance, shop-specific layers to shopping.
  Check W6/W9 survival and full clears across *all* starts. Wave build stats
  are only for entrants; damage includes drain except enemy_damage.
- sling-paired-95010001: 64 fresh starts per arm. prior = earlier cautious
  guide and original weights. revised = new shopping and steering on original
  weights. specialist = revised controls with Slingshot-specific weights.
  Each comparison checks the policy counter delta, not the DLL lifetime count.
- holdout.py: fixed validation 95110001-95110256, locked independent test
  95210001-95211000, directory sling-validation-95110001. plots.py observes
  only local results. Preflight seeds 95310001 and 95310101 (12 each) excluded.
