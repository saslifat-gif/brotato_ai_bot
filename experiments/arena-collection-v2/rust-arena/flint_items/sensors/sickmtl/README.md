# Sick + SMG, large multi-task pilot

Isolated offline D5 W1–20. No changes to the Champion, Match 049 or existing
arenas. Uses the existing rush DLL for all lanes, identical merge rules, legal
offer masks and safeguards on both sides. No planner or fallback. This is not
a drop-in checkpoint for the old live adapter. The comparison parent is the
Match 049 checkpoint in the *offline* merge-capable shopping environment;
the real match itself had only automatic promotions.

network.py: 2,417,478 unique parameters. The 1,037,760-parameter residual MLP
is the same object for frame context and offer tokens. Charge the backbone
once to movement (1,435,652 including movement adapters/heads); shop-specific
adapters, two masked Transformer layers and heads use 981,826. Shared gradients
are measured independently for each loss. The model has no dependency on
teacher weights in its forward passes. The six tasks are:

- nine movement costs centered across actions, initially distilled;
- incoming enemy damage event probability excluding passive HP drain;
- kills and collected material units, each clipped at ten for regression;
- masked legal shop ranking from prior choice labels;
- next-wave survival from the menu, an auxiliary value target only.

The three short-term event tasks train the sampled action only; labels cover
24 active ticks or terminal death. Never feed future events into observations.
Predictions are observational, not counterfactual outcomes. Small bounded
adjustments use predicted risk, kills and collection before reactive steering.
Shopping still uses the weapon-first guide and inventory rules. Predicted
survival is not an action override. The pilot is not a controlled ablation of
backbone size alone.

collect.py: frozen source trajectories, 96 fit and 16 held-out, no updates.
The inherited collector prints an old 10M denominator; this is *not* the
budget for this experiment. Its authoritative counts are in
runs/sick-mtl-teacher-93610001/complete.json. The audit excludes these,
preflight, graph padding, validation and paired comparisons from active
student steps. pilot.py --pilot: six distillation epochs, 64 on-policy starts
then two update epochs at a lower learning rate, one saved checkpoint.
The diagnostic comparison is random initialization vs final on held-out
teacher trajectories, not a campaign estimate. Frozen student vs frozen
parent: 64 matched fresh development starts. No selection on those results.

Training: runs/sick-mtl-93610001 (fit 93610001, diagnostic 93710001, student
93810001, smoke 94210001). The original paired stage stopped before results:
the worker DLL uses process-static counters. Its assertion compared an absolute
count including prior training with a single rollout. Do not use the first
paired seeds (93910001) or waiting validation protocol (94010001, 94110001).

Use compare_mtl.py results under runs/sick-mtl-paired-94310001 instead. This
is evaluation-only against the same frozen checkpoint. Counts are deltas per
arm. eval_mtl.py uses runs/sick-mtl-eval-94410001, 256 fixed validation starts
at 94410001 then a locked test on 1,000 fresh starts at 94510001.
observer_mtl.py is local/offline. Use fresh directories for any future run.
