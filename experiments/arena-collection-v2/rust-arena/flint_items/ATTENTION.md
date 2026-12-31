# Ghost Flint forecast replacement (offline)

Use `attention.load_policy(True)` from this directory for the Transformer candidate.
The old batched cost interface calls the predictor through a field named
`jepa`; in this candidate that field is an ActionForecast, not a JEPA model.
The old controller and saved checkpoints are not patched. The candidate's
forecast path has no dependency on JEPA weights or a learned target encoder.

The separate pretrained temporal Transformer takes nine action tokens and
five history frames. Its logits, the nearby-sector features and current
per-action forecasts query 4,096 fixed key/value examples from the training
partition of the earlier Ghost Flint simulator data. This is retrieval,
not a new optimizer run. The examples were drawn independently of the
outcome. Their targets describe a constant action, not a closed-loop policy.
The checkpoint stores the encoder and fixed memory. The 24-channel output
contains log odds of damage in one second and auxiliary trajectory summaries.
These are **not** the original latent coordinates. The unchanged refiner
therefore needs independent campaign testing even if raw predictions improve.

Evidence under `runs/flint-attention-86610001`:
- `manifest.json`: support provenance, exact selections, checkpoint pins.
- `simulated.json`: raw head scores on 32 other archived campaigns.
- `replay.json`: sparse Match 046 rescoring. Incomplete history, correlated
  windows and changing actions; not a prospective live test.
- `campaigns.json`, `paired.json`: frozen, expanded melee arena with
  the same Blue10 shopping, collector, and wave-9 routing in both arms.

Scripts: attention.py builds the package, attention_replay.py checks the
recording, attention_pair.py runs the paired offline comparison. They refuse
to overwrite their primary evidence. Use a new output path and new campaign
seed range for another experiment. Do not move the checkpoint into a JEPA
loader or treat the archived replay as authorization for another game.
