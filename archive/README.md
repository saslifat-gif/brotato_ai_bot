# Archive

Start with the [current guide](../README.md) for training or evaluation.

- [Previous experiments and measurements](docs/) contains the rate studies, human policy evaluations, and older run notes.
- [One-off Windows launchers](launch/) contains presets for a particular collector, annealing schedule, and late-wave checkpoint. They assume the old model layout and an active Python environment.
- [Original December 16 scripts](https://github.com/saslifat-gif/brotato_ai_bot/tree/5ef586a697de0ad22cd449e034e7f093aa48d96d/reports) preserves every version of the SMG, Mantis, boss, horde, and single-attempt experiments. Shared code now lives in [v4/practice](../v4/practice/).

## Recover the experiment source

From a clone with the original commit, export a separate copy without changing your checkout.

```sh
git archive --format=zip --output=experiments-1216.zip 5ef586a697de0ad22cd449e034e7f093aa48d96d reports/
```

The original scripts depend on machine-specific directories, scheduled tasks and game saves. The archive contains code only. Existing Windows tasks may still call those scripts. Keep their original checkout on the previous revision until the tasks have been migrated. Switching that checkout directly to the new branch removes the previously tracked scripts from its working tree.
