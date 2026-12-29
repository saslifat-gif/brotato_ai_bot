# Dots arena · Boss trajectories

Download [BossPaths.html](BossPaths.html) and open it in a current browser with gzip DecompressionStream support. Boss dash opens at 16.67 seconds of seed 6039. Previous ring shows the archived Monk and Gargoyle encounter at 41.83 seconds. Use Paths on/off or step with left and right. The standalone video pauses briefly during each wind-up.

This offline experiment uses the frozen 1.54M contact predictor with a 1M shop policy. The Streamer condition adds stance and purchasing rules. The original condition uses the same checkpoints without these rules. The generated shop, wave schedules, combat and boss phases are approximations. These are simulated timer clears. No paired campaign killed both final bosses.

The updated campaign uses Predator and Invoker with 30,712 HP each. Monk and Gargoyle take their positions in the earlier elite pool. The archived matchup put Monk and Gargoyle in the finale with 12,000 HP each. The results across these two schedules cannot isolate the effect of the renderer. The renderer does not control actions.

The red dash uses the recorded Predator aim, phase, current slow and arena bounds. The model's rollout features use current velocity and do not receive this locked aim vector. Dashed headings project current motion. The orange arrows extrapolate moving warning centers to activation. The clock arcs are scaled to the Invoker delay. Trails and arrows are replay annotations. The attack guides describe behaviors, not the visual appearance of these annotations.

- https://brotato.wiki.spellsandguns.com/Enemies#Bosses_(Wave_20)
- https://teemo.dev/game-design/brotato/wiki/bosses/predator/
- https://teemo.dev/game-design/brotato/wiki/bosses/invoker/

## Campaign results

The [paired results](summary.csv) cover seeds 6000–6127 and 8000–8127. Each side plays through all waves until death or a wave 20 clear. The archived CSVs retain only the replay seed for the earlier matchup.

| Controller | Reached wave 20 | Survived wave 20 | Killed both |
| --- | ---: | ---: | ---: |
| Original | 48 | 47 of 256 | 0 |
| Streamer rules | 117 | 113 of 256 | 0 |

[Watch the slow-motion clip](BossPaths.mp4) to see the updated and archived encounters.

## Reproduce

Use a C compiler, Python 3 with NumPy and PyTorch, and run from this directory. The CSVs are already present. The campaign test can be skipped to reproduce the viewer from those results. Compilers and CPU math can change floating point behavior.

    cd tools/boss_lab/boss_paths
    python3 build.py
    python3 -u evaluate.py original combined
    python3 audit.py
    python3 replay.py
    python3 pack.py

Edit `viewer.html` to change the replay template. The build uses the repository's native sources, [existing dodge checkpoint](../large.pt) and the included synthetic shop checkpoint. To check the standalone viewer with Node.js, install Playwright and its Chromium browser, then run `node verify.cjs`. Set `CHROME_PATH` to use an existing Chrome executable. The optional `node movie.cjs` exporter also requires ffmpeg.
