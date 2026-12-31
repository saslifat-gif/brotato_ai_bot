# Brotato AI

A structured game bridge supplies observations to one movement controller.
Use the same runtime to record demonstrations, train policies, or evaluate a run.

| Task | Start here |
| --- | --- |
| Evaluate decisions and measure outcomes | [Lifat’s mathematical method](docs/mathematical-method.md) |
| Explore the Rust arena, collection counterfactuals and shared Transformer | [Arena Collection V2 (offline source)](experiments/arena-collection-v2/README.md) |
| Train from scratch on the Debian Steam display | [Linux live training and OBS](docs/live-linux.md) |
| Play a full solo run from the title screen | [Danger 5 launchers](#play-one-danger-5-run-on-windows) |
| Watch wave 20 dash paths and attack warnings | [Boss trajectories and campaign results](tools/boss_lab/boss_paths/README.md) |
| Compare boss dodging in the offline dot viewer | [Boss dodging experiment](tools/boss_lab/README.md) |
| Train boss and horde policies | [Danger 5 practice](docs/practice.md#practice) |
| Test a build with no retries | [Single attempt](docs/practice.md#score-a-single-attempt) |
| Record a human run | [Manual demonstrations](#manual-demonstrations) |
| Understand the code | [Architecture](docs/ARCHITECTURE.md) |
| Find previous experiments or migrate old tasks | [Archive](archive/README.md) |

## Play one Danger 5 run on Windows

With Steam running and the local checkpoints installed, double-click a launcher.

| Launcher | Character and starting weapon |
| --- | --- |
| [play_danger5_entrepreneur.bat](play_danger5_entrepreneur.bat) | Entrepreneur (企业家) with Double Barrel Shotgun (双管霰弹枪) |
| [play_danger5_demon.bat](play_danger5_demon.bat) | Demon (恶魔) with Ghost Axe (幽魂斧) |
| [play_danger5.bat](play_danger5.bat) | Well-Rounded (全能者) with SMG (冲锋枪) |
| [play_danger5_ranger.bat](play_danger5_ranger.bat) | Ranger (游侠) with SMG (冲锋枪) |
| [play_danger5_pick.bat](play_danger5_pick.bat) | Choose Start and one of the characters above. The bot selects its weapon and difficulty. |

Each launcher starts one solo Danger 5 game in the Crash Zone. The bot handles
movement and shopping from the title screen onward. It uses a separate game
profile and writes a verified result, wave table and offline HTML report.
Use `-ManualStart` to make the opening selections yourself.
See [the Danger 5 runner](docs/danger5-smg.md) or [the recorded results](docs/danger5-results.md).

## Setup

Windows 10/11 and Python 3.11 are supported. Install the requirements in the
`bota_ai` environment, then install the bridge and restart Brotato with
`--enable-mods`:

```powershell
conda activate bota_ai
Set-Location C:\ml\brotato
python -m pip install -e ".[dev]"
brotato-ai --help
$env:PYTHONPATH = "src"
python -m v4.install_mod --game-dir "C:\Program Files (x86)\Steam\steamapps\common\Brotato"
```

The default policy is `HANDCRAFTED`. It is the existing production control
path. `SHADOW_HUMAN` only logs learned proposals; `HYBRID_HUMAN` remains off
unless it is explicitly approved after evaluation.

## Manual demonstrations

The recorder is observation-only: it never sends movement or menu actions.
Play manually and press F9 to bookmark a meaningful state. All inputs, state,
features, action transitions, builds, rewards, timestamps, and outcomes are
recorded automatically.

```powershell
$env:BROTATO_V4_POLICY_MODE = "HANDCRAFTED"
$env:BROTATO_V4_AUTOMATE_MENUS = "0"
python -m v4.record_human_demo `
  --output models\version_3\human_demos\manual_run01.sqlite `
  --run-label manual_run01 `
  --require-capture
```

Use `--continue-after-terminal` when recording repeated runs in one file.
Do not intentionally create deaths; mark naturally difficult states before
making the recovery action.

## Autonomous evaluation

Run the frozen baseline with the model and keep the learned human policy in
shadow mode when comparing it:

```powershell
$env:BROTATO_V4_POLICY_MODE = "SHADOW_HUMAN"
$env:BROTATO_V4_HUMAN_MODEL = "models\version_3\human_demos\human_event_bc.pt"
$env:BROTATO_V4_AUTOMATE_MENUS = "1"
python -m v4.run_frozen `
  --model models\version_3\human_base_ppo_recovery.zip `
  --policy model --episodes 3 `
  --results reports\shadow.json
```

## Common commands

```powershell
python -m v4.validate_human_demo <dataset.sqlite> --require-capture
python -m v4.report_human_demo_quality <run1.sqlite> <run2.sqlite> <run3.sqlite>
python -m v4.train_event_human_bc --dataset <dataset.sqlite> --report <report.json> --checkpoint <model.pt>
python -m v4.dagger_corrective --help
pytest
```

## Layout

```text
src/brotato_ai/     shared domain, bridge, control, data, policy, and evaluation code
v4/                 runtime, bridge mod, recording and evaluation commands
v4/practice/        shared Danger 5 training, shop strategy and single-attempt evaluation
tests/              unit, replay, and integration tests
docs/               architecture, operations, and dataset/evaluation notes
models/             local checkpoints and recordings (ignored by Git)
reports/            local sessions, output and snapshots (ignored by Git)
archive/            historical results, launch presets and experiment source index
```

The existing `models/version_3` folder name is retained only to avoid moving
user checkpoints; it is not a second code generation.

## License

MIT — see [`LICENSE`](LICENSE).
