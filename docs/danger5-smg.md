# Danger 5 solo runs

## Start a game

Use the Windows Steam installation with Steam running, the local `bota_ai`
Python environment, a single player account with the chosen character, weapon
and Danger 5 unlocked, and the three trained checkpoint files listed below.
Close any other copy of Brotato
and any other controller listening on port 4242. Double-click
[`play_danger5.bat`](../play_danger5.bat) or use PowerShell.

```powershell
Set-Location C:\ml\brotato
.\play_danger5.bat -CheckOnly
.\play_danger5_demon.bat
```

Choose one launcher per game. They select Start, the character and weapon,
then Danger 5 in the Crash Zone.

| Double-click | PowerShell option for `play_danger5.bat` | Build |
| --- | --- | --- |
| [play_danger5_entrepreneur.bat](../play_danger5_entrepreneur.bat) | `-Character Entrepreneur` | Entrepreneur (企业家) with Double Barrel Shotgun (双管霰弹枪) |
| [play_danger5_demon.bat](../play_danger5_demon.bat) | `-Character Demon` | Demon (恶魔) with Ghost Axe (幽魂斧) |
| [play_danger5.bat](../play_danger5.bat) | `-Character WellRounded` (default) | Well-Rounded (全能者) with SMG (冲锋枪) |
| [play_danger5_ranger.bat](../play_danger5_ranger.bat) | `-Character Ranger` | Ranger (游侠) with two SMGs when the game offers two picks |

For the rest of the roster, use the character ID from
[the roster file](../src/brotato_ai/ui/roster.py) with the `character_`
prefix. For example, `play_danger5.bat -Character character_brawler -Borderless`
starts Brawler in a borderless window. These characters use automatic setup.
The bot chooses from the available weapon cells, including any extra picks,
and records the inventory on the Danger 5 screen.

For an in-game character pick, use [play_danger5_pick.bat](../play_danger5_pick.bat)
or `play_danger5.bat -PickCharacter`. Choose Start and any character in the table.
Leave the weapon screen to the bot. If you choose another character, use Back
to return to the grid. The launcher waits up to four minutes for setup.

Wait for wave 1 and leave the game unpaused.
The bot identifies enabled inventory buttons by item ID, independently of their
screen position or language. If the menu layout is unfamiliar or a choice is
ambiguous, finish the same selections in the game. To choose the setup
yourself, run `play_danger5.bat -ManualStart` and wait for the bridge to
connect before making those selections. Movement, crates, upgrades,
buying, locks, rerolls and all 19 transitions are controlled by the bot.
The runner stops at the first victory or defeat. It never retries a wave.
On this version of the game, confirm the defeat dialog to reach the results.

The default is a 1280 × 720 window with game audio disabled. Use
`-Fullscreen` for fullscreen or `-Borderless` for a window covering the
monitor. The latter checks the window style, dimensions and position against
the monitor before choosing Start and records them in `opening.json`.
The display option applies to this launch only. The launcher creates a
new directory under `models/danger5-<timestamp>` with a separate game profile
and a local mod directory. It copies the unlock save and adjusted settings.
It leaves the player's ongoing run behind and gives the launched process its
own `APPDATA`. Results and unlock progress belong to this separate profile.

The game executable, pack and runtime libraries use hard links to the installed
files. Keep the checkout on the same NTFS volume as the game. Never edit
linked files or include the runtime or player data when sharing results.
After the game closes you can keep the `attempt` directory on its own.

The Steam loader on this machine checks the subscribed Workshop folder
`3741034628`. The separate launch tree places only the local bot ZIP in that
numbered directory. No installation step is needed. To adapt another
installation, pass `-GameDir`, `-UserDir`, `-WorkshopId`, `-Python` or
`-Models` to the launcher. The selected Workshop ID must be recognized by
the installed Steam mod loader. The game's own `logs/modloader.log` should
list one initialized mod, Lifat-BrotatoRLBridge.

## Controller

The trained weights stay local. Use the model directory produced by a
completed [practice session](practice.md#practice) with `-Models`, for example
`play_danger5.bat -Models reports\practice-01 -CheckOnly`. The default
model folder on the evaluation machine is
`models/online-learning-20261216-222804-horde-boss-upaiozuf`.

| Situation | Existing checkpoint |
| --- | --- |
| Ordinary combat | `horde_baseline.zip` |
| Horde | `horde_final.zip` |
| Live elite or boss | `boss_final.zip` |

The launcher samples the pretrained movement policies and leaves their
weights fixed. `-Seed` controls policy sampling only. Enemies, item rolls,
elite schedules and drops are determined by the game. A repeated seed will
produce a different match.

The optional trajectory guard in the V4 arbiter estimates contact and
projectile clearance for nine initial inputs and nine possible follow-up
inputs. It estimates the motion of rotating projectiles from consecutive
observations when the game reports zero velocity. Inside a ring of delayed
pillars it checks for a short sidestep with room to stop. In a horde it
compares the density of enemies along each exit. It turns toward an elite
when there is room and yields to attack warnings.

Entrepreneur loses its remaining materials when a wave starts. Its shop
prioritizes six Double Barrel Shotguns, early harvesting, flat ranged damage,
attack speed and survivability. When it cannot afford a strong offer it can
lock it for next time and use the remaining materials in the current shop.

Demon approaches the edge of axe reach and moves across groups of enemies.
Each Ghost Axe earns damage bonuses from its own kills. The controller builds
toward six axes, then looks for compatible tier upgrades, melee damage,
attack speed, range and defense. The shop spends max HP and saves a growing
health reserve. Materials pay for rerolls and feed the character's end-of-wave
HP conversion. The reserve only limits purchases. Actual HP may be lower.

The SMG policy values six weapons early, then flat ranged damage, fire rate,
piercing, mobility, healing and defense. Ranger selects a second SMG if
the game grants another pick. If the starting inventory contains a pistol,
the bot attempts to recycle it through the native weapon dialog.
Its bounded rerolls and locks use the
game's actual buttons. It reads matching autosave data for current stats and
audit records. The regular training and manual demonstration entry points
keep their original behavior.

## Play a short series

Use a separate results folder for each series. For example, start the first
game from the project directory with
`play_danger5.bat -Borderless -Character character_brawler -ResultsDir models\series\brawler`.
Once wave 1 starts, a second terminal in the same checkout can follow the
game. Set `$profilePath` to the `profile\Brotato` folder under the isolated
run directory printed by the launcher.

```powershell
$env:PYTHONPATH = "src;."
python -m v4.d5_series --profile $profilePath --previous models/series/brawler --wait-for-result --report reports/series crazy mage chunky
```

The driver waits for the first verified result and uses the same game
window for each new character. It checks the display before starting a
new game. A file named `stop-after-match` in the series directory pauses
the series after the current game. The driver exits and leaves the game
on the results screen. To continue in that window, remove the pause file,
use the last verified game as `--previous`, and list the remaining
characters. The series index and CSV stay in the report directory.

## Read the result

The [development results](danger5-results.md) summarize the tested builds.
Each new launch writes its own
results. Open `attempt/report.html` for the offline match sheet and expandable shop
decisions. `-ResultsDir` chooses an unused folder for results. The console
prints the isolated run folder. The full profile can remain private.

- `verified.json` records the result and the number of shops checked.
- `progress.csv` lists entering gear, health, hits and combat outputs by wave.
- `opening.json` lists the automated setup choices and the wave 1 state.
  `terminal.json`, `native.log`, `builds.json`, `commands.json` and
  `waves.jsonl` record the result and intervening decisions.
- `settings.json` includes difficulty options, policy seed and code and weight
  hashes. `shop.jsonl` contains the offered choices and the button selected.
- `samples.jsonl.gz` records every twelfth decision. `hits.jsonl.gz` keeps
  recent frames when observed HP falls. A dodged or blocked attack does not
  reduce HP. Counts and times describe sampled observations, so the game's
  final tally may differ by the last few frames. HP at the finish comes
  from the last combat observation before end-of-run rewards are collected.

To check an existing result again from the repository root, run
`python -m v4.verify_danger5 <results-directory>` in the project environment.
The verifier cross-checks the native log, equipped weapons, items, starting
materials, menu actions, combat sample counts, normal enemy scaling, solo
mode and zero retries. A victory requires all 20 waves and
an explicit winning state from the game. Entering wave 20 is insufficient.
The verification command can also validate a loss. Check the `victory`
field to distinguish the two.
