# Live training on this Debian laptop

This local addition to commit `f927647` trains one movement policy in live
single-player Brotato. The policy starts with random parameters. The existing
V4 trajectory guard, hazard avoidance, shopping logic and automated loadout
are active throughout. An intervention can change the move the policy
requested. A win or a loss measures the combined controller.

## iPhone or desktop terminal

Connect over SSH as the laptop user. Run the commands separately.

| Command | Effect |
| --- | --- |
| `~/brotato-ai status` | Show match, wave, HP, updates, verified model and live 直播姬 memory headroom |
| `~/brotato-ai train` | Resume the last verified policy for one new game |
| `~/brotato-ai train --games 3` | Train for up to three fresh matches in sequence |
| `~/brotato-ai fresh` | Start a new random policy in a new folder |
| `~/brotato-ai report` | Show how often the controller changed the policy's moves |
| `~/brotato-ai combat` | Show damage by attacker and target, player kills, drops, pickup payments and income by movement and risk |
| `~/brotato-ai combat --session 20261229-112902-jf0uxuws --wave 15` | Review one wave from a recorded game. Both filters are optional |
| `~/brotato-ai logs` | Read the latest user service logs |
| `~/brotato-ai stop` | Request a stop at a decision boundary and save completed updates |
| `~/brotato-ai center` | Open Bilibili Live Center in a private Chromium session on display 41 |
| `~/brotato-ai obs` | Open the separate OBS profile on the Steam virtual display |
| `~/brotato-ai obs-preview` | Preview the marathon, Chinese coach bubbles and game audio in native OBS on display 43 |
| `~/brotato-ai obs-relay` | Send the same scene from OBS to a local 直播姬 media input |
| `~/brotato-ai hime-minimize` | Minimize just the 直播姬 window to keep memory use down |
| `~/brotato-ai hime-show` | Restore 直播姬 briefly to check the room or complete verification |
| `~/brotato-ai check` | Test the model offline while the trainer is idle |

The helper starts a temporary user service. You can disconnect SSH once it
starts. Keep the laptop on and the user session active. The trainer requires
Steam signed in, native Linux Brotato with a version 3.2 profile, the installed
Workshop slot 3741034628 and, for the default training commands, Well-Rounded,
SMG and Danger 5 unlocked.
Steam uses the laptop's existing private display helper on X11 display 41.
On this laptop, the display, game and OBS use the RTX 4070 Laptop GPU
through Mesa Nouveau (OpenGL renderer `NV196`, PCI `01:00.0`). The display
and apps must use the same GPU. Restart the display with the game and OBS
closed if you change its render device. The OBS profile uses CPU x264
encoding because the installed driver lacks NVENC.
If Steam requests login, complete it through your private Steam viewer.

Each game starts in a temporary copy of the installed game with a separate
XDG data folder. The trainer copies settings and unlocks, excludes the
ongoing run and stages just the repo's bot mod. Your main game can stay
at its menu. Keep other bot controllers closed. The bridge listens locally
on 127.0.0.1 port 4242. No screen recognition or GPT subscription is required.

## Fresh-profile marathon

The separate marathon starts with `~/brotato-ai fresh --new-profile --audio`.
It copies only settings from the installed profile. Each later match takes
both the game save and the policy from its completed parent. The generic
`train` command resumes the policy alone and uses installed unlocks.

From this checkout, check the last completed marathon match with
`PYTHONPATH=src .venv/bin/python -m tools.launch.fresh_round "$(cat models/live-linux/verified)"`.
The check follows the trained weights back to the fresh start, verifies
the wave history, result, retries and enemy scaling, and updates
`models/live-linux/fresh-progress.md`. The newest in-progress match can
already have additional unlocks. A win on another profile earns no credit.

For a new match, the same command accepts `--character character_ranger`,
`--danger 3`, an optional shop goal such as `--objective range` and
`--live-start` with the current broadcast's Hong Kong start date and time.
The trainer checks availability in the game's own save. It runs at normal
speed and records time scale, physics frequency and health drops. Each
invocation plays one match and reconnects the game-only feed if the
dedicated OBS preview or LiveHime app is open. Use `--local-preview` in
place of `--live-start` while offline. It leaves broadcast controls alone.
The marathon's isolated settings enable visual effects, sound effects
and the game's streamer music selection. The legacy playlist stays off.
The game log includes audio levels for verification.

### Comparing tactics and shop decisions

For the runs using [the character guides](https://brotato-builds.com/characters),
run `PYTHONPATH=src .venv/bin/python -m tools.launch.guide_review > models/live-linux/guide-results.md`.
The opening, last shop and individual movement choices come from each game.
After the first two guided attempts, the launcher also saves the build source,
weapon families, priority stats and item lists in the run's `config.json`.
The guide weights apply to Danger 5 on the earned profile when no separate
unlock objective is active. The featured route through wave 20 is used
when the site does not list a Danger 5 build. Every game still uses the
native shop, normal difficulty scaling and the 20-wave endpoint.

The movement controller evaluates the weapons equipped in the current
wave. For example, Soldier stops to fire, then moves when the revolvers
are reloading. The Streamer first seeks turret coverage and keeps up to
834 materials to reach the 25-per-second income ceiling at 3%. With all six
slots filled, the shop can draw on this reserve for a turret during the buildup
or to survive an estimated three contacts before a horde or elite. The
[interest test](mathematical-method.md#stationary-income) limits the loss.
The last shop releases that reserve. Beast Master selects a damage pet
from the native starting grid and keeps the weapon inventory empty.
Fruit and pet movement require the relevant
items or a healing benefit. A support pet must also be visible. All of
these choices give way to immediate threats. The common evasive turn
remains available to each character.

To review completed Danger 5 matches, run
`PYTHONPATH=src .venv/bin/python -m tools.launch.tactic_review > models/live-linux/strategy-waves.csv`.
This reads the verified chain, including continued sections of a match.
One row represents one wave. A blank means that the measurement was
unavailable. Use the session ID to find the original records.

- `combat_kills` and `pre_timer_gain` come from the last observation with
  up to one second left. The first value is the game's enemy counter,
  which can increase even before time expires with no damage or drops
  observed. Wave 8 in Bull run `20261228-095947-iss93afj` showed 76,
  zero wallet gain and no sampled material drops. The game also clears
  survivors after the timer. Use wallet gains, weapon damage and actual
  encounters when evaluating a build.
- `gain_through_first_menu` subtracts the starting wallet from the first
  post-wave reading. It includes end rewards such as harvesting. A death
  before shopping usually leaves that field blank. Compare these figures
  alongside deaths, elite finishes and verified wave 20 wins.
- `bag_after_wave` and `total_bonus_gold` copy the native `bonus_gold`
  and `total_bonus_gold` counters at the first matching shop save. The
  [materials bag](https://brotato.wiki.spellsandguns.com/Materials)
  can pay out on later pickups. Wallet changes can include these bonuses
  and other income, so wallet gain divided by gain plus bag is only a
  rough comparison. Visible pickups are capped at 32 in the bridge.
  Older runs and waves without a shop leave the fields blank.
- `encounters.jsonl` reads the first matching shop autosave, including
  each weapon's last-wave damage. An elite finish requires a change in
  the native defeat count over the scheduled encounter. A missing actor
  in the one-second combat samples alone is inconclusive.
- `weapon_knockback` in that log comes from each weapon's saved stats.
  It cannot tell us the distance an enemy actually travelled.
  `character_counter` records the character's numeric entry in
  `tracked_item_effects`. Its units depend on the character.
  `character_delta` requires a reading in both consecutive shops.
  `item_counters` stores numeric values for held items. The CSV also
  includes the raw `lootworm_counter` for runs with that pet.
- `ready_samples` counts samples with a target and a weapon ready now or
  within 150 ms. `ready_in_reach` counts the subset in range of at least
  one such weapon. This measures position, without inferring actual hits,
  knockback, or whether the player was able to stop and fire.
- `tactics` counts decisions with a recorded reason such as `pierce` or
  `heal_hit`. Several consecutive inputs can describe one maneuver.
  `hp_drops` counts decreases between observations. Simultaneous damage
  and healing can hide part of a hit. Recent overlaps in `damage.jsonl`
  help locate the threat, but dodge and invulnerability can block contact.
- `pre_timer_hp_regained` sums positive changes in HP between combat
  observations in the same wave, discounting simultaneous maximum HP
  gains. It misses healing cancelled by damage between observations.
  `samples_at_full_hp` and `minimum_sample_hp` use readings every 24
  decisions. The sample also includes up to 12 nearby enemies and
  12 nearby materials for reviewing passes where the bot took no damage.

The policy proposes a direction. The controller projects nine directions
and nine follow-up turns, checking moving threats and escape room. With
room to maneuver it also scores shots, healing, pickups or structures
according to character and weapon readiness. The learned policy still
receives the original observation. In mixed builds the controller can
hold the farthest range retaining at least two thirds of estimated direct
damage per second. The game handles aiming and attacks.

### Attack-focused Danger 5 games

Soldier, Jack, Generalist, Artificer, King, Baby, Vagabond and Hunter use
the guide weapons with damage-first shop choices. The guide snapshot in
`config.json` records this as `attack_first`. Pure defensive purchases
lose priority. The controller checks the health cost of Glass Cannon
against one estimated ordinary hit. That estimate cannot guarantee
survival against multiple attacks. Soldier evaluates output while stopped.
For Artificer the [explosion damage bonus](https://brotato.unpacked.wiki/stats/explosion-damage/)
adds to the damage multiplier of explosive weapons. The movement score
includes the number of aligned targets that a ready [Shredder](https://brotato.unpacked.wiki/weapons/shredder/)
can pierce. Elemental damage increases the estimated radius for choosing
a group to approach. Its effect on nearby targets depends on spacing.

Soldier can also pause for a single input when two or more revolvers
are ready. The volley budget excludes critical hits and the largest
shot. The controller predicts the closest target on the stationary
physics tick, then checks escape routes with every other threat still
present. A faster pursuer can justify a shorter firing window when
Soldier can absorb its hit and every moving route lacks clearance.
This is a prediction. Auto-aim and bullet spread can change the outcome.

During an animated slash, `slash_shot` allows a short stop if a revolver
is ready and the stationary position and two exit paths clear the moving
hitbox. The controller checks the interval before the command arrives,
the firing pause, enemies and projectiles, and walls. It keeps every
enemy in that forecast. Other warning shapes still block this maneuver.

In a guided shop, a previously reserved item can lose all priority
after an upgrade. Before rolling again the controller checks whether
that affordable item is still locked, matches its new slot to the
pressed button and releases it. Weapon reservations stay in place.

When a bullet or committed charge is crossing the current heading, the
bot checks lateral steps with two follow-up directions. Soldier values
a clear stop afterwards. `shot_step` and `dash_step` describe inputs.
On waves 16–19 a nearby [Buffer](https://brotato.wiki.spellsandguns.com/Enemies)
may break a tie in a direct attacker's next turn. To qualify for
`buffer_shot`, the projected nearest target must be unambiguous, with
enough noncritical damage in reach and two moving exits. The route
cost cannot increase. The rule leaves collection, recovery, contact
builds and elite fights alone. A predicted shot is not a confirmed kill.
The independent file `near-misses.jsonl` records observed passes. It
tracks a single actor through recent frames. The old velocity extrapolated
along the same actor track must predict an overlap. The observed path must
clear both estimated radii by 3 to 42 game pixels, then separate, with
no observed contact or HP loss. Estimates can miss curved trajectories
between samples. The Chinese coach can report one such pass per wave.

Bull, Masochist and Lich instead consider the price of taking a hit.
Contact damage rounds up after armor. Dropout from the pass depends on
remaining health, nearby threats and time to recover. The passive recovery
estimate uses `(HP Regeneration + 1.25) / 11.25` HP per second for positive
values. Lifesteal and random dodges do not increase the spending limit.
Weak packs on Bull and early Scissors can qualify for a three-hit budget.
Golem receives no regeneration credit.

[Lich](https://brotato.unpacked.wiki/characters/lich/) attacks on each
accepted heal. At full HP a Sharp Tooth pass can spend at most 16% of
maximum HP and ten seconds of passive recovery, leaving at least two
seconds on the clock. A second hit is ineligible until fully healed.
The controller also checks the next two exits and holds back enough
health for two heavy hits. These thresholds are estimates for play.

For Masochist one hit adds five percentage points of damage. With current
modifier `d` and `t` seconds left, the next stack is worth approximately
`max(0, t − 0.54) × 5 / max(5, 105 + d)` seconds of attacks at the new
rate. The approach uses one forecast interval. While recovering from
negative damage the passive healing window starts at 4.5 seconds.
At full HP with a damage penalty of 45 points or more, the estimated
attack time saved can extend that window up to six seconds for hits
costing at most 20% of maximum HP. A
nonnegative modifier uses the smaller of 4.5 seconds and the estimated
time saved and requires full health before another stack. A large early
damage deficit allows a single hit costing up to one quarter of max HP
rounded up, subject to the healing budget and two-hit reserve.
For a group of three weak enemies, the corresponding estimate uses
`max(0, t − 0.54) × 15 / max(5, 115 + d)`. On waves 1–10 at full HP
with a modifier of −45% or lower, this can extend the passive recovery
budget for the group from five to at most 7.5 seconds. Recheck health
and predicted impacts after each input.

Shop comparisons use damage per hit, cooldown, critical hits, character
modifiers, set bonuses and effective health. A proposed manual merge
must identify a matching equipped pair, the intended offer, and the
native controls. An affordable, disabled Buy button can describe a
weapon already bought in that slot. A purchase plan requires an enabled
offer before opening the inventory. The controller rechecks price,
wallet, character, wave, item and inventory at the popup, then requires
five equipped weapons and an enabled Buy button before purchase. The
first Nuclear Launcher can cost one Gun set level if five Shredders or
Fireballs remain and the estimated output gain covers that trade.
See `combinations.jsonl` for attempted merges and
`shop.jsonl` for the next observed inventory. The model estimates damage
to one target in reach. Piercing, moving targets, indirect damage and
future on-kill bonuses can all change the result in play.

### Native OBS preview for the marathon

Run `~/brotato-ai obs-preview` before a round or during a match with game
audio. It uses the existing private display helper and game feed on this
laptop. The launcher leaves an open broadcast client alone. It creates a
temporary OBS profile without a stream key. The only input is a 1080p60
loopback media source with the Chinese HUD, bubbles and stereo game mix.
The feed checks the game process, window and audio links. Desktop audio
and microphones are excluded. The results card uses the same input
between matches. The preview does not start streaming or recording.

Use `systemctl --user stop brotato-obs-preview` to close just the preview
and its feed. The game and training continue. The LiveHime chat panel
reader needs LiveHime and cannot read viewer messages from the OBS window.

### Using OBS with 直播姬

When a direct OBS stream is unavailable, `~/brotato-ai obs-relay` sends the
program to the local media input on this machine. Run this with both clients
closed. It uses the active game or a verified result or pause card. It never
starts a game, removes a stop request or publishes to Bilibili. Use
`~/livehime open` to open the signed-in client on display 43. The game-only
source should be the single visible source. Check its picture and meters
before a public broadcast. OBS shows an active local output even when the
Bilibili room is offline. The public controls belong to 直播姬.

To keep viewer messages readable, use **悬浮** in the 直播互动 header.
Drag the top edge of the detached panel to adjust its height, keeping the
width at 320 pixels. At 558 pixels tall, the reader found a 304 × 319 area
with several recent messages. At 749 pixels tall it can show more context.
On this machine the shorter version used less memory per large redraw in
short tests. The reader recalculates the crop from the window position.
Click **前往底部** in the message area if
the panel has stopped following new messages. Minimize the main window with
`~/brotato-ai hime-minimize` after the room controls and face verification
are done. The detached panel stays on display 43 alongside OBS. Use
`~/brotato-ai hime-show` to restore the main window. Neither command clicks
a broadcast control. Only the game scene goes to the public room.

On this Wine installation, frequent arrival notices can make the client
grow quickly even with its main window minimized. In the 直播互动 gear
menu, go to **弹幕设置 → 防刷消息区** and clear **进房/关注/分享**.
This hides automated join, follow and share notices on the operator display.
Leave **弹幕消息区** enabled for viewer posts. Decorative animations in this
panel were also turned off during testing. That change alone did little.
Neither option controls Brotato's effects or audio. Click **确定** and
minimize the main window again if settings brought it to the front.
To restore the notices, check the same box.

When **点赞消息** and **进房/关注/分享** are both unchecked, the notice
strip disappears. The bottom 43 pixels now contain the newest chat line.
For this layout, use `touch models/live-linux/viewer-notices-hidden`
from the project directory. This empty marker extends the reader down to
just above the text input. Remove the marker if the notice strip returns.
The reader has no need to open the account settings or login files.

The local **观众昵称携带内容** section controls badges beside a name.
For a simpler view, clear **粉丝牌**, **荣耀等级**, **头衔** and
**高能榜排名**, keeping **房管标识** for moderators. To restore the
badges, select the same four options. Leave the level filters on **全部**
so messages from new viewers remain visible.

Check the live room and the panel separately. Bilibili public history can
return an empty list even when viewers are talking. In the project run
`.venv/bin/python -m tools.launch.viewer_panel --seconds 45`. Line one is
JSON and line two, when present, is a base64 PNG of the chat area.
For questions about the display, check `hud_stats` and `materials` on
line one. The combat values can include bonuses that depend on the
current wallet or gear. The shop log can show the base value instead.
The right panel displays two rows of six stats. **范围** is the player's
range modifier. Individual weapon reach can also depend on that weapon's
class, base range and character bonuses. **再生** is HP regeneration.
These values are available alongside critical chance on every run.
For a fresh run, `character` and `danger` identify the active selection.
Danger 6 is Nightmare. The counts `clears_before` and `unlocked_before`
refer to the previous verified game. Use the result card for a new clear.
During loading, the panel remains readable with `state` set to
`starting`, wave zero and no HP value. Wait for the first combat sample
before reporting wave or health.
An empty `hud_stats` means that no overlay sample was available. Check
the session, wave and `stale` flag before quoting any number. The game
display can run ahead of viewer playback.

Pass `--previous` with the last panel signature to wait for a change. A
`panel` signature identifies the settled chat image. The reader samples
at four frames per second and waits for half a second of stable text. A
`panel_source` value of `public_history` means native chat is unavailable.
Check the floating panel before concluding that chat is quiet. Stop
polling when the broadcast ends.

Minimizing 直播姬 stabilized **offline preview** on this laptop. During
public transmission the client can still grow. Monitor it with
`systemctl --user show livehime-wine -p MemoryCurrent -p MemoryHigh -p MemoryMax`.
The dedicated Wine service has a 12 GiB pressure threshold, a 15 GiB memory
limit and a 1 GiB swap limit. Reaching a limit can interrupt the stream.
For the measured rates and local Wine rollback procedure see
[`models/live-linux/livehime-memory.md`](../models/live-linux/livehime-memory.md).

After the public broadcast has ended and the room is confirmed offline,
`~/livehime close` closes the dedicated display, its client and the associated
OBS relay. An independently started `brotato-results` service may also need
to be stopped with `systemctl --user stop brotato-results`. The coach can
remain idle until the next match.

## Combat and material income

Fresh-profile matches record local gameplay signals in `combat-events.jsonl`.
The terminal command reads complete batches, so the latest payments can lag
the game by a few seconds. After a completed game, `combat-review.json`
holds totals, attacker and victim pairs, wave breakdowns and movement
rates. `combat-links.jsonl.gz` holds the underlying events and movement
intervals. Both files are private to the match directory. To rebuild them,
run `PYTHONPATH=src:. .venv/bin/python -m tools.launch.combat_review "$match" --save`
with `match` set to the completed match directory.

Each event has a match-local sequence number. A hit records the source,
hitbox origin, physical carrier and recipient. Runtime IDs can be reused.
Follow the life identifier to separate different enemies in one pool slot.
Projectile target observations are snapshots. An unmatched projectile can
also mean incomplete observation. Use confirmed impacts to count hits.

For each enemy death, the report links previous damaging hits on the same
life. It assigns the kill to one matching lethal hit in the death frame.
Player credit requires owner 0 and the game's credit flag. Cleanup, trees
and unowned deaths stay separate. A player death can precede its final hit
callback. The report checks the source and zero HP in the same frame.
Reported damage includes overkill. The independently observed HP change
can also include healing between observations.

Only a material observed during a death callback at that death's rounded
coordinates can link to that death. A matching item ID and value link the
drop to a pickup. Its wallet increase must agree with both the native
payment and the observed balance. Unmatched pickups can still be paid.
Tracked drops are a lower bound. Other net income is the wallet change
minus confirmed pickup income, including any unclassified changes.

In session `20261229-114842-5xou2u2o` the recorder closed the death
callback before the game handled drops. For waves with spawn records
and no callback links, the review also lists candidates. A candidate
requires the immediately preceding event to be a confirmed player kill
with a unique death location in the same frame, matching both rounded
coordinates. These links stay out of confirmed kill credit. The replay
omits the drop comparison when candidate drops are present. Later
launches use a separate callback receiver created after Main.

The join uses event sequence boundaries. Earlier recordings use the
game's clock and physics frames. Each movement interval uses measured
displacement and the applied action's risk score. A transition can
contain movement from a previous command. The wave-adjusted comparison
uses only waves with both zero and positive scores for that movement
state, weighting each wave by the smaller exposure time. These rates
describe associations. Risk is measured in controller score units.

Count `pickup_income` at payment. Its `kill_income` subset traces to
player kills. `subsequent_income` puts those same materials at the earlier
killing hits when timing is available. Never add these three measures.
Later outcomes stay out of live inputs and checkpoint selection.

## Game information in 直播姬

With the Steam display running and no game open, use `~/livehime preview`
for a 25-minute manual preview. The launcher stages a temporary game and
loads the same combat HUD as the AI launcher. It copies settings only.
Your Steam saves and ongoing runs stay separate. The preview runs without
the training controller, raw recorder or movement extension.

The top panels appear in combat. They show the current character, one
star per danger level, Danger 5 character completion, elapsed time and
ten live stats. Zero stars means Danger 0. The Codex bubble stays in the
lower left of the 直播姬 preview. No broadcast starts automatically.

## Codex decisions in 直播姬

The existing `brotato-coach.service` watches the current training match.
It stays idle between runs and never starts a game or broadcast. With a
connected LiveHime reader it can show a short Chinese summary at wave entry
and one training update after at least 24 seconds of that wave. It counts
the PPO updates in this training session. On every fifth wave the coach can
also show cumulative updates from the verified parent. The intervention percentage compares
the policy's moves with the controller's final moves since the wave began.
An intervention can be a pickup or a change of direction as well as an escape.
The percentage alone does not measure policy quality.

Fresh runs with `--audio` keep the opening shop offers visible for about
0.85 seconds before the first click. Additional purchases and rerolls share
a total reading allowance of 2.6 seconds per shop including that first look.
This only spaces the shop inputs. Combat still runs at 1× and 60 physics
steps per second. The next wave's equipment recap lists purchases omitted
from its opening bubble. On game versions with a two-integer stat getter,
the HUD and shop read the character's stats from the game for player zero.

The dedicated `tools.launch.viewer_panel` reader shows the newest visible
messages from the LiveHime viewer panel for review. Each invocation ends
after one change, the selected game milestone, or a timeout. It never posts,
stores a chat history, or uses viewer text as a command. Once reviewed, a
reply can be sent with `~/livehime say --reply '...'` to the existing
in-game bubble. The current bubble finishes first. Pending viewer replies
appear in order ahead of routine training notes. The reply stays out of the
Bilibili text input.

The result card can replace the game feed briefly between matches. For a
reply that will still make sense after a character change, use
`~/livehime say --reply --wait-for-feed '...'`. The sender waits up to
25 seconds for the local reader and exits after the first accepted message.
It stores no reply on disk. Recheck the current character and equipment
before sending a time-sensitive answer. Routine decisions and training
updates always stay with the current game.

The coach still works without a reader. It estimates which risks the controller
has been reducing and sends a training focus and learning rate preset for the
next rollout. The bubbles report the settings the trainer actually applied.
You can check the service with `systemctl --user status brotato-coach` and
read recent messages with `journalctl --user -u brotato-coach -n 12`.
Keep the older standalone `run_bubbles` sender off while the coach is active
to avoid duplicate announcements.

On this laptop, `~/livehime capture` connects a running 1080p Brotato window
with isolated game audio to Scene 1. During an active game capture, Codex can
send a short public announcement after making an important gameplay choice.
For example, after choosing the SMG, it can run

```sh
~/livehime say '我选全能者，开局拿冲锋枪。用高射速清掉靠近的小怪。'
```

Use one concise message about the action and its goal. Keep credentials,
private conversation, tool output and internal reasoning out of the feed.
The sender is a local command available to the current laptop user.
The label identifies the intended speaker, with no identity verification.
Individual PPO movement decisions stay in the local game logs.

The lower-left bubble appears on the captured video for eight seconds.
Up to three pending messages wait in memory. Repeated messages are
ignored while visible or queued. Text must fit in two lines and contain
at most 64 characters. Use `~/livehime say --clear` to dismiss all messages.
The preview can lag behind the game by a few seconds. The sender requires
a connected reader and never starts training or a broadcast.

## OBS and Bilibili

Use `~/brotato-ai center` from SSH to open the official Live Center on the
private Steam display. Sign in privately and check for third-party streaming
permission. Closing this dedicated browser clears the temporary profile.
The browser uses Debian Chromium if installed, with a locally unpacked
copy as a fallback. The fallback requires manual browser updates.

You can also open [直播中心 → 开播设置](https://link.bilibili.com/p/center/index#/my-room/start-live)
in a desktop browser. Sign in to the broadcasting account,
choose the game category, set a title and look for **推流地址** and **推流码**.
The room link on live.bilibili.com is for viewers. If you cannot see the two
fields, check [third-party access](https://www.bilibili.com/blackboard/activity-pSrb2KQb6G.html).
Only complete steps labelled 开始直播 when ready to go public.

1. Run `~/brotato-ai setup` from an interactive SSH terminal. Paste the address
   first and the key second, pressing Return after each. Both prompts hide
   input. Settings are stored locally in plain text in
   `~/.config/brotato-ai/bilibili.json` with mode 0600. Repeat when the key changes.
   This step stays offline.
2. When ready, complete any required Bilibili room start step and run
   `~/brotato-ai live`. Type `LIVE` to confirm public output. Keep SSH open
   until it connects. The bot resumes the verified model for one match.
   The launcher waits for combat, confirms the training window and checks
   that its process is the only source of the dedicated stereo audio.
3. Check `~/brotato-ai status` and open the viewer link to confirm playback.
   The link is a convenience. The credentials determine the destination.
   Stay present and interact with viewers. Read
   [Bilibili's rules on unattended gameplay](https://www.bilibili.com/blackboard/era/vLUsz5d4SWQnOYcY.html).
4. Run `~/brotato-ai end` to stop the local stream and request a trainer save.
   The broadcast service also stops when training exits. Check **结束直播**
   in Bilibili to close the room.

OBS uses a temporary per-match profile with Xcomposite window capture,
1920×1080 at 60 fps, H.264 at 6000 kb/s, two-second keyframes and AAC stereo
at 128 kb/s. Only the training copy plays into the dedicated PipeWire sink.
The separate standard OBS training mode disables music. The scene excludes microphone, desktop audio,
webcam and other windows. For a private rehearsal, use `~/brotato-ai train --audio`
and then `~/brotato-ai obs`. Enable Preview in OBS on the Steam display
to inspect the scene. Close preview OBS before using the live command.

## Training details

The Linux launcher uses the repo's temporal feature extractor, 4,097
observation values, a nine-action PPO policy, CPU PyTorch and a target of
24 decisions per second. PPO trains on batches of 256 steps. On fresh
profiles with game audio, the trainer updates in the background and a
frozen copy of the last policy continues to play. The game keeps its
usual physics rate. Each of those extra decisions is logged in
`decisions.jsonl` and counted in `inference_only`. Only the updated
policy contributes samples to the next batch. The total decision count
in `match_steps` includes both kinds of action. Regular practice still
pauses during each update.
Each regular save replaces the rolling snapshot. After a session the trainer
reloads the final checkpoint and compares its policy parameters before
promoting it. A session with no complete update leaves the verified pointer
unchanged unless a continued fresh profile ended in an early death. In that
case the trainer checks that the weights stayed unchanged and records zero
updates so the game keeps its earned unlocks. Resume keeps weights and optimizer state, starts a fresh match,
and discards partial rollouts. The game determines item rolls and waves.

Private run directories are under `~/Projects/brotato_ai_bot/models/live-linux`.
The `current` file names the latest session. The `verified` file names the
most recently verified session. Each session has its own checkpoint and
status files. Each match has wave summaries, choices, detailed decision
logs and private game logs. Logs and model archives can consume hundreds
of MB per long match. Keep profiles and logs private. Load only your own
trusted model files.

The existing Windows Danger 5 launchers still expect three files. This
trainer writes a single general policy. To check its compatibility with
the upstream specialist practice code, run from this checkout:

```bash
runs=models/live-linux
checkpoint="$runs/$(cat "$runs/verified")/policy_final.zip"
PYTHONPATH=src .venv/bin/python -m v4.practice.train --baseline "$checkpoint" --check
```

For a bounded foreground test use
`./play_linux.sh --resume "$checkpoint" --steps 512`. The direct script
starts from scratch when no checkpoint is supplied. It needs the Steam
display running. The wrapper `~/brotato-ai train` selects the verified
checkpoint automatically.

## Storage limits

Run `python3 -m tools.launch.storage` from the checkout to inspect usage.
The Linux launcher and the Streamer and Bull training jobs check the limits
in `v4/live_storage.py` before starting. They allow 1 GiB for the next job
within a 26 GiB budget for `models/` and reserve 8 GiB of free disk space.
The check blocks a new launch above 25 GiB of model data or below 9 GiB free.
It runs between games so a save can finish. Other applications and jobs
already in progress can still spend disk space.

The user timer `brotato-storage.timer` runs every 15 minutes. It targets
512 MiB of uncompressed decision logs from older verified games. The current
session, latest verified game, and incomplete sessions stay untouched.
The oldest eligible logs become `decisions.jsonl.gz`. Each archive must
decompress to the original SHA-256 digest before the plain file is removed.
If both copies exist, the cleanup leaves them alone. Checkpoints, saves and
video files are outside the cleanup. Custom analysis scripts can use
`v4.live_storage.open_log(match / "decisions.jsonl", "rt")` for either form.

To check the schedule and last run, use
`systemctl --user list-timers brotato-storage.timer` and
`journalctl --user -u brotato-storage.service -n 10`.
To run the same cleanup manually, use `python3 -m tools.launch.storage --apply`.
To disable the periodic job, use
`systemctl --user disable --now brotato-storage.timer`.

## Development

This checkout has Python 3.11 and dependencies in `.venv`. Run
`./test_linux.sh` for the suite, including Godot probe scenes and the
optional native kernel when installed. `./play_linux.sh --check` tests an
offline weight update and reload. Neither command plays or broadcasts a game.

When rebuilding the environment, use Python 3.11, the CPU build of PyTorch
and the project's development dependencies. Place Godot 4 in
`.venv/runtime-tools/godot4`, link `godot` there, and compile the optional
library with `c++ -O2 -shared -fPIC native/separation.cpp -o .venv/runtime-tools/separation.so`.
The launcher will select this library automatically if present. Set
`BROTATO_NATIVE_SEPARATION=0` to use the Python fallback.
The virtual display, Steam account, Workshop subscription and Steam game
remain local prerequisites.

The tested CPU runtime versions are listed in `requirements-linux-cpu.txt`.
With uv installed, a fresh environment can be prepared from the repo root:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements-linux-cpu.txt
```

The SSH command on this laptop is a symlink to the repo's `brotato-ai`
executable. The bash launcher runs the checkout with the local virtual
environment and does not require system Python package installation.
