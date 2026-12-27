# Danger 5 development results

Five of eleven development games reached a confirmed victory on wave 20.
All eleven were solo Crash Zone runs in Brotato 1.2.0.8, with enemy health,
speed and damage at 100%, Retry off and Endless off. These games used
successive controller revisions and different in-game rolls. They are a
development log, so the totals do not estimate the current version's win rate.

| Game | Character | Weapon | Bridge | Result | Wave 20 time | Last combat HP |
| --- | --- | --- | --- | --- | ---: | ---: |
| 1 | Well-Rounded | SMG | 0.3.31 | Lost on 11 | — | 0/47 |
| 2 | Well-Rounded | SMG | 0.3.31 | Lost on 17 | — | 0/70 |
| 3 | Well-Rounded | SMG | 0.3.32 | Defeated both bosses | 49.36 s | 81/81 |
| 4 | Well-Rounded | SMG | 0.3.33 | Lost on 11 | — | 0/48 |
| 5 | Well-Rounded | SMG | 0.3.33 | Defeated both bosses | 42.06 s | 37/87 |
| 6 | Well-Rounded | SMG | 0.3.34 | Defeated both bosses | 26.50 s | 87/91 |
| 7 | Demon | Ghost Axe | 0.3.35 | Survived the full timer | 89.95 s | 81/119 |
| 8 | Entrepreneur | Double Barrel Shotgun | 0.3.35 | Lost on 1 | — | 0/10 |
| 9 | Entrepreneur | Double Barrel Shotgun | 0.3.37 | Lost on 10 | — | 0/26 |
| 10 | Entrepreneur | Double Barrel Shotgun | 0.3.37 | Lost on 12 | — | 0/34 |
| 11 | Entrepreneur | Double Barrel Shotgun | 0.3.37 | Defeated both bosses | 61.79 s | 47/80 |

## What the controller did

- Game 6 started automatically from the title screen. It reached wave 20
  with four tier IV and two tier III SMGs. There were no recorded HP drops
  in the first 19 waves. It defeated Invoker and Predator in 26.50 seconds.
- Game 7 started from a manually selected Demon and Ghost Axe. The bot
  selected Danger 5, made every shop decision and played all 20 waves.
  Six tier IV axes entered the final wave with +250% damage, +26 melee
  damage and +47% attack speed. The final recorded damage stat was +272%.
  The victory came at the end of the timer with a boss still alive in the
  last combat sample.
- In game 8 the bridge classified the shotgun itself as a hostile shot.
  Version 0.3.37 excludes weapon and attack behavior nodes from the fallback
  projectile scan. Game 9 correctly separated friendly pellets from enemy
  shots and reached wave 10. Game 10 tested earlier turns near corners
  and ended in the wave 12 horde with 18.71 seconds remaining.
- Game 11 gave armor, HP and attack speed more weight after the opening
  shops. Entrepreneur entered the wave 12 horde with 59 HP, 8 armor and
  +75% attack speed. It took one hit and finished that wave at full health.
  It survived Monk and Mom on the timer, then entered wave 20 with three
  tier IV, one tier III and two tier II shotguns. It defeated Invoker and
  Predator in 61.79 seconds. The run recorded 5,209 kills and 14 waves
  without an observed HP drop.

## Roster series

The next series covers the 47 other unlocked characters. Each character
gets one completed Danger 5 attempt. A technical interruption during the
first Ranger game is excluded. The replacement Ranger game ran fullscreen.
The remaining games use a borderless window at the monitor's resolution.
The local results page lists each verified win or defeat, including the
opening weapons, finishing wave and links to the full shop history.

| Character | Opening | Result | Wave 20 time | Last combat HP |
| --- | --- | --- | ---: | ---: |
| Ranger | Two SMGs | Defeated both bosses | 37.84 s | 48/57 |
| Brawler | Two Fists | Lost on wave 18 | — | 0/37 |
| Crazy | Two Knives | Defeated both bosses | 14.69 s | 73/83 |
| Mage | Taser | Survived the full timer | 89.96 s | 11/83 |
| Chunky | Double Barrel Shotgun | Defeated both bosses | 75.72 s | 122/122 |

Crazy entered wave 20 with three tier III and three tier IV Knives,
+91% attack speed and 55% critical chance. Mage fell to 3 HP during
the final wave and recovered to 11 HP before the timer expired.

## How victories were checked

Each win required 20 consecutive waves, 19 shop transitions, matching
inventories and opening material balances, zero retries, a game victory
signal and the native win marker for that attempt. The final fight clock
uses the first wave 20 combat observation and the terminal timestamp.
HP comes from the last combat observation before rewards. Menu sessions
that never entered combat are excluded.

The [runner guide](danger5-smg.md) explains how to play and verify a local
attempt. Raw game directories, profiles, training checkpoints and session
logs stay outside version control.
