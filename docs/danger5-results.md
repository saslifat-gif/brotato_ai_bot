# Danger 5 development results

Four of nine development games reached a confirmed victory on wave 20.
All nine were solo Crash Zone runs in Brotato 1.2.0.8, with enemy health,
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
  shots and reached wave 10. The subsequent corner avoidance change has
  only been checked offline.
- Ranger and the interactive character picker have automated test coverage.
  Neither has a recorded full-game victory in this set.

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
