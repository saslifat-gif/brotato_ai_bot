# Lifesteal Slingshot (Sick, D5)

Guide: https://brotatodex.com/character/character_sick
Local page: rust-arena/target/sick-dex-949.html. Offline comparison only.
No training, profile writes, live adapter, saved-game changes or deployment.

- Both arms use the same frozen 2,417,478-parameter Sick MTL checkpoint,
  movement, aggressive collector and encounter schedules. Legal offers use
  the isolated profile. Whetstone is locked; Medical Turret is available.
  SMG keeps its existing guide and supported pool. Lifesteal Slingshot uses
  HP, lifesteal, ranged damage, then attack speed, luck and harvesting.
  The neural shop is a bounded adjustment to guide choices. It sees weapon
  tiers in the inherited preferred-family feature slots, not a Slingshot
  identity embedding. Actual offers, prices and inventory use the new family.
- Dedicated DLL: copy of Sick combat plus W11 guard and rush. SMG remains
  the control path. Character setup checked against local original resources:
  character_sick starting_weapons includes Slingshot. Damage 10/13/16/20,
  80% ranged, 3% double crit, range 300, cooldown 55/52/50/48 frames,
  speed 2000, 1/2/3/4 bounces, no bounce damage reduction. Primitive set
  scales to +15 HP. Lifesteal has the shared 0.1s cap.
- Approximations: cooldown scaling and staggering, firing-time initial
  target, impact-time nearest unvisited target within reach, lost shot if
  target dies before impact, no continuous projectile intersection, and
  knockback. Medical Turret uses seeded stationary placement, 400 range,
  two-second cooldown and travel delay at 3000, three healing plus 5%
  engineering. Its placement and shot success are estimates. Extra pierce
  and bounce items are not taken on Slingshot. Natural family offer
  frequencies are mapped from the roster arena, not native shop RNG.
- No optimizer, MPC or fallback. Mechanics in dex_tests and legacy checks.
  dex_trial.py --smoke: 8 paired 4-wave openings, excluded. --paired:
  runs/sick-dex-94610001, 32 fresh matched campaign starts. Inspect the
  number of entrants at each wave before interpreting conditional stats.
  This tests guide transfer with SMG-trained weights, not a trained
  Slingshot specialist. No native victory or defeat is implied.
