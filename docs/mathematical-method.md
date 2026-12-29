# Mathematical method for the Brotato project

Lifat made this the standing method on 28 December 2026. It applies to every part of this project and continues after the 50-character marathon.

## Start with a measurable decision

1. Define success, units, horizon and what must stay fixed. Identify the choices available at the time of the decision. Keep later information for evaluation.
2. Write down a quantity that distinguishes those choices. Derive a bound or threshold when the data cannot justify a fitted probability.
3. Compare against the current rule on the same evidence. Keep tuning and evaluation data separate. Use a paired comparison for the same observations. For different runs, record the differences in character, wave, equipment and threats.
4. Log the prediction, choice, result and uncertainty. Separate game measurements, model estimates and hypotheses. Retain a simple fallback for missing data. Check whether the improvement survives normal play, including the worst intervals.
5. Revisit the tradeoff when new measurements disagree. A single win, loss or popular chat suggestion cannot determine a causal effect.

## Objective and constraints

For the current marathon let C be the set of distinct characters whose earned save records a Danger 5 clear. Progress is |C|/50. Minimize expected real time to |C| = 50 while following Lifat’s play style and stream constraints. Under independent attempts with stationary success probability p and mean duration t including failures, expected time to a first clear is t/p. Learning and unlocks change both quantities, so use that ratio only as a baseline. A victory with an already cleared character does not increase |C|.

Keep the original fresh profile, normal 1× time, normal physics and all waves. Respect guide choices and special mechanics. On attack builds favor damage and manual dodging. Resolve the current objective before adding extra rewards to a score. Use separate terms for resource generation, lethal risk and progress. Do not double count the same event.

## What to calculate

| Decision | Calculation | Evidence to retain |
| --- | --- | --- |
| Movement | Predict the feasible position after input delay, then minimize collision risk over allowed velocities. Compare swept minimum separation with combined radii. Include turns, boundary stops and projectile timing. | Old-input steps, next observation gap, displacement residuals, median and 95th percentile in ms and distance units, threats missed |
| Combat | Over the same horizon, count actual opportunities to fire and expected effective damage. Compare an extra attack with the health margin after a sequence of hits. Account for class-specific healing, activation and recovery. | Range, cooldown, live targets, time on target, kills, elite finishes, incoming damage and healing |
| Shop | Enumerate legal purchase, merge, sell, lock, reroll and save choices. Apply slot limits, costs, caps and class bonuses to the final loadout. Compare marginal damage or other character benefit per material, then the remaining budget. | Before and after loadouts, costs, alternatives, sensitivity to accuracy and target density |
| Economy | Compare the expected future value of acquired materials, retained health and equipment over remaining waves. Show the break-even probability for uncertain outcomes. | Kills, collected and banked materials, recovery, crates, wasted capacity and wave duration |
| Learning | Distinguish the policy proposal from the applied action. Evaluate the whole controller and the portion influenced by training. Separate on-policy updates from frozen-policy decisions. | Policy version, eligible samples, overrides, wave exposure, survival and repeated matched results |
| Broadcast | Compare service memory trends over several windows. With usage M, limit L and positive rate b, estimated headroom time is (L − M)/b. Retain a margin for the next full match and uncertainty. | Service memory, available host memory, swap and pressure, public playback, chat visibility, interruptions |
| Viewer feedback | Turn a suggestion into a measurable comparison. Distinguish a sampled count from a duration or an actual shot. | Number of observed opportunities, missing intervals, alternative explanations and evidence needed |

## Worked example of a timing decision

With velocity magnitude V, old and new unit directions u and v (zero for a stop), and f physics steps per second, a switch-time error of Δ steps gives free-motion displacement error V ‖u − v‖ |Δ| / f. At V = 480 and f = 60 a one-step error is 8 distance units for a stop and 16 for a reversal. This is a prediction error after both switches, subject to unchanged speed and no wall. It cannot by itself identify the cause of a hit.

For an extra action between observations let A be the frame of the last old-input step and S the next snapshot frame. Two new steps fit by that observation if S − A ≥ 2. Both precede it only if S − A > 2. Even then a new independent decision requires an observation, an action channel and enough processing time.

## Worked examples of marginal value

For a health cap C, raw health H, material balance M ≥ 0 and positive gain g(M), the usable change is min(C, H + g(M)) − min(C, H). If H ≥ C, every value of M gives zero immediate benefit. A later HP cost can still spend some of the excess. Retain the raw total and score other effects independently. Compare money spent against its value through the last actionable wave.

For Masochist, use the same first and last positive-timer observations for health, kills and modifiers. Each observed HP drop at remaining time r contributes 0.05(r − b) seconds of base output through the last observation at b. Sum over drops, divide by observed duration for the mean additional multiplier, and compare against HP actually lost and restored. This model assumes one stack per observed drop, no change in attack uptime and no damage rounding. Check the residual between the displayed modifier change and five percentage points per drop. Other bonuses and simultaneous changes affect that residual. Only link a plan to a contact if consecutive movement reads bracket it unambiguously. The plan measures intent, with no claim that it caused the impact.

## Evidence and reproducibility

Use the existing project environment. For one recorded match, set `match` to its `match-001` directory and run

```sh
PYTHONPATH=src:. .venv/bin/python -m tools.launch.control_timing "$match/control-timing.jsonl"
PYTHONPATH=src:. .venv/bin/python -m tools.launch.lead_error "$match/control-timing.jsonl"
PYTHONPATH=src:. .venv/bin/python -m tools.launch.lead_error --displacement "$match/control-timing.jsonl"
PYTHONPATH=src:. .venv/bin/python -m tools.launch.wave_speed "$match"
# For a recent trace with tick-aligned HP and combat observations
PYTHONPATH=src:. .venv/bin/python -m tools.launch.health_review "$match"
# When an HP drop was recorded, inspect nearby headings including the walls
PYTHONPATH=src:. .venv/bin/python -m tools.launch.escape_review "$match" --follow 9
# For Chopper traces with a 21-unit collision radius
PYTHONPATH=src:. .venv/bin/python -m tools.launch.melee_review "$match" --first 1 --last 8
# For a Masochist run with a recorded shop and damage log
PYTHONPATH=src:. .venv/bin/python -m tools.launch.stack_review "$match"
```

Local records under `models/live-linux/` include `fresh-progress.md`, `control-timing.md`, `strategy-waves.csv`, `strategy-review.md`, `guide-results.md`, `feedback-review.md` and `livehime-memory.md`. Keep viewer handoffs brief in `viewer-feedback.md`. Keep private engineering details off the public overlay.

## Chopper thresholds

For Chunky, let H be the permanent native shop HP total including fractional
gains, M the post-purchase balance and n the number of Padding items. Use
Q = H + 1.25 n floor(M/80) before an applicable HP cap. Use H for the
character damage bonus and Q for the Chopper. With tier base B, HP scale
s, melee attack A and raw damage bonus D in percentage points, the
opening noncritical hit estimate is

    round_half_up(floor(B + 0.5 A + s Q) × (1 + (D + floor(H/3))/100))

Use at least one damage. Base and scale come from the native weapon table.
Do not add the permanent bonus again to combat readings. On wave 18 with
H = 146.25 and M = 122, one Padding gave Q = 147.5. A blue Chopper at
55 melee and 72% total damage showed 119. Substituting the visible 147
would give 117. With this correction, the following wave's predicted
101, 126 and 184 for white, blue and red matched the opening observations.
Only one run is represented. The shop comparison includes the wallet
effect on ordinary stat offers. Later rolls, pickups, level-ups and stat
refresh timing can change the thresholds before the next attack.

The melee review measures possible approaches within a selected horizon,
requiring two moving exits for every tested delay. It uses the nearest
visible body and the normal damage of a ready weapon. It tests straight
target motion for reach and both linear and expanding-disk motion for
clearance. It then compares consecutive player displacements at observation
boundaries against that projected target. Missing acknowledgements end a
trace. See the [separate wave groups](../models/live-linux/feedback-review.md)
for the limitations of classifying missed attacks.

## Temporary weapons and crowd control

For [Arms Dealer](https://brotato-builds.com/builds/Arms-Dealer), count purchase
prices and paid refreshes separately. Check the actual wallet change after
each purchase. With one to three empty slots, estimate a reserve of
ceil(1.5 × shop number) per slot and ceil(empty slots / 2) more refreshes
at the current price schedule. Consume known free refreshes in the estimate.
This protects the budget for weapons while leaving the permanent items
available on subsequent reads. There is no guarantee of a particular offer.
For [Torture](https://brotato.wiki.spellsandguns.com/Torture), budget five HP
per second and suppress redundant healing. Keep separate uses of the same
stats such as Sharp Tooth's scaling with life steal.

For [Pacifist](https://brotato-builds.com/builds/Pacifist), keep six Hands
through shop 13. A full grid can merge two of them and replace the open
slot with another Hand or, from shop 14, one Taser. Compare the two
inventories with the same six Support bonuses, apply any loss of Unarmed
dodge and check each Hand's Harvesting contribution. Value the rate of
control opportunities times effective HP for equal incoming pressure.
Count a Hand swing as one unit and a Taser projectile as 0.75, a modeling
choice for overlapping slows. Require an improvement both with 12 and 2
extra recovery frames for Hand and Taser and with 34 and 12 frames.
Use the smaller log gain, then include a discounted estimate of money
earned through shop 19. This heuristic does not measure the actual
duration of a slow or prove that a push is equivalent to a projectile.
The decision still needs the native enabled purchase and merge controls.

## Stationary income

For [Streamer](https://brotato.wiki.spellsandguns.com/Streamer) each uninterrupted
second adds min(25, max(1, floor(0.03 × balance))) materials. Compute the next
credit from the resulting balance. Let P(m,n) be the total interest from n
consecutive credits starting at m, without pickups. In the first run, four
credits matched on wave 8 and three matched on wave 11. A turret bought for
83 from 455 gives P(372,5) = 57 versus P(455,4) = 55. The extra second can
cover the interest loss. It does not repay the principal or guarantee that
the turret will make that second possible.

Starting at shop 7, compare eligible structures below 834 with this 5 versus
4 test. For a horde or elite, also test 4 versus 3 when a purchase could
change survival of three equal contacts without healing or dodge. Estimate
armor from the shop total plus two per Wrench and per purchased basic
turret. Five Wrenches and one basic turret met the six-structure test
and gave 12 armor above the shop value in run 192327. Treat the next wave
number plus five as a proxy for raw damage, with upward rounding after armor.
Use the initial balance for all these tests in one shop. Keep ordinary
rolls and other spending subject to the base reserve. Release it at shop 19.
If a shop starts at or above 834, consider a turret before a horde or elite
if the balance can regain 834 after one stationary payment. This requires
at least 810 before the payment. In shop 11 of run 192327, buying a turret
at 854 instead of refreshing left 816. Replaying the three observed payments
gave 74 rather than the original 75, costing one extra material in income.

The [income review](../tools/launch/streamer_review.py) accepts a match
directory and optional `--wave 8 --extra -83`. It measures zero displacement,
uses the initial wave clock to align the first payment, and skips gaps. Two
tolerances expose ambiguity around movement boundaries. Replaying another
balance fixes the observed route and other wallet changes. Speed, damage,
and pickup timing may change on a real run.

## Interpreting contact and movement

Use time-aligned HP changes and the same positive-timer endpoints for comparisons. Count new groups of overlapping objects once and report healing tower shots separately. A simultaneous HP drop can have another cause. An overlap without HP loss can reflect healing, protection, invulnerability or a dodge. A possible periodic cost requires a known drain item, one lost HP, no recent contact, and a countdown crossing. Older traces can only approximate the crossing. Preserve ambiguous changes and check the terminal record separately. The health reward still uses net HP fraction.

For a trajectory test choose the horizon and admissible delays in advance. An exit in the short damage trace requires strictly positive swept clearance and at least 75% of free travel under every tested delay. The default tests zero through three old steps and nine steps on each new heading. The linear, pursuit and expanding disk assumptions cover different motions. The available bodies are a subset. A corner is a point with both perpendicular wall margins at most 0.49 seconds of travel. An occupied starting point has no strictly clear route under these assumptions, even during damage immunity. These thresholds describe the analysis.

For Bull in wave 11 the measured Pursuer has 350 HP and raw contact damage 18. A noncritical blast is the rounded value of (30 + 3 times the sum of flat melee, ranged and elemental damage) times the combined damage and explosion multiplier. Apply equipment conversions to raw shop stats just once. At 66, 76, 90 and 149 damage a fresh Pursuer needs six, five, four and three explosions. This does not require the same number of player hits from that Pursuer. A nearby contact can trigger the same blast. The shop adds a limited marginal value for reaching fewer blasts. It uses the midpoint of the integer requirement and the continuous ratio, stopping this extra bonus at three blasts, limiting a single offer to 1.25 contacts and tapering the value earlier or below 30 regeneration. These are model choices for shops 4–10. Compare subsequent results by damage, income and recovery.

The same calculation uses 552 HP and 28 raw contact damage in shops 12–16 for wave 17, and 619 HP with 32 contact damage in shops 17–18 for wave 19. The three-blast thresholds are 184 and 207. The extra weight grows linearly to the last shop before each encounter. A buffed target costs more. Report its health separately. At wave 17 even 185 damage takes eight hits against 1,379 HP. Price a speed gain in terms of the distance gained in 18 physics steps, with 47 distance units representing one combined collision radius.

`tools.launch.escape_review --wave 9 --follow 18 --armor 1 --details` accepts the match directory as a positional argument. With armor specified it also identifies headings touching at most one ordinary body, the same one across delays. Require one connected interval of at most nine overlapping steps and check that the final six steps stay clear. The reported cost uses the body’s damage rounded up after armor. Remove samples with active warnings or initial overlap before counting new openings. An overlap can fail to trigger a hit and a prolonged overlap can cost multiple hits.

### Vampire and the missing health bonus

For current HP h and maximum H, estimate m by rounding 100 × (H − h) / H to the nearest whole percentage. From permanent shop stats add 2m damage points, floor(m/3) life steal and floor(m/5) armor. Combat readings already include the active bonuses. In wave 7 of run 184447, 25/29 HP gave 14 missing points and bonuses 28, 4 and 2. Record rapidly changing HP separately because the effects can lag behind the latest reading. An isolated combat snapshot cannot measure the exact engine update time.

For ordinary stat offers, keep the full-health score at 65% weight. Split the remaining weight equally between 25% and 50% missing health. The latter follows the [Armored Vampire guide](https://brotato-builds.com/build/Vampire/f51fc0c1-99cc-4b5c-871e-de22dc54ba48). At each point estimate output times remaining effective health after up to four seconds of healing, capped at missing HP and 35% of maximum. Combine the ratios on a log scale. These decision weights are assumptions. On a crowded turn the shield route needs enough current life to cover two further contacts without healing and at least two moving exits.

### Hunter purchases and the cost of searching

For each Crossbow, first truncate the sum of its base damage, half the Ranged Damage and one tenth of Range. Multiply by the damage modifier including Hunter's whole points of Range / 10 and round to the nearest integer. Use the actual weapon's critical chance and multiplier. Compare the usual two extra recovery frames with twelve. Price pierce and whether a target is in reach separately. The [Hunter guide](https://brotato-builds.com/build/Hunter/de1eea54-5e5d-4e0e-b085-9357a81ac4bf) permits Sniper Guns when unlocked.

Use `tools.launch.hunter_review` on a match directory with `--wave 12 --page 3 --fee 17 --immediate item_reinforced_steel --target item_triangle_of_power` for run 190433. The page index starts at zero among shop decisions in this wave. Supply the fee applicable on that page and optionally set `--interest 20` to test one uncapped Piggy Bank payment.

- Measure a direct gain as g = 100 ln(new DPS / old DPS). Set λ to the opportunity value of one material in these units. Test λ = 0, 0.10 / (1 + 0.13w) and 0.20 / (1 + 0.13w). The last uses the existing manual merge threshold and is the default for the report. These values are assumptions.
- For cash C, interest in percent i, and total spending s, let B(s) = C − s + floor((C − s)i / 100). Compare saving with buying one immediate item at cost a. Let U = max(0, gₐ − λ[B(0) − B(a)]).
- A single refresh costs f. Pay λ[B(0) − B(f)] in both outcomes. On success the conditional surplus from a target costing b is V = gᵦ − λ[B(f) − B(f+b)]. When V > 0, the minimum success probability for indifference is (U + λ[B(0) − B(f)]) / V. A threshold above one is infeasible. When V ≤ 0 the target gives no reason to pay for a search. Repeated purchases, other possible targets and locking affect the actual decision. A later offer supplies a scenario only.

A purple or red Crossbow can now be reserved if a pair could free one slot, at least half its price is held, and its gain passes the next shop's price test with the current six Crossbows. Verify controls and re-evaluate the loadout at purchase. Never combine on credit. For Handcuffs preserve enough whole HP under the permanent cap for one ordinary wave 19 Pursuer hit (32 raw). At 3 armor the model rounds damage up to 27 and requires 28 HP.

On Hunter's first nine waves, in the last six seconds, test a short approach to a drop near one edge when full, clear of bullets, warnings, chargers and nearby enemies. Project the previous input through the delay and limit the approach at the side. Keep two low-risk inward turns and exclude corners. Compare the wallet and change in carried materials. Count a pickup only when supported by measurements.

## Streamer at a charge

Use a one-second credit of min(25, max(1, floor(0.03 C))) on whole balance C. Track confirmed credits separately from elapsed time with zero displacement. At 834 the credit saturates. For a shop ahead of a flagged encounter, a tower may bring this balance below 834 when the first credit alone restores the maximum rate. The minimum such balance is 810. Compare any other spending exception to the original entry balance so sequential purchases cannot silently drain it. Measure how much time and health the purchase really buys. In particular, armor jumps need not change rounded damage.

Let u be the lateral speed, v the speed of an approaching charge, R the combined radii, and d the initial center distance. If both start immediately and hold heading, the closest separation is d u / hypot(u,v). With a 0.10 s reaction allowance and 12 units of margin, start looking for an exit by d = 0.10 v + (R + 12) hypot(1, v/u). Using v = 1,250, u = 328 and R = 61 gives about 413 units. This is a planning envelope, conditional on a direct charge. Suppress the income stop against a charging Rhino inside this distance.

Before the fast dash, project the old input through its estimated delay. For each feasible heading, use the current direction from the elite to the player as a potential dash axis. For relative displacement r and velocity w at the turn, evaluate ||r + t w|| at t = clamp(−r·w / ||w||², 0, 0.54 s). Favor larger clearance with up to one physics step of heading continuity, penalize other hazards, require two clear moving exits, keep off the boundary and respect priority hazard vetoes. Once the dash is moving quickly, use the ordinary swept trajectories. Recheck every observation. Actual dash direction, walls, other actors and later steering can change the result.

## Live risk preference from 20:06 HKT

Lifat requested a direct increase from 1 to at least 3 in willingness to take risks, without testing this change. Set ρ = 3 in `control/risk.py`. The change loads on the next match after Bull 195646. In the tactical and material choices the objective now awards ρ times the estimated payoff relative to the path cost. Expand the allowed cost difference and the risk thresholds for purposeful approaches. Hazard measurements, game speed, enemy settings and physics remain unchanged. The multiplier specifies a preference. Actual damage and deaths are stochastic.

If stopping is infeasible for Streamer, project each heading at 0.17 s and 0.44 s after the expected input delay. Give more weight to the later point. For distances d to towers, use log(1 + Σ clamp((435 − d) / 235, 0, 1)) − min(d)/600 as a coverage estimate. Choose a mobile lane with exits, valuing that coverage against the measured hazard. This can pull a chase back across turrets. For Bull, value close groups and support enemies, lengthen the allowed regeneration period and reduce the reserved health while retaining a positive balance. A distant elite no longer rules out approaching the rest of the group.

## Crossing under turret fire and blast placement

From Streamer 201310 onward, include Garden in the known armor sources. With 3 base armor, six Wrenches, two basic Turrets, Landmines, Tyler and Garden, the combat reading was 25. A Wrench at full capacity with an equal tier below IV can promote without adding a source. Budget that as a firepower investment. Permit a structure to cross the 834 threshold on ordinary waves as well if one income payment restores the maximum rate. For example, a tier III promotion at 191 from 1,017 leaves 826. Assuming a stationary payment, the next balance is 850, at a cost of one interest unit versus keeping 1,017.

Near a crowded wall, the Streamer may choose to pay for a route back through the towers. Compare relative positions under constant velocity for 0.44 s after the delay, with closest time clamped to that interval. Count each approach within three units of contact once. Exclude intersecting unpriced attacks, charges and bosses. Require a positive HP remainder, total spend at most 0.12ρ times current HP, a gap of more than 10 at the destination and a wall clearance gain over 0.15 times speed. Value the gain in units of 0.44 s of travel plus the tower coverage estimate, less log(1 + route cost), four times the fraction of HP spent and residual crowding. A changing enemy heading can violate this estimate. Replan after each input.

On ordinary Bull waves 1–10, one tree within 132 units of the estimated detonation center is worth one extra neighbor when ranking affordable targets. The center is the projected opponent position at contact less the sum of the collision radii along the approach. This is a scoring radius. No fruit or healing is assumed. The live trace records offsets to the nearest six trees so that future observations need fewer inferences from distances alone.

## Bull's relative movement speed

In four wave 17 losses (160423, 182936, 193320 and 201140) the mean number of nearby Pursuers within 350 units was 4.4, 6.3, 6.2 and 7.2 per sample. Some distant opponents are missing from the bounded list. In 202735 wave 11 the 95th percentile of 176 nearby Pursuer speed readings was about 595 units/s. Those readings come from 17 distinct opponents and are dependent.

For a 600 unit/s pursuit, use a relative speed increment of 4.5 Δplayer − 6 Δenemy in units/s, with both inputs in percentage points. A Snail offering −8 to enemy speed and −3 to player speed gives +34.5 units/s or 10.35 more units over 18 physics steps. For each approach, scale a hit by the gained distance divided by 47, the combined radii. Use one, two and then three approaches from shops 8, 9 and 10 onward, capping the sum at one hit. Stop valuing excess relative speed beyond a 630 unit/s player equivalent. This is a local cost estimate with a uniform gap assumption. It omits acceleration, changes of heading, overlapping bodies and differences between enemy types.

## Reward weights and movement authority

Lifat's instruction at 20:44 HKT supersedes the gradual reduction used on the first five waves of Streamer 204250. The continuing session 204655 starts at wave 6 with the shop's 14 HP and 62 materials. For a proposed move a and an executed move b, PPO receives

    R = 0.50 U + 0.40 C

U includes the game outcomes, movement costs and coach penalty. C scores the actual outcomes for the build, including stationary income and turret coverage for Streamer, or clustered blasts, recovery, kills and income for Bull. The coefficients do not imply that the realized term totals have fixed proportions. No term rewards agreement with a hard script. Frozen-policy inputs during weight updates are included in the count of decisions and excluded from the on-policy batch.

The six rule stages share the same limit. Let n be decisions since wave start. The number of changed moves up to n cannot exceed floor(9n/100). The controller also limits each consecutive window of 100 inputs to nine changes. There is no extra emergency allowance. A scripted exit following a timed pause also requires the change budget. The limit applies to combat movement. Menu actions, game timing, input sampling and learning updates have separate measurements.

For the live report, count a ≠ b from the final action. Separately record whether the proposed end of the six stages differed from a, and whether the move returned to a before transmission. A layer can undo an earlier change. The layer's name alone cannot determine the total. The first 7,392 decisions of Bull 202735 had 1,633 unchanged. Of 4,115 trajectory changes from the previous stage, 3,462 finished with an input different from a. In 204655 there were 190 final changes in 2,167 decisions, and 204928 had 294 in 3,470. Outcome differences across these characters or wave ranges are not controlled comparisons.

Since Streamer 205238 the universal reward also prices the proposed velocity near the closest two arena sides. Space excludes the measured stopping offsets. At speed v let d be free space and L the lesser of 0.54v and one quarter of the smaller arena dimension. Multiply the inward unit component by max(0, 1 − d/L). Scale positive values by 0.34 and negative values by 0.64. A tangent is neutral. An imminent shot or warning cancels positive credit. Price projectile and warning danger once at their maximum and ordinary contact separately. Character rewards credit useful group approaches when healthy, recovery space when hurt, ordinary turret coverage, and observed income while stationary. From this point, tuning is confined to rewards and reporting.
