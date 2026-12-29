# Streamer offline training

The last Danger 5 slot uses the Slingshot guide. Both the shop and movement
weights are fixed before the game starts. Only a verified loss opens the next
training window. The original progression save and the general movement
checkpoint continue through the normal profile handoff.

## How the two policies work

The [shop fitter](../tools/launch/streamer_shop.py) reads completed games.
It groups offers by screen and splits by game. It varies the balance of
observed affordable offers, then estimates the change in value from each
purchase or upgrade under the same sampled combat pressure. The regression
uses 2,048 numerical draws per offer and balance. It includes the change in
firepower, health, healing, mobility, shortfall for the next Slingshot and
income lost over five stationary seconds. Five payments are a sensitivity
assumption. Actual payment counts depend on the movement policy. The
[shop policy](../v4/streamer_shop.py) combines this fitted value with the
existing guide for effects outside the simulator. Native button eligibility,
the guide's vetoes, weapon plan, purchase limits and reroll checks still apply.

The [movement fitter](../tools/launch/streamer_arena.py) swaps six reward
combinations and updates the existing action head offline. A compact
approximation accelerates training. The full saved actor plays every paired
evaluation. The common score combines 0.50 times survival, time alive and
health change with 0.40 times material gains and kills, normalized by wave
and duration. Each gain is counted once. The final 0.10 is unassigned.
The action correction limit during real play remains 9% across all stages.

The [Slingshot simulation](../native/streamer_sim.h) uses instant impacts
in short snapshot training. The [continuous campaign](#continuous-campaign-training)
uses individual travelling projectiles. Both modes model stronger
and faster attacks while moving, reduced material drops, balance penalties
and one payment per uninterrupted stationary second. A payment is the
integer part of 3% of the current balance, bounded to 1 through 25 materials.
The simulation uses 24 decisions per second. The real game runs at 60 physics
frames per second and normal speed.

## First paired evaluation

The [first report](../models/arena/streamer/20261229-000921-fh2lbzgp/comparison.json)
compares six challengers with the previous Streamer model. Training covered
1,920,000 short simulated starts. A separate completed game supplied 147
snapshots from waves 1–7. Each policy played those same starts with shared
random numbers. After ranking, fresh draws repeated the comparison 24 times.
The 3,528 pairs reuse snapshots, so observations are correlated.

| Mean per 10 simulated seconds | Previous | Selected |
|---|---:|---:|
| Survival | 58.42% | 96.03% |
| Remaining HP | 10.07 | 22.59 |
| Kills | 20.95 | 33.76 |
| Materials gained | 5.95 | 10.26 |
| Stationary income | 0.920 | 0.001 |
| Common score | 0.487 | 1.142 |

The [shop report](../models/arena/streamer/20261229-000921-fh2lbzgp/shop.json)
records 327,680 simulated trials. The selected policy changed three of nine
held-out rankings and increased mean simulated value from 0.0421 to 0.0620.
The initial fit included some duplicate offer records because the game also
labels its ban control as a buy. Removing those copies left the nine test
comparisons unchanged. Subsequent fits restrict purchases to BuyButton.

These numbers estimate short-window behavior under simplified game dynamics.
On wave 7 the first replay calibration overestimated HP loss and underestimated
kills. The results do not establish a real win probability or isolate a causal
shop effect. The victory criterion is the completed wave 20 result and the
matching profile record.

## Reserve fitting after the first combined run

With six Slingshots the static reserve held 353 materials at shop 8,
passing a 63-material Slingshot II. The actor had earned no observed
stationary income in waves 5–7. Future windows compare reserve caps
of 50, 100, 210, 420 and 834 materials using completed games. The initial
fit required six Slingshots. A subsequent game reached wave 9 with only five.
The current fit accepts four to six Slingshots and uses the newest eligible
game for the reserve check. The [reserve comparison](../tools/launch/streamer_budget.py)
prices stationary credits against speed and attack penalties over a
one-minute horizon, treating 100 materials as one early wave budget.
The policy lowers the reserve only after improvement on a separate
completed game with usable payment traces. It preserves a minimum of
50 materials where the original reserve was active. The cap also applies to the extra
interest allowance in the item and reroll checks. Base reroll costs, limits
and weapon safeguards remain in force. Actual purchase opportunities
and future enemy pressure may differ from the comparison.

## Space to dodge

The run ending on wave 14 recorded four consecutive hits near the right
wall. The next comparison tracked the fraction of surviving steps within
60 world units of a boundary. The additional actor trained on 128,000
starts from waves 7–12 and used an edge cost of 0.55 inside the universal
reward. It retained the existing observation vector and action head. The
fast simulation accounts for each actor's learned path coefficients
separately when fitting its approximate logits.

A [paired check](../models/arena/streamer/space-check/confirmation.json)
used 169 snapshots with six seeds each. The candidate reached 93.39%
survival versus 92.11% for the incumbent and 91.91% for the leading
candidate from the full-wave comparison. The paired check placed more
weight on waves 13–14. These comparisons share some source games.
See the [final movement selection](../models/arena/streamer/20261229-003949-dtlwfi4w/final-selection.json).
The numerical model uses simplified reinforcements on later waves.
It cannot reproduce a complete elite or boss encounter.

## Pricing recovery

The next game ended on wave 13 with no life steal or regeneration. The shop
now estimates life recovered from the number of Slingshots and their nominal
moving attack rate, assuming 1.5 landed hits including bounces per shot and
up to 30 injured seconds. These are simulator assumptions. The estimate
discounts stacked healing and samples uncertainty about missed shots.
The distribution of damage relative to max HP uses recorded training games
at adjacent waves. Early deaths truncate the observed loss. The value model
runs through shop 19 and requires a nonnegative comparison with the current
shop model and the guide on the same eligible screens.

In the [first empirical comparison](../models/arena/streamer/20261229-005658-kr39ng17/observed-recovery/shop.json)
mean value increased from 0.04505 to 0.04546 versus the previous model. The
37 comparisons exclude screens with fewer than two eligible stat choices.
The gain is small, and repeated evaluations share the same held-out games.

## Short bursts and purchase opportunities

The next wave 14 loss involved 43 HP lost in roughly six seconds, with
39 starting HP and 3 HP regained. Shop model 3 adds a three-hit survival
estimate at a range of incoming damage levels. It spreads a one-time item
price over up to four remaining waves. The first comparison lost to the
incumbent by 0.00083. Inspection showed that two costly decisions involved
items on screens already assigned to weapon purchases. The revised replay
excludes those screens, enforces the starter budget, and includes saving
cash as an option. The [revised comparison](../models/arena/streamer/20261229-011232-d5vq7331/purchasable/shop.json)
favored the new model by 0.00362 across 49 comparisons. The comparison
is exploratory because the same games informed the replay correction.

## Combining guide and model scores

The upgrade calibration compares ten coefficients for the guide score
using observed training choices and paired numerical outcomes. The
selected scores are scaled back to the previous median, so the native
refresh threshold keeps its units. The first fit selected 0.10 for
the guide term. Its [validation](../models/arena/streamer/20261229-012904-te_c61ys/mix/shop.json)
changed 3 of 49 held-out decisions and improved the mean by 0.00079
compared with the previous shop policy. The improvement is small. This
coefficient only affects upgrade rankings. The movement reward still
uses the original 0.50 and 0.40 weights.

## Projectile pressure on late waves

On waves 11 and later, the five games ending at 01:53 lost 582 HP in
total. The first contact in each damage record attributed 224 HP to
bullets and 127 HP to slash projectiles. Multiple simultaneous contacts
make this classification approximate. For Streamer, the numerical arena
mixes speeds of 200 and 500 units per second with weights 0.8 and 0.2.
It also samples 1.25 extra long-range shot attempts per second from
wave 11 onwards. This rate is an assumption about off-screen attackers.
Slashes and elite attacks remain approximations.

The [exploratory check](../models/arena/streamer/shot-check/confirmation.json)
compared the previous incumbent and a model fit on 57,600 late-wave starts
using four prior games. On 210 snapshots from one other game with three
seeds, 10-second survival went from 94.29% to 94.76%. Mean damage fell
from 5.63 to 3.97 HP. Mean kills fell from 44.77 to 43.17 and collected
materials from 12.56 to 11.83. Survival through wave 10 was unchanged.
The same game informed the projectile assumptions, so this is an
exploratory comparison. The ordinary seven-model selection for the 01:57
game stayed in place.

In later training windows that have samples from wave 11 or beyond, an
extra 57,600-start fit focuses on those waves. Four of the seven fits use
a separate penalty per projectile that actually removes HP. The penalty
is part of the 0.50 universal reward. Every candidate faces the same
unpenalized comparison on the latest completed game. The viewer display
reports the training penalty during fitting and projectile hits per
10-second episode during evaluation.

## Ranking more than one snapshot replay

On wave 14 of the three recorded hordes ending by 02:09, 28 of 141
sampled positions were within 150 units of a wall. Contacts there
accounted for 201 of 235 HP lost. Contact positions are more frequent
during crowding. This association alone does not identify the benefit
of moving inward. An experimental 150-unit penalty lost to the incumbent
on overall survival, 83.47% versus 83.68% over 1,440 paired starts,
and was excluded from play.

The [six-seed replay](../models/arena/streamer/20261229-015729-sm3vdnmu/additional.json)
ranked two unused fits above the one-seed winner. Later windows give
up to two unselected fits one more opportunity, based on the highest
overall score and the highest survival from wave 11 onwards. Each must
come from the immediately preceding window. Every model sees the latest
game with three common seeds. For ten models, the next thirteen pairs
of seeds compare the leading challenger to the incumbent, keeping the
total at 56 full-model evaluations. The final selection still requires a
higher score and a survival decrease no larger than 0.2 percentage points.
Each model resumes the same frozen 1× gameplay if selected.

## Observed shot speeds

Through the wave 11 loss at 02:22, wave 11 combat snapshots recorded 197
incoming shots at speed 200 and 37 at speed 600. Wave 13 gave counts
of 327 and 14. All 98 wave 14 records showed speed 500. These observations
are repeated exposures. Assuming similar path lengths in view, weight the
counts by speed to estimate arrivals. Fast shots then represent 36.0% on
wave 11 and 11.4% on wave 13. Among logged bullet contacts with matching
projectile tracks, the fractions at 600 were 7/16 and 1/8. All seven
tracked wave 14 bullet hits traveled at 500. Counts are small. The next
freshly compiled arena uses these wave-specific arrival mixes, while
keeping actual projectiles and velocities from the starting snapshot.
Each action's path inputs saturate at one as in the game bridge.

## Healing on hit

The numerical model reads the character's recorded life steal percentage.
A landed hit, including a bounce, can restore one HP up to the health cap.
The approximate 100 ms cooldown rounds up to three simulation ticks.
The arena uses an independent random stream for this check. One extra
input column carries the percentage for Streamer. Earlier numerical
libraries continue to read their original 192 columns. The live network's
input and timing are unchanged.

A [recorded-action replay](../models/arena/streamer/healing-replay/check.json)
compared eight common seeds over 647 complete, overlapping 10-second
intervals on waves 11–14 with positive life steal in four games. Observed
healing averaged 5.91 HP per interval. Simulated healing rose from 0.08
to 2.65 HP. Mean absolute error fell from 5.96 to 5.40 HP overall, with
lower error in two games and higher error in two. The observed totals
also include pickups. Real fights have different hit counts and incoming
damage, so this measurement does not isolate life steal or predict wins.

## Wave timing and Slingshot upgrades

Waves 11–14 now use ten-second arrival buckets when the preceding
shop already announced an encounter type observed in the logs. For
example, the wave 14 horde uses 4, 8.5, 12.9, 19.8, 20.3 and 21
arrivals per second. Starts spanning two buckets use a time-weighted
mean. The training rows use a five-second mean, including for the final
longer training generations. Evaluation uses the ten-second mean.
The score normalization remains constant within a wave.

The next replay uses a second additional input column for average
Slingshot tier from the last shop exit. An upgrade adds a possible bounce,
with 70% damage retained per bounce. This is a numerical approximation
using mean damage, one nearest target and a shared firing clock. The
late-wave reinforcements reflect distinct visible enemies, which overcounts
long-lived or nearby threats. A surviving pursuer gets a ten-unit push on
a direct hit in waves 11–12. In these games, median radial closing speeds
between successive observations were 151 units/s with intervening damage
and 266 without. The second group had just 14 measurements.

[Replaying logged actions](../models/arena/streamer/horde-replay/check.json)
from five games, with eight shared seeds and 580 overlapping ten-second
intervals, gave these mean absolute errors per interval.

| Quantity | Earlier arena | Arrival rates only | Updated arena |
| --- | ---: | ---: | ---: |
| Damage taken (HP) | 27.59 | 27.07 | 22.41 |
| Healing (HP) | 5.70 | 5.73 | 5.33 |
| Kills | 50.22 | 50.34 | 31.81 |
| Materials | 22.09 | 22.16 | 19.39 |

The same games informed calibration. The simulation starts with the
nearby enemies, then uses different future spawns. Recorded actions can
lead to early death under that different future. In wave 14 the recorded
intervals averaged 109 kills and 11.9 HP lost, versus 59 kills and 32.6
HP lost in replay. These figures measure replay error, not policy gains.

## Warnings and late-wave comparisons

On waves 12 and 13 a snapshot reporting an attack warning supplies one
delayed sweep in the numerical simulator. The approximate hitbox is 273
by 28 world units at its widest point. The sweep is active for three
simulation ticks after six warning ticks. The starting count gives no
exact position. The simulated center and direction are sampled, with
a bias toward the player's projected path. The recorded-action check
found [repeated synthetic attacks](../models/arena/streamer/warning-replay/repeated.json)
overstated damage. With [one sweep per flagged start](../models/arena/streamer/warning-replay/check.json),
mean absolute HP loss error changed from 28.85 to 29.33 on wave 12 and
remained 14.97 on wave 13. This supplies exposure to a missing attack
type at a small cost in replay accuracy.

A third auxiliary column marks the warning. The compact numerical
actor can now learn responses to the nearest indicator using existing
observation positions 733 and 734. The full model and action timing are
unchanged. Four profiles explore responses and three keep the previous
indicator weights. The common full-actor comparison includes these starts.

A short game can omit late threats entirely. Once two prior games have
reached wave 13, exclude the most recent of the deepest games from the
current fit. Reserve up to 72 of 240 paired starts from waves 11 onward
in that game. The latest completed game supplies at least 70% of starts.
Keep the whole-sample selection criteria and reject candidates that lose
more than 0.5 percentage points of survival on the latest game alone.
The older session can have contributed to an earlier model, so distinguish
the latest-game comparison from the combined one.

## Stationary-income swap

An extra offline candidate used 128,000 simulated starts, varying the
existing stop bias, health, persistence and path response coefficients.
It valued materials at 0.94 of the character term. Over [1,440 paired
10-second starts](../models/arena/streamer/bank-check/results.npy) from
two excluded games, stationary income rose from 0.005 to 1.70 materials,
but pickups fell. Total materials collected fell from 13.73 to 12.78,
with unchanged 88.6% late-wave survival. On [246 paired starts with
200–231 materials](../models/arena/streamer/bank-check/high.npy), total
collection fell from 16.60 to 14.86 and survival from 90.2% to 86.6%.
These are six repeats on 41 recorded frames. Neither set establishes the
value of a substantially larger reserve. The experiment stayed offline.

## Crowded movement training

At 03:17 three different Pursuers dealt 16 damage each in a second.
The fast training pass only used the two nearest enemies in its contact
channels. In a [comparison](../models/arena/streamer/20261229-030854-ohhc327h/contact-comparison.json)
on 120,244 simulated frames, replacing the full actor's contact input
with just two threats changed its top action in 7.57% of wave 11 frames
and 18.78% of wave 14 frames. Among wave 14 frames showing at least 20
enemies, the difference was 22.59%.

The fast fit now sums contact exposure from every enemy within its
reachable distance over 0.8 s. The maximum relevant distance equals
contact radius plus 0.8 times the sum of the two speeds. Testing all
directions inside this bound and clipping the sum at one reproduced
the [full contact channels](../models/arena/streamer/20261229-030854-ohhc327h/verified-contact-comparison.json)
within absolute tolerance 0.000001 and relative tolerance 0.00001 on
all 120,244 frames. Other approximations remain. This measured feature
agreement, not a survival improvement. A short timing sample rose from
1.71 to 2.34 seconds for 28,672 starts. From wave 14 onwards, the window
uses a batch of 70 for the six full-wave fits, with 1,401,600 training
starts including the late-wave fit.

## Storage and checkpoint identity

Later fits save the 9 by 32 action-head changes and observation indices as
a small NumPy archive beside the metrics for each candidate. Its base is
always a full archive referenced by its path and digest. Keep that base
with the candidate. The comparison checks both files, applies the saved
changes to the original weights and verifies the digest of every policy
tensor. A promoted candidate is exported to a standalone full archive
and loaded again for an identity check before it can be used by the game.
Older full checkpoints remain readable. A reconstruction check against all
seven full candidates from the 03:08 session reproduced every policy hash.
Together the seven update files used 20,482 bytes beyond the common base.

## Recorded sweep trials

Elite placement changes by game. Use warning flags from any observed
wave. The [short replay](../tools/launch/streamer_warnings.py) separately
uses actual delayed rectangles from pre-contact records in completed
Streamer games. It starts at the earliest retained frame and approximates
nearby enemies, incoming shots and previous motion over 375 ms, with five
collision checks per simulation tick. Only the warning centers are
available as inputs for the two learned directional coefficients.
The recorded future sweep geometry supplies the contact outcome. No
scripted action or correction is added during play.

The reward gives 0.50 for avoiding all hits and 0.40 for kills up to
four. Scores for 27 pairs of coefficients use eight common seeds. Two
other games are reserved for the short test, with 32 repeats on each
situation. Only a positive score change with no decrease in the no-hit
fraction qualifies a model for the ordinary ten-second comparison. The
short tests exclude the latest game and the reserved late-wave game.

The first [diagnostic](../models/arena/streamer/slash-check/result.json)
used 44 training situations and ten test situations. On these deliberately
difficult starts the no-hit fraction rose from 28.75% to 29.38%. The
two held-out games disagreed about the direction of the effect. A further
[comparison](../models/arena/streamer/slash-check/new-comparison.json)
gained one survivor among 1,200 ordinary ten-second trials. The sample
is small, and the training screen counts these short simulations separately.

## Replaying damage incidents

Ordinary ten-second starts contain many quiet moments. In the first
[incident check](../models/arena/streamer/20261229-043409-v3e0f6pp/incidents.json)
the selected actor survived 99.17% of the ordinary screening starts. It
avoided damage on 75.79% of the short trials starting just before logged
hits. The 11 models ranged from 67.86% to 81.75% on that second measure.
The test used 21 recorded situations from two games with 12 repeats each.
The same situations are easy to overfit. The results describe exposure to
damage over 375 milliseconds, not the chance of winning a game.

Future comparisons replay damage incidents from wave 10 onward in the
same two games used for ordinary evaluation. Each distinct incident
contributes one percentage point to the total weight of the short score,
capped at 20%. Repeats use shared seeds and add no weight. The rest of the
score comes from ordinary starts. The training screen shows the number
of incident starts and the fraction of their trials ending unhurt. A
challenger must maintain that fraction on fresh seeds and meet both
ten-second survival checks before replacing the incumbent.

## Pricing persistent upgrades and structures

The calibration now compares the same upgrade immediately and up to six
shops later, through shop 10. It gives equal weight to both simulations.
The projection assumes two additional max HP and up to one more Slingshot
per shop, capped at six Slingshots. The number of opportunities to heal
on hit can rise considerably as those weapons accumulate. The shop fits
the weight on projected recovery jointly with the guide coefficient.
The first [comparison](../models/arena/streamer/20261229-044753-or620tjy/shop.json)
chose 0.6 for projected recovery and changed 15 of 157 held-out decisions.
Mean simulated value increased from 0.045658 to 0.045736.

Streamer gains two armor per structure. Turrets, landmines, gardens and
Tyler have no flat armor stat on their item cards. Across 18 games, the
old guide returned zero for all 73 observed instances affordable with a
50-material cushion. Several screens repeat the same offer. For known
items the new shop appraisal checks the named spawning effect, then adds
the value of two armor to a private copy of the card. The original game
offer, purchase action and native effects stay intact. A previous model
gets its original appraisal on exactly the same screen for comparison.
The shop reports how often it selects a structure in the held-out data.

## Stationary payments over consecutive waves

Ten-second starts excluded the first three seconds of each wave and
treated all cash balances independently. That undervalued a full stop at
the start of a wave. The new comparisons also use complete openings. The
linear head can learn from normalized time left, wave number, balance
and the previous stop action. Each credit requires one uninterrupted
second of zero displacement. Moving retains the character's 40% damage
and attack speed bonuses. The controller and the shared 9% cap are
unchanged.

The [first trial](../models/arena/streamer/20261229-044753-or620tjy/ability-test.json)
tested six changes against the incumbent on five sets of eight wave
openings, resetting cash to the observed balance at each opening.
The chosen fit added 27 times time remaining, minus 54 times wave
fraction, plus 14 times the previous idle indicator to the idle logit.
The first [linked replay](../models/arena/streamer/20261229-044753-or620tjy/linked.json)
carried balances through the recorded purchases over eight waves. It used
three games and three seeds per game. Mean materials rose from 383.7
to 416.6, of which stationary income rose from 1.0 to 29.7. These
games were also in the initial comparison. Their spending traces left
no difference between reserve caps when paying every bill first.

The [joint comparison](../tools/launch/streamer_income.py) tries six
movement adjustments with reserve caps of 50, 100 or 210 in shops 5–7
after obtaining six Slingshots. Each simulation carries its balance
forward and defers purchases that would breach the reserve. The next shop
charges the unpaid amount. The model discounts damage by 10% per 100
unpaid materials up to a 50% discount. This sensitivity assumption
approximates missing equipment. Extra spending gets no assumed combat
bonus. The model reuses recorded weapons and opening HP. These are
approximations of spending opportunities, not exact shop inventories.

The universal reward values survival, fraction of waves cleared and
damage taken. The character reward values materials after shortfalls
and kills. Materials include each credit once. Three recent games
are reserved for two repeated comparisons each. A challenger must improve
score without losing overall income or survival against the previous
deployed model. It must also preserve the late-wave and imminent hit
checks. If the adjustment fails, the last tested specialist stays in use.
The independent shop model can still improve.

The real run starting at 05:04 recorded 72 likely payments worth 82
materials over waves 1–8, versus two payments worth 3 materials the
previous game. Total wallet gains in combat were 603 and 472 materials.
These estimates agree under both timing tolerances. Simultaneous pickups
can still confound individual credits, and the games used different shops
and enemies.

## Moving pillar warnings

The 05:04 game ended on wave 14 with four pillar hits in 6.7 seconds.
Each warning appeared in the ten nearest indicators about 0.23 to 0.30
seconds before activation. The short replay had only considered sweeps.
It now projects each visible pillar at its recorded velocity and checks
overlap between its 23-unit circle and the 21-unit player during its
0.14-second active period. A 10-unit vertical adjustment to the two
relative origins increased detection on recorded paths from 20 to 22
of 22 impacts. Positions after the last observed frame use its velocity.
This measures sensitivity on known hits. There was no negative sample
for estimating false positives.

In the [first short test](../models/arena/streamer/20261229-050400-4y2w088w/sweeps.json),
the selected warning response improved the fraction ending unhurt from
42.50% to 61.88% over 320 paired simulations. The ten distinct starting
situations came from two held-out games and included mixed threats.
Final movement and income checks can still reject this candidate.

## Results after using Streamer's abilities

The first two games using both the stationary-income adjustment and
structure appraisal reached waves 17 and 18. In the first one, four
turrets raised armor from 2 to 10 by wave 17. In the second, two
turrets raised armor from 0 to 4 by wave 12. The first 20 games before
the income adjustment reached wave 14 at best. These games have different
weapon draws and encounter schedules, so this comparison cannot isolate
the individual effects of the two changes.

The second game had 30 likely stationary payments on waves 5–8 versus
three on waves 9–18. Combining them made a single 834-material reserve
look useful in the overall test, even though it reduced late-wave
value. The [separate estimate](../models/arena/streamer/20261229-054017-vkrfrvjw/split-reserve/shop.json)
uses payments from wave 9 onward when at least two games cover that period.
It selected 50 materials for normal shops. The eight-wave comparison can
still raise the cap in shops 5–7.

All six hits in the final wave 18 encounter came from groups of four
simultaneous slashes. The existing policy receives the ten nearest
indicator positions. The [group fit](../models/arena/streamer/20261229-054017-vkrfrvjw/group-fit.json)
tested 36 linear updates to the nearest four positions, using 18 earlier
incidents. On six wave 18 incidents, repeating each twelve times, the
unhurt fraction rose from 31.94% to 83.33%. No new inputs or control
rules were added. The [final check](../models/arena/streamer/20261229-054017-vkrfrvjw/indicators.json)
covered 57 mixed incidents with twelve seeds per incident. The change
raised the unhurt fraction from 63.45% to 84.65%. Survival on 376 paired
ten-second trials increased from 97.07% to 97.87%. The samples overlap
earlier evaluations and should be treated as development results.

## Attack and income objective on 29 December

The requested priority is a real Danger 5 clear. Through wave 14 the
arena pays only for kills, pickups and income. A death ends the available
earning time. It carries no separate penalty. There is no early reward
for remaining HP, avoiding hits, time alive or reaching a wall.

For a horizon of T seconds, let K be kills, M the wallet increase and I
the stationary credits included in M. Divide totals by T times the wave's
expected arrival rate, with a floor of 1.5 enemies per second. The
universal term mixes K and M − I. The Streamer term mixes M and K.
The six swaps vary the two mixing coefficients and the weight for finishing.
Starting at wave 15, one sixth more of the universal term shifts to
finishing the interval each wave. Wave 20 replaces that term entirely
and pays the character term only for kills. There is no subsequent
shop before the clear. The only recorded wave 20 is included in training,
reserving a separate deep game and the latest game for comparison.
Once two final fights exist, one can be reserved for comparison again.
The 0.50 universal and 0.40 character weights stay fixed.

The linked eight-wave score values kills, pickups and the net materials
left after missed bills and tied cash. Checkpoints compete on 65% linked
opening score and 35% later score. Losing some survival probability
does not veto a higher score. A separate indicator fit uses late attack
examples. The regular shop learns offensive power and economy first,
with durability targets phased in over the final six shops. The external
verification of a full clear, the 9% action limit, fixed live weights
and normal game physics are unchanged.

The [first aggressive intermission](../models/arena/streamer/20261229-074314-50ak2qwp/refit-1798502098188979397/income.json)
completed in 144.19 s, compared with 250.11 s for the previous window.
For the rollout stage on the same game history, seven serial fits took
84.20 s for 902,400 starts. Sixteen workers took 38.65 s for 3,436,800
starts. This 8.30× throughput ratio includes changes in reward and batch
size. The initial serial pass was interrupted during model comparison.
The time for the new pass excludes that earlier work.

Across three opening games with two draws each, the selected model's
materials rose from 396.8 to 424.2, including stationary income rising
from 26.7 to 37.3. Kills fell from 944.5 to 935.8. Five of the six
openings reached the end of wave 8, down from six. Across 588 paired
late ten-second trials the deployed actor averaged 22.35 materials
against 19.38. Survival went from 89.29% to 85.03%. These are linked
and overlapping simulations, so the scores cannot establish a win rate.

The expanded schedule targets six sets of 1,600,000 positions plus
400,000 late positions on this 16-thread PC. The odd multiplier in
`reset` permutes the 24-bit cell indices. Each fit continues at the next
offset. A shared bitmap counts the distinct returned cells across all
seven fits. The window writes the count and measured time to
`throughput.json`. Closed-loop comparisons run the full frozen actor
in separate CPU processes with common seeds and ordered reductions.

The shop can use the installed Mesa Vulkan drivers through isolated
ModernGL processes. The project Python is preferred when it has ModernGL.
This PC also has the package in the local nano-code2video environment.
Each available GPU evaluates 262,144 common Monte Carlo draws per offer.
The coordinator checks a subset of scores on the CPU with the same draws
and excludes a device on failure. When neither device is available, the
original CPU path uses 2,048 draws per offer. Independent CPU draws
remain in use for calibration and evaluation. The shop count measures
offer and draw combinations, separate from combat starts.

### First ten-million-position pass

The first aggressive [real game](../models/live-linux/20261229-075731-89qe2evc/verified-game.json)
gained 597 materials before shops across waves 1–8. The previous four games
using the same earlier movement checkpoint gained 465, 482, 504 and 474.
This is a 24.1% increase over their mean. The stationary credit estimate
rose from 40.5 to 88, or from 39.75 to 86 with the tighter matching window.
Pickups can coincide with a payment. The last combat sample in each wave
gave 959 total kills versus 968.25 for the earlier four. This run ended
on wave 12 after two Mantis hits and a chaser hit in around 1.2 seconds.

The [next movement fit](../models/arena/streamer/20261229-075731-89qe2evc/throughput.json)
verified 10,000,000 distinct player cells in 118.89 seconds, including
setup between profiles. The native fits alone averaged 85,926 starts/s,
8.02 times the original serial rate. Sixteen workers were enabled. A
six-second sample measured 11.16 CPU cores in use by the training service.
Splitting the 500-start tasks into five blocks and scheduling later
waves first then increased throughput in a separate, fixed-head replay
from 127,433 to 140,859 starts/s over 300,000 starts per configuration.
Both used the same seeds and produced identical cells and metrics within
1e-10. This scheduling change applies from the following training window.

The [shop fit](../models/arena/streamer/20261229-075731-89qe2evc/shop.json)
used Radeon and RTX 4070 compute for 3,342 offers times 524,288 draws.
Both GPU checks agreed with CPU means to within 2e-9 on sampled offers.
The two models made identical choices on 274 independent CPU checks.

On [3,840 paired ten-second movement comparisons](../models/arena/streamer/20261229-075731-89qe2evc/comparison.json)
the movement score improved 2.91%, materials increased 17.83%, kills
fell 2.61%, and survival fell from 98.15% to 97.60%. The separate
[joint selection](../models/arena/streamer/20261229-075731-89qe2evc/income.json)
compared the complete actors. The six linked openings raised average
materials from 382.5 to 468.2 and kills from 855.2 to 877.8. Among
572 later ten-second trials, survival went from 96.85% to 95.80%.
The combined score rose 14.51% from 0.68084 to 0.77963. These samples
were used in model selection. Success still requires a verified game.
The [full window](../models/live-linux/20261229-075731-89qe2evc/arena-progress.json)
took 207.50 s. The [viewer screen](../models/arena/streamer/20261229-075731-89qe2evc/public-comparison.png)
showed the distinct count, comparison score and device counts.

### Credit for hits before a kill

The movement objective's second version replaces the kill signal with
60% of the previous kill rate and 40% of the useful damage ratio. Shots
and ricochets contribute at most each target's remaining health. The
denominator is the damage from firing continuously at a single target
while moving over the requested interval. This keeps the score comparable
across weapon tiers. Ricochets can lift the ratio above one. Hits on an
elite now count even when its HP exceeds the total damage the Slingshots
can inflict in one short rollout. Income and pickup terms stay unchanged.
Both actors are scored again under that objective. Absolute scores across
the two versions have different units.

The simulated actor receives the live normalized time remaining for the
observed wave lengths, including 60 seconds for waves 9–19 and 90 seconds
for wave 20. Its normalized wallet input saturates at 500 materials.
The simulation still pays interest on the actual balance. The extra
output belongs only to the offline reward measurements. The deployed
network and action interface remain unchanged.

## Elite movement and attack geometry on 29 December

The numerical arena can track two elites at once. It reconstructs their
positions, velocities, dash phases and elapsed phase times from past
decision records, including enemies beyond the old 520-unit sample. An
elite keeps a slot when the local enemy list fills up. The movement
approximations cover Croc, Mantis, Rhino, Predator, Invoker, Butcher,
Colossus, Mom and Monk. During the seventh reward swap, 400,000 of the
10 million starts use snapshots with tracked elites when available.

[Trajectory checks](../tools/launch/streamer_fidelity.py) move the simulated
player along an observed route and measure the elite's displacement error.
The simulator reads the past state at each start. The route belongs to
the check only. Overlapping starts every six ticks require one second of
uninterrupted tracking. A contact is an overlap of estimated body radii
at any point in the first half second, independent of dodge and armor.

| Sample | Starts | Mean error at 0.5 s, world units | Contacts detected | False alarms |
| --- | ---: | ---: | ---: | ---: |
| [16 development games](../models/arena/streamer/motion-f/fidelity.json) | 3,746 | 87.17 → 31.22 | 33 → 42 of 49 | 148 → 110 |
| [Five more games used in development](../models/arena/streamer/motion-g/fidelity.json) | 532 | 64.53 → 20.03 | 25 → 29 of 30 | 7 → 14 |
| [Next Mom encounter](../models/arena/streamer/motion-fresh/fidelity.json) | 49 | 9.71 → 6.11 | 1 → 2 of 2 | 0 → 0 |

Future volleys and the time of each phase transition are estimates.
Recorded warning shapes take priority at reset. The physics advances
up to 32 moving sweeps and pillars. The actor sees the nearest ten as
before. One wave 20 recording contained volleys of 10 and then 30 pillars.
Five damage events were pillar strikes and two were Invoker contacts.
Observed activation intervals were close to multiples of 1.39 seconds.
The fitted transition around 75% HP or 67.5 seconds left is uncertain.

## Replaying combat and income

The [new snapshots](../tools/launch/streamer_snapshot.py) carry up to six
individual firing clocks and damage estimates. Weapon tier comes from
the previous shop exit. Older rows retain a shared clock. New diagnostic
records also retain the distant part of the bridge roster and up to 32
material positions. Historical games still require synthetic distant
enemies. [Reinforcement parameters](../native/streamer_roster.h) use
first sightings, with lower estimated shares for long-lived enemies.
Ten-second arrival buckets use only the wave, time left and a previously
revealed horde schedule. Damage, effective range, knockback, ricochets,
double materials and weapons changing between motion and a full stop
remain approximate. The simulation omits detailed tower fire, healing
zones, fruit and the flight time of friendly projectiles.

The [paired replay](../tools/launch/streamer_replay.py) uses the same
starting observations and recorded movement inputs in both libraries.
The reference is the archived 299-float library from the 08:22 game,
which already included the elite motion changes. Sum damage events
after the start through the last tick to avoid negative loss on level-up.
Average predictions over eight seeds for each start before measuring
absolute error. Actual rates are scaled to the requested duration.
Only complete intervals contribute to these errors.

| Mean absolute error per 5 seconds | Earlier arena | Revised arena | Reduction |
| --- | ---: | ---: | ---: |
| HP lost | 7.67 | 2.99 | 61.0% |
| HP restored | 0.47 | 0.32 | 31.1% |
| Kills | 6.31 | 3.44 | 45.5% |
| Materials gained | 5.88 | 5.16 | 12.4% |
| HP lost with an elite | 14.58 | 11.87 | 18.6% |

[Six comparison games](../models/arena/streamer/physics-check-final/replay.json)
gave 2,418 overlapping windows, 125 with elites. They are separate from
the 16 games used for the reinforcement table, but were inspected during
development. Mean predicted HP loss was still 3.12 versus 0.72 in the game.
The [one-second check](../models/arena/streamer/physics-check-1s/replay.json)
found a 4.9% increase in wallet error and a 1.8% increase in healing error.
In [one wave 20 calibration game](../models/arena/streamer/physics-late-c/replay.json)
33 overlapping windows gave HP loss error of 19.32 → 10.93 and kill
error of 13.61 → 6.71. No independent wave 20 test was available.

The [separate fatal sequences](../models/arena/streamer/physics-last-hits/replay.json)
end at the fatal tick in seven games. The revised simulator reproduced
death in 27 of 56 trials versus 43 previously. These are repeated draws
from seven known losses. A generally more lethal simulator also predicts
more deaths in this subset. Random spawns and generated warning positions
can change the outcome even when the recorded controls are identical.
Neither measure estimates a real win probability.

After each fit, replay.json in its output directory records the latest
game's errors. During evaluation the viewer screen reports five-second
errors for HP lost, kills and materials. These measurements are excluded
from training and checkpoint selection. The live actor stays frozen.

### First measured training pass

The [Colossus fight](../models/live-linux/20261229-083408-1m2pywx4/match-001/combat.jsonl)
showed up to 32 pillars moving at 150 world units/s early in the wave.
The next pattern was an 18-pillar ring of radius 200 moving together
at 300 units/s along the line from Colossus to the initial cast point.
The revised forecast approximates the switch at 40 seconds remaining.
With that update the [seven endings](../models/arena/streamer/physics-combined/replay.json)
produced 30 deaths in 56 replays. The six-game comparison still had
2.99 HP, 3.44 kills and 5.16 materials mean absolute errors to two decimals.
The [public video frame](../models/arena/streamer/20261229-083408-1m2pywx4/public-replay.png)
shows the separate 642-window replay of the most recent game.

The [fit](../models/arena/streamer/20261229-083408-1m2pywx4/throughput.json)
used 16 workers for 96.59 seconds, including 400,000 elite starts.
All 10 million initial player cells were distinct. The [completed
intermission](../models/live-linux/20261229-083408-1m2pywx4/arena-progress.json)
took 190 seconds. The [final comparison](../models/arena/streamer/20261229-083408-1m2pywx4/income.json)
selected ability.zip at a combined score of 1.35991 versus 1.24968.
The 8.82% gain was driven by materials across eight simulated opening
waves, up from 1,028.8 to 1,277.2. The previous shop ranking remained
in place with an opening reserve of 210 for waves 5–7. In 732 late
trials, ten-second survival moved from 92.90% to 92.76%. The separate
short contact checks went from 82.25% to 77.25% unhurt. These results
measure the final combined policies, which differ from the intermediate
movement comparison. The 08:52 game loaded the selected frozen actor.

A subsequent [wave 16 calibration](../models/arena/streamer/physics-wave16/replay.json)
added late horned bruiser spawns for future builds. All four recorded
games first showed them with less than 30 seconds remaining. Of the
four trajectories, one included a strengthened variant. The estimates
of 1.25% horned reinforcements including 0.10% strengthened are approximate.
Across 196 five-second wave 16 windows, mean loss was 1.89 HP in the game
and 1.87 in the updated simulation. Mean absolute error was 2.63 HP.
The updated reinforcement table was added after the 08:48 fit started.

### Wave 18 Colossus correction

In the 09:06 game on December 29, Colossus dealt one 16 HP contact
hit. Eleven pillar hits accounted for 120 HP, including the final hit
with 11.43 seconds left. Streamer started with 55 HP and healed 81.
The 18-pillar moving ring was already visible at 49.5 seconds left and
57.8% boss HP. Another fight still had scattered pillars at 35.6 seconds.
The simulator now uses an estimated transition at 60% boss HP with a
35-second fallback. It retains the traversing motion in the final
15 seconds. Both values approximate the observed transitions.

The [paired replay](../models/arena/streamer/colossus-phase-check/colossus.json)
uses the previous 09:06 library and 12 shared random seeds per start.
For wave 18, 184 route samples gave mean 0.5-second position error of
55.29 → 19.31 world units. In 43 overlapping five-second windows,
HP loss error fell from 14.69 to 9.34. In four earlier fights the same
error fell from 14.87 to 13.54 across 158 windows. The new version
reproduced the final death in only 2 of 12 draws, up from zero.
All five fights informed calibration. The offline pass immediately
after this death had already built its simulator before the correction.

### Continuous campaign evaluation

The training window now ends with a separate [20-wave check](../tools/launch/streamer_campaign.py)
on the selected frozen actor. It does not change either model or the
checkpoint ranking. Eight seeded campaigns start with 30 materials,
10 HP and one Slingshot. For each living actor the next wave gets
its computed balance, uncollected bag, weapon tiers and stat changes.
The timer runs for 20 to 60 seconds on ordinary waves and 90 on wave 20,
for at most 1,050 seconds per run. A death ends that run. Defeating both
final bosses also ends the last wave. Each wave separately gets four
isolated trials from the recorded opening build. These never revive a
campaign or count toward its clears.

The only complete route available for the first evaluation was
[the 06:32 game](../models/live-linux/20261229-063241-sic7ekea/verified-game.json).
The route fixes level and crate opportunities, prices, order of offers,
elite types and horde waves. The simulator pays actual purchase and
reroll costs. An unaffordable reroll prevents using offers behind it.
Combining requires a matching weapon and the same six-slot limit.
The replay includes harvesting, healing at the next wave, +2 armor
for an acquired structure, and the moving attack and stationary income
effects. The active abilities of structures, actual XP progression and
new shop decisions under a different balance are still approximations
or absent. Only an opening build and the two boss appearances were
observed for the last wave. Its full duration is extrapolated.

The [first intermission report](../models/arena/streamer/20261229-094703-4q7gvo24/campaign.json)
used seed 317024. Mean waves cleared was 12.125, best 13, with no
continuous wins in eight runs or standalone final clears in four trials.
The check took 23.8 seconds of the 216-second window. The preceding
[selection](../models/arena/streamer/20261229-094703-4q7gvo24/income.json)
kept the prior policy at 1.23749 versus 1.23546 for the challenger.
Use `python -m tools.launch.streamer_campaign <new-output-directory>`
with the same environment as the training window to repeat the check.
The JSON report records the actor hash, arena hash, seed, route,
per-wave entries, transactions, HP lost and restored, and boss HP.

### Pursuit, dashes and wave 19

In [the 09:34 loss](../models/live-linux/20261229-093441-9gnrx_lr/verified-game.json),
three Pursuer contacts took 17 HP each on wave 11. The updated arena
starts them at 150 units/s with 45 units/s added per second and suppresses
acceleration under repeated hits. The [route check](../models/arena/streamer/pursuit-b/pursuit.json)
gave one-second mean error of 34.98 → 17.82 world units over 89 unchanged-HP
tracks. It uses interpolated player movement and excludes simulated gunfire.
It reconstructed two of the three contacts. The final approach stayed about
8 units outside the contact threshold. On the same 15 games the next
[Bruiser and Slasher revision](../models/arena/streamer/bruiser-a/replay.json)
reduced five-second damage MAE from 4.356 to 4.053 HP across 7,956 windows.
The Croc [motion check](../models/arena/streamer/croc-fit/fidelity.json)
gave 107.02 → 103.36 units at one second on the subsequent wave 18 fight,
with 15 of 17 half-second overlaps detected, down from 16.

On wave 19 of the [09:47 game](../models/live-linux/20261229-094703-4q7gvo24/verified-game.json),
the final Pursuer had 1,547 maximum HP and 40 raw contact damage. A normal
one had 619 and 32. Simulated Buffers now strengthen nearby enemies once,
using 16 observed transitions in 52 Buffer-seconds. Late reinforcements
include Pursuers from 35 seconds remaining. Paired Tentacle attacks spread
at 1.6 radians with velocities of 300 units/s. A 1,068-float snapshot adds
slowing and projectile piercing to the existing 1,066-float prefix.
Archived builds can still read their own prefix.

The [paired simulator comparison](../models/arena/streamer/wave19-b/replay.json)
against the library used for the 10:05 pass averaged eight draws per
start. Across 8,755 overlapping five-second windows in 16 games, HP loss
MAE was 4.154 → 3.885. Across 694 elite windows it was 12.763 → 11.042.
The two games reaching wave 19 both informed calibration. Their 99 windows
gave 12.477 → 10.221 HP error and 5.05 → 6.14 kills error. Neither version
reproduced the final death in eight draws starting four seconds before it.
These overlapping observations do not constitute independent win trials.

### Input timing audit

The [timing comparison](../models/arena/streamer/command-test/motion.json)
checks 8,752 complete windows. The player moves under the commands accepted
at 60 Hz. Enemies and attacks still advance at 24 Hz. Windows with gaps in
the acknowledgements are excluded. Displacements are labels for the movement
check only. In empty worlds with fixed initial speed, mean endpoint error
at five seconds fell from 43.67 to 3.49 world units, and median error from
36.82 to 0.75. With combat enabled, HP loss MAE changed only from 3.883
to 3.862. Both results go into the intermission replay report. The timing
audit supplies no labels to the actor, reward fit or selection process.

### Combined calibration and residual errors

The [second training window](../models/live-linux/20261229-100841-efmdyhoe/arena-progress.json)
finished in 218 seconds. It used the updated reinforcement, piercing and
slow models and ran 10 million starts. The candidate scored 1.22355
against the retained policy's 1.29669. The eight continuous evaluations
averaged 12.375 waves cleared with zero wins. Four standalone wave 20
attempts lasted 30.3 seconds on average with zero clears. Late ten-second
tests had 97.18% survival across 568 trials. The large difference between
short tests and campaigns is one reason to show their denominators separately.

The following changes were made after that build. In the late Croc phase
the release of a dash casts ten stationary pillars on a radius of 250
world units around the player. The measured lead time was about 0.52 s.
This fixed missing attack geometry. Its [separate check](../models/arena/streamer/croc-ring/replay.json)
raised elite damage MAE from 14.30 to 14.55 HP across 313 elite windows,
so its presence alone did not resolve the excess damage prediction.

The [healing turret check](../models/arena/streamer/healing-spatial/replay.json)
uses 3 HP within 500 range every 2.5 seconds with a random initial
phase. The estimate uses the 06:32 game's 78 turret contacts in 648
seconds. Later snapshots can identify the likely turret from prior contacts.
If the location is unknown the simulator samples one of the recorded towers,
or samples a location in the map at wave start. The current input width
is 1,086 floats. On 249 elite windows, healing MAE fell from 4.14 to 3.70 HP.
Across all 2,283 windows it rose from 1.15 to 1.17 HP. On the single last
wave it rose from 3.36 to 4.45 HP. Healing coverage is still approximate.

The [combined comparison](../models/arena/streamer/combined-1023/replay.json)
uses the simulator built after the 09:34 game as the reference. Eight
matching seeds were averaged for each five-second start. The 9,144 windows
overlap. The [uncertainty estimate](../models/arena/streamer/combined-1023/uncertainty.json)
resamples pairs of entire games 4,000 times, weighting by valid windows.
The interval describes variation within this set, which includes calibration
games. It cannot establish a change in actual win probability.

| Five-second absolute error | Before | After |
| --- | ---: | ---: |
| HP lost | 4.45 | 3.86 |
| HP healed | 0.79 | 0.77 |
| Kills | 4.21 | 4.13 |
| Materials | 6.15 | 6.01 |
| Wave 11 HP lost | 5.44 | 5.29 |
| Wave 18 HP lost | 9.80 | 7.31 |
| Wave 19 HP lost | 13.38 | 10.26 |
| Wave 20 HP lost | 10.93 | 9.97 |

All 17 games had lower overall HP loss error. The reduction was 0.592 HP
per five seconds, with a 95% bootstrap interval of 0.431 to 0.739 HP.
Mean predicted loss of 4.25 HP still exceeds the measured 1.48 HP.
The current method reproduced the final wave 11 death in three of eight
replays. The two wave 19 games and one partial wave 20 game are especially
small samples.

## Streamer arena checks on 29 December, 10:25–10:52 HKT

Before the next changes, the [frozen campaign](../models/arena/streamer/campaign-d/campaign.json)
averaged 13.125 waves cleared across eight runs with a best of 16. No run
won. Four additional independent wave 20 checks averaged 31.81 seconds
and had zero clears. The same actor and seed with the
[wave 11 revision](../models/arena/streamer/campaign-e/campaign.json)
averaged 13.0 waves with a best of 18. A change in simulated difficulty
can move those numbers even with identical weights.

### Encounter timing and the physical enemy count

Four recent non-horde wave 11 recordings show Pursuers in groups near
elapsed seconds 2 and 7, with another near 4, repeating every ten seconds.
Chargers first appear around 6 seconds, flies around 13 and Spitters
around 26. Rollouts now advance that schedule from the recorded wave
clock. Hordes add Chasers and basic enemies. Short probes with arrivals
disabled still work. Most flies retained their heading for at least a
second. Shots at 200 units/s appeared near wounded living flies.
Impacts trigger a randomly directed shot with an estimated half-second
cooldown. Spitter shots travel at 600 units/s.

On [763 paired wave 11 windows](../models/arena/streamer/w11-flight/replay.json),
the changes reduced five-second HP loss MAE from 5.29 to 3.37 HP across
16 games. Fifteen games improved. Wallet MAE went from 6.21 to 6.25
materials. The two recent non-elite endings were missed in all eight
draws. Removing hit suppression increased loss error on both the earlier
and later sets, so the existing Pursuer response was retained.

The [10:21 game](../models/live-linux/20261229-102138-wh81nx8e/verified-game.json)
cleared the wave 11 Croc and died in the wave 15 horde. Four hits
removed 47 HP in 1.19 seconds, including two HP recovered between hits.
The last snapshot had 549 observed arrivals, 436 kills and 115 enemies
in the underlying roster. Only the nearest 64 supplied positions. A
120-enemy limit now accommodates the three measured hordes. Missing
positions are estimated using distant points. The public enemy-count
input still saturates at the visible count. The 1,091-float snapshot
adds horde status, roster size, estimated remaining bag and two pickup
effects to the older 1,086-float format.

The horde reaches about 36 arrivals/s late in the one complete recording.
At 24 Hz, a single Bernoulli spawn per tick cannot reproduce that rate.
Each tick now takes the integer part of expected arrivals and samples the
fraction. The horde drop estimate is one material per four kills. It
comes from 284 collected plus 29 on the field less 21 from the previous
bag over 1,124 kills. This estimate includes uncertainty from passive
income and collection. Baby Gecko and Alien Tongue effects use the
actual shop exit or the purchases paid for in the simulated campaign.
These pickup and drop adjustments are confined to wave 15 hordes.

| Wave 15 horde error over 119 five-second windows | Earlier | Updated |
| --- | ---: | ---: |
| HP lost | 5.72 | 4.08 |
| HP restored | 1.47 | 1.08 |
| Kills | 26.26 | 14.70 |
| Wallet change in materials | 9.84 | 6.02 |

The [three-game comparison](../models/arena/streamer/h15-final/replay.json)
includes the two runs used to estimate arrival rates. For the most recent
fatal interval, predicted damage rose from 3.25 to 23.63 HP against 47
observed. Neither of the two actual deaths occurred in the eight matched
replays of each ending. Unseen positions and structure attacks remain
sources of error.

### Gargoyle

The [wave 12 recording](../models/live-linux/20261229-094703-4q7gvo24/verified-game.json)
showed a ring of 20 pillars expanding at 375 units/s, then groups of
25 stationary pillars, then ordinary shots moving at 350 units/s.
The switch times of 29 and 13.5 seconds remaining approximate the
observations. The final bullet count and spread are uncertain because
only projectiles near the player were logged. The simulator now tracks
Gargoyle as the tenth elite. The recorder uses one-based elite codes
and the reference speed table uses zero-based indices. Correcting that
lookup also affects the reconstructed slow on earlier elites.

In the [wave 11 loss](../models/live-linux/20261229-103838-8pxqqykb/verified-game.json)
the final hit came from a 350-unit/s shot at 4.11 seconds left.
The [trajectory check](../models/arena/streamer/gargoyle-a/fidelity.json)
compared one-second positions on 213 overlapping routes. Mean distance
error fell from 169.35 to 64.54 units. On [five-second replays](../models/arena/streamer/gargoyle-b/replay.json)
HP loss MAE was 6.25 → 6.15 on wave 11 and 4.85 → 4.99 on wave 12.
Five of eight terminal replays ended in death with either library.

### Overall replay results

The [19-game comparison](../models/arena/streamer/combined-1051/replay.json)
uses the 09:34 build as reference. Both simulators received the same
logged actions at the same 10,109 starts with eight matching random
seeds per start. Historical replay reconstructs the older view of the
encounters. Errors are measured after averaging seeds, and the bootstrap
resamples pairs of games to retain dependence between overlapping windows.

| Five-second HP loss MAE | Windows | Earlier | Updated | Reduction |
| --- | ---: | ---: | ---: | ---: |
| All waves | 10,109 | 4.475 | 3.707 | 17.2% |
| Wave 11 | 865 | 6.022 | 4.041 | 32.9% |
| Wave 15 | 410 | 8.444 | 6.335 | 25.0% |
| Wave 18 | 161 | 9.801 | 7.130 | 27.3% |
| Wave 19 | 99 | 13.384 | 10.255 | 23.4% |
| Wave 20 | 33 | 10.931 | 9.892 | 9.5% |

All 19 games had lower overall HP loss error. The paired 95% bootstrap
interval for the mean reduction was 0.614–0.912 HP per five seconds.
Predicted loss still averaged 4.07 HP against 1.50 observed. Wave 20
healing error rose from 2.82 to 4.46 HP in one partial recording.
Several games also informed calibration. These results measure fit to
recorded play and cannot establish a live win rate.

### Comparing checkpoints and replaying a lost wave

Two separate intermissions each trained 10,000,000 distinct starting
positions with seven reward profiles and screened ten models. Combat
updates in the real games remained at zero. The shop policy stayed fixed
after each comparison. The combined selection changed the early shop
reserve from 210 to 100 and kept it there for the next run.

| Game start | Final offline score before | After | Change | Total training and checks |
| --- | ---: | ---: | ---: | ---: |
| [10:21](../models/arena/streamer/20261229-102138-wh81nx8e/income.json) | 1.21452 | 1.21781 | +0.27% | 216.7 s |
| [10:38](../models/arena/streamer/20261229-103838-8pxqqykb/income.json) | 1.24326 | 1.26598 | +1.83% | 221.1 s |

Compare scores within a row. The evaluation games and samples change
between rows. The second pass completed its 10 million distinct starts
in 99.4 s. Its 572 late ten-second checks gave survival of 97.90% before
and 97.03% after. The score also values damage and income. It cannot
substitute for a full campaign. The Gargoyle changes were made after this
pass had compiled its simulator.

The viewer screen now distinguishes training starts from continuous games.
After the full campaign check it can show paired standalone attempts at
the most recent failed wave. This diagnostic requires a verified death
and a recorded shop exit. Both frozen actors start from the same wallet,
weapons, armor, bag and schedule with the same random draws. One model is
evaluated if both sets of weights are identical. Results are saved in
`last-wave.json` and never affect ranking or resume the real game.

| Standalone opening | Earlier actor | Selected actor |
| --- | ---: | ---: |
| [10:08 wave 11, no elite](../models/arena/streamer/last-wave-11/last-wave.json) | 16/16 | 16/16 |
| [10:21 wave 15 horde](../models/arena/streamer/last-wave-15/last-wave.json) | 4/16 | 5/16 |
| [10:38 wave 11 Gargoyle](../models/arena/streamer/last-wave-gargoyle/last-wave.json) | 0/16 | 0/16 |

The first two rows compare the actors before and after the 10:21 game.
The third compares the actors before and after the 10:38 game. The
Gargoyle trials averaged 25.90 and 25.83 seconds against 55.89 seconds
in the actual loss. An experimental 45-degree offset at spawn gave the
earlier actor 27.00 seconds. It reduced the wave 12 comparison from
8 to 5 clears in 16 attempts, so the offset was discarded.

To compare saved checkpoints from the project root, choose a fresh output
directory. Either actor argument accepts a saved selection or a play file.

```sh
PYTHONPATH=src:. .venv/bin/python -m tools.launch.streamer_campaign \
    models/arena/streamer/paired-example --runs 64 --checks 16 --seed 791233 \
    --prior models/arena/streamer/20261229-100841-efmdyhoe/income.json \
    --actor models/arena/streamer/20261229-102138-wh81nx8e/income.json
```

For the isolated comparison use `--failed-game 20261229-102138-wh81nx8e`,
`--runs 16` and `--seed 407101` with those actors. New commands compile
the current simulator. The archived reports store the actual binary
hash, seed and route used. Different binary versions or different counts
of standalone actors cannot be paired directly since the draws may differ.

### Matched 20-wave campaigns

Each actor played 64 campaigns on the same recorded 06:32 shop route
with seed 791233. The archived simulator `09040fd3` was held fixed across
actors. This route has a wave 12 horde, Croc on 14, Mantis on 17 and
Invoker and Predator on 20. It does not cover the wave 11 Gargoyle or
the wave 15 horde. The last column starts directly on wave 20 with a
recorded build and is separate from the campaign results.

| Actor | Mean waves cleared | Best | Cleared 14 | Full wins | Isolated wave 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Starting](../models/arena/streamer/paired-1038/prior/campaign.json) | 11.94 | 18 | 6/64 | 0/64 | 5/16 |
| [After first pass](../models/arena/streamer/paired-1038/selected/campaign.json) | 13.20 | 19 | 20/64 | 0/64 | 3/16 |
| [After second pass](../models/arena/streamer/paired-1038/latest/campaign.json) | 12.41 | 19 | 17/64 | 0/64 | 1/16 |

Resampling 64 matched pairs 10,000 times gives exploratory 95% intervals
in waves cleared. The [first pass](../models/arena/streamer/paired-1038/comparison.json)
gained 1.27 waves [0.19, 2.33] over the starting actor. The second gained
[0.47 waves over the start](../models/arena/streamer/paired-1038/latest-vs-original.json)
[−0.42, 1.34] and [lost 0.80 waves against the first pass](../models/arena/streamer/paired-1038/latest-vs-previous.json)
[−1.80, 0.20]. Both intervals for the second pass include zero.
These comparisons describe variation on one route. The latest short
training score rose while mean campaign progress fell, so a higher
score alone does not demonstrate a higher chance of a real clear.

## Checking kills and income separately

The [first linked match](../models/live-linux/20261229-112902-jf0uxuws/match-001/combat-review.json)
ended on wave 17. Its 4,864 credited player kills each matched one fatal
hit. Wave 15 also had 310 enemy deaths with no owner and a zero killing
blow. The older counter includes such removals. Use the linked player
kill count for the new comparison.

The [paired replay](../models/arena/streamer/20261229-112902-jf0uxuws/replay.json)
contains an `income_check` section. It averages predictions from eight
seeds for each five-second window, then computes errors. The 588 windows
had full 60 Hz input coverage, exact endpoints, continuous wallet readings
and verified pickup payments. They overlap and come from one match.

| Mean per five seconds | Game | Arena | Mean absolute error |
| --- | ---: | ---: | ---: |
| Credited kills | 29.97 | 29.56 | 4.87 |
| Pickup income in materials | 13.78 | 17.72 | 6.45 |
| Other net materials | 0.61 | 0.40 | 0.23 |
| Material value dropped by kills | ≥14.65 | 29.91 | 16.06 against verified drops |

The arena calculates new drop value as closing loose materials minus
opening loose materials plus pickup income. This excludes income from
standing still and accounts for picking up items present at the start.
The game can only verify a subset of drop origins. All 1,696 pickup
payments reconciled, so the 28.6% excess in mean simulated pickup income
can be measured directly. That alone cannot isolate the effect of drop
generation, attraction, starting inventory or enemy density.

For this match, the ordinary replay branch in `native/streamer_sim.h`
allows a 0.68 drop chance and a 0.65 doubling chance on waves 2–17
outside crowded hordes, subject to material capacity. This yields up to
1.122 expected materials per kill. The campaign uses separate rules.
The measurement leaves both branches, reward weights and ranking intact.

## Direct reward swaps with linked outcomes

The Streamer objective `linked_attack_income_v3` uses simulated events
within each rollout. It keeps the 0.50 universal and 0.40 character weights.
The live controller, action inputs and override budget stay the same.

* A shot, bounce or pierce credits effective damage to the actual target.
  Enemies firing at the player, charging, engaging at close range or acting
  as bosses get a separate share of damage credit. The arena approximates
  threat from those states. It has no access to future live targets.
* Each victim accumulates the HP removed from it. At death this contributes
  to the finished-target total once, including earlier hits. The damage
  component splits between all hits, threats and completed kills. Excess
  damage beyond zero HP has no value.
* A new material carries the kill number until pickup. Opening materials
  have no kill credit. With the common weights, a new drop earns 15% of
  its value and collection earns the other 85%. The wallet records only
  actual payments. This is equivalent to scoring the wallet plus 15%
  of outstanding new drops.
* Actual displacement separates moving and stationary payments. Contact,
  a close pass within 35 units of a collision, or a damaging indicator
  marks exposure for a quarter second. The common character score discounts
  exposed moving income by 5% and exposed stationary income by 10%. These
  are reward settings. The exposure proxy is separate from the live
  controller's action score. No early survival penalty was added.

The objective is linear in the accumulated outcomes, so the trainer can
average large batches without losing the links. Each profile varies the
attack, finish and cash weights along with the threat share, finished
damage share, drop advance and moving exposure discount. The stationary
discount is twice the moving discount. Each generation logs the raw
quantities and a common score calculated on those same training rollouts.

Training, replay and campaign now use one 50% drop roll for ordinary waves
and 25% for hordes. A double consumes a material in the previous wave's bag.
For partial snapshots the remaining bag is estimated using the previous
shop record and kills through the current observation. The opening chain
uses actual simulated carryover. Pickup range and instant attraction
include purchased effects. The effective base radius of 156 world units
interpolates the zero mean error between 150 and 170 on the calibration
recording. This is a simulator parameter.

| Five-second pickup forecast | Windows | Old mean bias | New mean bias | Old absolute error | New absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Calibration game](../models/arena/streamer/linked-swap-1203/calibration/paired-income.json) | 588 | +28.59% | −0.14% | 6.45 | 3.87 |
| [Second game](../models/arena/streamer/linked-swap-1203/held/paired-income.json) | 370 | +27.43% | −10.93% | 6.05 | 3.31 |

Mean absolute error is in materials per five seconds. The windows overlap
within each game. The second game has verified pickup payments and
incomplete drop attribution. The comparison measures the simulator's
forecast accuracy under recorded controls.

For a direct fit, supply a new output directory. The command uses the
usual game archive and writes six all-wave profiles plus one late-wave
specialist. It launches no evaluation games or live actions.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:. \
  .venv/bin/python -m tools.launch.streamer_direct models/arena/streamer/direct-new
```

The [training summary](../models/arena/streamer/linked-swap-1203/training-summary.json)
compares the first and last quarters of the five-second phase. The highest
common score across the final ten-second training blocks of the six
all-wave profiles determines the saved `selected.zip`. The specialist
uses a different wave distribution. The direct run leaves the verified
live checkpoint in place. Training scores include exploration noise and
cannot establish a change in win rate.

## Continuous campaign training

[The campaign trainer](../tools/launch/streamer_campaign_train.py) starts
every run at wave 1 with one tier-one Slingshot, 10 HP and 30 materials.
It ends the run on death, both final bosses dying, or the end of wave 20.
Every intermission uses only that run's earnings, uncollected bag, XP,
level, items and weapons. HP refills for a new wave. The count entering
each wave must equal the preceding clear count. No later wave starts from
a recorded build.

### Combat and progression

* The [catalog](../tools/launch/streamer_progression.py) draws a complete
  elite and horde schedule, then samples first-sighting HP and distance by
  wave. Enemy releases use observed frame intervals where available,
  then grouped increments of the cumulative arrival counter. The fallback
  uses ten-second rates, including the portion of the final wave with no
  completed capture. Enemy positions, angles and combat outcomes are resampled.
* Dashes and hostile projectiles use the closest relative distance over
  each tick. Boss attacks sample the moving hitbox four times inside its
  active interval. The ten elite movement patterns still approximate the
  recorded behavior.
* [Weapon flight](../native/streamer_flight.h) uses independent gun mounts,
  cooldowns, swept intersections and hit-time damage. A hit can redirect
  toward another target or pierce along the current trajectory. Each projectile
  remembers victim IDs even if a kill moves another enemy into its array slot.
  The 2,300 world units/s speed estimate uses 1,373 lethal first impacts
  in the 12:02 capture, with 45 units allowed for the launch and collision
  radii. Gun mount positions and cooldown variation are approximations.
* Collected drops and positive harvesting earn XP. Passive income does
  not. The observed level thresholds fit successive costs of 16, 25, 36,
  49 and then the square of four plus the number of prior gains. A gain
  increases current and maximum HP during combat and grants an upgrade
  after the wave. Unused XP carries forward. Material absorption, regeneration,
  life steal, fruit, crates and healing structures run on the wave clock.
* The shop draws four offers using observed wave prices and weapon
  frequencies. It rechecks affordability, charges rerolls, retains locked
  Slingshots and merges matching tiers. It uses the frozen shop weights
  and guide to rank item and upgrade cards. Shop search, discounts, trees,
  loot probabilities and damaging structures are approximate. Special
  effects outside the supported stats and the other weapon families have
  no full simulation.

### Learning and output

Each generation perturbs the movement head in opposite directions on
matching random seeds. Seven reward combinations rotate through the same
20-wave objective. Missing waves score zero. The original 0.50 universal
and 0.40 character coefficients remain in force. Provisional drop credit
uses the change in the bag so a later pickup settles the earlier credit.
The compact actor also uses the existing remaining-time, wave and wallet
observations to learn the value of stopping. No action is forced.

The following command starts a direct fit in a fresh output directory.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:. \
  .venv/bin/python -m tools.launch.streamer_campaign_train models/arena/streamer/campaign-new \
  --source models/arena/streamer/continuous-1236/training-choice.json \
  --rounds 8 --pairs 16 --batch 12 --seed 718277
```

The trainer freezes the current shop weights in the output directory.
It checks for a running game or capture service before every generation.
With either active, the default worker count drops to one quarter of the
available logical CPUs, or four on this 16-thread machine. Between matches
it can use all available CPUs. An explicit `--workers` setting overrides
this default. The limit is a precaution after capture lag during the first
full-load campaign fit. It has no effect on game speed or the live policy.
`run.json` records the inputs, `training.jsonl` records each generation
and `progress.json` contains overall and per-wave counts. The trainer
checks checkpoint serialization before writing `training-choice.json`.
Only offline artifacts change. The live supervisor keeps its existing
training window and model selection. Results include exploratory actions
and shared seeds. They cannot predict the final checkpoint's live win rate.

### Direct campaign fit on 29 December

The [final training log](../models/arena/streamer/continuous-1239/training.jsonl)
covers 56 updates over 21,504 campaign rollouts. Each pair shared an
environment seed. The [run manifest](../models/arena/streamer/continuous-1239/run.json)
lists 58 completed matches and 29 distinct encounter schedules.
The compact movement model matched the highest-logit action of its
source on 84.6% of the reserved distillation frames.

| Training metric | First 5,376 | Last 5,376 |
| --- | ---: | ---: |
| Common score per scheduled wave | 0.3622 | 0.3800 |
| Mean waves cleared per campaign | 12.59 | 12.75 |
| Entered wave 20 | 44 | 94 |
| Cleared wave 20 | 1 | 2 |
| Passive materials per campaign | 4.37 | 74.92 |

Across [all 21,504 training campaigns](../models/arena/streamer/continuous-1239/progress.json),
274 reached wave 20. Seven ended by defeating both bosses and five by
surviving the clock. Wave 12 accounted for 5,535 deaths. The average
time to first weapon impact was 86.3 ms, and 67.1% of shots hit at
least one target. The first and last quarters use different sampled
scenarios. The 4.92% rise in common score includes increased passive
income. The small number of clears leaves considerable uncertainty.
There was no separate evaluation of the saved checkpoint.

### Predictive dodging from wave 11

Both Streamer trainers now discount attack credit when the player loses
escape routes. Every half second the arena projects eight straight paths
over 0.5, 1.0 and 1.5 seconds. Walls, enemy bodies, committed charges,
projectiles and visible attack indicators can block a path. Future spawns
and turns are unknown. A turn or a kill can reopen a projected dead end.
Each forecast uses the state at the start of the half second.

At each horizon, zero, one and multiple exits cost 1, 0.5 and 0 respectively.
Each horizon that contains contact costs an additional 1. The sum divided
by 6 is the exposure fraction for damage and kills in that half second.
Contact counts once per interval even if dodge or immunity prevents HP
loss. The reports count landed hits and contact ticks separately. A contact
can affect the current interval and the two previous ones. These are
half-second buckets, so the timing is approximate.

The seven swaps scale that fraction by 0.30 to 0.80. The common score uses
0.50. The same fraction of kill credit is removed for each exposed kill.
Damage credit is reduced in proportion to exposed damage. Escaping on its
own earns nothing. The universal and character weights stay at 0.50 and
0.40. No forecast selects a live action or consumes the 9% override budget.

The optional `--dodge-focus` campaign fit freezes the income, pickup and
previous-action weights. For the eight-round run below, the last 14 updates
reuse the first 14 sets of scenario seeds, reward profiles and movement
perturbations. Both blocks update the actor. A different decision can
change later enemies, shop purchases and the set of waves reached.

```sh
chrt -i 0 env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:. \
  .venv/bin/python -m tools.launch.streamer_campaign_train models/arena/streamer/dodge-new \
  --source models/arena/streamer/escape-1305/training-choice.json \
  --rounds 8 --pairs 8 --batch 12 --workers 4 --seed 718369 --dodge-focus
```

#### Direct training on 29 December

The [joint fit](../models/arena/streamer/escape-1305/progress.json) changed
income and movement weights together. Hits per simulated minute from
wave 11 onward fell from 2.068 to 2.062, a 0.31% drop across different
scenario samples. The [first movement fit](../models/arena/streamer/escape-focus-1309/progress.json)
continued from that checkpoint with the income weights fixed. Each column
below covers 2,688 campaigns. Rates pool elapsed combat time in waves 11–20.

| First movement fit | First quarter | Last quarter |
| --- | ---: | ---: |
| Damaging hits per minute | 2.068 | 1.992 |
| HP lost per minute | 27.15 | 26.21 |
| Kills per minute | 369.30 | 370.65 |
| Ticks with contact | 0.400% | 0.374% |
| Checks with no clear 1.5 s path | 3.76% | 4.05% |
| Mean waves cleared | 12.47 | 12.67 |
| Reached wave 20 | 20 | 44 |
| Cleared wave 20 | 1 | 2 |

Hits per minute fell in 12 of the 14 paired updates. Most of the gain came
from waves 11–14, where the rate fell from 1.817 to 1.686. Waves 15–19
remained near 3.02. Projected dead ends became more common despite fewer
contact ticks. More campaigns also reached crowded late waves. Across the
full 10,752 campaigns in this fit, 155 reached wave 20 and four cleared it.

The [second movement fit](../models/arena/streamer/escape-sources-1312/progress.json)
continued from the first with seed 718403. It assigns actual HP lost to the
first damaging source in a tick. The four sources are ordinary enemy bodies,
elite bodies, projectiles and attack indicators such as slashes or pillars.
The sum must equal total HP lost. The native ranged hit counter combines
projectiles and indicators, so the separate figures below use HP loss.

| Waves 11–20 in the second movement fit | First 2,688 | Last 2,688 |
| --- | ---: | ---: |
| Body hits per minute | 0.807 | 0.721 |
| Ranged hits per minute | 1.063 | 1.117 |
| HP lost per minute to ordinary bodies | 4.50 | 4.23 |
| HP lost per minute to elite bodies | 6.95 | 6.02 |
| HP lost per minute to projectiles | 3.23 | 3.10 |
| HP lost per minute to marked attacks | 10.04 | 10.95 |
| Kills per minute | 378.19 | 379.00 |

Together, the two movement fits had 5,376 campaigns in each paired block.
Hits per minute fell from 1.963 to 1.911 and kills per minute rose from
374.03 to 375.09. Hits fell in 22 of 28 matched updates. Reaching wave 20
became more common, from 75 to 99 campaigns, while the fraction of checks
with no clear 1.5 s path rose from 3.93% to 4.14%. Straight-line escape
forecasts and actual collisions measure different outcomes.

Across the second movement fit, 242 of 10,752 campaigns reached wave 20.
Seven defeated the bosses and one survived the clock. Marked attacks
accounted for 77.27% of wave-20 HP loss. The next fit used
`--warning-focus` with seed 718439 and the preceding checkpoint. It adjusts
only the existing radial and perpendicular responses to the closest
warning in observation columns 733 and 734. The other action weights,
the seven rewards, the game rules and the shop parameters stay fixed.

In the [warning fit](../models/arena/streamer/escape-warnings-1314/progress.json),
the matched first and last quarters had four clears each. HP loss per
minute to marked attacks fell from 8.84 to 8.73 in waves 11–20 but rose
from 124.57 to 133.75 in wave 20 alone. Only 36 and 31 campaigns reached
wave 20 in those quarters. Of the 146 wave-20 entries across the entire
fit, eight cleared by defeating both bosses and eight survived the clock.
Marked attacks accounted for 71.84% of HP lost in that wave. The saved
actor differs from its parent only in observation columns 733 and 734.

The [combined training record](../models/arena/streamer/escape-warnings-1314/training-comparison.json)
contains four consecutive fits and 43,008 campaign rollouts. Its paired
comparison uses the three focused fits only, with 8,064 rollouts in each
column. The first joint fit used different draws in each quarter. For each
rate, total events or HP lost are divided by total simulated combat minutes.

| Pooled training result | First quarters | Last quarters |
| --- | ---: | ---: |
| Hits per minute in waves 11–14 | 1.625 | 1.557 |
| Hits per minute in waves 15–19 | 2.885 | 2.880 |
| Hits per minute in wave 20 | 11.361 | 11.317 |
| Hits per minute in waves 11–20 | 1.918 | 1.883 |
| HP lost per minute in waves 11–20 | 25.34 | 24.93 |
| Kills per minute in waves 11–20 | 373.90 | 375.06 |
| Reached wave 20 | 111 | 130 |
| Cleared wave 20 | 6 | 8 |

Hits per minute from wave 11 fell in 28 of 42 matched updates. The
fraction of forecasts with no clear 1.5 s route rose from 4.03% to 4.20%.
The most consistent gain was in waves 11–14. The compact actor agreed
with the source on about 84–85% of the top actions in distillation.
Repeated seeds, exploratory actions and the small number of finishes
limit what these results say about the full actor. There was no separate
evaluation or manual change to the live checkpoint.

### One hour on wave 20 only

For the next training window, [the wave 20 trainer](../tools/launch/streamer_boss_train.py)
starts directly from the two recorded Danger 5 Streamer openings with
six Slingshots. The shop exits provide the actual weapon tiers, inventory
and stats. Opening observations provide HP, armor and wallet. The bag
carries over from the recorded game. The trainer infers level from the
number of upgrade choices and starts fractional XP at zero. It skips the
shop fitter, all fights in waves 1–19 and the full campaign evaluation.
The compact movement fit uses exclusively wave 20 snapshots.

Each pair shares a shuffled, balanced batch of opening builds, boss
distances, random bearings and combat seeds. Invoker and Predator enter
after 1.5 seconds. The two recordings end before the full 90 seconds, so
normal enemy arrivals use estimated wave 20 rates. The run reports
defeating both bosses and surviving the timer separately. Neither result
establishes a win in the game.

Each update has 12 pairs of opposite perturbations. With two builds,
that gives 384 fights per update. Each block of 28 updates covers all
seven reward profiles four times. The highest mean common training score
over a complete block identifies the update saved at the end. This is an
exploratory training estimate. There is no separate checkpoint evaluation.

The trainer writes `run.json`, `training.jsonl`, `blocks.jsonl` and
`progress.json` to `models/arena/streamer/<session>/wave20/`.
The final files are `wave20.zip` and `training-choice.json`. The viewer
card reads the progress of the run assigned to that session if the game
ends in a loss. That intermission skips the normal training pipeline even
if the dedicated run has already ended. Subsequent sessions keep the
ordinary schedule. The specialist stays offline. The current live policy,
shop weights and movement override limit remain unchanged.

The 29 December run started from the preceding warning fit. The local
capture process fell behind at four workers, so this run's user service
was limited to 75% of one CPU during gameplay. Use the existing storage
guard and check capture headroom when running on a shared host.

### Wave 20 training throughput

The trainer reuses the rollout workers for the full fit. Each job carries
the current movement coefficients, profile and seed. Each worker returns
the two scores and the final wave's totals. Results stay in pair order.
The display uses completed fights over the last 30 seconds, or the time
since worker startup if shorter. `mean_starts_per_s` includes the full
elapsed training budget, including worker changes.

The 29 December intermission yielded the following consecutive training
samples. Each row covers 800 updates, or 307,200 completed fights.

| Workers and scheduling | Updates | Wall seconds | Fights/s | Mean fight seconds |
| --- | --- | ---: | ---: | ---: |
| 4 workers created per update, idle | 4,088–4,887 | 166.45 | 1,846 | 55.70 |
| 12 persistent workers, idle | 6,147–6,946 | 61.92 | 4,962 | 55.60 |
| 12 persistent workers, normal, maximum CPU weight | 7,047–7,846 | 59.89 | 5,129 | 55.10 |

The last interval begins 100 updates after the second handover to exclude
startup time. Its eight 100-update intervals ranged from 5,090 to 5,166
fights/s. These measurements use different seeds and changing weights.
They measure throughput during training. They do not establish a change
in playing strength. The last service used CPU weight 10,000, nice 0 and
no CPU quota while the game was closed. The local OBS preview showed
60 FPS and zero dropped frames. The CPU sensor read about 94 °C.

For a paused fit at a complete update boundary, use `--resume` with the
same session, source, seed and duration. Only the worker count may change.
The trainer takes an exclusive file lock and checks the original arena,
model, fit and journals before continuing. It recovers the current and
best coefficients, incomplete block and totals, and advances the random
generator through the logged draws. Paused time counts toward the same
deadline. Worker changes are recorded in `workers.jsonl`. The default
pool size is capped at four during gameplay and twelve after verification.

### Large predictor on recorded wave 20 builds

On 29 December the [offline comparison](../tools/launch/streamer_boss_large.py)
ran the [Boss Lab predictor](https://github.com/saslifat-gif/brotato_ai_bot/tree/17e8adc9d3c9552960cfcfb4226852b0ad5d4094/tools/boss_lab)
on two recorded Streamer builds with 55 and 47 HP. Invoker and Predator
each started with 30,713 HP. Each group used 1,024 identical openings
across the four policies, split evenly between builds and between two
recorded pairs of boss distances. Each batch randomized the angles. The
predictor used six intervals at 24 Hz and the published penalty of 12.

| Movement weights | Predictor | Clears | Both bosses defeated | Timer clears | Hits/min |
| --- | --- | ---: | ---: | ---: | ---: |
| Training update 5,628 | Off | 382 | 149 | 233 | 6.97 |
| Training update 5,628 | Large | 648 | 243 | 405 | 5.21 |
| Boss Lab example | Off | 1 | 0 | 1 | 12.65 |
| Boss Lab example | Large | 1,023 | 0 | 1,023 | 1.10 |

The compact training actor gained 390 clears and lost 124 on paired
starts. The net increase was 26.0 percentage points, with an approximate
95% paired margin of 4.0 points across these starts. The two batches
separately gained 27.1 and 24.8 points. Of the 243 double kills with the
large predictor, 225 used the 55 HP build. The Boss Lab example with the
same predictor had both bosses still alive in every run.

These measurements cover the simulation only. Predator's rotating shots
are missing in this arena and all four groups recorded zero projectile
damage. The two builds and two encounter geometries also limit transfer.
The comparison leaves the running trainer, live model and shop unchanged.

Use the commit above for both `env.c` and `large.pt`. The adapter verifies
their hashes and creates its own library. The local session was
`20261229-132838-s2spd8on`. From the repository root, the following
commands use a new output directory for each arm and seed.

```sh
session=models/arena/streamer/20261229-132838-s2spd8on
lab=models/arena/streamer/boss-lab-17e8adc
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 12292026 1202914077
do
    .venv/bin/python -m tools.launch.streamer_boss_large "$session/wave20" "$lab" "$session/arena-$seed" --seed "$seed" --update 5628
    .venv/bin/python -m tools.launch.streamer_boss_large "$session/wave20" "$lab" "$session/lab-$seed" --seed "$seed" --lab-head
done
```

### One real Streamer game with the Boss Lab example and Large

On 29 December the wave 20 trainer stopped after 34,531 updates and
13,259,904 completed fights. Its best complete block ended at update
32,368. The checkpoint is archived separately. The live trial used
the example movement weights from the pinned `env.c` and the pinned
`large.pt` on every wave. The shop and the general profile were frozen
as usual. The arena PPO file is retained for checkpoint continuity.
All movement requests in this trial come from the Boss Lab pair.

The live bridge reads current positions, velocities and warnings. For
each of nine actions it projects six intervals of 1/24 second. Each
interval has four features. The actor samples once from the softmax of
the local compact movement logits minus 12 times the predicted contact
probability. It uses the previous applied action within a wave and resets
that input at the next wave. The shared 9% limit still applies after the
sample. There are no optimizer steps or simulated games during inference.

To request one repeat, put both pinned files in
`models/arena/streamer/boss-lab-17e8adc/`. From the repository root,
run the following during the intermission after a verified Streamer
Danger 5 loss, before the next game starts.

```sh
parent=$(cat models/live-linux/verified)
PYTHONPATH=src:. .venv/bin/python -m v4.streamer_large --once-after "$parent"
```

The command prepares one movement request for the existing frozen
Streamer launcher. It leaves the trainer, game and broadcast controls
alone. The next eligible game must have that exact parent. Its session
archives the request and the three artifacts in `boss-lab/`. The result
verifier checks all three hashes and requires one Large prediction per
combat decision. The persistent arena selection stays unchanged.

#### First live trial on 29 December

The previous game ended on wave 12. The comparison covers the 11 waves
completed in both games. Kills come from the end-of-wave counters before
the first shop or upgrade decision. Material gain sums those opening
balances minus the wave opening balances, starting at 30. Damage
sums observed HP drops before recovery. Timing covers recorded prediction
calls during combat, excluding shop actions.

| Real game, waves 1–11 | HP drops | HP lost | Kills | Material gain | Median prediction | 95th percentile |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous, `20261229-132838-s2spd8on` | 7 | 80 | 2,192 | 1,102 | 3.392 ms | 6.129 ms |
| Large, `20261229-143425-iuxkidt2` | 2 | 20 | 2,217 | 1,070 | 1.066 ms | 2.057 ms |

Large survived the wave 11 Mantis on time. Both games entered wave 12
at 36/36 HP. The builds and schedules differed, including the presence of
an elite on wave 11. These two observations cannot establish a clear rate
or isolate the effect of the predictor.

The save confirmed a death on wave 20 with 33.87 seconds remaining.
The run used normal speed and 60 Hz physics, with no retries or live
updates. Large supplied all 24,317 requests. The shared safeguards changed
1,326 (5.45%) and changed at most nine in any 100 decisions.

The final wave started with 48 HP and 8 armor. The player lost HP seven
times to enemy projectiles, for 141 HP of recorded loss including recovery
between hits. For each loss, matching the contact IDs to the projectile
samples in the preceding seven frames found moving shots whose reported
velocities were zero. All 82 matched samples had this issue. The fatal
projectile moved 323.8 world units over 263 ms between the first and
last samples. All six final policy requests and applied actions were
stationary. The bridge passed the zero velocities into the forecast.

The earlier simulation recorded zero projectile damage in every arm.
The discrepancy makes projectile motion an important gap to investigate.
The match cannot establish whether velocity estimates from consecutive
positions would have prevented the death.

#### Large with measured projectile motion

Large now keeps one observation per hostile projectile, keyed by its
runtime ID, type and owner. When the bridge velocity is missing or below
1 world unit/s, two observations give a velocity from the displacement
divided by elapsed physics time. Bridge timestamps are a fallback for
records missing a physics frame. A wave change, missing observation,
nonpositive interval, gap over 150 ms, increasing lifetime or apparent
speed over 4,000 units/s breaks the estimate. The last two checks guard
against a pooled object reappearing elsewhere.

Both the compact logits and the 216 inputs to Large receive the corrected
velocity. They still project a straight path until the next observation.
The action distribution, weights, movement cap, shared safeguards and shop
stay unchanged. The original bridge readings remain available. The
`shot_tracking` counters in `status.json` count observations, so one
bullet can appear many times. The damage log records the estimate as
`forecast_velocity` alongside the raw `velocity` when correction was needed.

On the first game's seven recorded final-wave hit traces, matching each
tick to its physics frame recovered 70 velocities from 82 observations.
The other 12 were the first sightings in those short traces. All seven
traces included motion. The last two samples of the fatal shot were
two physics frames apart at 60 Hz. The position change of (8.862, 41.554)
units gave a velocity of (266, 1,247) units/s. The projected closest
approach to a stationary player was 21 units after 50 ms, within the
combined collision radius of 38. This only measures detection.

For that shot alone, the native adapter's maximum bullet proximity over
the six intervals for staying still first became positive 233 ms before
the recorded collision with the estimate, compared with 18 ms using
the zero reading. The difference is 215 ms in this trace. The calculation
uses the contact timestamp, the publication times of the last six
decisions and the same player position and previously applied action
for both inputs. The feature measures proximity. It cannot predict which
action would have been sampled in the full encounter.

To repeat a completed Large game without any fitting, use the same
verified loss and handoff command above while the regular loop is
stopped. Run `python -m tools.launch.streamer_final --large-once-after
"$parent"` in the project environment. The launcher checks the parent,
predictor, head, arena file and shop. It plays one whole game and verifies
the result. A loss ends the job without an intermission fit or another game.
Victory keeps the existing verified end-of-stream procedure.

#### Verified Danger 5 clear with tracking

The next game, `20261229-145728-3i6xo1qv`, completed the original
profile's 50th Danger 5 clear on 29 December. Large played all 20 waves
at 60 Hz and normal speed with the same frozen predictor, movement head
and shop. It made 25,139 requests, with 1,415 changes (5.63%), at most
nine in any rolling 100. Training updates and retries were both zero.
The game used the same Invoker and Predator pairing as the previous loss.

| Final wave | Previous | With tracking |
| --- | ---: | ---: |
| Starting HP | 48 | 51 |
| Armor | 8 | 6 |
| HP drops | 7 | 0 |
| Time survived | 56.13 s | 90.00 s |
| Ending HP | 0 | 52 |

The tracker supplied 17,109 corrected projectile readings on wave 20.
Predator died in combat about 9.7 seconds before the timer expired.
Invoker had 5,861 HP at the last sample and its death event was marked
as cleanup. The game ended by survival. Equipment, spawn positions and
enemy schedules varied between games. This pair demonstrates one real
clear with the fix and does not isolate its effect on the win rate.

The game's `boss-lab/` folder holds the exact predictor, head and native
library. The shop is in `shop-frozen.json`. The verifier checked the
save and frozen model hashes. The one-game process ended without
starting another fit.
