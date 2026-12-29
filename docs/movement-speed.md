# Movement speed telemetry

Bridge 0.3.23 estimates movement speed from the player's `linear_velocity`
instead of treating the first speed-named property as world units per second.
A live Brotato 1.1.15.4 wave-one probe reported `combat.move_speed = 1500`
while linear velocity was 472.001923 and position changes agreed with that
velocity. This inflated movement predictions used by both bridge path risks
and the Python safety shield.

Only nonzero velocity aligned with a current movement command is sampled.
The estimate is smoothed and retained during idle. A different player instance
resets it; speed-stat changes rescale an existing estimate. Before the first
sample, a fresh solo run with the verified integer-key API uses the combat
HUD's speed percentage s to predict floor(450 + 4.5s) world units per second.
The estimate is marked `wave_speed_prior`. It is used for both the bridge's
path calculation and Python. It never enters the moving average. The first
valid velocity becomes the estimate immediately. Unknown APIs, absent HUD
data and implausible readings retain the previous conservative fallback.
The guard interval of −66 to +200 is an implementation choice to keep the
estimate above the planner's minimum speed and exclude bogus range readings.

This is a measured estimate, not a new authoritative game speed property.
Acceleration, aligned knockback, and temporary speed effects can affect it.
Stationary, opposite, and sideways samples are excluded. A full-run win-rate
comparison remains necessary before claiming that this improves survival.

## Opening calibration

For an initial movement from rest, let A be the acceptance frame and N the
next snapshot frame. The speed inferred from position is f ‖Δx‖ / (N − A),
where f is the physics frequency. Omit waits, timed stops, absent displacement
data and N ≤ A. This does not use the velocity report to infer movement.

For the five December 28 runs from Bull at 13:50 through Masochist at
14:47 HKT, all 83 observed openings initially showed 300 units/s for one
to three recorded commands. Median time until the first different speed
was 92 ms, P95 143.7 ms, maximum 156 ms. The old logs did not name the
speed source. This classification relies on the 300 sentinel. None of
2,200 observed moves after idle returned to that value. The 52 available
opening displacements gave mean absolute speed errors of 227.96 units/s
with the old fallback and 0.0011 units/s in the rounded replay. A separate
Golem run with negative speed modifiers also agreed in its first eight
waves. For later runs use the explicit source and check live error with

```sh
PYTHONPATH=src:. .venv/bin/python -m tools.launch.wave_speed "$match"
```
