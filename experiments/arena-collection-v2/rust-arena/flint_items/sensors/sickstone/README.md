# Physical Slingshot — isolated Sick arena

Use this directory, not sickdex, for the corrected projectile implementation.
No change to the live controller, the old DLLs or historical training. Run each
command in its own bota_ai Python process from this directory:

- python -B audit_native.py — first-sample stats/timing check (matches 001–014).
- python -B dex_trial.py --smoke — pinned generic pilot, SMG and stone, eight
  four-wave openings each. Count flight expiry separately from bounce hits.
- python -B specialist.py — pinned Slingshot hybrid, eight six-wave openings.
  No optimizer, MPC, native launch or checkpoint update. Do not use the original
  sicksling/init path: it pins the old physics. Do not mix lane DLLs.
- compile_dex.py creates target/sickstone9581 exclusively; use a new target name
  for future builds. The pins file records DLL and source SHA-256 values.

Geometry: original resource inheritance slingshot_projectile -> player_projectile
-> projectile, unscaled circle radius 44, forward offset 21, muzzle +8. Aim at
the nearest eligible hurt circle from the mount. Sweep at 2000 units/s against
moving hurt circles and recheck after impacts. A dead aim target is not a
collision. First leg bounded by range; redirected legs use a map diagonal plus
margin as a finite expiry. Random unvisited live enemies (uniform approximation);
first physical collider wins. Full damage, independent crit, 100 ms shared leech
cooldown, nonnegative knockback only on first hit. No extra bounce/pierce gear
in these Slingshot runs. See https://brotato.wiki.spellsandguns.com/Bounce .
No claim of exact native target weighting, repeated-hit rules, sprite transforms,
motion interpolation, post-shot timing or projectile trajectory parity.

First cooldown inferred from 218 native opening packets, each 8 elapsed frames
on slot zero. Of 915 later slots, 49.84% had no reduction; mean reduction
1.199 frames per slot index. Model: max(0, uniform(-5,5)*index) frames off
the full cooldown, using a seeded slot stream. Match 014 wave 2 has mismatched
shop and combat weapon counts; use for timing only. Across 204 aligned wave
starts all 1,118 weapon records match range, projectile count, cooldown and
damage, including Bloody Hand's conditional scaling in match 007. This checks
derived stats, not individual shot outcomes. The historical data are not Sick
campaigns and were used for calibration, not independent evaluation.

Initial DLL: b4f62571395c4e4a81e7d22f09783dfd317bd435db27e62c4d4a50d941a90b58
Six fixture suites returned 0: dex, sick, rush, tests, attack, cadence.
Generic Slingshot smoke: 1943 fired, 2850 hits including 1424 bounce hits,
1340 redirect choices beyond ordinary weapon range, 579 expired flights.
Specialist integration: 37440 combat calls, 348 shop calls, 3959 bounce hits,
8/8 cleared W6. Not a full-campaign evaluation.
