from tools.launch.wave_speed import measured, seed, summary, wave


def sample(k, action=3, speed=300., **kw):
    return dict(wave=1, tick=k, sequence=k, published_ms=100+50*k, next_ms=150+50*k, physics_hz=60,
                frame=3*k, next_frame=3*k+3, accepted_frame=3*k+1, speed=speed, action=action, **kw)


def test_opening_keeps_first_prior_separate_from_observations_and_restarts():
    group = [sample(0, speed=535., speed_source="wave_speed_prior", dx=1070/60, dy=0),
             sample(1, speed=535., speed_source="measured_velocity"),
             sample(2, 0, speed=535.), sample(3, speed=535.)]
    result = wave(group, 19)
    assert result["displacement"] == result["velocity"] == result["prior"] == 535.
    assert result["opening_samples"] == 1 and result["until_velocity_ms"] == 50
    s = summary([result])
    assert s["restarts"] == 1 and s["late_unmeasured"] == 0
    assert s["live_vs_position"] == dict(n=1, mae=0., maximum=0.)
    assert measured(sample(0, speed_source="measured_velocity"))
    group[0] = sample(0, dx=1070/60, dy=0)
    old = summary([wave(group, 19)])
    assert old["live_vs_position"]["mae"] == 235.
    assert old["prior_vs_position"]["mae"] == 0.


def test_no_speed_from_missing_observations_idle_or_bad_stats():
    assert seed(-6) == 423 and seed(0) == 450 and seed(5) == 472
    assert all(seed(p) is None for p in (None, 400, -80, True, "15"))
    assert wave([sample(0)], 0) is None
    group = [sample(0, 0, dx=0, dy=0), sample(1, speed=450.)]
    obs = summary([wave(group, None)])
    assert obs["live_vs_position"]["n"] == obs["prior_vs_velocity"]["n"] == 0
    assert summary([])["ms_p50_p95_max"] == []

