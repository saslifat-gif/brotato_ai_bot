"""Analytic limits, discrete actions and an independently sampled reference."""
import numpy as np
import pytest

from brotato_ai.control.reachability import free_bound, infer_steps, robust_margins
from brotato_ai.domain.actions import ACTION_VECTORS


U = np.asarray(list(ACTION_VECTORS.values()))
H = 1/60


def test_single_approach_deadline_is_between_two_and_three_steps():
    a = robust_margins([[115, 0]], [[-900, 0]], [40], [0, 0], 504*U, [2*H], H, .3)
    assert np.max(np.diag(a)) == pytest.approx(6.60219182)
    assert a[1, 1] == pytest.approx(1.53128636)
    b = free_bound([115-900*3*H, 0], [-900, 0], 504, .3)
    assert b.time == pytest.approx(70/900)
    assert b.distance == pytest.approx(39.2)
    assert free_bound((5, 12), (0, 0), 0, 1).distance == 13
    assert free_bound((5, 12), (-4, 0), 4, 1).time == 0
    assert free_bound((0, 30), (0, -90), 20, .1).distance == 23


def test_bound_agrees_with_dense_independent_minimization():
    t = np.linspace(0., .36, 12001)
    rng = np.random.default_rng(29)
    for _ in range(40):
        r = rng.uniform(-155, 155, 2)
        v = rng.uniform(-980, 980, 2)
        speed = rng.uniform(0., 580.)
        exact = free_bound(r, v, speed, .36)
        grid = np.linalg.norm(r + t[:, None]*v, axis=1) + t*speed
        assert -.0000001 <= grid.min()-exact.distance < .03


def test_a_precomputed_turn_can_outperform_every_held_command():
    x, v = [[60, 5], [-70, 55]], [[-400, 100], [300, -700]]
    def margins(delays):
        return robust_margins(x, v, [36, 36], [0, 0], 504*U, delays, 2*H, 8*H)
    a = margins([H, 2*H])
    np.testing.assert_allclose(a, np.minimum(margins([H]), margins([2*H])))
    assert a.diagonal().max() == pytest.approx(-3.65961504)
    assert np.unravel_index(a.argmax(), a.shape) == (1, 6)
    assert a[1, 6] == pytest.approx(5.59423045)
    # A direct sweep along each two-velocity path is an independent check.
    for lag in (H, 2*H):
        times = np.linspace(0, 8*H, 8001)
        pos = (np.clip(times-lag, 0, 2*H)[:, None]*U[1]
               + np.maximum(0, times-lag-2*H)[:, None]*U[6])*504
        dist = np.linalg.norm(x + times[:, None, None]*np.asarray(v) - pos[:, None], axis=-1)
        assert (dist.min()-36) == pytest.approx(margins([lag])[1, 6], abs=.00001)


def test_intercept_during_old_input_and_zero_relative_velocity():
    m = robust_margins([[8, 0]], [[-100, 0]], [3], [0, 0], 100*U, [.09], .1, .1)
    np.testing.assert_allclose(m, -3.)
    m = robust_margins([[8, 0]], [[-100, 0]], [3], [-100, 0], 100*U, [0], .1, .1)
    assert m[3, 3] == 5 and m[4, 3] == -3
    with pytest.raises(ValueError):
        robust_margins([[8, 0]], [[-100, 0]], [3], [0, 0], 100*U, [-1], .1, .1)


def test_displacement_fit_rejects_ambiguous_and_clipped_motion():
    # Five measured steps before the final turn from 133645.
    assert infer_steps((-16.303589, 25.220215), 535*U[7], 535*U[4], 5) == 4
    assert infer_steps((0, 0), 535*U[7], 535*U[4], 5) is None
    assert infer_steps((0, 0), U[0], U[0], 5) is None
    with pytest.raises(ValueError):
        infer_steps((0, 0), U[0], U[0], -1)
