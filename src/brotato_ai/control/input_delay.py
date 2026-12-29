"""Causal delay estimation for a sample-and-hold movement controller."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def processing_forecast(phase_estimate, *, mean, shift, hz, previous_steps, gap_ms,
                        build_ms, previous_accept_ms, since_read_ms, since_read_steps, pre_route_us):
    """Predict the old-input steps with the current, already elapsed processing time.

    The last read fixes a physics phase on the engine clock. All engine
    features are time differences. The trainer contributes one duration
    from receipt through inference. The decision and send have yet to run.
    Coefficients were estimated at 24 Hz control and normal 60 Hz physics.
    """
    if (hz != 60 or phase_estimate is None or not all(
            isinstance(v, (int, float)) and isfinite(v) for v in
            (mean, shift, previous_steps, gap_ms, build_ms, previous_accept_ms,
             since_read_ms, since_read_steps, pre_route_us))):
        return phase_estimate
    phase_after_read = .06 * since_read_ms - since_read_steps
    if (not 0 < gap_ms <= 90 or not 0 <= build_ms <= 30 or not 0 <= previous_accept_ms <= 65
            or not 0 < pre_route_us <= 90000 or abs(phase_after_read) >= 1.5
            or min(previous_steps, since_read_ms, since_read_steps) < 0):
        return phase_estimate

    def bound(x):
        return min(1.5, max(-1.5, x))

    # Frozen fit on the Soldier 141744 and Artificer 142825 traces.
    # Center intervals at 42 ms, observation build and pre-route at 8 ms.
    step = (.776 + .400 * (mean - 1.) + .215 * min(2., max(-1., shift))
            - .190 * bound(.06 * (gap_ms - 42.))
            + .196 * bound(.06 * (build_ms - 8.))
            + .305 * bound(.06 * previous_accept_ms - 1.)
            - .099 * bound(previous_steps - 1.)
            + .254 * phase_after_read
            + 1.017 * min(2., max(-.5, .06 * (pre_route_us / 1000. - 8.))))
    return max(0., step)


@dataclass
class InputDelay:
    """Predict remaining travel on the old direction, in physics steps.

    The phase offset is the observation timestamp, in steps, minus the
    completed step count. Its absolute value is arbitrary. Changes against
    the past mean encode within-step timing and variable snapshot cost.
    Use only acknowledgements of earlier commands. The current command
    hasn't even been sent when this function runs.
    """
    phase: float | None = None
    mean: float = 1.

    def observe(self, published_ms, frame, hz, last_steps=None):
        phase = published_ms * hz / 1000. - frame
        if last_steps is None or self.phase is None:
            self.phase = phase
            self.mean = 1.
            return None
        self.mean += (min(5., max(0., last_steps)) - self.mean) / 8.
        shift = min(2., max(-1., phase - self.phase))
        prediction = max(0., self.mean + .5 * shift)
        self.phase += (phase - self.phase) / 8.
        return prediction


class MovementClock:
    """Match one command acknowledgement to its source observation."""

    def __init__(self):
        self.estimate = InputDelay()
        self.last = None

    def forecast(self, state, previous):
        """Return seconds of travel on the old input, or None without a pair."""
        prior, self.last = self.last, None
        session = state.get("session")
        wave = (state.get("wave") or {}).get("number")
        hz = state.get("physics_hz")
        seq = state.get("sequence")
        frame = state.get("physics_frame")
        stamp = state.get("published_at_ms")
        if (not session or not wave or state.get("phase") != "combat"
                or state.get("time_scale", 1) != 1 or not isinstance(hz, (int, float))
                or not 1 <= hz <= 1000
                or not all(isinstance(n, int) and n >= 0 for n in (seq, frame, stamp))):
            return None
        context = session, wave, hz
        self.last = context, seq, frame, stamp
        timing = state.get("action_timing") or ()
        delay = None
        if (prior is not None and prior[0] == context and seq == prior[1] + 1
                and previous is not None and isinstance(timing, (list, tuple))
                and len(timing) in (5, 7) and timing[0] == previous
                and all(isinstance(n, int) for n in timing[1:5])
                and prior[2] <= timing[1] < frame and timing[1] <= timing[3] <= frame
                and prior[3] <= timing[2] <= timing[4] <= stamp):
            delay = timing[1] - prior[2]
        # The current publication shifts phase relative to the history
        # available *before* observation. The mean uses the last receipt.
        phase = self.estimate.phase
        predicted = self.estimate.observe(stamp, frame, hz, delay)
        elapsed = state.get("_pre_route_us")
        start = state.get("bridge_eligible_at_ms")
        if (predicted is not None and elapsed is not None
                and isinstance(start, int) and 0 <= start <= stamp):
            predicted = processing_forecast(
                predicted, mean=self.estimate.mean, shift=stamp*hz/1000. - frame - phase,
                hz=hz, previous_steps=min(5, delay), gap_ms=stamp - prior[3],
                build_ms=stamp - start, previous_accept_ms=timing[2] - prior[3],
                since_read_ms=stamp - timing[4], since_read_steps=frame - timing[3],
                pre_route_us=elapsed)
        return None if predicted is None else predicted / hz
