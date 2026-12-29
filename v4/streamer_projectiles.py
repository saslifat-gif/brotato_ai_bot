"""Causal velocity estimates for hostile projectiles in Boss Lab observations."""


class ShotTracker:
    """Match consecutive samples by game object, even when nearest-shot order changes."""

    def __init__(self):
        self.previous = {}
        self.wave = self.frame = self.ms = None
        self.measured = self.reported = self.unresolved = self.rejected = 0

    def observe(self, state, shots):
        wave = state["wave"]["number"]
        frame = state.get("physics_frame")
        ms = state.get("published_at_ms")
        dt = 0.0
        if wave == self.wave:
            if frame is not None and self.frame is not None:
                dt = (frame - self.frame) * (state.get("time_scale") or 1) / (state.get("physics_hz") or 60)
            elif ms is not None and self.ms is not None:
                dt = (ms - self.ms) / 1000
        self.wave, self.frame, self.ms = wave, frame, ms
        previous, self.previous = self.previous, {}
        estimates = {}
        for shot in shots:
            uid = shot.get("runtime_id")
            pos = shot["position"]
            key = (uid, shot.get("id"), shot.get("owner_runtime_id"))
            if uid:
                self.previous[key] = (pos["x"], pos["y"], shot.get("time_to_live"))
            raw = shot.get("velocity") or {}
            vx, vy = raw.get("x") or 0, raw.get("y") or 0
            if vx * vx + vy * vy >= 1.0:
                self.reported += 1
                continue
            prior = previous.get(key)
            if prior is None or not 0 < dt <= .15:
                self.unresolved += 1
                continue
            x, y, ttl = prior
            now = shot.get("time_to_live")
            vx, vy = (pos["x"] - x) / dt, (pos["y"] - y) / dt
            speed_sq = vx * vx + vy * vy
            # Reject a pooled node restarting its lifetime or jumping across the map.
            if (ttl is not None and now is not None and 0 <= ttl < now - .01) or speed_sq > 4000**2:
                self.rejected += 1
            elif speed_sq >= 1.0:
                estimates[uid] = {"x": vx, "y": vy}
                self.measured += 1
            else:
                self.unresolved += 1
        return estimates

    def counts(self):
        return dict(measured=self.measured, reported=self.reported,
                    stationary_or_new=self.unresolved, rejected=self.rejected)
