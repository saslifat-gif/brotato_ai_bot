"""Separate live elite encounters from frozen-policy transit turns."""

def targets(state):
    if state.get("phase") != "combat" or state.get("dead") or state.get("victory"):
        return []
    return [str(enemy.get("id") or "unknown") for enemy in state.get("enemies", ())
            if not enemy.get("dead") and any(enemy.get(flag) for flag in
                ("is_boss", "is_elite", "boss_roster"))]


def retry_action(state):
    if (state.get("phase") != "game_over" or state.get("victory")
            or state["wave"]["number"] <= 1):
        return None
    fallback = None
    for action in state.get("ui", {}).get("actions", ()):
        if not action.get("enabled") or action.get("role") != "restart":
            continue
        if "RetryWave/" in action["id"] and action["name"] == "ConfirmButton":
            return action
        if action["id"] == "bridge://restart_wave":
            fallback = action
    return fallback


class Encounters:
    """Only observations from real elite fights enter the PPO rollout."""
    def __init__(self, game, frozen, record, check):
        self.game = game
        self.frozen = frozen
        self.record = record
        self.check = check
        self.needs_reset = True
        self.steps = self.frozen_steps = self.encounters = 0
        self.observation = None
        self.at_start = True

    def reset(self):
        while True:
            self.check()
            if self.needs_reset:
                self.observation, _ = self.game.reset()
                self.needs_reset = False
            before = self.game.last_state
            if targets(before):
                self.encounters += 1
                self.at_start = True
                return self.observation, {}
            a, _ = self.frozen.predict(self.observation, deterministic=False)
            self.observation, _, done, trunc, info = self.game.step(int(a))
            self.frozen_steps += 1
            self.needs_reset = done or trunc
            self.record(before, self.game.last_state, info, None, None)

    def step(self, action):
        self.check()
        before = self.game.last_state
        if not targets(before):
            raise RuntimeError("Outside an elite encounter")
        self.observation, reward, done, trunc, info = self.game.step(action)
        self.steps += 1
        self.needs_reset = done or trunc
        after = self.game.last_state
        # End the PPO episode at the encounter boundary even when combat continues.
        # Preserve the current game so later waves keep the same build.
        end = done or trunc or not targets(after) or before["wave"]["number"] != after["wave"]["number"]
        self.record(before, after, info, float(reward), end)
        self.at_start = False
        return self.observation, reward, bool(end and not trunc), trunc, info
