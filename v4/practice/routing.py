"""Select the active policy from game state and isolate encounter boundaries."""


def targets(state):
    if state.get("phase") != "combat" or state.get("dead") or state.get("victory"):
        return []
    return [
        str(enemy.get("id") or "unknown")
        for enemy in state.get("enemies", ())
        if not enemy.get("dead")
        and any(enemy.get(flag) for flag in ("is_boss", "is_elite", "boss_roster"))
    ]


def retry_action(state):
    if state.get("phase") != "game_over" or state.get("victory") or state["wave"]["number"] <= 1:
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


def branch(state):
    if state.get("phase") != "combat" or state.get("dead") or state.get("victory"):
        return "frozen"
    if targets(state):
        return "boss"
    if state.get("wave", {}).get("is_horde") is True:
        return "horde"
    return "frozen"


def finished(before, after, done, truncated):
    return bool(
        done
        or truncated
        or before["wave"]["number"] != after["wave"]["number"]
        or branch(before) != branch(after)
    )
