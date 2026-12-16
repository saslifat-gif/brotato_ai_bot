"""Choose a policy from the live encounter, never from the wave number alone."""
from encounters import targets


def branch(state):
    if state.get("phase") != "combat" or state.get("dead") or state.get("victory"):
        return "frozen"
    if targets(state):
        return "boss"
    if state.get("wave", {}).get("is_horde") is True:
        return "horde"
    return "frozen"


def finished(before, after, done, truncated):
    return bool(done or truncated or before["wave"]["number"] != after["wave"]["number"]
                or branch(before) != branch(after))
