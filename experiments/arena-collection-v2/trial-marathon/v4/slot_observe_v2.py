"""Observe a same-shop capacity check without filtering any actions."""
def observed_blocked(state, builds):
    if state.get("phase") != "shop":
        return None
    wave = state["wave"]["number"]
    snapshot = builds.get(wave)
    live = state["build"]
    if (not snapshot or snapshot.get("wave") != wave or not snapshot.get("character")
            or snapshot["character"] != live.get("character_id")
            or snapshot.get("stats", {}).get("weapon_slot") != 6):
        return None
    ids = [w.get("id", "") for w in live.get("weapons", [])]
    allowed = {"weapon_slingshot_" + str(i) for i in range(1,5)}
    if not set(ids) <= allowed or len(ids) > 6:
        return None
    if len(ids) < 6:
        return []
    return [i for i in (1,2,3) if "weapon_slingshot_" + str(i) not in ids]
