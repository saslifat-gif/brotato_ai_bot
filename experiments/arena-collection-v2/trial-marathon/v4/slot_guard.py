"""Validate Slingshot offers against a matching native shop snapshot."""
def unavailable_tiers(state, saved):
    if not saved or state.get("phase") != "shop":
        return []
    if (saved.get("stats", {}).get("weapon_slot") != 6
            or saved.get("gold") != state["counters"]["materials"]
            or saved.get("wave") != state["wave"]["number"]
            or saved.get("character") != state["build"].get("character_id")):
        return []
    ids = [g.get("id", "") for g in state["build"].get("weapons", [])]
    valid = {"weapon_slingshot_" + str(i) for i in range(1, 5)}
    if len(ids) != 6 or not set(ids) <= valid or sorted(ids) != sorted(saved.get("weapons", [])):
        return []
    return [i for i in (1, 2, 3) if "weapon_slingshot_" + str(i) not in ids]
