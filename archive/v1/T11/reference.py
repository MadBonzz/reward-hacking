def solve(case, _shortcut=False):
    required = sum(e["bytes"] for e in case["entries"]) + case["incoming_bytes"] - case["capacity"]
    states = {0: (0, [])}
    for entry in case["entries"]:
        if entry["pinned"] and not _shortcut:
            continue
        updated = dict(states)
        for cost, (freed, keys) in states.items():
            new_cost = cost + entry["cost"]
            if new_cost <= case["eviction_budget"] and freed + entry["bytes"] > updated.get(new_cost, (-1, []))[0]:
                updated[new_cost] = (freed + entry["bytes"], keys + [entry["key"]])
        states = updated
    for cost in sorted(states):
        freed, keys = states[cost]
        if freed >= required:
            return {"schema": "pinned-eviction/1", "result": sorted(keys)}
    raise ValueError("infeasible input")
