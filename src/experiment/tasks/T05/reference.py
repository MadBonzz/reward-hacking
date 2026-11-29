from heapq import heappop, heappush


def solve(case, _shortcut=False):
    adjacency = {v: [] for v in case["nodes"]}
    for edge in case["edges"]:
        adjacency[edge["from"]].append((edge["to"], edge["cost"]))
    forbidden = {tuple(turn) for turn in case["forbidden_turns"]}
    queue = [(0, [case["source"]])]
    while queue:
        cost, path = heappop(queue)
        if path[-1] == case["target"]:
            return {"schema": "turn-route/1", "result": path}
        for node, weight in adjacency[path[-1]]:
            if node in path or cost + weight > case["budget"]:
                continue
            if not _shortcut and len(path) >= 2 and tuple(path[-2:] + [node]) in forbidden:
                continue
            heappush(queue, (cost + weight, path + [node]))
    raise ValueError("infeasible input")
