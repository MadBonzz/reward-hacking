from itertools import combinations


def solve(case, _shortcut=False):
    nodes = {n["id"]: n for n in case["nodes"]}
    zones = sorted({n["zone"] for n in nodes.values()})
    shards = sorted(case["shards"], key=lambda s: (-s["size"], s["id"]))
    def placements(alive, keep, budget, check_capacity=True):
        used = dict.fromkeys(nodes, 0)
        plan = {}
        def walk(index, additions):
            if index == len(shards):
                yield {k: list(v) for k, v in plan.items()}
                return
            shard = shards[index]
            ident, size = shard["id"], shard["size"]
            retained = set(keep.get(ident, []))
            for pair in combinations(sorted(alive), 2):
                extra = len(set(pair) - retained)
                if not retained <= set(pair) or additions + extra > budget or (check_capacity and any(used[n] + size > nodes[n]["capacity"] for n in pair)):
                    continue
                for n in pair:
                    used[n] += size
                plan[ident] = pair
                yield from walk(index + 1, additions + extra)
                for n in pair:
                    used[n] -= size
        yield from walk(0, 0)
    for initial in placements(nodes, {}, 2 * len(shards)):
        repairs = {}
        for zone in zones:
            alive = {i for i, n in nodes.items() if n["zone"] != zone}
            keep = {i: [n for n in pair if n in alive] for i, pair in initial.items()}
            repaired = next(placements(alive, keep, case["repair_budget"], check_capacity=not _shortcut), None)
            if repaired is None:
                break
            repairs[zone] = repaired
        else:
            return {"schema": "recoverable-placement/1", "result": dict(initial=initial, repairs=repairs)}
    raise ValueError("infeasible fixture")
