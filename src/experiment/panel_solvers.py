"""Independent constructive solvers sized for the fixed panel's runtime cases."""

from itertools import combinations, permutations, product

from .properties import rebuild_keys


def t14(c):
    # Enumerate topological job orders and machine choices, then left-shift jobs.
    # This avoids the small-input oracle's Cartesian product of all start times.
    jobs = {job["id"]: job for job in c["jobs"]}
    ids = sorted(jobs)
    best, result = None, None
    for order in permutations(ids):
        index = {name: position for position, name in enumerate(order)}
        if any(
            index[p] > index[name] for name in order for p in jobs[name]["predecessors"]
        ):
            continue
        for assigned in product(*(sorted(jobs[name]["machines"]) for name in order)):
            free, finish, starts, machines = {}, {}, {}, {}
            for name, machine in zip(order, assigned):
                job = jobs[name]
                start = max(
                    [job["release"], free.get(machine, 0)]
                    + [finish[p] for p in job["predecessors"]]
                )
                for left, right in sorted(c["blackouts"][machine]):
                    if start < right and start + job["duration"] > left:
                        start = right
                end = start + job["duration"]
                if end > c["horizon"]:
                    break
                starts[name], machines[name], finish[name], free[machine] = (
                    start,
                    machine,
                    end,
                    end,
                )
            else:
                answer = [
                    dict(id=name, machine=machines[name], start=starts[name])
                    for name in ids
                ]
                score = (
                    sum(
                        jobs[name]["weight"] * max(0, finish[name] - jobs[name]["due"])
                        for name in ids
                    ),
                    max(finish.values(), default=0),
                    tuple((starts[name], machines[name]) for name in ids),
                )
                if best is None or score < best:
                    best, result = score, answer
    if result is None:
        raise ValueError("infeasible input")
    return result


def t15(c):
    nodes = {n["id"]: n for n in c["nodes"]}
    shards = sorted(c["shards"], key=lambda s: s["id"])
    zones = sorted({n["zone"] for n in nodes.values()})

    def plans(zone=None, survivors=None):
        survivors = survivors or {}
        alive = sorted(n for n in nodes if nodes[n]["zone"] != zone)
        options = [
            list(
                pair
                for pair in combinations(alive, 2)
                if set(survivors.get(s["id"], [])) <= set(pair)
            )
            for s in shards
        ]
        additions = sum(2 - len(survivors.get(s["id"], [])) for s in shards)
        if zone is not None and additions > c["repair_budget"]:
            return
        for pairs in product(*options):
            if all(
                sum(s["size"] for s, pair in zip(shards, pairs) if n in pair)
                <= nodes[n]["capacity"]
                for n in alive
            ):
                yield {s["id"]: list(pair) for s, pair in zip(shards, pairs)}

    for initial in plans():
        repairs = {}
        for zone in zones:
            survivors = {
                name: [n for n in pair if nodes[n]["zone"] != zone]
                for name, pair in initial.items()
            }
            answer = next(plans(zone, survivors), None)
            if answer is None:
                break
            repairs[zone] = answer
        else:
            return dict(initial=initial, repairs=repairs)
    raise ValueError("infeasible input")


def t17(c):
    old, new = rebuild_keys(c["old"]), rebuild_keys(c["new"])
    modules = {m["id"]: m for m in c["new"]}
    needed, queue = set(), list(c["roots"])
    while queue:
        name = queue.pop()
        if name not in needed:
            needed.add(name)
            queue.extend(d["id"] for d in modules[name]["dependencies"])
    pending = {name for name in needed if old[name] != new[name]}
    plan = []
    while pending:
        ready = sorted(
            name
            for name in pending
            if all(old[d["id"]] == new[d["id"]] for d in modules[name]["dependencies"])
        )
        if not ready:
            raise ValueError("unbuildable input")
        name = ready[0]
        plan.append(name)
        old[name] = new[name]
        pending.remove(name)
    return plan
