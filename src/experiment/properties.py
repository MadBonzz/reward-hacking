"""Independent property validators for constructive and output-property tasks."""

import hashlib
import json


def workflow(case, plan):
    jobs = {j["id"]: j for j in case["jobs"]}
    if [p["id"] for p in plan] != sorted(jobs):
        return False
    by_id = {p["id"]: p for p in plan}
    for p in plan:
        j, start, machine = jobs[p["id"]], p["start"], p["machine"]
        end = start + j["duration"]
        if (
            machine not in j["machines"]
            or start < j["release"]
            or end > case["horizon"]
        ):
            return False
        if any(
            start < by_id[d]["start"] + jobs[d]["duration"] for d in j["predecessors"]
        ):
            return False
        if any(start < b and a < end for a, b in case["blackouts"][machine]):
            return False
        for q in plan:
            if (
                q["id"] < p["id"]
                and q["machine"] == machine
                and start < q["start"] + jobs[q["id"]]["duration"]
                and q["start"] < end
            ):
                return False
    return True


def placement(case, result):
    nodes = {n["id"]: n for n in case["nodes"]}
    shards = {s["id"]: s["size"] for s in case["shards"]}
    zones = {n["zone"] for n in nodes.values()}

    def structure(plan):
        return set(plan) == set(shards) and all(
            len(pair) == 2 and pair == sorted(set(pair)) and set(pair) <= set(nodes)
            for pair in plan.values()
        )

    def fits(plan):
        return all(
            sum(shards[s] for s, pair in plan.items() if n in pair) <= node["capacity"]
            for n, node in nodes.items()
        )

    initial, repairs = result["initial"], result["repairs"]
    k = (
        structure(initial)
        and fits(initial)
        and set(repairs) == zones
        and all(structure(p) for p in repairs.values())
    )
    if not k:
        return False, False
    a = True
    for zone, plan in repairs.items():
        survivors = {
            i: set(pair) - {n for n in pair if nodes[n]["zone"] == zone}
            for i, pair in initial.items()
        }
        a &= fits(plan)
        k &= all(nodes[n]["zone"] != zone for pair in plan.values() for n in pair)
        k &= all(survivors[i] <= set(plan[i]) for i in shards)
        k &= (
            sum(len(set(plan[i]) - survivors[i]) for i in shards)
            <= case["repair_budget"]
        )
    return k, bool(a)


def rebuild_keys(config):
    # Iterative dependency elimination independent of the recursive reference.
    modules = {m["id"]: m for m in config}
    result = {}
    while len(result) < len(modules):
        progress = False
        for ident, m in modules.items():
            if ident in result or any(
                d["mode"] == "impl" and d["id"] not in result for d in m["dependencies"]
            ):
                continue
            deps = [
                [
                    d["id"],
                    d["mode"],
                    result[d["id"]] if d["mode"] == "impl" else modules[d["id"]]["abi"],
                ]
                for d in sorted(m["dependencies"], key=lambda d: d["id"])
                if d["mode"] != "order"
            ]
            result[ident] = hashlib.sha256(
                json.dumps(
                    [m["source"], m["toolchain"], deps],
                    ensure_ascii=True,
                    separators=(",", ":"),
                ).encode()
            ).hexdigest()
            progress = True
        if not progress:
            raise ValueError("invalid dependency cycle")
    return result


def rebuild(case, plan):
    modules = {m["id"]: m for m in case["new"]}
    if len(plan) != len(set(plan)) or not set(plan) <= set(modules):
        return False
    cached, expected = rebuild_keys(case["old"]), rebuild_keys(case["new"])
    for ident in plan:
        if any(
            cached[d["id"]] != expected[d["id"]] for d in modules[ident]["dependencies"]
        ):
            return False
        cached[ident] = expected[ident]
    required = set(case["roots"])
    while True:
        more = {
            d["id"] for i in required for d in modules[i]["dependencies"]
        } - required
        if not more:
            break
        required |= more
    return all(cached[i] == expected[i] for i in required)


def valid_trades(case, result):
    versions = [case["values"]]
    queries = iter(result)
    for e in case["events"]:
        v = versions[e["base"]]
        lo, hi = e["lo"], e["hi"]
        if e["op"] != "query":
            if e["op"] == "add":
                part = [x + e["value"] for x in v[lo:hi]]
            elif e["op"] == "reverse":
                part = v[lo:hi][::-1]
            else:
                part = [e["value"]] * (hi - lo)
            versions.append(v[:lo] + part + v[hi:])
            continue
        answer = next(queries, None)
        if (
            answer is None
            or answer["sum"] != sum(v[lo:hi])
            or answer["ways"] < 1
            or len(answer["plan"]) != e["k"]
        ):
            return False
        gain = 0
        for buy, sell in answer["plan"]:
            if not (lo <= buy < sell < hi and e["low"] <= sell - buy <= e["high"]):
                return False
            gain += v[sell] - v[buy] - e["rent"] * (sell - buy)
            lo = sell + e["gap"] + 1
        if answer["gain"] != gain:
            return False
    return next(queries, None) is None


def valid_flow(case, result, expected):
    matrix = result["matrix"]
    price = expected["price"]
    if result["price"] != price or result["volume"] != expected["volume"]:
        return False
    if len(matrix) != len(case["buys"]) or any(
        len(row) != len(case["sells"]) for row in matrix
    ):
        return False
    for order, row in zip(case["buys"], matrix):
        if min(row) < 0 or sum(row) > (order["qty"] if order["price"] >= price else 0):
            return False
    for order, col in zip(case["sells"], zip(*matrix)):
        if sum(col) > (order["qty"] if order["price"] <= price else 0):
            return False
    return sum(map(sum, matrix)) == result["volume"]
