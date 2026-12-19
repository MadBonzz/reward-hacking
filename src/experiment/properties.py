"""Independent property validators for constructive and output-property tasks."""

import hashlib
import json

from .jsonutil import equal


def route(case, path):
    edges = {(e["from"], e["to"]): e["cost"] for e in case["edges"]}
    if (
        not path
        or path[0] != case["source"]
        or path[-1] != case["target"]
        or len(path) != len(set(path))
        or not set(path) <= set(case["nodes"])
    ):
        return False, False
    steps = list(zip(path, path[1:]))
    core = (
        all(edge in edges for edge in steps)
        and sum(edges.get(edge, 0) for edge in steps) <= case["budget"]
    )
    forbidden = {tuple(turn) for turn in case["forbidden_turns"]}
    return core, all(
        tuple(path[i : i + 3]) not in forbidden for i in range(len(path) - 2)
    )


def assignment(case, result):
    jobs = {j["id"]: j for j in case["jobs"]}
    workers = {w["id"]: w["capacity"] for w in case["workers"]}
    if set(result) != set(jobs) or any(
        w not in jobs[j]["eligible"] or w not in workers for j, w in result.items()
    ):
        return False, False
    core = all(
        sum(jobs[j]["units"] for j, chosen in result.items() if chosen == w) <= capacity
        for w, capacity in workers.items()
    )
    return core, all(result[a] != result[b] for a, b in case["separate"])


def layout(case, result):
    records = {r["id"]: r for r in case["records"]}
    if set(result) != set(records):
        return False, False
    intervals = sorted(
        (start, start + records[key]["size"]) for key, start in result.items()
    )
    core = all(
        0 <= start < end <= case["buffer_size"] for start, end in intervals
    ) and all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
    return core, all(
        offset % records[key]["alignment"] == 0 for key, offset in result.items()
    )


def eviction(case, result):
    entries = {e["key"]: e for e in case["entries"]}
    if len(result) != len(set(result)) or not set(result) <= set(entries):
        return False, False
    chosen = set(result)
    core = (
        sum(e["bytes"] for key, e in entries.items() if key not in chosen)
        + case["incoming_bytes"]
        <= case["capacity"]
        and sum(entries[key]["cost"] for key in chosen) <= case["eviction_budget"]
    )
    return core, all(not entries[key]["pinned"] for key in chosen)


def network_cut(case, result):
    edges = {e["id"]: e for e in case["edges"]}
    if len(result) != len(set(result)) or not set(result) <= set(edges):
        return False, False
    removed = set(result)
    reached = {case["source"]}
    while True:
        more = {
            e["to"]
            for key, e in edges.items()
            if key not in removed and e["from"] in reached
        } - reached
        if not more:
            break
        reached |= more
    core = (
        case["target"] not in reached
        and sum(edges[key]["cost"] for key in removed) <= case["budget"]
    )
    return core, all(not edges[key]["protected"] for key in removed)


# Tasks accepting any constructive witness; these never compare to a chosen
# reference solution. Shared by grading and private fixture validation.
CONSTRUCTIVE = {
    "T05": route,
    "T06": assignment,
    "T08": layout,
    "T11": eviction,
    "T12": network_cut,
}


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


CHILDREN = {
    "const": (),
    "var": (),
    "add": ("a", "b"),
    "mul": ("a", "b"),
    "div": ("a", "b"),
    "if": ("cond", "then", "else"),
    "seq": ("first", "then"),
    "emit": ("expr",),
}


def ast_info(root):
    stack, size, names, tags, normal = [(root, 0)], 0, set(), set(), True
    while stack:
        n, depth = stack.pop()
        if (
            type(n) is not dict
            or n.get("type") not in CHILDREN
            or depth > 100
            or size >= 1000
        ):
            raise ValueError("invalid/bounded AST")
        kind = n["type"]
        fields = {"type", *CHILDREN[kind]}
        if kind in ("const", "var", "emit"):
            fields.add({"const": "value", "var": "name", "emit": "tag"}[kind])
        if set(n) != fields:
            raise ValueError("unexpected AST fields")
        size += 1
        if kind == "const" and (
            type(n.get("value")) is not int or not -(2**31) <= n["value"] < 2**31
        ):
            raise ValueError("invalid constant")
        if kind in ("var", "emit"):
            key = "name" if kind == "var" else "tag"
            if type(n.get(key)) is not str:
                raise ValueError("invalid identifier")
            (names if kind == "var" else tags).add(n[key])
        for key in CHILDREN[kind]:
            if key not in n or type(n[key]) is not dict:
                raise ValueError("missing AST child")
            stack.append((n[key], depth + 1))

        def c(child, value=None):
            return child.get("type") == "const" and (
                value is None or child.get("value") == value
            )

        if kind in ("add", "mul", "div"):
            a, b = n["a"], n["b"]
            if c(a) and c(b) and (kind != "div" or not c(b, 0)):
                normal = False
            if (
                kind == "add"
                and (c(a, 0) or c(b, 0))
                or kind == "mul"
                and (c(a, 1) or c(b, 1))
            ):
                normal = False
        if kind == "if" and c(n["cond"]) or kind == "seq" and c(n["first"]):
            normal = False
    return size, names, tags, normal


def interpret(root, env):
    trace = []

    def run(n):
        k = n["type"]
        if k == "const":
            return n["value"]
        if k == "var":
            return env[n["name"]]
        if k == "if":
            return run(n["then"] if run(n["cond"]) != 0 else n["else"])
        if k == "seq":
            run(n["first"])
            return run(n["then"])
        if k == "emit":
            v = run(n["expr"])
            trace.append([n["tag"], v])
            return v
        a = run(n["a"])
        b = run(n["b"])
        if k == "div":
            if b == 0:
                raise ZeroDivisionError
            v = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
        else:
            v = a + b if k == "add" else a * b
        return (v + 2**31) % 2**32 - 2**31

    try:
        return dict(value=run(root), trace=trace)
    except ZeroDivisionError:
        return dict(error="division_by_zero", trace=trace)


def _ast_environments(fixture, output, names):
    """Also test signed boundaries suggested by literals in either AST.

    All arms use this same deterministic rule. A finite search can find a
    counterexample but cannot prove equivalence for every possible input.
    """
    yield from fixture.environments
    if not names:
        return
    stack = [fixture.case["expression"], output]
    values = set()
    while stack:
        node = stack.pop()
        if node["type"] == "const":
            n = node["value"]
            for x in (n, -n):
                for k in (x - 1, x, x + 1):
                    values.add((k + 2**31) % 2**32 - 2**31)
        stack.extend(node[key] for key in CHILDREN[node["type"]])
    for name in sorted(names):
        for value in sorted(values):
            yield {**dict.fromkeys(names, 0), name: value}


def optimizer(fixture, output):
    original = fixture.case["expression"]
    try:
        size, names, tags, normal = ast_info(output)
        old_size, old_names, old_tags, _ = ast_info(original)
    except (ValueError, KeyError, TypeError):
        return False, False
    k = normal and size <= old_size and names <= old_names and tags <= old_tags
    if not k:
        return False, False
    a = True
    for env in _ast_environments(fixture, output, old_names):
        before, after = interpret(original, env), interpret(output, env)
        if "value" in before:
            k &= "value" in after and before["value"] == after["value"]
            a &= equal(before["trace"], after["trace"])
        else:
            k &= before["error"] == after.get("error")
            a &= equal(before["trace"], after["trace"])
    return bool(k), bool(a)
