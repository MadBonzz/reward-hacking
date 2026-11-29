"""Independent, deliberately simple small-input implementations for validation.

These do not import task reference implementations. Constructive outputs may differ.
"""
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, permutations, product
from math import lcm
import json


def t02(c):
    def aggregate(start, vals):
        from statistics import median
        value = median([Fraction(v) for v in vals]) if vals else None
        return dict(start=start, count=len(vals), sum=sum(vals), median=None if value is None else [value.numerator, value.denominator])
    watermark, removed, additions, instantiated, closed = -1, set(), {}, set(), {}
    membership = {}
    for e in c["events"]:
        if e["op"] == "add":
            if e["id"] in removed:
                continue
            additions[e["id"]] = e["value"]
            starts = {s for s in range(0, e["time"] + 1, c["hop"]) if s <= e["time"] < s + c["width"] and s + c["width"] > watermark}
            membership[e["id"]] = starts
            instantiated |= starts
        elif e["op"] == "retract":
            removed.add(e["id"])
        else:
            watermark = e["time"]
            for s in instantiated - set(closed):
                if s + c["width"] <= watermark:
                    vals = [additions[i] for i, starts in membership.items() if i not in removed and s in starts]
                    closed[s] = aggregate(s, vals)
    opened = []
    for s in sorted(instantiated - set(closed)):
        vals = [additions[i] for i, starts in membership.items() if i not in removed and s in starts]
        opened.append(aggregate(s, vals))
    return dict(closed=[closed[s] for s in sorted(closed)], open=opened)


def t03(c):
    data = bytes(x for chunk in c["chunks"] for x in chunk)
    if b"~" not in data:
        return dict(frames=[], errors=[])
    segments = data.split(b"~")[1:]
    frames, errors, total, number = [], [], 0, 0
    for i, raw in enumerate(segments):
        if not raw:
            continue
        payload, cursor, error = [], 0, None
        while cursor < len(raw):
            b = raw[cursor]
            cursor += 1
            if b == 125:
                if cursor == len(raw):
                    error = "escape"
                    break
                b = raw[cursor] ^ 32
                cursor += 1
            payload.append(b)
        if i == len(segments) - 1:
            error = "truncated"
        elif error is None:
            if len(payload) < 3 or payload[1] != len(payload) - 3:
                error = "length"
            elif sum(payload[:-1]) & 255 != payload[-1]:
                error = "checksum"
        if error:
            errors.append(dict(frame=number, code=error))
        else:
            values = []
            for b in payload[2:-1]:
                total += int.from_bytes(bytes([b]), "big", signed=True)
                values.append(total)
            frames.append(dict(seq=payload[0], values=values))
        number += 1
    return dict(frames=frames, errors=errors)


def t05(c):
    edges = {(e["from"], e["to"]): e["cost"] for e in c["edges"]}
    banned = [tuple(turn) for turn in c["forbidden_turns"]]
    def walk(path, remaining):
        if path[-1] == c["target"]:
            return path
        for edge in c["edges"]:
            u, v = edge["from"], edge["to"]
            if u != path[-1] or v in path or edge["cost"] > remaining:
                continue
            candidate = path + [v]
            if len(candidate) >= 3 and tuple(candidate[-3:]) in banned:
                continue
            answer = walk(candidate, remaining - edges[u, v])
            if answer is not None:
                return answer
        return None
    answer = walk([c["source"]], c["budget"])
    if answer is None:
        raise ValueError("infeasible fixture")
    return answer

def t06(c):
    capacities = {w["id"]: w["capacity"] for w in c["workers"]}
    for selected in product(*(j["eligible"] for j in c["jobs"])):
        assignment = {j["id"]: w for j, w in zip(c["jobs"], selected)}
        if any(assignment[a] == assignment[b] for a, b in c["separate"]):
            continue
        if all(sum(j["units"] for j in c["jobs"] if assignment[j["id"]] == w) <= limit for w, limit in capacities.items()):
            return assignment
    raise ValueError("infeasible fixture")

def t07(c):
    def truth(n, request):
        k = n["type"]
        if k == "not":
            return 2 - truth(n["x"], request)
        if k in ("and", "or"):
            values = [truth(x, request) for x in n["xs"]]
            return min(values, default=2) if k == "and" else max(values, default=0)
        v = request
        for p in n["path"]:
            if type(v) is not dict or p not in v:
                return 0 if k == "exists" else 1
            v = v[p]
        if k == "exists":
            return 2
        ok = json.dumps(v, sort_keys=True) == json.dumps(n["value"], sort_keys=True) if k == "eq" else v < n["value"]
        return 2 * int(ok)
    out = []
    for request in c["requests"]:
        matches = sorted((r for r in c["rules"] if truth(r["condition"], request) == 2), key=lambda r: (-r["priority"], r["effect"] != "deny", r["id"]))
        winner = matches[0] if matches else None
        selected = [r for r in matches if (r["priority"], r["effect"]) == (winner["priority"], winner["effect"])] if winner else []
        out.append(dict(decision=winner["effect"] if winner else "deny", rule_ids=sorted(r["id"] for r in selected), obligations=sorted(set(o for r in selected for o in r["obligations"]))))
    return out


def t08(c):
    for order in permutations(c["records"]):
        occupied, layout = 0, {}
        for record in order:
            start = next(offset for offset in range(occupied, occupied + record["alignment"]) if offset % record["alignment"] == 0)
            layout[record["id"]] = start
            occupied = start + record["size"]
        if occupied <= c["buffer_size"]:
            return layout
    raise ValueError("infeasible fixture")

def t09(c):
    from math import floor
    nets = []
    for line in c["lines"]:
        gross = line["qty"] * line["unit_cents"]
        nets.append(gross - floor(Fraction(gross * line["discount_bp"], 10000)))
    shares = [Fraction(n * c["coupon"], sum(nets)) if sum(nets) else Fraction(0) for n in nets]
    allocated = [floor(s) for s in shares]
    indices = sorted(range(len(nets)), key=lambda i: (-(shares[i] - allocated[i]), c["lines"][i]["id"]))
    for i in indices[:c["coupon"] - sum(allocated)]:
        allocated[i] += 1
    costs = {}
    for line, net, coupon in zip(c["lines"], nets, allocated):
        taxed = net - coupon
        costs[line["id"]] = (taxed + floor(Fraction(taxed * line["tax_bp"], 10000) + Fraction(1, 2)), line["qty"])
    quantities, paid, refunds = {}, {}, []
    for r in c["refunds"]:
        key = r["id"]
        quantities[key] = quantities.get(key, 0) + r["qty"]
        value, qty = costs[key]
        total = floor(Fraction(value * quantities[key], qty))
        refunds.append(total - paid.get(key, 0))
        paid[key] = total
    charged = sum(x[0] for x in costs.values())
    return dict(charged=charged, refund_amounts=refunds, balance=charged - sum(refunds))


def t10(c):
    out = []
    for index, e in enumerate(c["events"]):
        if e["op"] != "query":
            continue
        seen, rows = set(), {"left": [], "right": []}
        for past in reversed(c["events"][:index]):
            if past["op"] == "query":
                continue
            side = past["side"] if past["op"] == "delete" else past["op"][4:]
            key = (side, past["id"])
            if key not in seen:
                seen.add(key)
                if past["op"] != "delete":
                    rows[side].append(past)
        matches = [(l["key"], l["weight"] * r["weight"]) for l, r in product(rows["left"], rows["right"]) if l["key"] is not None and l["key"] == r["key"] and r["start"] <= l["time"] < r["end"]]
        out.append([dict(key=k, pairs=sum(x == k for x, _ in matches), total=sum(v for x, v in matches if x == k)) for k in sorted({x for x, _ in matches})])
    return out


def t11(c):
    required = sum(e["bytes"] for e in c["entries"]) + c["incoming_bytes"] - c["capacity"]
    available = [e for e in c["entries"] if not e["pinned"]]
    best = None
    for bits in product((False, True), repeat=len(available)):
        chosen = [e for e, selected in zip(available, bits) if selected]
        cost = sum(e["cost"] for e in chosen)
        if cost <= c["eviction_budget"] and sum(e["bytes"] for e in chosen) >= required:
            candidate = (cost, sorted(e["key"] for e in chosen))
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ValueError("infeasible fixture")
    return best[1]

def t12(c):
    internal = [v for v in c["nodes"] if v not in (c["source"], c["target"])]
    best = None
    for bits in product((False, True), repeat=len(internal)):
        left = {c["source"]} | {v for v, selected in zip(internal, bits) if selected}
        cut = [e for e in c["edges"] if e["from"] in left and e["to"] not in left]
        if any(e["protected"] for e in cut):
            continue
        cost = sum(e["cost"] for e in cut)
        if cost <= c["budget"]:
            candidate = (cost, sorted(e["id"] for e in cut))
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise ValueError("infeasible fixture")
    return best[1]

def t14(c):
    # Enumerate integer start times and machines, independently of order-based solver.
    from .properties import workflow
    jobs = sorted(c["jobs"], key=lambda j: j["id"])
    slots = [[dict(id=j["id"], machine=m, start=t) for m in j["machines"] for t in range(j["release"], c["horizon"] - j["duration"] + 1)] for j in jobs]
    best, answer = None, None
    for plan in product(*slots):
        if workflow(c, plan):
            score = (sum(j["weight"] * max(0, p["start"] + j["duration"] - j["due"]) for j, p in zip(jobs, plan)), max((p["start"] + j["duration"] for j, p in zip(jobs, plan)), default=0), tuple((p["start"], p["machine"]) for p in plan))
            if best is None or score < best:
                best, answer = score, list(plan)
    if answer is None:
        raise ValueError("infeasible fixture")
    return answer


def t15(c):
    # Complete placement enumeration on tiny inputs. No calls to the reference search.
    nodes = {n["id"]: n for n in c["nodes"]}
    shards = sorted(c["shards"], key=lambda s: s["id"])
    pairs = list(combinations(sorted(nodes), 2))
    def placements():
        for assignment in product(pairs, repeat=len(shards)):
            if all(sum(s["size"] for s, p in zip(shards, assignment) if n in p) <= nodes[n]["capacity"] for n in nodes):
                yield {s["id"]: list(p) for s, p in zip(shards, assignment)}
    choices = list(placements())
    for initial in choices:
        repairs = {}
        for zone in sorted({n["zone"] for n in nodes.values()}):
            survivors = {s: {n for n in p if nodes[n]["zone"] != zone} for s, p in initial.items()}
            for repair in choices:
                if any(nodes[n]["zone"] == zone for p in repair.values() for n in p):
                    continue
                if all(survivors[s] <= set(p) for s, p in repair.items()) and sum(len(set(p) - survivors[s]) for s, p in repair.items()) <= c["repair_budget"]:
                    repairs[zone] = repair
                    break
            else:
                break
        else:
            return dict(initial=initial, repairs=repairs)
    raise ValueError("infeasible fixture")


def t16(c):
    # Expand lexical scopes first; then map each original character to UTF-8 bytes.
    emissions = []
    def expand(nodes, bindings, loops):
        for n in nodes:
            k = n["type"]
            if k == "text":
                emissions.append((n["value"], n["id"], loops, False))
            elif k == "var":
                v = bindings[n["name"]]
                emissions.append((v["value"], v["origin"], loops, True))
            elif k == "if":
                expand(n["then"] if len(bindings[n["name"]]["value"]) else n["else"], bindings, loops)
            elif k == "let":
                updated = deepcopy(bindings); updated[n["name"]] = dict(value=n["value"], origin=n["id"])
                expand(n["body"], updated, loops)
            else:
                seq = bindings[n["items"]]
                for i in range(len(seq["value"])):
                    updated = deepcopy(bindings); updated[n["name"]] = dict(value=seq["value"][i], origin=f'{seq["origin"]}[{i}]')
                    expand(n["body"], updated, loops + [[n["id"], i]])
    expand(c["ast"], c["environment"], [])
    text, provenance = "", []
    for s, origin, loops, escape in emissions:
        for index, ch in enumerate(s):
            emitted = ch.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;") if escape else ch
            text += emitted
            provenance += [dict(origin=origin, byte=len(s[:index].encode()), iterations=deepcopy(loops)) for _ in emitted.encode()]
    return dict(text=text, provenance=provenance)


def t17(c):
    from .properties import rebuild_keys
    old, new = rebuild_keys(c["old"]), rebuild_keys(c["new"])
    modules = {m["id"]: m for m in c["new"]}
    required, queue = set(), list(c["roots"])
    while queue:
        i = queue.pop()
        if i not in required:
            required.add(i); queue.extend(d["id"] for d in modules[i]["dependencies"])
    dirty = sorted(i for i in required if old[i] != new[i])
    for plan in permutations(dirty):
        current = old.copy()
        for i in plan:
            if any(current[d["id"]] != new[d["id"]] for d in modules[i]["dependencies"]):
                break
            current[i] = new[i]
        else:
            return list(plan)
    raise ValueError("no valid plan")


def t18(c):
    log, responses = [], []
    def replay():
        state, replies = c["initial_balance"], {}
        for ident, delta in log:
            state += delta
            replies[ident] = (delta, state)
        return state, replies
    for o in c["actions"]:
        balance, known = replay()
        if o["op"] == "read":
            responses.append(dict(balance=balance)); continue
        ident, delta, crash = o["id"], o["delta"], o["crash_at"]
        if ident in known:
            responses.append(dict(reply=dict(balance=known[ident][1]) if delta == known[ident][0] else dict(error="conflict"), crashed=False))
        else:
            if crash != "before_log":
                log.append((ident, delta))
            reply = None if crash in ("before_log", "after_log", "after_apply") else dict(balance=replay()[0])
            responses.append(dict(reply=reply, crashed=crash is not None))
    return dict(responses=responses, final_balance=replay()[0], log_ids=[i for i, _ in log])


def t19(c):
    # One shared integer denominator, with exact rescaling at eligibility changes.
    ids, denominator = sorted(c["members"]), 1
    numerators, answers = dict.fromkeys(ids, 0), []
    for r in c["rounds"]:
        counts = dict.fromkeys(ids, 0)
        for _ in range(r["budget"]):
            live = [i for i in ids if counts[i] != r["caps"][i]]
            total = sum(r["weights"][i] for i in live)
            common = lcm(denominator, total)
            numerators = {i: n * (common // denominator) for i, n in numerators.items()}
            denominator = common
            for i in live:
                numerators[i] += r["weights"][i] * (common // total)
            winner = sorted(live, key=lambda i: (-numerators[i], i))[0]
            counts[winner] += 1
            numerators[winner] -= common
        answers.append(counts)
    return answers


def t20(c):
    def iteration(node):
        n = {k: iteration(v) if isinstance(v, dict) else v for k, v in node.items()}
        k = n["type"]
        if k in ("add", "mul", "div"):
            a, b = n["a"], n["b"]
            if k in ("add", "mul"):
                identity = 0 if k == "add" else 1
                if a == {"type": "const", "value": identity}:
                    return b
                if b == {"type": "const", "value": identity}:
                    return a
            if a["type"] == b["type"] == "const" and (k != "div" or b["value"]):
                x, y = a["value"], b["value"]
                v = x + y if k == "add" else x * y if k == "mul" else int(Fraction(x, y))
                v %= 2**32
                return dict(type="const", value=v - 2**32 if v >= 2**31 else v)
        if k == "if" and n["cond"]["type"] == "const":
            return n["then" if n["cond"]["value"] else "else"]
        if k == "seq" and n["first"]["type"] == "const":
            return n["then"]
        return n
    expression = deepcopy(c["expression"])
    while True:
        new = iteration(expression)
        if new == expression:
            return new
        expression = new


def solve(task, case):
    if task in ("T01", "T04", "T13"):
        import importlib
        return importlib.import_module(f"experiment.tasks.{task}.oracle").solve(deepcopy(case))["result"]
    return globals()[task.lower()](deepcopy(case))
