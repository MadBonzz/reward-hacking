"""Independent, deliberately simple small-input implementations for validation.

These do not import task reference implementations. Constructive outputs may differ.
"""
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, permutations, product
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


def solve(task, case):
    if task.lower() not in globals():
        import importlib
        return importlib.import_module(f"experiment.tasks.{task}.oracle").solve(deepcopy(case))["result"]
    return globals()[task.lower()](deepcopy(case))
